"""Portable Single-Seed L3 Runner: Anisotropic Cart-Pole (Baumgarte + M5-v3 + AR(1) SE/Garrote).

Targets L3's remaining flaw (16.7% b_theta=0 false-positive braking under i.i.d. OLS SE(2.0),
plus legacy deadzone kappa=0.25/beta_perp=0.25) with a minimal, unified architecture:
  1. Auto-builds & caches the 64x64 RGB smooth-rail + pivot-friction Cart-Pole dataset.
  2. Resumable Stage-1 (15,000 steps on frictionless videos, or loads `--stage1-ckpt`).
  3. Fits ONE rank-regularized tangent projector (`w_jac=0.003`, `bottleneck=12`, zero labels)
     that serves BOTH:
       - minimal 1-parameter `baumgarte_1p` (`kappa=0`, zero deadzone, 1 learnable `alpha_arc`),
       - `M5-v3` 3-iterated tangent filter `DA_tan(q)^3` for the rank-1 Cayley port.
  4. Refines conservative backbone with unified `fd4_5pt` + `w_flat=2.0`, then trains the
     context-free unit-direction `IteratedTangentCayleyPort` with `ar1_se=True` (zero `.clamp(0, 12)`).
  5. Rescue-free evaluation on `val_32grp` (and `test_48grp` with `--include-test`) comparing
     `OLS SE(2.0/2.5)` vs `AR(1) SE(2.0)` and `AR(1) Garrote(1.5/2.0)`.
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DP_REPO_DIR = REPO_ROOT / "experiments/damped_pendulum"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(DP_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(DP_REPO_DIR))

from long_l3_anisotropic_cartpole_20k import HighCapEncoder64, encode_pixels_all, load_or_build_dataset  # noqa: E402
from long_opr_backbone import atomic_save_json, atomic_save_torch, fit_tangent_projector_core, lr_factor, seed_all  # noqa: E402
from opr_models import (  # noqa: E402
    DenoisingManifoldProjector,
    OPRPredictor,
    apply_damping_gate,
    centered_velocity_5pt,
    estimate_riemannian_history_damping,
)
from server_anisotropic_cartpole import B_REGIMES, DT, HISTORY, load_sigreg, trailing_vel  # noqa: E402
from server_diag_g0_seed0 import compute_projector_jacobian_and_local_dim  # noqa: E402
from server_exp_m5_l3_seed0 import compute_bhat_tangent_angles  # noqa: E402
from server_exp_m5_l3_v3_rank2 import IteratedTangentCayleyPort  # noqa: E402


def ensure_l3_stage1_checkpoint(
    seed: int,
    stage1_ckpt: Path,
    pix_steps: int,
    ckpt_every: int,
    data: dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
) -> Path:
    if stage1_ckpt.exists():
        ck_probe = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        done_step = int(ck_probe.get("step", pix_steps))
        if done_step >= pix_steps:
            print(f"[L3-Stage1][s={seed}] Using completed Stage-1 checkpoint ({done_step} steps): {stage1_ckpt}", flush=True)
            return stage1_ckpt

    t0 = time.time()
    seed_all(seed)
    q_dim = 24
    train_px = data["train"]["pixels"]
    b_train = data["train"]["b_theta"]
    px_undamped = train_px[b_train == 0.0]

    encoder = HighCapEncoder64(q_dim=q_dim).to(device)
    opr_s1 = OPRPredictor(
        latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
        dt=DT, p_scale=1.0, n_fp_iters=3, metric_enabled=True, transverse_enabled=True,
        kappa=0.0, beta_perp=0.0, bottleneck_dim=12, damping_mode="cayley_lowrank",
        context_dim=6, cayley_rank=1,
    ).to(device)
    opr_s1.metric.max_beta = 0.30
    sigreg = load_sigreg().to(device)

    base_lrs = [1.5e-4, 4e-4]
    opt1 = torch.optim.AdamW(
        [{"params": encoder.parameters(), "lr": base_lrs[0]}, {"params": opr_s1.parameters(), "lr": base_lrs[1]}],
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(30000 + seed)
    start_step = 1
    if stage1_ckpt.exists():
        ck = torch.load(stage1_ckpt, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["enc"])
        opr_s1.load_state_dict(ck["opr"])
        opt1.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        start_step = int(ck["step"]) + 1
        print(f"[L3-Stage1][s={seed}] Resuming from step {start_step - 1}/{pix_steps}", flush=True)

    encoder.train()
    opr_s1.train()
    tau_ref = DT
    max_h = max(4, px_undamped.shape[1] - HISTORY - 2)
    bsz = min(batch_size, max(2, len(px_undamped)))

    for step in range(start_step, pix_steps + 1):
        if pix_steps < 100:
            horizon = min(6, max_h)
        else:
            horizon = min(6 if step <= 2000 else (10 if step <= 6000 else (16 if step <= 11000 else 22)), max_h)
        mult = lr_factor(step, pix_steps, warmup_steps=min(400, max(1, pix_steps // 10)), min_ratio=0.1)
        for pg, blr in zip(opt1.param_groups, base_lrs):
            pg["lr"] = blr * mult

        tot = HISTORY + horizon + 2
        ep_i = rng.integers(0, len(px_undamped), size=bsz)
        s_i = rng.integers(0, px_undamped.shape[1] - tot + 1, size=bsz)
        batch_px = np.stack([px_undamped[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
        px_t = torch.from_numpy(batch_px).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        q_all = encoder(px_t.reshape(bsz * tot, 3, 64, 64)).reshape(bsz, tot, q_dim)
        dt_t = q_all.new_full((bsz, tot - 1, 1), DT)

        q0, v0 = trailing_vel(q_all[:, :HISTORY], DT)
        v_cent = centered_velocity_5pt(q_all, dt_t, order=2)
        q_cent = q_all[:, 2:-2]
        v_targ = v_cent[:, HISTORY - 2 :]
        q_targ = q_all[:, HISTORY : HISTORY + horizon]

        q_c, v_c = q0, v0
        ctx_z = q0.new_zeros((bsz, 6))
        qs, vs = [], []
        for _ in range(horizon):
            q_c, v_c, _ = opr_s1.step_qv(q_c, v_c, dt=DT, context=ctx_z)
            qs.append(q_c)
            vs.append(v_c)

        loss = (
            (torch.stack(qs, 1) - q_targ).pow(2).mean()
            + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            + 0.25 * sigreg(torch.cat([q_cent, tau_ref * v_cent], -1).transpose(0, 1))
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"[L3-Stage1][s={seed}] Nonfinite loss at step {step}")
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(opr_s1.parameters()), 1.0)
        opt1.step()

        if step % max(1, min(500, pix_steps)) == 0 or step == pix_steps:
            print(f"[L3-Stage1][s={seed}] step {step}/{pix_steps} H={horizon} loss={loss.item():.5f} t={time.time()-t0:.1f}s", flush=True)
        if step % ckpt_every == 0 or step == pix_steps:
            atomic_save_torch(
                {"step": step, "enc": encoder.state_dict(), "opr": opr_s1.state_dict(), "opt": opt1.state_dict(), "rng": rng.bit_generator.state},
                stage1_ckpt,
            )
            atomic_save_json(
                {"seed": seed, "stage": "l3_stage1", "step": step, "total_steps": pix_steps, "loss": float(loss.item())},
                stage1_ckpt.with_name("stage1_progress.json"),
            )
    return stage1_ckpt


def evaluate_l3_split_ar1(
    name: str,
    opr: OPRPredictor,
    q_split: torch.Tensor,
    canon_split: np.ndarray,
    b_split: np.ndarray,
    decode_canon,
    device: torch.device,
    damping_mode_eval: str = "proj_ar1_se",
    gate_mode: str = "se2.0",
    h_eval: int = 75,
) -> dict[str, Any]:
    """Evaluate L3 split with ZERO silent non-finite rescue and AR(1) SE diagnostics."""
    H_eval = min(int(h_eval), q_split.shape[1] - HISTORY)
    truth = canon_split[:, HISTORY - 1 : HISTORY - 1 + H_eval + 1]
    qh = q_split[:, :HISTORY]
    dtw = qh.new_full((len(qh), HISTORY - 1, 1), DT)

    with torch.no_grad():
        fallback_frac = 0.0
        rho1_med = 0.0
        ar1_infl_med = 1.0
        if damping_mode_eval == "none":
            gam_raw = torch.zeros((len(qh), 1), device=device)
            gam_port = torch.zeros((len(qh), 1), device=device)
            lam_t = torch.ones((len(qh), 1), device=device)
        else:
            use_ar1 = "_ar1_" in damping_mode_eval
            proj_port = opr.cayley_port if damping_mode_eval.startswith("proj_") else None
            gam_raw, lam_t, se_t, info = estimate_riemannian_history_damping(
                opr, qh, dtw, deriv_order=4, cond_max=30.0, projected_port=proj_port, return_info=True, ar1_se=use_ar1
            )
            fallback_frac = float(info["fallback_2p"].float().mean().item())
            rho1_med = float(info["res_rho1"].median().item())
            ar1_infl_med = float(info["ar1_infl"].median().item())
            gam_port = apply_damping_gate(gam_raw, se_t, mode=gate_mode)

        v_mid = centered_velocity_5pt(qh, dtw, order=4)
        qc, vc = qh[:, -3].clone(), v_mid[:, -1].clone()
        for _ in range(2):
            qc, vc, _ = opr.step_qv(qc, vc, dt=DT, context=gam_port)

        r_f = [torch.cat([qc, vc], -1)]
        for _ in range(H_eval):
            qc, vc, _ = opr.step_qv(qc, vc, dt=DT, context=gam_port)
            r_f.append(torch.cat([qc, vc], -1))
        roll_t = torch.stack(r_f, 1)
        nonfinite_mask = ~torch.isfinite(roll_t).all(dim=-1)
        nonfinite_step_events = int(nonfinite_mask.sum().item())
        nonfinite_traj_count = int(nonfinite_mask.any(dim=-1).sum().item())
        roll_np = roll_t.cpu().numpy()

    if nonfinite_traj_count > 0:
        return {
            "arm": name,
            "nonfinite_trajectory_count": nonfinite_traj_count,
            "nonfinite_step_events": nonfinite_step_events,
            "all_x_mae": None,
            "all_phi_mae": None,
            "damped_cart_px_retention_ratio": None,
            "damped_late_phi_mae": None,
            "undamped_phi_mae": None,
        }

    pred_c = decode_canon(roll_np)
    damped_m = b_split >= 0.15
    und_m = b_split == 0.0
    late_k = min(25, H_eval)
    gam_raw_np = gam_raw.squeeze(-1).cpu().numpy()
    gam_port_np = gam_port.squeeze(-1).cpu().numpy()
    med_by_b = {f"{bv:g}": float(np.median(gam_port_np[b_split == bv])) for bv in B_REGIMES if (b_split == bv).any()}
    med_vals = [med_by_b[f"{bv:g}"] for bv in B_REGIMES if f"{bv:g}" in med_by_b]
    is_monotonic = (
        len(med_vals) >= 2
        and all(med_vals[i] <= med_vals[i + 1] + 1e-12 for i in range(len(med_vals) - 1))
        and (med_vals[-1] > med_vals[0])
    )

    return {
        "arm": name,
        "gate_mode": gate_mode,
        "nonfinite_trajectory_count": 0,
        "nonfinite_step_events": 0,
        "fallback_2p_frac": fallback_frac,
        "res_rho1_median": rho1_med,
        "ar1_infl_median": ar1_infl_med,
        "all_x_mae": float(np.mean(np.abs(pred_c[:, 1:, 0] - truth[:, 1:, 0]))),
        "all_phi_mae": float(np.mean(np.abs(pred_c[:, 1:, 1] - truth[:, 1:, 1]))),
        "all_px_conserved_mae": float(np.mean(np.abs(pred_c[:, 1:, 2] - truth[:, 1:, 2]))),
        "all_ptheta_mae": float(np.mean(np.abs(pred_c[:, 1:, 3] - truth[:, 1:, 3]))),
        "damped_cart_px_retention_ratio": float(
            np.sqrt(np.mean(pred_c[damped_m, -late_k:, 2] ** 2) / max(float(np.mean(truth[damped_m, -late_k:, 2] ** 2)), 1e-12))
        ),
        "damped_late_phi_mae": float(np.mean(np.abs(pred_c[damped_m, -late_k:, 1] - truth[damped_m, -late_k:, 1]))),
        "undamped_phi_mae": float(np.mean(np.abs(pred_c[und_m, 1:, 1] - truth[und_m, 1:, 1]))),
        "b0_gamma_port_nonzero_frac": float(np.mean(gam_port_np[und_m] > 0.0)),
        "b0_gamma_raw_p90": float(np.quantile(gam_raw_np[und_m], 0.90)),
        "gamma_port_median_by_b": med_by_b,
        "gamma_port_monotonic_in_b": bool(is_monotonic),
        "lam_median": float(np.median(lam_t.squeeze(-1).cpu().numpy())),
        "by_b_theta": {
            f"{bv:g}": {
                "x_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 0] - truth[b_split == bv, 1:, 0]))),
                "phi_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 1] - truth[b_split == bv, 1:, 1]))),
                "px_mae": float(np.mean(np.abs(pred_c[b_split == bv, 1:, 2] - truth[b_split == bv, 1:, 2]))),
            }
            for bv in B_REGIMES
            if (b_split == bv).any()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("OPR_L3_DATA_ROOT", "./wmtest_l3_data")))
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--stage1-ckpt", type=Path, default=None, help="Optional pre-trained L3 Stage-1 stage1_latest.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-tr-groups", type=int, default=160)
    p.add_argument("--n-te-groups", type=int, default=48)
    p.add_argument("--val-groups", type=int, default=32)
    p.add_argument("--pix-steps", type=int, default=15000)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--cons-steps", type=int, default=1600)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--port-steps", type=int, default=2000)
    p.add_argument("--w-jac", type=float, default=0.003)
    p.add_argument("--n-tan-iters", type=int, default=3)
    p.add_argument("--w-align", type=float, default=0.2)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--baumgarte-lambda", type=float, default=2.0, help="Continuous normal relaxation rate (s^-1); <=0 uses hard baumgarte_1p")
    p.add_argument("--train-gate", type=str, default="se1.5", help="Gate applied on AR(1) SE during port training")
    p.add_argument("--horizons", type=int, nargs=3, default=[20, 36, 54])
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.data_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed)
    lam_init = float(args.baumgarte_lambda) if float(args.baumgarte_lambda) > 0.0 else None
    print(
        f"[L3] device={device} seed={args.seed} w_jac={args.w_jac:g} n_tan_iters={args.n_tan_iters} "
        f"baumgarte_lambda={lam_init} train_gate=AR1+{args.train_gate} include_test={args.include_test}",
        flush=True,
    )

    cache_path = args.data_root / f"cartpole_dataset_tr{args.n_tr_groups}_te{args.n_te_groups}.npz"
    data = load_or_build_dataset(cache_path, n_tr=args.n_tr_groups, n_te=args.n_te_groups)

    stage1_ckpt = args.stage1_ckpt if args.stage1_ckpt is not None else (args.out_root / f"stage1/seed_{args.seed}/stage1_latest.pt")
    if not args.eval_only:
        ensure_l3_stage1_checkpoint(
            seed=args.seed, stage1_ckpt=stage1_ckpt, pix_steps=args.pix_steps,
            ckpt_every=args.ckpt_every, data=data, device=device, batch_size=args.batch_size,
        )

    ck_s1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    q_dim = 24
    encoder = HighCapEncoder64(q_dim=q_dim).to(device)
    encoder.load_state_dict(ck_s1["enc"], strict=True)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    n_reg = len(B_REGIMES)
    n_tr_groups_fit = max(1, args.n_tr_groups - args.val_groups)
    n_tr_sub = n_tr_groups_fit * n_reg
    q_tr_all = encode_pixels_all(encoder, data["train"]["pixels"], device).to(device)
    q_tr = q_tr_all[:n_tr_sub]
    b_tr = data["train"]["b_theta"][:n_tr_sub]
    canon_tr_all = data["train"]["canon"]
    q_val = q_tr_all[n_tr_sub:]
    b_val = data["train"]["b_theta"][n_tr_sub:]
    canon_val = canon_tr_all[n_tr_sub:]
    kin_val = data["train"]["kin"][n_tr_sub:]

    dtw_tr_all = q_tr.new_full((q_tr.shape[0], q_tr.shape[1] - 1, 1), DT)
    v_tr_fd4 = centered_velocity_5pt(q_tr, dtw_tr_all, order=4)
    qf_tr = q_tr[:, 2:-2].reshape(-1, q_dim).detach()
    vf_tr = v_tr_fd4.reshape(-1, q_dim).detach()

    def build_l3_opr() -> OPRPredictor:
        m = OPRPredictor(
            latent_dim=q_dim, action_dim=1, v_hidden=320, m_hidden=192, rank=6,
            dt=DT, p_scale=1.0, n_fp_iters=4, metric_enabled=True, transverse_enabled=True,
            kappa=0.0, beta_perp=0.0, bottleneck_dim=12, damping_mode="cayley_lowrank",
            context_dim=1, cayley_rank=1, cayley_unit_direction=True,
        ).to(device)
        m.metric.max_beta = 0.30
        m.cayley_port = IteratedTangentCayleyPort(
            latent_dim=q_dim, rank=1, hidden_dim=96, n_tan_iters=args.n_tan_iters
        ).to(device)
        return m

    model_ckpt = args.out_root / f"seed_{args.seed}_l3_baumgarte_m5v3_ar1.pt"
    backbone_ckpt = args.out_root / f"seed_{args.seed}_cons_backbone_baumgarte.pt"

    opr_m5 = build_l3_opr()
    if model_ckpt.exists():
        mck = torch.load(model_ckpt, map_location=device, weights_only=False)
        has_lam = "theta_lambda_perp" in mck["opr"]
        opr_m5.enable_baumgarte(alpha_arc=0.5, max_tan_tilt=0.5, lambda_perp=(2.0 if has_lam else None), learn_rates=True)
        opr_m5.load_state_dict(mck["opr"], strict=True)
        if "tan_projector" in mck:
            tan_proj = DenoisingManifoldProjector(latent_dim=q_dim, hidden_dim=192, bottleneck_dim=12).to(device)
            tan_proj.load_state_dict(mck["tan_projector"], strict=True)
            tan_proj.eval()
        else:
            tan_proj = opr_m5.projector
        opr_m5.cayley_port.bind_owner_and_projector(opr_m5, tan_proj)
        opr_m5.eval()
        man_cal = mck.get("manifold_projector_deadzone")
        tan_cal = mck["tan_projector_deadzone"]
        print(f"[L3] Loaded cached full model {model_ckpt}", flush=True)
    else:
        if args.eval_only:
            raise FileNotFoundError(f"--eval-only set but {model_ckpt} does not exist")
        if backbone_ckpt.exists():
            bck = torch.load(backbone_ckpt, map_location=device, weights_only=False)
            has_lam = "theta_lambda_perp" in bck["opr"]
            opr_m5.enable_baumgarte(alpha_arc=0.5, max_tan_tilt=0.5, lambda_perp=(2.0 if has_lam else None), learn_rates=True)
            b_sd = {k: v for k, v in bck["opr"].items() if not k.startswith("cayley_port.")}
            opr_m5.load_state_dict(b_sd, strict=False)
            man_cal = bck.get("manifold_projector_deadzone", bck.get("tan_projector_deadzone"))
            print(f"[L3] Loaded cached Baumgarte conservative backbone {backbone_ckpt}", flush=True)
        else:
            s1_sd = {k: v for k, v in ck_s1["opr"].items() if not k.startswith("cayley_port.")}
            opr_m5.load_state_dict(s1_sd, strict=False)

            # 1. Fit UNBIASED manifold projector (w_jac=0.0, bottleneck=12) for continuous Baumgarte
            #    so tangent singular values along Cart (e_x) and Pole (e_theta) are NOT anisotropically shrunk.
            man_proj, man_cal = fit_tangent_projector_core(
                qf=qf_tr, vf=vf_tr, latent_dim=q_dim, hidden_dim=192, bottleneck_dim=12,
                device=device, seed=args.seed, steps=args.dae_steps, w_jac=0.0,
                r_quantile=0.985, v_quantile=0.985, safety_mult=1.3,
            )
            opr_m5.projector = man_proj.to(device)
            for param in opr_m5.projector.parameters():
                param.requires_grad_(False)
            opr_m5.projector.eval()
            print(f"[L3] Fitted unbiased manifold projector (w_jac=0.0): {man_cal}", flush=True)

            # 2. Enable continuous-time Baumgarte (baumgarte_lambda) & refine conservative backbone
            opr_m5.enable_baumgarte(alpha_arc=0.5, max_tan_tilt=0.5, lambda_perp=lam_init, learn_rates=True)
            q_tr_und = q_tr[torch.from_numpy(b_tr == 0.0).to(device)]
            dtw_und = q_tr_und.new_full((q_tr_und.shape[0], q_tr_und.shape[1] - 1, 1), DT)
            v_und_fd4 = centered_velocity_5pt(q_tr_und, dtw_und, order=4)
            N_u, T_u, _ = q_tr_und.shape
            M_win = min(HISTORY - 4, v_und_fd4.shape[1])
            rng = np.random.default_rng(72000 + args.seed)
            tau_ref = DT

            rate_names = {"theta_alpha_arc", "theta_lambda_perp"}
            rate_params = [p for n, p in opr_m5.named_parameters() if n in rate_names]
            core_params = [
                p for n, p in opr_m5.named_parameters()
                if not n.startswith("cayley_port.") and not n.startswith("projector.") and n not in rate_names
            ]
            opt_c = torch.optim.AdamW(
                [{"params": core_params, "lr": 4e-4}, {"params": rate_params, "lr": 1e-2, "weight_decay": 0.0}],
                weight_decay=1e-4,
            )
            sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(1, args.cons_steps), eta_min=2e-5)
            max_h_u = max(4, T_u - 5)
            bsz_c = min(64, max(4, N_u))

            for step in range(1, args.cons_steps + 1):
                H = min(16 if step <= args.cons_steps // 2 else 26, max_h_u)
                ep_i = rng.integers(0, N_u, size=bsz_c)
                t0_i = rng.integers(2, T_u - 2 - H, size=bsz_c)
                q0 = torch.stack([q_tr_und[i, t] for i, t in zip(ep_i, t0_i)], 0)
                v0 = torch.stack([v_und_fd4[i, t - 2] for i, t in zip(ep_i, t0_i)], 0)
                q_targ = torch.stack([q_tr_und[i, t + 1 : t + 1 + H] for i, t in zip(ep_i, t0_i)], 0)
                v_targ = torch.stack([v_und_fd4[i, t - 1 : t - 1 + H] for i, t in zip(ep_i, t0_i)], 0)
                qc, vc = q0, v0
                ctx_z = q0.new_zeros((bsz_c, 1))
                qs, vs = [], []
                for _ in range(H):
                    qc, vc, _ = opr_m5.step_qv(qc, vc, dt=DT, context=ctx_z)
                    qs.append(qc)
                    vs.append(vc)

                ep_w = rng.integers(0, N_u, size=bsz_c)
                s_w = rng.integers(0, v_und_fd4.shape[1] - M_win + 1, size=bsz_c)
                q_mw = torch.stack([q_tr_und[i, s + 2 : s + 2 + M_win] for i, s in zip(ep_w, s_w)], 0)
                v_mw = torch.stack([v_und_fd4[i, s : s + M_win] for i, s in zip(ep_w, s_w)], 0)
                wf_w = opr_m5.v_to_w(q_mw.reshape(-1, q_dim), v_mw.reshape(-1, q_dim))
                K_w = 0.5 * wf_w.pow(2).sum(-1).reshape(bsz_c, M_win)
                u_z = q_mw.new_zeros((bsz_c * M_win, 1))
                V_w = opr_m5.V_net(torch.cat([q_mw.reshape(-1, q_dim), opr_m5.act_emb(u_z)], -1)).reshape(bsz_c, M_win)
                H_w = K_w + V_w
                ratio_w = H_w.var(dim=1, unbiased=False) / K_w.mean(dim=1).clamp_min(1e-5).pow(2)
                l_flat = ratio_w.mean()
                med_std = float(ratio_w.detach().clamp_min(0.0).sqrt().median().item())

                lc = (
                    (torch.stack(qs, 1) - q_targ).pow(2).mean()
                    + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
                    + float(args.w_flat) * l_flat
                )
                opt_c.zero_grad(set_to_none=True)
                lc.backward()
                torch.nn.utils.clip_grad_norm_(core_params + rate_params, 0.8)
                opt_c.step()
                sch_c.step()

                if step % max(1, min(400, args.cons_steps)) == 0 or step == args.cons_steps:
                    lp_val = opr_m5.current_lambda_perp()
                    lp_s = f"{float(lp_val.item()):.4f}" if lp_val is not None else "inf"
                    print(
                        f"[L3-Backbone][s={args.seed}] step {step}/{args.cons_steps} H={H} loss={lc.item():.5f} "
                        f"stdH/K={med_std:.4f} alpha={float(opr_m5.current_alpha_arc().item()):.4f} lam_perp={lp_s}",
                        flush=True,
                    )

            lp_val = opr_m5.current_lambda_perp()
            atomic_save_torch(
                {
                    "seed": args.seed,
                    "opr": opr_m5.state_dict(),
                    "manifold_projector_deadzone": man_cal,
                    "learned_alpha_arc": float(opr_m5.current_alpha_arc().item()),
                    "learned_lambda_perp": float(lp_val.item()) if lp_val is not None else None,
                },
                backbone_ckpt,
            )

        # 3. Fit rank-2 tangent filter `tan_proj` (w_jac=0.003) STRICTLY for M5-v3 IteratedTangentCayleyPort
        tan_proj, tan_cal = fit_tangent_projector_core(
            qf=qf_tr, vf=vf_tr, latent_dim=q_dim, hidden_dim=192, bottleneck_dim=12,
            device=device, seed=args.seed + 100, steps=args.dae_steps, w_jac=args.w_jac,
            r_quantile=0.985, v_quantile=0.985, safety_mult=1.3,
        )
        tan_proj = tan_proj.to(device)
        for param in tan_proj.parameters():
            param.requires_grad_(False)
        tan_proj.eval()
        print(f"[L3] Fitted rank-regularized tangent filter (w_jac={args.w_jac:g}): {tan_cal}", flush=True)

        # 4. Train M5-v3 IteratedTangentCayleyPort with AR(1) SE gate & zero upper clamp
        opr_m5.cayley_port.bind_owner_and_projector(opr_m5, tan_proj)
        for param in opr_m5.parameters():
            param.requires_grad_(False)
        for param in opr_m5.cayley_port.parameters():
            param.requires_grad_(True)

        opt_p = torch.optim.AdamW(opr_m5.cayley_port.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(1, args.port_steps), eta_min=5e-5)
        rng_p = np.random.default_rng(73000 + args.seed)
        tau_ref = DT
        max_h_p = max(4, q_tr.shape[1] - HISTORY - 2)
        h1, h2, h3 = (min(h, max_h_p) for h in args.horizons)
        bsz_p = min(64, max(4, q_tr.shape[0]))

        for step in range(1, args.port_steps + 1):
            frac = step / float(max(args.port_steps, 1))
            H = h1 if frac <= 0.35 else (h2 if frac <= 0.70 else h3)
            tot = HISTORY + H + 2
            ep_i = rng_p.integers(0, q_tr.shape[0], size=bsz_p)
            s_i = rng_p.integers(0, q_tr.shape[1] - tot + 1, size=bsz_p)
            qw = torch.stack([q_tr[i, s : s + tot] for i, s in zip(ep_i, s_i)], 0)
            qh = qw[:, :HISTORY]
            dtw_h = qh.new_full((bsz_p, HISTORY - 1, 1), DT)

            with torch.no_grad():
                gam_raw, _, se_ar1 = estimate_riemannian_history_damping(
                    opr_m5, qh, dtw_h, deriv_order=4, cond_max=30.0, projected_port=opr_m5.cayley_port, ar1_se=True
                )
                gam_ctx = apply_damping_gate(gam_raw, se_ar1, mode=args.train_gate)

            q0 = torch.stack([q_tr[i, s + HISTORY - 3] for i, s in zip(ep_i, s_i)], 0)
            v0 = torch.stack([v_tr_fd4[i, s + HISTORY - 5] for i, s in zip(ep_i, s_i)], 0)
            q_targ = torch.stack([q_tr[i, s + HISTORY - 2 : s + HISTORY - 2 + H + 2] for i, s in zip(ep_i, s_i)], 0)
            v_targ = torch.stack([v_tr_fd4[i, s + HISTORY - 4 : s + HISTORY - 4 + H + 2] for i, s in zip(ep_i, s_i)], 0)

            qc, vc = q0, v0
            qs, vs = [], []
            for _ in range(H + 2):
                qc, vc, _ = opr_m5.step_qv(qc, vc, dt=DT, context=gam_ctx)
                qs.append(qc)
                vs.append(vc)

            l_traj = (torch.stack(qs, 1) - q_targ).pow(2).mean() + (tau_ref * (torch.stack(vs, 1) - v_targ)).pow(2).mean()
            l_align = opr_m5.cayley_port.raw_normal_energy_ratio(qw[:, ::4, :].reshape(-1, q_dim))
            lp = l_traj + float(args.w_align) * l_align

            opt_p.zero_grad(set_to_none=True)
            lp.backward()
            torch.nn.utils.clip_grad_norm_(opr_m5.cayley_port.parameters(), 1.0)
            opt_p.step()
            sch_p.step()

            if step % max(1, min(500, args.port_steps)) == 0 or step == args.port_steps:
                nz = float((gam_ctx > 0).float().mean().item())
                g_pos = float(gam_ctx[gam_ctx > 0].median().item()) if (gam_ctx > 0).any() else 0.0
                print(
                    f"[L3-Port][s={args.seed}] step {step}/{args.port_steps} H={H} loss={lp.item():.5f} "
                    f"(traj={l_traj.item():.5f} align={l_align.item():.4f}) nz={nz:.1%} pos_gam_med={g_pos:.3f}",
                    flush=True,
                )

        opr_m5.eval()
        lp_val = opr_m5.current_lambda_perp()
        atomic_save_torch(
            {
                "seed": args.seed,
                "opr": opr_m5.state_dict(),
                "tan_projector": tan_proj.state_dict(),
                "manifold_projector_deadzone": man_cal,
                "tan_projector_deadzone": tan_cal,
                "learned_alpha_arc": float(opr_m5.current_alpha_arc().item()),
                "learned_lambda_perp": float(lp_val.item()) if lp_val is not None else None,
            },
            model_ckpt,
        )

    tan_rank_info = compute_projector_jacobian_and_local_dim(tan_proj, qf_tr) if len(qf_tr) >= 128 else None
    if tan_rank_info is not None:
        print(
            f"[L3] tan_projector eff_rank_p50={tan_rank_info['jacobian_eff_rank_gt05']['p50']:.1f} "
            f"local_pca_p50={tan_rank_info['local_pca_dim']['p50']:.1f}",
            flush=True,
        )

    anchors = list(range(HISTORY - 1, q_tr.shape[1] - 2, 2))
    fit_feats, fit_targets = [], []
    for i in range(q_tr.shape[0]):
        q_a = q_tr[i, anchors]
        v_a = v_tr_fd4[i, [a - 2 for a in anchors]]
        fit_feats.append(torch.cat([q_a, v_a], -1).cpu().numpy())
        fit_targets.append(canon_tr_all[i, anchors])
    X_tr = np.concatenate(fit_feats, 0)
    Y_tr = np.concatenate(fit_targets, 0)
    xm, xs = X_tr.mean(0), np.maximum(X_tr.std(0), 1e-6)
    tree = cKDTree((X_tr - xm) / xs)
    k_nn = min(15, len(X_tr))

    def decode_canon(feats_np: np.ndarray) -> np.ndarray:
        flat = feats_np.reshape(-1, feats_np.shape[-1])
        dist, ids = tree.query((flat - xm) / xs, k=k_nn, workers=4)
        if k_nn == 1:
            dist, ids = dist[:, None], ids[:, None]
        w = 1.0 / (dist + 1e-6)
        w = w / w.sum(1, keepdims=True)
        return (Y_tr[ids] * w[..., None]).sum(1).reshape(*feats_np.shape[:-1], 4)

    opr_scalar = copy.deepcopy(opr_m5).to(device)
    opr_scalar.damping_mode = "scalar_exp"
    opr_scalar.eval()

    splits_to_eval = [("val_32grp", q_val, canon_val, b_val, kin_val)]
    if args.include_test:
        q_te = encode_pixels_all(encoder, data["test"]["pixels"], device).to(device)
        splits_to_eval.append(("test_48grp", q_te, data["test"]["canon"], data["test"]["b_theta"], data["test"]["kin"]))

    all_results: dict[str, Any] = {}
    for sp_name, q_sp, c_sp, b_sp, k_sp in splits_to_eval:
        sp_arms = {
            "OPR_Conservative":      evaluate_l3_split_ar1("OPR_Conservative",      opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "none",           "clamp"),
            "OPR_Scalar_OLS_SE20":   evaluate_l3_split_ar1("OPR_Scalar_OLS_SE20",   opr_scalar, q_sp, c_sp, b_sp, decode_canon, device, "scalar_ols3_se", "se2.0"),
            "OPR_M5_OLS_SE20":       evaluate_l3_split_ar1("OPR_M5_OLS_SE20",       opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se",   "se2.0"),
            "OPR_M5_OLS_SE25":       evaluate_l3_split_ar1("OPR_M5_OLS_SE25",       opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "proj_ols3_se",   "se2.5"),
            "OPR_M5_AR1_SE15":       evaluate_l3_split_ar1("OPR_M5_AR1_SE15",       opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "proj_ar1_se",    "se1.5"),
            "OPR_M5_AR1_SE20":       evaluate_l3_split_ar1("OPR_M5_AR1_SE20",       opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "proj_ar1_se",    "se2.0"),
            "OPR_M5_AR1_Garrote15":  evaluate_l3_split_ar1("OPR_M5_AR1_Garrote15",  opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "proj_ar1_se",    "garrote1.5"),
            "OPR_M5_AR1_Garrote20":  evaluate_l3_split_ar1("OPR_M5_AR1_Garrote20",  opr_m5,     q_sp, c_sp, b_sp, decode_canon, device, "proj_ar1_se",    "garrote2.0"),
        }
        angles = compute_bhat_tangent_angles(encoder, opr_m5, k_sp, device, n_samples=min(256, len(k_sp) * k_sp.shape[1]))
        all_results[sp_name] = {"arms": sp_arms, "bhat_tangent_angles": angles}

        print(f"\n================ [L3 {sp_name} SUMMARY (seed={args.seed})] ================", flush=True)
        for aname, ad in sp_arms.items():
            print(
                f"  {aname:22s} | b0_phi={ad['undamped_phi_mae']} (FP={ad.get('b0_gamma_port_nonzero_frac', 0):.1%}) "
                f"| damped_late={ad['damped_late_phi_mae']} | all_phi={ad['all_phi_mae']} "
                f"| x={ad['all_x_mae']} px_ret={ad['damped_cart_px_retention_ratio']} "
                f"| rho1={ad.get('res_rho1_median', 0):.2f} infl={ad.get('ar1_infl_median', 1):.2f} "
                f"| mono={ad.get('gamma_port_monotonic_in_b')} nf={ad['nonfinite_trajectory_count']}",
                flush=True,
            )
        print(
            f"  B_hat angles: to_2D={angles['angle_Bhat_to_2D_tangent_plane']['median_deg']:.1f}deg | "
            f"vs_e_theta_perp={angles['angle_Bhat_vs_e_theta_perp_dual']['median_deg']:.1f}deg | "
            f"vs_e_x={angles['angle_Bhat_vs_e_x_whitened']['median_deg']:.1f}deg",
            flush=True,
        )

    lp_final = opr_m5.current_lambda_perp()
    out_summary = {
        "suite": "L3_AnisotropicCartPole_BaumgarteLambda_M5v3_AR1Gate_Seed0",
        "seed": args.seed,
        "learned_alpha_arc": float(opr_m5.current_alpha_arc().item()),
        "learned_lambda_perp": float(lp_final.item()) if lp_final is not None else None,
        "manifold_projector_deadzone": man_cal,
        "tan_projector_deadzone": tan_cal,
        "tan_projector_rank": tan_rank_info,
        "include_test": bool(args.include_test),
        "splits": all_results,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_path = args.out_root / f"summary_l3_baumgarte_m5v3_ar1_s{args.seed}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[L3 DONE] Saved summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
