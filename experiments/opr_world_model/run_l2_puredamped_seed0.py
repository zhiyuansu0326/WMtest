"""Portable Single-Seed L2 Runner (Pure-Damped Training, ZERO b=0 Videos).

Targets L2's exact remaining bottlenecks with minimal, clean upgrades:
  1. 100% pure-damped (`b > 0` only, ZERO `b = 0` videos in training or readout!).
  2. Resumable Stage-1 (20,000 steps, `H` in {4,8,12,16}, or loads existing `--stage1-ckpt`).
  3. Stage-2 (800 steps on `b > 0` ONLY) combining:
       - Minimal 1-parameter `baumgarte_1p` (`kappa=0`, zero deadzone, 1 learnable `alpha_arc`),
         replacing legacy `conserve_e` (`kappa=0.05, beta_perp=0.18`).
       - **Cross-Window Work-Energy Flatness**: on each damped episode, pairs `sg(gamma)` from
         an earlier (higher-amplitude) window with a later (lower-amplitude) window and vice versa,
         preventing `(G, V)` from hiding amplitude-dependent energy leakage inside single-window OLS.
  4. Rescue-free evaluation on `Val-Long`, `Test-A` (unseen `b=0`), `Test-Single`, and `Test-Multi`
     (explicitly reporting `b=0.05` MAE) across `OLS SE(2.0/1.0)` vs `AR(1) SE` & `Garrote` gates.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DP_REPO_DIR = REPO_ROOT / "experiments/damped_pendulum"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(DP_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(DP_REPO_DIR))

from run_l1_baumgarte_3seed import ensure_datasets  # noqa: E402


def parity_horizon(step: int, total_steps: int) -> int:
    if total_steps < 100:
        return 4 if step <= total_steps // 2 else 8
    if step <= 1500:
        return 4
    if step <= 5000:
        return 8
    if step <= 12000:
        return 12
    return 16


def work_flatness_per_traj(
    model,
    qn_mid: torch.Tensor,
    vn_mid: torch.Tensor,
    gam_frame_detached: torch.Tensor,
) -> torch.Tensor:
    """Return per-trajectory Var_t[K + V + sg(gamma) * W] / (mean_t K)^2 of shape (B,)."""
    B, M, d = qn_mid.shape
    qf = qn_mid.reshape(B * M, d)
    vf = vn_mid.reshape(B * M, d)
    wf = model.opr.v_to_w(qf, vf)
    w_norm2 = wf.pow(2).sum(dim=-1).reshape(B, M)
    K = 0.5 * w_norm2
    u_zero = qf.new_zeros((B * M, model.opr.action_dim))
    V = model.opr.V_net(torch.cat([qf, model.opr.act_emb(u_zero)], dim=-1)).reshape(B, M)

    inc = 0.5 * (w_norm2[:, :-1] + w_norm2[:, 1:])  # dt_frame = 1.0
    W = torch.cat([inc.new_zeros(B, 1), inc.cumsum(dim=1)], dim=1)
    E_comp = K + V + gam_frame_detached.clamp_min(0.0) * W

    var_E = E_comp.var(dim=1, unbiased=False)
    mean_K = K.mean(dim=1).clamp_min(1e-5)
    return var_E / mean_K.pow(2)


def rollout_damped_or_antidamped_substep(
    model,
    q0_raw: torch.Tensor,
    v0_raw: torch.Tensor,
    gam_frame: torch.Tensor,
    horizon: int,
    n_substeps: int = 2,
    anti_damped: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable substepped Strang rollout with -gamma (forward) or +gamma (time-reversed parity)."""
    s = float(model.coord_scale)
    qc = q0_raw / s
    vc = v0_raw / s
    dt_sub = 1.0 / float(n_substeps)
    h_col = qc.new_full((len(qc), 1), dt_sub)
    u_zero = qc.new_zeros((len(qc), 1))
    sign = +1.0 if anti_damped else -1.0
    half_factor = torch.exp((0.5 * sign * dt_sub) * gam_frame.clamp_min(0.0))

    qs, vs = [], []
    opr = model.opr
    for _ in range(horizon):
        for _ in range(n_substeps):
            st0 = opr.metric.cached_state(qc) if opr.metric is not None else None
            w = (opr.metric.l_inv_mul_cached(st0, vc) if st0 is not None else opr.v_to_w(qc, vc)) * half_factor
            w, _ = opr.transverse_half_step(qc, w, m_st=st0, return_gate=False, h_step=h_col)
            p0 = opr.metric.lt_inv_mul_cached(st0, w) if st0 is not None else opr.w_to_p(qc, w)

            qc, p1, st1 = opr.step_conservative_qp(qc, p0, u_zero, h_col, st0=st0)

            w1 = opr.metric.lt_mul_cached(st1, p1) if st1 is not None else opr.p_to_w(qc, p1)
            w1, _ = opr.transverse_half_step(qc, w1, m_st=st1, return_gate=False, h_step=h_col)
            w1 = w1 * half_factor
            vc = opr.metric.l_mul_cached(st1, w1) if st1 is not None else opr.w_to_v(qc, w1)
        qs.append(qc * s)
        vs.append(vc * s)
    return torch.stack(qs, dim=1), torch.stack(vs, dim=1)


def ensure_l2_stage1_checkpoint(
    seed: int,
    stage1_ckpt: Path,
    steps: int,
    ckpt_every: int,
    tr_samp,
    device: torch.device,
    batch_size: int = 32,
) -> Path:
    from long_opr_backbone import (
        HISTORY,
        TARGET_TAIL,
        OfficialConvOPR32D,
        atomic_save_json,
        atomic_save_torch,
        lr_factor,
        p_interp_series,
        seed_all,
    )

    if stage1_ckpt.exists():
        ck_probe = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
        done_step = int(ck_probe.get("step", steps))
        if done_step >= steps:
            print(f"[L2-Stage1][s={seed}] Using completed checkpoint ({done_step} steps): {stage1_ckpt}", flush=True)
            return stage1_ckpt

    t0 = time.time()
    seed_all(seed)
    model = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp").to(device)
    enc_params = list(model.encoder.parameters()) + list(model.projector.parameters()) + list(model.history_initializer.parameters())
    opr_params = [p for p in model.opr.parameters() if p.requires_grad]
    base_lrs = [5e-5, 1.8e-4]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": base_lrs[0]}, {"params": opr_params, "lr": base_lrs[1]}],
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(20000 + seed)
    start_step = 1
    if stage1_ckpt.exists():
        ck = torch.load(stage1_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng_state"]
        start_step = int(ck["step"]) + 1
        print(f"[L2-Stage1][s={seed}] Resuming from step {start_step - 1}/{steps}", flush=True)

    model.train()
    model.opr.kappa = 0.0
    model.opr.beta_perp = 0.0
    model.opr.transverse_jacobian_proj = False
    model.opr.transverse_baumgarte = False
    model.opr.n_fp_iters = 2
    s_coord = float(model.coord_scale)
    max_h = max(4, tr_samp.pixels.shape[1] - HISTORY - TARGET_TAIL)

    for step in range(start_step, steps + 1):
        H = min(parity_horizon(step, steps), max_h)
        H_bwd = min(H, 14)
        mult = lr_factor(step, steps, warmup_steps=min(500, max(1, steps // 10)), min_ratio=0.1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        px = tr_samp.sample_batch(rng, batch_size=batch_size, total_frames=HISTORY + H + TARGET_TAIL, device=device)
        z_hist = model.encode_pixels(px[:, :HISTORY])
        z_fut = model.encode_pixels(px[:, HISTORY:])
        z = torch.cat([z_hist, z_fut], dim=1)
        p_ref = p_interp_series(z, 1.0)

        with torch.no_grad():
            gam_frame = model.estimate_gamma_frame(z_hist.detach(), deriv_order=4).clamp(0.0, 0.25)

        q0, p0 = model.initial_qp(z_hist)
        q_fwd, p_fwd = model.rollout_from_qp(q0, p0, horizon=H, gam_frame=gam_frame, calibrated=False)
        loss_fwd = F.mse_loss(q_fwd, z[:, HISTORY : HISTORY + H]) + F.mse_loss(p_fwd, p_ref[:, HISTORY : HISTORY + H])

        qc_b, vc_b = z[:, HISTORY - 1] / s_coord, -p_ref[:, HISTORY - 1] / s_coord
        anti_decay = torch.exp(+0.5 * gam_frame)
        qb_list, pb_list = [], []
        for _ in range(H_bwd):
            w = model.opr.v_to_w(qc_b, vc_b) * anti_decay
            pb_in = model.opr.w_to_p(qc_b, w)
            qc_b, pb_out, st1 = model.opr.step_conservative_qp(
                qc_b, pb_in, qc_b.new_zeros((len(qc_b), 1)), qc_b.new_ones((len(qc_b), 1))
            )
            w1 = (model.opr.metric.lt_mul_cached(st1, pb_out) if st1 is not None else model.opr.p_to_w(qc_b, pb_out)) * anti_decay
            vc_b = model.opr.metric.l_mul_cached(st1, w1) if st1 is not None else model.opr.w_to_v(qc_b, w1)
            qb_list.append(qc_b * s_coord)
            pb_list.append(-vc_b * s_coord)

        idx_bwd = [HISTORY - 1 - k for k in range(1, H_bwd + 1)]
        loss_bwd = F.mse_loss(torch.stack(qb_list, dim=1), z[:, idx_bwd]) + F.mse_loss(torch.stack(pb_list, dim=1), p_ref[:, idx_bwd])
        phase = torch.cat([z[:, 2:-2], p_ref[:, 2:-2]], dim=-1)
        reg_loss = model.sigreg(phase.transpose(0, 1))
        loss = loss_fwd + 0.5 * loss_bwd + 0.25 * reg_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"[L2-Stage1][s={seed}] Nonfinite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(500, steps)) == 0 or step == steps:
            print(
                f"[L2-Stage1][s={seed}] step {step}/{steps} H={H} loss={loss.item():.5f} "
                f"(fwd={loss_fwd.item():.5f} bwd={loss_bwd.item():.5f} gam_med={gam_frame.median().item()*10:.3f}) "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )
        if step % ckpt_every == 0 or step == steps:
            atomic_save_torch(
                {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "rng_state": rng.bit_generator.state},
                stage1_ckpt,
            )
            atomic_save_json(
                {"seed": seed, "stage": "l2_stage1", "step": step, "total_steps": steps, "loss": float(loss.item())},
                stage1_ckpt.with_name("stage1_progress.json"),
            )
    return stage1_ckpt


def train_or_load_l2_stage2(
    seed: int,
    stage1_ckpt: Path,
    stage2_ckpt: Path,
    tr_samp,
    dae_steps: int,
    harm_steps: int,
    w_flat: float,
    w_xflat: float,
    lr: float,
    device: torch.device,
    eval_only: bool = False,
):
    from long_opr_backbone import (
        HISTORY,
        OfficialConvOPR32D,
        atomic_save_torch,
        encode_split_pixels,
        fit_deadzone_projector,
        seed_all,
    )
    from opr_models import DenoisingManifoldProjector, centered_velocity_5pt, estimate_riemannian_history_damping

    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp").to(device)

    if stage2_ckpt.exists():
        ck2 = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)
        proj_h = ck2["model"]["opr.projector.fc1.weight"].shape[0]
        mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=proj_h, bottleneck_dim=16).to(device)
        mod.opr.enable_baumgarte(alpha_arc=1.0, max_tan_tilt=0.5, lambda_perp=None, learn_rates=True)
        mod.load_state_dict(ck2["model"], strict=True)
        mod.opr.n_fp_iters = 3
        mod.eval()
        z_tr = encode_split_pixels(mod, tr_samp.pixels, device)
        print(f"[L2-Stage2][s={seed}] Loaded cached {stage2_ckpt.name} (alpha_arc={float(mod.opr.current_alpha_arc().item()):.4f})", flush=True)
        return mod, z_tr, ck2.get("train_log", [])

    if eval_only:
        raise FileNotFoundError(f"--eval-only set but {stage2_ckpt} does not exist")

    ck1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    mod.load_state_dict(ck1["model"], strict=False)
    mod.eval()
    for p in list(mod.encoder.parameters()) + list(mod.projector.parameters()) + list(mod.history_initializer.parameters()):
        p.requires_grad_(False)

    # Encode strictly b > 0 training split (ZERO b=0 videos!)
    z_tr = encode_split_pixels(mod, tr_samp.pixels, device)
    dz_cal = fit_deadzone_projector(mod, z_tr, device=device, seed=seed, steps=dae_steps, w_jac=0.0)
    print(f"[L2-Stage2][s={seed}] Fitted projector (w_jac=0.0, b>0 only): {dz_cal}", flush=True)

    mod.opr.enable_baumgarte(alpha_arc=1.0, max_tan_tilt=0.5, lambda_perp=None, learn_rates=True)
    mod.opr.n_fp_iters = 3
    for p in mod.opr.parameters():
        p.requires_grad_(True)
    for p in mod.opr.projector.parameters():
        p.requires_grad_(False)
    mod.opr.gamma_scale.data.fill_(1.0)
    mod.opr.gamma_bias.data.fill_(0.0)
    mod.opr.gamma_scale.requires_grad_(False)
    mod.opr.gamma_bias.requires_grad_(False)

    scalar_params = [p for n, p in mod.opr.named_parameters() if p.requires_grad and n == "theta_alpha_arc"]
    core_params = [p for n, p in mod.opr.named_parameters() if p.requires_grad and n != "theta_alpha_arc"]
    opt = torch.optim.AdamW(
        [{"params": core_params, "lr": float(lr)}, {"params": scalar_params, "lr": 1.0e-2, "weight_decay": 0.0}],
        weight_decay=1e-4,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, harm_steps), eta_min=1e-5)

    z_dev = z_tr.to(device)
    N, T_tot, _ = z_dev.shape
    dt_all = torch.ones((N, T_tot - 1, 1), device=device, dtype=z_dev.dtype)
    v_fd4 = centered_velocity_5pt(z_dev, dt_all, order=4)
    s_coord = float(mod.coord_scale)

    seed_all(seed + 71000)
    rng = np.random.default_rng(71000 + seed)
    B_sz = min(48, max(4, N))
    dt_hist = torch.ones((B_sz, HISTORY - 1, 1), device=device, dtype=z_dev.dtype)
    train_log: list[dict[str, float]] = []
    t0 = time.time()

    max_H_avail = max(4, T_tot - 3 - 18)
    for step in range(1, harm_steps + 1):
        frac = step / float(max(harm_steps, 1))
        H_fwd = min(24 if frac <= 0.40 else (36 if frac <= 0.80 else 48), max_H_avail)
        H_bwd = min(16, 16)
        max_s = max(0, T_tot - 3 - 18 - H_fwd)

        ep_i = rng.integers(0, N, size=B_sz)
        s_i = rng.integers(0, max_s + 1, size=B_sz) if max_s > 0 else np.zeros(B_sz, dtype=np.int64)

        z_hist = torch.stack([z_dev[e, s : s + HISTORY] for e, s in zip(ep_i, s_i)], dim=0)
        qn_hist = z_hist / s_coord
        vn_hist_mid = torch.stack([v_fd4[e, s : s + HISTORY - 4] for e, s in zip(ep_i, s_i)], dim=0) / s_coord

        with torch.no_grad():
            gam_m1, _, _, info_h = estimate_riemannian_history_damping(
                mod.opr, qn_hist, dt_hist, deriv_order=4, cond_max=30.0, v_mid_override=vn_hist_mid, return_info=True
            )
            gam_frame = gam_m1.clamp(0.0, 0.25)

        t_anc = s_i + 18
        q_anc = torch.stack([z_dev[e, ta] for e, ta in zip(ep_i, t_anc)], dim=0)
        v_anc = torch.stack([v_fd4[e, ta - 2] for e, ta in zip(ep_i, t_anc)], dim=0)
        qt_f = torch.stack([z_dev[e, ta + 1 : ta + 1 + H_fwd] for e, ta in zip(ep_i, t_anc)], dim=0)
        vt_f = torch.stack([v_fd4[e, ta - 1 : ta - 1 + H_fwd] for e, ta in zip(ep_i, t_anc)], dim=0)
        qt_b = torch.stack([z_dev[e, [ta - k for k in range(1, H_bwd + 1)]] for e, ta in zip(ep_i, t_anc)], dim=0)
        vt_b = -torch.stack([v_fd4[e, [ta - 2 - k for k in range(1, H_bwd + 1)]] for e, ta in zip(ep_i, t_anc)], dim=0)

        qp_f, vp_f = rollout_damped_or_antidamped_substep(mod, q_anc, v_anc, gam_frame, horizon=H_fwd, n_substeps=2, anti_damped=False)
        qp_b, vp_b = rollout_damped_or_antidamped_substep(mod, q_anc, -v_anc, gam_frame, horizon=H_bwd, n_substeps=2, anti_damped=True)
        loss_fwd = F.mse_loss(qp_f, qt_f) + F.mse_loss(vp_f, vt_f)
        loss_bwd = F.mse_loss(qp_b, qt_b) + F.mse_loss(vp_b, vt_b)

        # Own-window work-compensated flatness
        flat_own_vec = work_flatness_per_traj(mod, qn_hist[:, 2:-2], vn_hist_mid, gam_frame)
        loss_flat = flat_own_vec.mean()
        med_std = float(flat_own_vec.detach().clamp_min(0.0).sqrt().median().item())

        # Cross-Window Work-Energy Flatness: earlier (high-amp) vs later (low-amp) windows on same trajectory
        max_shift = T_tot - HISTORY
        shift = min(20, max_shift)
        if shift >= 6 and w_xflat > 0.0:
            max_s1 = max(0, T_tot - HISTORY - shift)
            s1_i = rng.integers(0, max_s1 + 1, size=B_sz) if max_s1 > 0 else np.zeros(B_sz, dtype=np.int64)
            s2_i = s1_i + shift
            qn_w1 = torch.stack([z_dev[e, s : s + HISTORY] for e, s in zip(ep_i, s1_i)], dim=0) / s_coord
            vn_w1 = torch.stack([v_fd4[e, s : s + HISTORY - 4] for e, s in zip(ep_i, s1_i)], dim=0) / s_coord
            qn_w2 = torch.stack([z_dev[e, s : s + HISTORY] for e, s in zip(ep_i, s2_i)], dim=0) / s_coord
            vn_w2 = torch.stack([v_fd4[e, s : s + HISTORY - 4] for e, s in zip(ep_i, s2_i)], dim=0) / s_coord
            with torch.no_grad():
                g1, _, _, i1 = estimate_riemannian_history_damping(
                    mod.opr, qn_w1, dt_hist, deriv_order=4, cond_max=30.0, v_mid_override=vn_w1, return_info=True
                )
                g2, _, _, i2 = estimate_riemannian_history_damping(
                    mod.opr, qn_w2, dt_hist, deriv_order=4, cond_max=30.0, v_mid_override=vn_w2, return_info=True
                )
                g1c, g2c = g1.clamp(0.0, 0.25), g2.clamp(0.0, 0.25)
                both_ok = (i1["active"] & i2["active"] & (~i1["fallback_2p"]) & (~i2["fallback_2p"])).squeeze(-1)
                gam_diff_sec = float((g1c[both_ok] - g2c[both_ok]).abs().mean().item() * 10.0) if both_ok.any() else 0.0
            if both_ok.any():
                xf1 = work_flatness_per_traj(mod, qn_w1[both_ok, 2:-2], vn_w1[both_ok], g2c[both_ok])
                xf2 = work_flatness_per_traj(mod, qn_w2[both_ok, 2:-2], vn_w2[both_ok], g1c[both_ok])
                loss_xflat = 0.5 * (xf1.mean() + xf2.mean())
            else:
                loss_xflat = loss_flat.new_zeros(())
        else:
            loss_xflat = loss_flat.new_zeros(())
            gam_diff_sec = 0.0

        loss = loss_fwd + 0.6 * loss_bwd + float(w_flat) * loss_flat + float(w_xflat) * loss_xflat
        if not torch.isfinite(loss):
            raise RuntimeError(f"[L2-Stage2][s={seed}] Nonfinite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core_params + scalar_params, 0.8)
        opt.step()
        sch.step()

        if step % max(1, min(100, harm_steps)) == 0 or step == harm_steps:
            alp = float(mod.opr.current_alpha_arc().item())
            rec = {
                "step": step,
                "H_fwd": H_fwd,
                "loss": float(loss.item()),
                "flat": float(loss_flat.item()),
                "xflat": float(loss_xflat.item()),
                "stdE_over_K": med_std,
                "xwin_gam_abs_diff_sec": gam_diff_sec,
                "alpha_arc": alp,
                "elapsed_sec": round(time.time() - t0, 1),
            }
            train_log.append(rec)
            print(
                f"[L2-Stage2][s={seed}] step {step}/{harm_steps} H={H_fwd} loss={rec['loss']:.5f} "
                f"stdE/K={med_std:.4f} xflat={rec['xflat']:.5f} |g1-g2|={gam_diff_sec:.4f} alpha={alp:.4f} t={rec['elapsed_sec']:.1f}s",
                flush=True,
            )

    mod.eval()
    atomic_save_torch(
        {
            "seed": seed,
            "model": mod.state_dict(),
            "deadzone": dz_cal,
            "learned_alpha_arc": float(mod.opr.current_alpha_arc().item()),
            "train_log": train_log,
        },
        stage2_ckpt,
    )
    return mod, z_tr, train_log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("OPR_DATA_ROOT", "./wmtest_data")))
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--stage1-ckpt", type=Path, default=None, help="Optional pre-trained L2 Stage-1 parity_latest.pt")
    p.add_argument("--data-config", type=Path, default=DP_REPO_DIR / "configs/passive_family_smooth_v1.json")
    p.add_argument("--auto-generate-data", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stage1-steps", type=int, default=20000)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--harm-steps", type=int, default=800)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--w-xflat", type=float, default=1.5)
    p.add_argument("--lr", type=float, default=2.2e-4)
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--max-eval-horizon", type=int, default=320)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    t_all = time.time()
    os.environ["OPR_DATA_ROOT"] = str(args.data_root.resolve())
    args.out_root.mkdir(parents=True, exist_ok=True)
    data_paths = ensure_datasets(args.data_root, args.data_config, auto_generate=args.auto_generate_data)

    from long_opr_backbone import HISTORY, InMemoryEpisodeSampler, atomic_save_json, encode_split_pixels
    from server_exp_m2_seed0 import fit_readout_fd4_from_encoded
    from server_exp_m34_seed0 import evaluate_m34_arm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[L2] device={device} seed={args.seed} w_flat={args.w_flat} w_xflat={args.w_xflat} include_test={args.include_test}", flush=True)

    with h5py.File(data_paths["seen"], "r") as f:
        train_len = int(f["ep_len"][f["splits/train"][0]])
    with h5py.File(data_paths["val_long"], "r") as f:
        eval_len = min(int(f["ep_len"][f["splits/val"][0]]), HISTORY + int(args.max_eval_horizon))

    # Strictly b > 0 training split (ZERO b=0 videos!)
    tr_samp = InMemoryEpisodeSampler(data_paths["seen"], "train", max_frames=train_len, only_positive_damping=True)
    assert bool((tr_samp.damping > 0.0).all()), "L2 pure-damped training must contain ZERO b=0 episodes"
    und_ref = InMemoryEpisodeSampler(data_paths["undamped"], "train", max_frames=train_len)
    omega_scale = float(np.std(und_ref.states[..., 1]))
    del und_ref

    cohorts = {"val_long_384": InMemoryEpisodeSampler(data_paths["val_long"], "val", max_frames=eval_len)}
    if args.include_test:
        cohorts["test_a_128"] = InMemoryEpisodeSampler(data_paths["undamped"], "test", max_frames=eval_len)
        cohorts["test_single_128"] = InMemoryEpisodeSampler(data_paths["single"], "test", max_frames=eval_len)
        cohorts["test_multi_768"] = InMemoryEpisodeSampler(data_paths["seen"], "test", max_frames=eval_len)

    stage1_ckpt = args.stage1_ckpt if args.stage1_ckpt is not None else (args.out_root / f"stage1/seed_{args.seed}/parity_latest.pt")
    if not args.eval_only:
        ensure_l2_stage1_checkpoint(
            seed=args.seed, stage1_ckpt=stage1_ckpt, steps=args.stage1_steps,
            ckpt_every=args.ckpt_every, tr_samp=tr_samp, device=device, batch_size=args.batch_size,
        )

    stage2_ckpt = args.out_root / f"stage2_baumgarte_xflat/seed_{args.seed}_stage2.pt"
    mod, z_tr, train_log = train_or_load_l2_stage2(
        seed=args.seed, stage1_ckpt=stage1_ckpt, stage2_ckpt=stage2_ckpt,
        tr_samp=tr_samp, dae_steps=args.dae_steps, harm_steps=args.harm_steps,
        w_flat=args.w_flat, w_xflat=args.w_xflat, lr=args.lr, device=device, eval_only=args.eval_only,
    )

    readout = fit_readout_fd4_from_encoded(z_tr, tr_samp.states)
    enc_cohorts = {cn: encode_split_pixels(mod, samp.pixels[:, :HISTORY], device) for cn, samp in cohorts.items()}

    eval_arms = [
        ("CentKFit_OLS_SE20",      "centered_f18_kfit", "ols3_se",          2.0),
        ("CentKFit_OLS_SE10",      "centered_f18_kfit", "ols3_se1.0",       1.0),
        ("CentKFit_AR1_SE15",      "centered_f18_kfit", "ols3_ar1_se",      1.5),
        ("CentKFit_AR1_SE20",      "centered_f18_kfit", "ols3_ar1_se",      2.0),
        ("CentKFit_AR1_Garrote10", "centered_f18_kfit", "ols3_ar1_garrote", 1.0),
        ("CentKFit_AR1_Garrote15", "centered_f18_kfit", "ols3_ar1_garrote", 1.5),
        ("CentF18_AR1_Garrote10",  "centered_f18",      "ols3_ar1_garrote", 1.0),
    ]

    arms_out: dict[str, Any] = {}
    for aname, sm, dm, zt in eval_arms:
        arms_out[aname] = evaluate_m34_arm(
            mod, readout, omega_scale, cohorts, enc_cohorts, device,
            start_mode=sm, damping_mode_eval=dm, z_thresh=zt,
            n_substeps=2, n_fp_iters=6, transverse_mode="baumgarte",
            kappa_override=0.0, max_eval_horizon=args.max_eval_horizon,
        )
        vl = arms_out[aname]["val_long_384"]
        hk = str(max(int(k) for k in vl["horizons"].keys()))
        by_b = vl["horizons"][hk]["by_damping"]
        b0 = f"{by_b['0']['angle_mae_rad']:.4f}" if "0" in by_b else "n/a"
        b05 = f"{by_b['0.05']['angle_mae_rad']:.4f}" if "0.05" in by_b else "n/a"
        print(
            f"  [L2 s={args.seed}] {aname:24s} | Val(H={hk}) all={vl['horizons'][hk]['all']['angle_mae_rad']:.4f} "
            f"b0={b0} b05={b05} stops={vl['horizons'][hk]['all']['stopped_trajectory_count']} "
            f"b_RMSE={vl['diagnostics']['gamma_port_vs_true_b_rmse']:.4f} "
            f"rho1={vl['diagnostics']['res_rho1_median']:.2f} in_tau={vl['diagnostics']['b0_rollout_frac_inside_tau_r']}",
            flush=True,
        )

    out_summary = {
        "suite": "L2_PureDamped_Baumgarte_CrossWindowFlat_AR1Garrote_Seed0",
        "seed": args.seed,
        "only_positive_damping_zero_b0_videos": True,
        "w_flat": args.w_flat,
        "w_xflat": args.w_xflat,
        "learned_alpha_arc": float(mod.opr.current_alpha_arc().item()),
        "include_test": bool(args.include_test),
        "arms": arms_out,
        "train_log": train_log,
        "wall_sec": round(time.time() - t_all, 2),
    }
    out_path = args.out_root / f"summary_l2_baumgarte_xflat_s{args.seed}.json"
    atomic_save_json(out_summary, out_path)
    print(f"\n[L2 DONE] Saved summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
