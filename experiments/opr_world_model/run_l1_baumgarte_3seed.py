"""Portable 3-Seed Runner: Minimal Baumgarte Velocity Port + AR(1) SE Soft/Garrote Damping Gates.

Designed to run identically on Google Colab GPUs (T4/L4/A100) or any Linux GPU server
with zero hardcoded paths:
  1. Optionally auto-generates the official `dpbench` smooth_v1 datasets (`a/undamped.h5`,
     `single/damping.h5`, `multi/seen.h5`, and 341-frame `val_long.h5`) into `--data-root`.
  2. For each seed in `--seeds` (default 0 1 2):
       - Runs resumable 20,000-step Stage-1 on `undamped.h5` (or reuses existing
         `stage1_latest.pt` from `--stage1-root` / `--out-root/stage1`).
       - Fits self-supervised `DenoisingManifoldProjector` (`w_jac=0.0`, `bottleneck=16`).
       - Enables minimal filtered-normal Baumgarte port directly on `OPRPredictor`
         (`baumgarte_1p`, `baumgarte_lambda`, or `baumgarte_lambda_tube`) and runs
         800-step Stage-2 long-horizon training (`H=[24, 44, 76]`, `kappa=0.0`, no deadzone).
       - Evaluates `Val-Long (384)` (and locked `Test-A / Test-Single / Test-Multi` when
         `--include-test` is passed) across OLS `SE(2.0)` vs AR(1) SE + Soft/Garrote gates,
         with zero silent non-finite rescue.
  3. Aggregates all finished seeds into `summary_l1_<mode>_3seed_master.json`.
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


def generate_val_long_h5(config: dict[str, Any], out_path: Path) -> None:
    """Generate the 384-episode (64 val groups x 6 seen dampings) 341-frame `val_long.h5`."""
    from dpbench.generate import energy, render, simulate, validate_renderer
    from dpbench.passive_family import sample_groups

    if out_path.exists():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = validate_renderer(config.get("renderer", "legacy"))
    groups = sample_groups(config)
    val_g = groups["val"]
    frames = int(config["test_frames"])
    records = []
    for damping_id, damping in enumerate(config["seen_damping"]):
        for i, group in enumerate(val_g["group_id"]):
            records.append(
                {
                    "split": "val",
                    "initial": val_g["initial"][i],
                    "energy_band": int(val_g["energy_band"][i]),
                    "group_id": int(group),
                    "damping": float(damping),
                    "damping_id": int(damping_id),
                    "regime": "seen",
                    "frames": frames,
                }
            )
    lengths = np.asarray([r["frames"] for r in records], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    total, episodes = int(lengths.sum()), len(records)

    tmp_path = out_path.with_suffix(".h5.tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    with h5py.File(tmp_path, "w") as f:
        f.attrs.update(
            schema_version=1,
            family_name=config["family_name"],
            renderer=renderer,
            config_json=json.dumps(config, sort_keys=True),
            history_required=config["history"],
            dt=config["dt"],
            mass=config["mass"],
            length=config["length"],
            gravity=config["gravity"],
        )
        f.create_dataset("ep_len", data=lengths)
        f.create_dataset("ep_offset", data=offsets)
        for key in ("group_id", "damping_id", "energy_band"):
            f.create_dataset(key, data=np.asarray([r[key] for r in records], dtype=np.int64))
        f.create_dataset("regime_id", data=np.asarray([r["damping_id"] for r in records], dtype=np.int64))
        f.create_dataset("damping", data=np.asarray([r["damping"] for r in records]))
        f.create_dataset("initial_state", data=np.stack([r["initial"] for r in records]))
        f.create_dataset("mode", data=np.zeros(episodes, dtype=np.int64))
        f.create_dataset("splits/train", data=np.zeros(0, dtype=np.int64))
        f.create_dataset("splits/val", data=np.arange(episodes, dtype=np.int64))
        f.create_dataset("splits/test", data=np.zeros(0, dtype=np.int64))
        f.create_dataset("pixels", (total, config["image_size"], config["image_size"], 3), dtype="u1", chunks=(1, config["image_size"], config["image_size"], 3), compression="lzf")
        for key, shape in (("state", (total, 2)), ("energy", (total,)), ("work", (total,)), ("dissipation", (total,)), ("reference_residual", (total,))):
            f.create_dataset(key, shape, dtype="f8", compression="lzf")
        f.create_dataset("action", (total, 1), dtype="f4", fillvalue=0.0, compression="lzf")
        f.create_dataset("dt_frame", data=np.full((total, 1), config["dt"], dtype=np.float32), compression="lzf")
        f.create_dataset("valid_transition", data=np.ones(total, dtype=bool), compression="lzf")

        for damping_id in sorted({r["damping_id"] for r in records}):
            ids = [i for i, r in enumerate(records) if r["damping_id"] == damping_id]
            damping = records[ids[0]]["damping"]
            initial = np.stack([records[i]["initial"] for i in ids])
            action = np.zeros((len(ids), frames - 1), dtype=np.float64)
            state, work, dissipation = simulate(
                initial, action, config["dt"], config["substeps"],
                config["mass"], config["length"], config["gravity"], damping,
            )
            en = energy(state, config["mass"], config["length"], config["gravity"])
            residual = np.diff(en, axis=1) + dissipation[:, :-1]
            for local, ep in enumerate(ids):
                start, end = int(offsets[ep]), int(offsets[ep] + lengths[ep])
                images = np.stack([render(q, config["image_size"], renderer=renderer) for q in state[local, :, 0]])
                f["pixels"][start:end] = images
                for key, values in (("state", state), ("energy", en), ("work", work), ("dissipation", dissipation)):
                    f[key][start:end] = values[local]
                f["reference_residual"][start:end] = np.r_[residual[local], 0.0]
                f["valid_transition"][end - 1] = False
    os.replace(tmp_path, out_path)


def ensure_datasets(data_root: Path, config_path: Path, auto_generate: bool) -> dict[str, Path]:
    paths = {
        "undamped": data_root / "a/undamped.h5",
        "single": data_root / "single/damping.h5",
        "seen": data_root / "multi/seen.h5",
        "val_long": data_root / "val_long.h5",
    }
    missing = [k for k, p in paths.items() if not p.exists()]
    if not missing:
        return paths
    if not auto_generate:
        raise FileNotFoundError(
            f"Missing datasets in {data_root}: {missing}. Pass --auto-generate-data to generate them."
        )

    from dpbench.damping_stage_data import generate as generate_stage
    from dpbench.passive_family import generate_undamped, validate_config

    config = validate_config(json.loads(config_path.read_text()))
    data_root.mkdir(parents=True, exist_ok=True)
    if not paths["undamped"].exists():
        print(f"[Data] Generating {paths['undamped']} ...", flush=True)
        generate_undamped(config, data_root / "a")
    if not paths["single"].exists():
        print(f"[Data] Generating {paths['single']} ...", flush=True)
        generate_stage(config, data_root / "single", damping=0.2, multi=False)
    if not paths["seen"].exists():
        print(f"[Data] Generating {paths['seen']} ...", flush=True)
        generate_stage(config, data_root / "multi", damping=0.2, multi=True)
    if not paths["val_long"].exists():
        print(f"[Data] Generating {paths['val_long']} ...", flush=True)
        generate_val_long_h5(config, paths["val_long"])
    return paths


def horizon_for_step(step: int, total_steps: int) -> int:
    if total_steps < 100:
        return 4 if step <= total_steps // 2 else 8
    if step <= 1000:
        return 4
    if step <= 4000:
        return 8
    if step <= 10000:
        return 16
    return 32


def ensure_stage1_checkpoint(
    seed: int,
    stage1_ckpt: Path,
    steps: int,
    ckpt_every: int,
    und_tr,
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
            print(f"[Stage1][s={seed}] Using completed Stage-1 checkpoint ({done_step} steps): {stage1_ckpt}", flush=True)
            return stage1_ckpt

    t0 = time.time()
    seed_all(seed)
    model = OfficialConvOPR32D(
        latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp", metric_enabled=True
    ).to(device)
    enc_params = list(model.encoder.parameters()) + list(model.projector.parameters()) + list(model.history_initializer.parameters())
    opr_params = [p for p in model.opr.parameters() if p.requires_grad]
    base_lrs = [5e-5, 1.8e-4]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": base_lrs[0]}, {"params": opr_params, "lr": base_lrs[1]}],
        weight_decay=1e-4,
    )
    rng = np.random.default_rng(10000 + seed)
    start_step = 1
    if stage1_ckpt.exists():
        ck = torch.load(stage1_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng_state"]
        start_step = int(ck["step"]) + 1
        print(f"[Stage1][s={seed}] Resuming from step {start_step - 1}/{steps}", flush=True)

    model.train()
    model.opr.kappa = 0.0
    model.opr.transverse_jacobian_proj = False
    model.opr.transverse_baumgarte = False
    model.opr.n_fp_iters = 2

    max_h = max(4, und_tr.pixels.shape[1] - HISTORY - TARGET_TAIL)
    for step in range(start_step, steps + 1):
        H = min(horizon_for_step(step, steps), max_h)
        mult = lr_factor(step, steps, warmup_steps=min(500, max(1, steps // 10)), min_ratio=0.1)
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult

        px = und_tr.sample_batch(rng, batch_size=batch_size, total_frames=HISTORY + H + TARGET_TAIL, device=device)
        z_hist = model.encode_pixels(px[:, :HISTORY])
        z_fut = model.encode_pixels(px[:, HISTORY:])
        z = torch.cat([z_hist, z_fut], dim=1)
        p_ref = p_interp_series(z, 1.0)
        q0, p0 = model.initial_qp(z_hist)
        q_pred, p_pred = model.rollout_from_qp(q0, p0, horizon=H)

        pos_loss = F.mse_loss(q_pred, z[:, HISTORY : HISTORY + H])
        mom_loss = F.mse_loss(p_pred, p_ref[:, HISTORY : HISTORY + H])
        phase = torch.cat([z[:, 2:-2], p_ref[:, 2:-2]], dim=-1)
        reg_loss = model.sigreg(phase.transpose(0, 1))
        loss = pos_loss + mom_loss + 0.25 * reg_loss

        if not torch.isfinite(loss):
            raise RuntimeError(f"[Stage1][s={seed}] Nonfinite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, min(500, steps)) == 0 or step == steps:
            print(
                f"[Stage1][s={seed}] step {step}/{steps} H={H} loss={loss.item():.5f} "
                f"(q={pos_loss.item():.5f} p={mom_loss.item():.5f} sig={reg_loss.item():.4f}) "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )
        if step % ckpt_every == 0 or step == steps:
            atomic_save_torch(
                {
                    "step": step,
                    "metric_enabled": True,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "rng_state": rng.bit_generator.state,
                },
                stage1_ckpt,
            )
            atomic_save_json(
                {"seed": seed, "stage": "stage1", "step": step, "total_steps": steps, "loss": float(loss.item())},
                stage1_ckpt.with_name("stage1_progress.json"),
            )
    return stage1_ckpt


def train_or_load_stage2_baumgarte(
    seed: int,
    stage1_ckpt: Path,
    stage2_ckpt: Path,
    baumgarte_mode: str,
    und_tr,
    horizons: tuple[int, int, int],
    dae_steps: int,
    harm_steps: int,
    w_jac: float,
    w_flat: float,
    lr: float,
    tube_sigma_max: float,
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
    from opr_models import DenoisingManifoldProjector, centered_velocity_5pt
    from server_exp_m2_seed0 import energy_flatness_loss
    from server_verify_l1_layer23_fix import rollout_substep_train

    mode_cfg = {
        "baumgarte_1p":          (None, False),
        "baumgarte_lambda":      (1.0,  False),
        "baumgarte_lambda_tube": (1.0,  True),
    }
    lam_init, use_tube = mode_cfg[baumgarte_mode]

    mod = OfficialConvOPR32D(latent_dim=32, v_hidden=512, m_hidden=256, rank=8, damping_mode="scalar_exp").to(device)

    if stage2_ckpt.exists():
        ck2 = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)
        proj_h = ck2["model"]["opr.projector.fc1.weight"].shape[0]
        mod.opr.projector = DenoisingManifoldProjector(latent_dim=32, hidden_dim=proj_h, bottleneck_dim=16).to(device)
        mod.opr.enable_baumgarte(alpha_arc=1.0, max_tan_tilt=0.5, lambda_perp=lam_init, learn_rates=True)
        mod.load_state_dict(ck2["model"], strict=True)
        mod.opr.n_fp_iters = 3
        mod.eval()
        z_und = encode_split_pixels(mod, und_tr.pixels, device)
        print(
            f"[Stage2][s={seed}] Loaded cached {stage2_ckpt.name} "
            f"(alpha_arc={float(mod.opr.current_alpha_arc().item()):.4f}"
            + (f", lam_perp={float(mod.opr.current_lambda_perp().item()):.4f}" if lam_init is not None else "")
            + ")",
            flush=True,
        )
        return mod, z_und, ck2.get("train_log", [])

    if eval_only:
        raise FileNotFoundError(f"--eval-only specified but {stage2_ckpt} does not exist")

    ck1 = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    mod.load_state_dict(ck1["model"], strict=True)
    mod.eval()
    for p in list(mod.encoder.parameters()) + list(mod.projector.parameters()) + list(mod.history_initializer.parameters()):
        p.requires_grad_(False)

    z_und = encode_split_pixels(mod, und_tr.pixels, device)
    dz_cal = fit_deadzone_projector(mod, z_und, device=device, seed=seed, steps=dae_steps, w_jac=w_jac)
    print(f"[Stage2][s={seed}] Fitted projector (w_jac={w_jac:g}, dae_steps={dae_steps}): {dz_cal}", flush=True)

    mod.opr.enable_baumgarte(alpha_arc=1.0, max_tan_tilt=0.5, lambda_perp=lam_init, learn_rates=True)
    mod.opr.n_fp_iters = 3
    for p in mod.opr.parameters():
        p.requires_grad_(True)
    for p in mod.opr.projector.parameters():
        p.requires_grad_(False)
    mod.opr.gamma_scale.requires_grad_(False)
    mod.opr.gamma_bias.requires_grad_(False)

    rate_names = {"theta_alpha_arc", "theta_lambda_perp"}
    scalar_params = [p for n, p in mod.opr.named_parameters() if p.requires_grad and n in rate_names]
    core_params = [p for n, p in mod.opr.named_parameters() if p.requires_grad and n not in rate_names]
    param_groups = [
        {"params": core_params, "lr": float(lr)},
        {"params": scalar_params, "lr": 1.0e-2, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, harm_steps), eta_min=8e-6)

    s_coord = float(mod.coord_scale)
    z_und_dev = z_und.to(device)
    N, T_tot, _ = z_und_dev.shape
    dt_ones = torch.ones((N, T_tot - 1, 1), device=device, dtype=z_und_dev.dtype)
    v_und_fd4 = centered_velocity_5pt(z_und_dev, dt_ones, order=4)
    qn_und_mid = z_und_dev[:, 2:-2] / s_coord
    vn_und_mid = v_und_fd4 / s_coord

    M_win = min(HISTORY - 4, qn_und_mid.shape[1])
    max_H = max(4, T_tot - 5)
    h1, h2, h3 = (min(h, max_H) for h in horizons)
    seed_all(seed + 60000)
    rng = np.random.default_rng(60000 + seed * 97)
    train_log: list[dict[str, float]] = []
    t_h0 = time.time()

    for step in range(1, harm_steps + 1):
        frac = step / float(max(harm_steps, 1))
        H = h1 if frac <= 0.40 else (h2 if frac <= 0.80 else h3)
        n_fwd, n_bwd = min(48, max(4, N)), min(16, max(2, N))

        max_t0 = T_tot - 3 - H
        ep_f = rng.integers(0, N, size=n_fwd)
        t0_f = rng.integers(2, max_t0 + 1, size=n_fwd)
        q0_f = torch.stack([z_und_dev[i, t] for i, t in zip(ep_f, t0_f)], dim=0)
        v0_f = torch.stack([v_und_fd4[i, t - 2] for i, t in zip(ep_f, t0_f)], dim=0)
        qt_f = torch.stack([z_und_dev[i, t + 1 : t + 1 + H] for i, t in zip(ep_f, t0_f)], dim=0)
        vt_f = torch.stack([v_und_fd4[i, t - 1 : t - 1 + H] for i, t in zip(ep_f, t0_f)], dim=0)

        if use_tube:
            with torch.no_grad():
                half = n_fwd // 2
                qn_half = q0_f[half:] / s_coord
                eps_n = F.normalize(torch.randn_like(qn_half), dim=-1)
                _, eps_perp, _ = mod.opr.projector.jr_jvp_and_vjp(qn_half, eps_n)
                eps_perp = F.normalize(eps_perp, dim=-1)
                sig_u = torch.empty((len(qn_half), 1), device=device).uniform_(0.0, float(tube_sigma_max))
                q0_f = q0_f.clone()
                q0_f[half:] = q0_f[half:] + s_coord * (sig_u * eps_perp)

        ep_b = rng.integers(0, N, size=n_bwd)
        te_b = rng.integers(2 + H, T_tot - 2, size=n_bwd)
        q0_b = torch.stack([z_und_dev[i, te] for i, te in zip(ep_b, te_b)], dim=0)
        v0_b = -torch.stack([v_und_fd4[i, te - 2] for i, te in zip(ep_b, te_b)], dim=0)
        qt_b = torch.stack([z_und_dev[i, [te - k for k in range(1, H + 1)]] for i, te in zip(ep_b, te_b)], dim=0)
        vt_b = -torch.stack([v_und_fd4[i, [te - 2 - k for k in range(1, H + 1)]] for i, te in zip(ep_b, te_b)], dim=0)

        q0_all = torch.cat([q0_f, q0_b], dim=0)
        v0_all = torch.cat([v0_f, v0_b], dim=0)
        qp_all, vp_all = rollout_substep_train(mod, q0_all, v0_all, horizon=H, n_substeps=2)
        loss_fwd = F.mse_loss(qp_all[:n_fwd], qt_f) + F.mse_loss(vp_all[:n_fwd], vt_f)
        loss_bwd = F.mse_loss(qp_all[n_fwd:], qt_b) + F.mse_loss(vp_all[n_fwd:], vt_b)

        n_flat = min(64, max(4, N))
        ep_w = rng.integers(0, N, size=n_flat)
        s_w = rng.integers(0, qn_und_mid.shape[1] - M_win + 1, size=n_flat)
        qf_w = torch.stack([qn_und_mid[i, s : s + M_win] for i, s in zip(ep_w, s_w)], dim=0)
        vf_w = torch.stack([vn_und_mid[i, s : s + M_win] for i, s in zip(ep_w, s_w)], dim=0)
        loss_flat, med_flat = energy_flatness_loss(mod, qf_w, vf_w)

        loss = 0.80 * loss_fwd + 0.20 * loss_bwd + float(w_flat) * loss_flat
        if not torch.isfinite(loss):
            raise RuntimeError(f"[Stage2][s={seed}] Nonfinite loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core_params + scalar_params, 0.5)
        opt.step()
        sch.step()

        if step % max(1, min(100, harm_steps)) == 0 or step == harm_steps:
            alp_cur = float(mod.opr.current_alpha_arc().item())
            lam_t = mod.opr.current_lambda_perp()
            lam_cur = None if lam_t is None else float(lam_t.item())
            rec = {
                "step": step,
                "H": H,
                "loss": float(loss.item()),
                "med_std_H_over_K": float(med_flat),
                "alpha_arc": alp_cur,
                "lambda_perp": lam_cur,
                "elapsed_sec": round(time.time() - t_h0, 1),
            }
            train_log.append(rec)
            print(
                f"[Stage2][{baumgarte_mode}][s={seed}] step {step}/{harm_steps} H={H} "
                f"loss={rec['loss']:.5f} stdH/K={med_flat:.4f} alpha={alp_cur:.4f}"
                + (f" lam={lam_cur:.4f}" if lam_cur is not None else "")
                + f" t={rec['elapsed_sec']:.1f}s",
                flush=True,
            )

    mod.eval()
    atomic_save_torch(
        {
            "seed": seed,
            "baumgarte_mode": baumgarte_mode,
            "horizons": list(horizons),
            "w_jac": w_jac,
            "model": mod.state_dict(),
            "deadzone_ref": dz_cal,
            "learned_alpha_arc": float(mod.opr.current_alpha_arc().item()),
            "learned_lambda_perp": None if mod.opr.current_lambda_perp() is None else float(mod.opr.current_lambda_perp().item()),
            "train_log": train_log,
        },
        stage2_ckpt,
    )
    return mod, z_und, train_log


def _mean_std(vals: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "per_seed": vals}
    arr = np.asarray(clean, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "per_seed": vals}


def aggregate_seeds(seed_summaries: list[dict[str, Any]], max_h_key: str) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    arm_names = list(seed_summaries[0]["arms"].keys())
    cohort_names = list(seed_summaries[0]["arms"][arm_names[0]].keys())
    for aname in arm_names:
        agg[aname] = {}
        for cname in cohort_names:
            maes, b0_maes, stops, rmses, b0_fps, in_dz, nonf = [], [], [], [], [], [], []
            for s in seed_summaries:
                c = s["arms"][aname][cname]
                h_data = c["horizons"][max_h_key]
                maes.append(h_data["all"]["angle_mae_rad"])
                b0_maes.append(h_data["by_damping"]["0"]["angle_mae_rad"] if "0" in h_data["by_damping"] else None)
                stops.append(h_data["all"]["stopped_trajectory_count"])
                diag = c["diagnostics"]
                rmses.append(diag["gamma_port_vs_true_b_rmse"])
                b0_fps.append(diag.get("b0_gamma_port_nonzero_frac"))
                in_dz.append(diag.get("b0_rollout_frac_inside_tau_r"))
                nonf.append(diag["nonfinite_trajectory_count"])
            agg[aname][cname] = {
                f"h{max_h_key}_all_angle_mae_rad": _mean_std(maes),
                f"h{max_h_key}_b0_angle_mae_rad": _mean_std(b0_maes),
                f"h{max_h_key}_stops": _mean_std(stops),
                "gamma_port_vs_true_b_rmse": _mean_std(rmses),
                "b0_gamma_port_nonzero_frac": _mean_std(b0_fps),
                "b0_rollout_frac_inside_tau_r": _mean_std(in_dz),
                "nonfinite_trajectory_count": _mean_std(nonf),
            }
    return agg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path(os.environ.get("OPR_DATA_ROOT", "./wmtest_data")))
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--stage1-root", type=Path, default=None, help="Optional dir with existing seed_{s}/stage1_latest.pt")
    p.add_argument("--data-config", type=Path, default=DP_REPO_DIR / "configs/passive_family_smooth_v1.json")
    p.add_argument("--auto-generate-data", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--stage1-steps", type=int, default=20000)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--dae-steps", type=int, default=3500)
    p.add_argument("--harm-steps", type=int, default=800)
    p.add_argument("--horizons", type=int, nargs=3, default=[24, 44, 76])
    p.add_argument("--w-jac", type=float, default=0.0)
    p.add_argument("--w-flat", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--tube-sigma-max", type=float, default=0.06)
    p.add_argument("--baumgarte-mode", type=str, default="baumgarte_1p", choices=["baumgarte_1p", "baumgarte_lambda", "baumgarte_lambda_tube"])
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--max-eval-horizon", type=int, default=320)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    os.environ["OPR_DATA_ROOT"] = str(args.data_root.resolve())
    args.out_root.mkdir(parents=True, exist_ok=True)
    data_paths = ensure_datasets(args.data_root, args.data_config, auto_generate=args.auto_generate_data)

    from long_opr_backbone import (
        HISTORY,
        InMemoryEpisodeSampler,
        atomic_save_json,
        encode_split_pixels,
    )
    from server_exp_m2_seed0 import fit_readout_fd4_from_encoded
    from server_exp_m34_seed0 import evaluate_m34_arm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Run] device={device} mode={args.baumgarte_mode} seeds={args.seeds} include_test={args.include_test}", flush=True)

    with h5py.File(data_paths["undamped"], "r") as f:
        train_len = int(f["ep_len"][f["splits/train"][0]])
    with h5py.File(data_paths["val_long"], "r") as f:
        eval_len = min(int(f["ep_len"][f["splits/val"][0]]), HISTORY + int(args.max_eval_horizon))

    und_tr = InMemoryEpisodeSampler(data_paths["undamped"], "train", max_frames=train_len)
    omega_scale = float(np.std(und_tr.states[..., 1]))
    cohorts = {"val_long_384": InMemoryEpisodeSampler(data_paths["val_long"], "val", max_frames=eval_len)}
    if args.include_test:
        cohorts["test_a_128"] = InMemoryEpisodeSampler(data_paths["undamped"], "test", max_frames=eval_len)
        cohorts["test_single_128"] = InMemoryEpisodeSampler(data_paths["single"], "test", max_frames=eval_len)
        cohorts["test_multi_768"] = InMemoryEpisodeSampler(data_paths["seen"], "test", max_frames=eval_len)

    eval_arms = [
        ("CentF18_Cons",           "centered_f18",      "none",             2.0),
        ("CentKFit_OLS_SE20",      "centered_f18_kfit", "ols3_se",          2.0),
        ("CentKFit_AR1_SE15",      "centered_f18_kfit", "ols3_ar1_se",      1.5),
        ("CentKFit_AR1_Soft10",    "centered_f18_kfit", "ols3_ar1_soft",    1.0),
        ("CentKFit_AR1_Garrote15", "centered_f18_kfit", "ols3_ar1_garrote", 1.5),
        ("CentF18_OLS_SE20",       "centered_f18",      "ols3_se",          2.0),
        ("CentF18_AR1_Garrote15",  "centered_f18",      "ols3_ar1_garrote", 1.5),
    ]

    seed_summaries: list[dict[str, Any]] = []
    for seed in args.seeds:
        t_seed = time.time()
        s1_base = args.stage1_root if args.stage1_root is not None else (args.out_root / "stage1")
        stage1_ckpt = s1_base / f"seed_{seed}/stage1_latest.pt"
        if not args.eval_only:
            ensure_stage1_checkpoint(
                seed=seed,
                stage1_ckpt=stage1_ckpt,
                steps=args.stage1_steps,
                ckpt_every=args.ckpt_every,
                und_tr=und_tr,
                device=device,
                batch_size=args.batch_size,
            )

        stage2_ckpt = args.out_root / f"stage2_{args.baumgarte_mode}/seed_{seed}_stage2.pt"
        mod, z_und, train_log = train_or_load_stage2_baumgarte(
            seed=seed,
            stage1_ckpt=stage1_ckpt,
            stage2_ckpt=stage2_ckpt,
            baumgarte_mode=args.baumgarte_mode,
            und_tr=und_tr,
            horizons=tuple(args.horizons),
            dae_steps=args.dae_steps,
            harm_steps=args.harm_steps,
            w_jac=args.w_jac,
            w_flat=args.w_flat,
            lr=args.lr,
            tube_sigma_max=args.tube_sigma_max,
            device=device,
            eval_only=args.eval_only,
        )

        readout = fit_readout_fd4_from_encoded(z_und, und_tr.states)
        enc_cohorts = {cn: encode_split_pixels(mod, samp.pixels[:, :HISTORY], device) for cn, samp in cohorts.items()}

        arms_out: dict[str, Any] = {}
        for aname, sm, dm, zt in eval_arms:
            arms_out[aname] = evaluate_m34_arm(
                mod,
                readout,
                omega_scale,
                cohorts,
                enc_cohorts,
                device,
                start_mode=sm,
                damping_mode_eval=dm,
                z_thresh=zt,
                n_substeps=2,
                n_fp_iters=6,
                transverse_mode="baumgarte",
                kappa_override=0.0,
                max_eval_horizon=args.max_eval_horizon,
            )
            vl = arms_out[aname]["val_long_384"]
            hk = str(max(int(k) for k in vl["horizons"].keys()))
            b0_str = f"{vl['horizons'][hk]['by_damping']['0']['angle_mae_rad']:.4f}" if "0" in vl["horizons"][hk]["by_damping"] else "n/a"
            print(
                f"  [s={seed}] {aname:24s} | Val(H={hk}) all={vl['horizons'][hk]['all']['angle_mae_rad']:.4f} "
                f"b0={b0_str} stops={vl['horizons'][hk]['all']['stopped_trajectory_count']} "
                f"b_RMSE={vl['diagnostics']['gamma_port_vs_true_b_rmse']:.4f} "
                f"rho1={vl['diagnostics']['res_rho1_median']:.2f} "
                f"in_tau={vl['diagnostics']['b0_rollout_frac_inside_tau_r']}",
                flush=True,
            )

        s_summary = {
            "seed": seed,
            "baumgarte_mode": args.baumgarte_mode,
            "learned_alpha_arc": float(mod.opr.current_alpha_arc().item()),
            "learned_lambda_perp": None if mod.opr.current_lambda_perp() is None else float(mod.opr.current_lambda_perp().item()),
            "horizons": list(args.horizons),
            "include_test": bool(args.include_test),
            "arms": arms_out,
            "train_log": train_log,
            "wall_sec": round(time.time() - t_seed, 2),
        }
        atomic_save_json(s_summary, args.out_root / f"summary_l1_{args.baumgarte_mode}_s{seed}.json")
        seed_summaries.append(s_summary)

    sample_vl = seed_summaries[0]["arms"][eval_arms[0][0]]["val_long_384"]
    max_h_key = str(max(int(k) for k in sample_vl["horizons"].keys()))
    master = {
        "suite": f"L1_{args.baumgarte_mode}_AR1SoftGate_3Seed_Master",
        "seeds": args.seeds,
        "baumgarte_mode": args.baumgarte_mode,
        "horizons": list(args.horizons),
        "max_eval_horizon": int(max_h_key),
        "include_test": bool(args.include_test),
        "learned_alpha_arc": _mean_std([s["learned_alpha_arc"] for s in seed_summaries]),
        "learned_lambda_perp": _mean_std([s["learned_lambda_perp"] for s in seed_summaries]),
        "aggregate": aggregate_seeds(seed_summaries, max_h_key),
    }
    master_path = args.out_root / f"summary_l1_{args.baumgarte_mode}_3seed_master.json"
    atomic_save_json(master, master_path)
    print(f"\n[DONE] Saved master summary -> {master_path}", flush=True)


if __name__ == "__main__":
    main()
