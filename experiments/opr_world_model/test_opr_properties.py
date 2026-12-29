"""Float64 machine-precision verification of OPR-WM mathematical theorems."""
from __future__ import annotations

import json
import math
from pathlib import Path
import torch

from opr_models import (
    OPRPredictor,
    LowRankCayleyPort,
    apply_damping_gate,
    estimate_riemannian_history_damping,
    gate_damping_by_se,
    gate_damping_garrote,
    gate_damping_posterior_mean,
    gate_damping_soft,
)


def verify_all() -> dict:
    torch.manual_seed(20261202)
    torch.set_default_dtype(torch.float64)
    results = {}

    # 1. Analytical gradient of C^1 deadzone potential vs autograd + optional gated steering & Jacobian projection
    d = 12
    model = OPRPredictor(
        latent_dim=d, action_dim=1, v_hidden=48, m_hidden=48, rank=3,
        dt=0.1, n_fp_iters=14, metric_enabled=True, transverse_enabled=True,
        kappa=0.35, beta_perp=0.3, bottleneck_dim=4, damping_mode="scalar_exp",
    )
    assert hasattr(model.projector, "deadzone_gate"), "Optional deadzone_gate path must be preserved"
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.15)
        model.projector.tau_r.fill_(0.8)
        model.projector.tau_v.fill_(0.25)

    q_small = torch.randn(16, d) * 0.1
    with torch.no_grad():
        v_small = torch.randn(16, d) * 0.2
        model.projector.calibrate_deadzone(q_small, v_small, r_quantile=1.0, v_quantile=1.0, safety_mult=1.05)

    # Check bitwise in-tube transparency for optional gated steering path
    v_perp_val, g_perp = model.projector.deadzone_potential_and_grad(q_small, kappa=0.5)
    w_small = model.v_to_w(q_small, v_small)
    w_after, diss_perp_in = model.transverse_half_step(q_small, w_small)
    results["tube_inside_max_V_perp"] = float(v_perp_val.abs().max().item())
    results["tube_inside_max_grad_V_perp"] = float(g_perp.abs().max().item())
    results["tube_inside_max_dw_perp"] = float((w_after - w_small).abs().max().item())
    results["tube_inside_max_diss_perp"] = float(diss_perp_in.abs().max().item())
    assert results["tube_inside_max_V_perp"] == 0.0
    assert results["tube_inside_max_grad_V_perp"] == 0.0
    assert results["tube_inside_max_dw_perp"] == 0.0

    # Check turning-point stability for both gated steering AND Jacobian projection
    v_turning = torch.cat([torch.zeros(4, d), 1e-15 * torch.randn(4, d), 1e-7 * torch.randn(8, d)], dim=0)
    w_turning = model.v_to_w(q_small, v_turning)
    w_turning_gated, diss_turning_gated = model.transverse_half_step(q_small, w_turning)
    assert float((w_turning_gated - w_turning).abs().max().item()) == 0.0
    assert float(diss_turning_gated.abs().max().item()) == 0.0
    model.transverse_jacobian_proj = True
    w_turning_after, diss_turning = model.transverse_half_step(q_small, w_turning)
    model.transverse_jacobian_proj = False
    assert bool(torch.isfinite(w_turning_after).all().item())
    assert float(diss_turning.abs().max().item()) == 0.0
    assert float(w_turning_after[:4].abs().max().item()) == 0.0
    results["turning_point_jacproj_diss_max"] = float(diss_turning.abs().max().item())

    # Check C^1 deadzone potential analytical gradient vs autograd on mixed inside/outside batch
    q_mix = torch.cat([q_small[:8], torch.randn(8, d) * 3.0], dim=0).detach().requires_grad_(True)
    val_an, grad_an = model.projector.deadzone_potential_and_grad(q_mix, kappa=0.45)
    (grad_auto,) = torch.autograd.grad(val_an.sum(), q_mix)
    dz_grad_err = float((grad_an - grad_auto).abs().max().item())
    results["deadzone_potential_grad_err"] = dz_grad_err
    assert dz_grad_err < 1e-14, f"dz_grad_err={dz_grad_err}"

    # Verify M4 optional gated energy-conserving steering path (`conserve_e`)
    q_ood_g = torch.randn(256, d) * 10.0
    w_ood_g = torch.randn(256, d) * 10.0
    p_ood_g = model.w_to_p(q_ood_g, w_ood_g)
    H_before_g = model.H_tot_from_qp(q_ood_g, p_ood_g)
    model.transverse_conserve_energy = True
    w_m4_after, diss_m4, gate_m4 = model.transverse_half_step(q_ood_g, w_ood_g, return_gate=True)
    p_m4_after = model.w_to_p(q_ood_g, w_m4_after)
    H_m4_after = model.H_tot_from_qp(q_ood_g, p_m4_after)
    rel_scale_g = (1.0 + H_before_g.abs()).max().item()
    m4_dH_rel_err = float((H_m4_after - H_before_g).abs().max().item() / rel_scale_g)
    model.transverse_conserve_energy = False
    results["m4_conserve_energy_dH_rel_err"] = m4_dH_rel_err
    assert m4_dH_rel_err < 1e-14 and float(diss_m4.abs().max().item()) == 0.0 and float(gate_m4.mean().item()) > 0.0

    # 2. Exact symplecticity & time-reversibility of pure conservative core (both metric_enabled=True and False)
    u0 = torch.zeros(1, 1)
    ctx_zero = torch.zeros(1, 1)
    h = 0.05
    zeros = torch.zeros(d, d)
    eye = torch.eye(d)
    omega = torch.cat([torch.cat([zeros, eye], dim=1), torch.cat([-eye, zeros], dim=1)], dim=0)

    for use_metric, tag_m in [(True, "riem"), (False, "nometric")]:
        m_core = OPRPredictor(
            latent_dim=d, action_dim=1, v_hidden=48, m_hidden=48, rank=3,
            dt=0.1, p_scale=1.6, n_fp_iters=14, metric_enabled=use_metric,
            transverse_enabled=True, kappa=0.0, beta_perp=0.0, bottleneck_dim=4,
            damping_mode="scalar_exp", transverse_jacobian_proj=False,
        )
        with torch.no_grad():
            for p in m_core.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.15)
        q0 = q_small[:1].detach().clone()
        v0 = (v_small[:1] * 0.2).detach().clone()
        p0 = m_core.g_inv_mul(q0, v0)

        def step_canon_full(qp_vec: torch.Tensor) -> torch.Tensor:
            qi = qp_vec[:d].unsqueeze(0)
            pi = qp_vec[d:].unsqueeze(0)
            vi = m_core.g_mul(qi, pi)
            q_next, v_next, _ = m_core.step_qv(qi, vi, u=u0, dt=h, context=ctx_zero)
            p_next = m_core.g_inv_mul(q_next, v_next)
            return torch.cat([q_next.squeeze(0), p_next.squeeze(0)], dim=0)

        qp0 = torch.cat([q0.squeeze(0), p0.squeeze(0)], dim=0)
        J_mat = torch.func.jacrev(step_canon_full)(qp0)
        symp_err = float((J_mat.T @ omega @ J_mat - omega).abs().max().item())
        results[f"core_{tag_m}_zero_gamma_symplectic_err"] = symp_err
        assert symp_err < 1e-13, f"{tag_m} symp_err={symp_err}"

        q1, v1, _ = m_core.step_qv(q0, v0, u=u0, dt=h, context=ctx_zero)
        q_back, v_back_neg, _ = m_core.step_qv(q1, -v1, u=u0, dt=h, context=ctx_zero)
        rev_err = float(max((q_back - q0).abs().max().item(), (-v_back_neg - v0).abs().max().item()))
        results[f"core_{tag_m}_zero_gamma_reversibility_err"] = rev_err
        assert rev_err < 1e-13, f"{tag_m} rev_err={rev_err}"

        # 3. Default Jacobian tangent projection exact kinetic energy conservation (both metric=True and False)
        m_core.transverse_jacobian_proj = True
        q_ood = torch.randn(256, d) * 10.0
        w_ood = torch.randn(256, d) * 10.0
        p_ood = m_core.w_to_p(q_ood, w_ood)
        H_before = m_core.H_tot_from_qp(q_ood, p_ood)
        w_c1a_after, diss_c1a, _ = m_core.transverse_half_step(q_ood, w_ood, return_gate=True)
        p_c1a_after = m_core.w_to_p(q_ood, w_c1a_after)
        H_c1a_after = m_core.H_tot_from_qp(q_ood, p_c1a_after)
        rel_scale = (1.0 + H_before.abs()).max().item()
        c1a_dH_rel_err = float((H_c1a_after - H_before).abs().max().item() / rel_scale)
        c1a_diss_max = float(diss_c1a.abs().max().item())
        results[f"jacproj_{tag_m}_dH_rel_err"] = c1a_dH_rel_err
        results[f"jacproj_{tag_m}_diss_max"] = c1a_diss_max
        assert c1a_dH_rel_err < 1e-14 and c1a_diss_max == 0.0

        # 3b. Minimal filtered-normal Baumgarte velocity port (both 1-param and combined lambda+alpha)
        legacy_sd = {k: v.clone() for k, v in m_core.state_dict().items()}
        assert "theta_alpha_arc" not in legacy_sd and "theta_lambda_perp" not in legacy_sd
        for bg_tag, lam_init in [("bg1p", None), ("bg_lam", 1.2)]:
            m_bg = OPRPredictor(
                latent_dim=d, action_dim=1, v_hidden=48, m_hidden=48, rank=3,
                dt=0.1, p_scale=1.6, n_fp_iters=14, metric_enabled=use_metric,
                transverse_enabled=True, kappa=0.0, beta_perp=0.0, bottleneck_dim=4,
                damping_mode="scalar_exp",
            )
            m_bg.load_state_dict(legacy_sd, strict=True)
            m_bg.enable_baumgarte(alpha_arc=1.0, max_tan_tilt=0.5, lambda_perp=lam_init, learn_rates=True)
            p_bg_before = m_bg.w_to_p(q_ood, w_ood)
            H_bg_before = m_bg.H_tot_from_qp(q_ood, p_bg_before)
            w_bg_after, diss_bg, tilt_bg = m_bg.transverse_half_step(q_ood, w_ood, return_gate=True, h_step=0.5)
            p_bg_after = m_bg.w_to_p(q_ood, w_bg_after)
            H_bg_after = m_bg.H_tot_from_qp(q_ood, p_bg_after)
            bg_dH_rel_err = float((H_bg_after - H_bg_before).abs().max().item() / (1.0 + H_bg_before.abs()).max().item())
            bg_diss_max = float(diss_bg.abs().max().item())
            results[f"{bg_tag}_{tag_m}_dH_rel_err"] = bg_dH_rel_err
            results[f"{bg_tag}_{tag_m}_diss_max"] = bg_diss_max
            assert bg_dH_rel_err < 1e-14 and bg_diss_max == 0.0
            assert bool((tilt_bg >= 0.0).all().item()) and float(tilt_bg.max().item()) <= 0.5 + 1e-12
            # Turning-point safety (v=0, 1e-15, 1e-7)
            w_tp_bg, diss_tp_bg = m_bg.transverse_half_step(q_small, m_bg.v_to_w(q_small, v_turning), h_step=0.5)
            assert bool(torch.isfinite(w_tp_bg).all().item()) and float(diss_tp_bg.abs().max().item()) == 0.0
            assert float(w_tp_bg[:4].abs().max().item()) == 0.0
            # Differentiable rate parameter check via full step_qv
            q_g, v_g, _ = m_bg.step_qv(q_ood[:8], m_bg.w_to_v(q_ood[:8], w_ood[:8]), dt=0.5, context=torch.zeros(8, 1))
            (q_g.pow(2).mean() + v_g.pow(2).mean()).backward()
            assert m_bg.theta_alpha_arc.grad is not None and bool(torch.isfinite(m_bg.theta_alpha_arc.grad).all().item())
            if lam_init is not None:
                assert m_bg.theta_lambda_perp.grad is not None and bool(torch.isfinite(m_bg.theta_lambda_perp.grad).all().item())
                # Continuous-time O(h) relaxation check: as h -> 0, ||w_next - w|| / ||w|| scales O(h)
                w_h0, _ = m_bg.transverse_half_step(q_ood[:8], w_ood[:8], h_step=1e-6)
                rel_small_h = float(((w_h0 - w_ood[:8]).norm(dim=-1) / w_ood[:8].norm(dim=-1).clamp_min(1e-12)).max().item())
                assert rel_small_h < 1e-4, f"baumgarte_lambda failed O(h) small-step limit: {rel_small_h}"

        # Position projection switch (`transverse_position_proj=True`, `kappa=0.0`) check
        m_core.transverse_position_proj = True
        m_core.kappa = 0.0
        q_pp, v_pp, diag_pp = m_core.step_qv(q_ood[:16], m_core.w_to_v(q_ood[:16], w_ood[:16]), dt=h, context=torch.zeros(16, 1))
        assert bool(torch.isfinite(q_pp).all().item()) and bool(torch.isfinite(v_pp).all().item())
        assert float(diag_pp["diss_perp"].abs().max().item()) == 0.0

        # Damping estimator unified v_to_w check on actual OPRPredictor instance
        qh_dummy = torch.randn(4, 21, d) * 0.2
        dth_dummy = torch.full((4, 20, 1), 0.1)
        gam_d, lam_d, se_d = estimate_riemannian_history_damping(m_core, qh_dummy, dth_dummy, deriv_order=4, ar1_se=True)
        assert bool(torch.isfinite(gam_d).all().item()) and bool(torch.isfinite(lam_d).all().item()) and bool(torch.isfinite(se_d).all().item())

    # M5: Context-free unit-direction LowRankCayleyPort exact norm=1 & energy contraction
    port_m5 = LowRankCayleyPort(latent_dim=d, context_dim=1, rank=1, unit_direction_only=True)
    qc_m5 = torch.randn(32, d)
    wc_m5 = torch.randn(32, d) * 2.0
    b_hat = port_m5.direction_B_hat(qc_m5)
    b_hat_norm_err = float((b_hat.norm(dim=1) - 1.0).abs().max().item())
    gam_m5 = torch.rand(32, 1) * 1.5
    w_m5_n, diss_m5 = port_m5.half_step(qc_m5, wc_m5, 0.1, gam_m5)
    drop_m5 = 0.5 * wc_m5.pow(2).sum(-1) - 0.5 * w_m5_n.pow(2).sum(-1)
    m5_id_err = float((drop_m5 - diss_m5).abs().max().item() / (1.0 + 0.5 * wc_m5.pow(2).sum(-1)).max().item())
    results["m5_unit_direction_norm_err"] = b_hat_norm_err
    results["m5_cayley_energy_id_err"] = m5_id_err
    assert b_hat_norm_err < 1e-14 and m5_id_err < 1e-14
    w_m5_z, diss_m5_z = port_m5.half_step(qc_m5, wc_m5, 0.1, torch.zeros_like(gam_m5))
    assert float((w_m5_z - wc_m5).abs().max().item()) == 0.0 and float(diss_m5_z.abs().max().item()) == 0.0

    # 4. LowRankCayleyPort exact algebraic contraction & frictionless nullspace conservation
    for rank in (1, 2):
        port = LowRankCayleyPort(latent_dim=d, context_dim=2, rank=rank)
        with torch.no_grad():
            for p in port.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.5)
        qc = torch.randn(64, d)
        wc = torch.randn(64, d) * 3.0
        ctxc = torch.cat([torch.rand(64, 1) * 2.0 + 0.1, torch.randn(64, 1)], dim=-1)
        hc = 0.17
        w_next, diss_cayley = port.half_step(qc, wc, hc, ctxc)
        actual_drop = 0.5 * wc.pow(2).sum(dim=-1) - 0.5 * w_next.pow(2).sum(dim=-1)
        k_scale = (1.0 + 0.5 * wc.pow(2).sum(dim=-1)).max().item()
        cayley_id_err = float((actual_drop - diss_cayley).abs().max().item() / k_scale)
        results[f"cayley_rank{rank}_energy_identity_rel_err"] = cayley_id_err
        results[f"cayley_rank{rank}_min_drop"] = float(actual_drop.min().item())
        assert cayley_id_err < 1e-14 and actual_drop.min().item() >= -1e-14

        # Project wc onto frictionless nullspace ker(B^T) and verify exact conservation
        B = port.factor_B(qc, ctxc)  # (64, d, r)
        # P_null w = w - B (B^T B)^{-1} B^T w
        gram_b = torch.bmm(B.transpose(1, 2), B)
        w_null = wc - torch.bmm(B, torch.linalg.solve(gram_b, torch.bmm(B.transpose(1, 2), wc.unsqueeze(-1)))).squeeze(-1)
        w_null_next, diss_null = port.half_step(qc, w_null, hc, ctxc)
        null_err = float((w_null_next - w_null).abs().max().item())
        results[f"cayley_rank{rank}_nullspace_err"] = null_err
        assert null_err < 1e-14, f"null_err={null_err}"

        # Zero context => exact zero dissipation
        ctx_z = torch.zeros_like(ctxc)
        w_z, diss_z = port.half_step(qc, wc, hc, ctx_z)
        assert float((w_z - wc).abs().max().item()) == 0.0 and float(diss_z.abs().max().item()) == 0.0

    # 5. Scale- & Curvature-Invariance of Riemannian History Energy-Balance Estimator (Theorem 5)
    # Simulate nonlinear damped pendulum theta'' + b*theta' + 9.81*sin(theta) = 0 over 21 frames (dt=0.05)
    # Embed theta into R^16 via curved non-uniform speed map:
    #   s(theta) = theta + 0.35 * sin(2 * theta)  (|s'(theta)| varies from 0.3 to 1.7 -> 5.6x!)
    #   q(theta) = U_orth @ [cos(s), sin(s), 0.4*cos(2s), 0.4*sin(2s), 0, ..., 0]^T
    d_sim = 16
    U_orth, _ = torch.linalg.qr(torch.randn(d_sim, d_sim))
    dt_sim = 0.05
    T_hist = 21
    sub = 50
    b_regimes = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]

    def embed_curve(theta: torch.Tensor) -> torch.Tensor:
        s = theta + 0.35 * torch.sin(2.0 * theta)
        coords = torch.zeros(*theta.shape, d_sim)
        coords[..., 0] = torch.cos(s)
        coords[..., 1] = torch.sin(s)
        coords[..., 2] = 0.4 * torch.cos(2.0 * s)
        coords[..., 3] = 0.4 * torch.sin(2.0 * s)
        return coords @ U_orth.T

    def speed_sq(theta: torch.Tensor) -> torch.Tensor:
        # ||dq/ds||^2 = sin^2(s)+cos^2(s) + 4*0.16*(sin^2(2s)+cos^2(2s)) = 1 + 0.64 = 1.64
        # ds/dtheta = 1 + 0.7 * cos(2*theta) => ||dq/dtheta||^2 = 1.64 * (1 + 0.7*cos(2*theta))^2
        return 1.64 * (1.0 + 0.7 * torch.cos(2.0 * theta)).pow(2)

    # Invert theta from q on (-pi/2, pi/2) via s = atan2(q_local_1, q_local_0) & Newton for theta
    def decode_theta_exact(q: torch.Tensor) -> torch.Tensor:
        qloc = q @ U_orth
        s = torch.atan2(qloc[..., 1], qloc[..., 0])
        th = s.clone()
        for _ in range(12):
            th = th - (th + 0.35 * torch.sin(2.0 * th) - s) / (1.0 + 0.7 * torch.cos(2.0 * th))
        return th

    q_hist_all, b_true_all = [], []
    g_over_l = 2.0
    for b_val in b_regimes:
        for th0, om0 in [(1.1, 0.0), (0.9, -1.0), (-1.0, 1.1), (1.25, 0.4)]:
            th = torch.tensor(th0)
            om = torch.tensor(om0)
            qs = [embed_curve(th)]
            h_sub = dt_sim / sub
            for _ in range(T_hist - 1):
                for _ in range(sub):
                    # Symmetric Strang: exp(-b h/2) -> Verlet -> exp(-b h/2)
                    om = om * math.exp(-0.5 * h_sub * b_val)
                    om_h = om - 0.5 * h_sub * g_over_l * torch.sin(th)
                    th = th + h_sub * om_h
                    om = om_h - 0.5 * h_sub * g_over_l * torch.sin(th)
                    om = om * math.exp(-0.5 * h_sub * b_val)
                qs.append(embed_curve(th))
            q_hist_all.append(torch.stack(qs, dim=0))
            b_true_all.append(b_val)

    q_hist_t = torch.stack(q_hist_all, dim=0)  # (24, 21, 16)
    dt_hist_t = torch.full((len(b_true_all), T_hist - 1, 1), dt_sim)
    b_true_t = torch.tensor(b_true_all)

    # Compare Euclidean M=I vs Riemannian (with c_E=7.3, c_0=-11.4, and K:V ratio mismatch c_K=1.12*c_V)
    class MockRiemPredictor:
        action_dim = 1
        def __init__(self, use_riem: bool, c_E: float = 1.0, c_0: float = 0.0, c_K_mult: float = 1.0):
            self.use_riem = use_riem
            self.c_E = c_E
            self.c_0 = c_0
            self.c_K_mult = c_K_mult
        def act_emb(self, u):
            return u
        def v_to_w(self, q, v):
            scale = math.sqrt(self.c_E * self.c_K_mult)
            if not self.use_riem:
                return scale * v
            th = decode_theta_exact(q)
            return scale * v / speed_sq(th).sqrt().unsqueeze(-1)
        def V_net(self, qu):
            q = qu[:, :d_sim]
            th = decode_theta_exact(q)
            return self.c_E * g_over_l * (1.0 - torch.cos(th)) + self.c_0

    # Test 2-param vs 3-param (M1) on curved embedding + 12% K:V scale mismatch
    est_euclid_2p, _, _ = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=False), q_hist_t, dt_hist_t, deriv_order=4, force_2param=True
    )
    est_riem_deg2_3p, _, _ = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True), q_hist_t, dt_hist_t, deriv_order=2
    )
    est_riem_1, lam_1, se_1 = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=1.0, c_0=0.0), q_hist_t, dt_hist_t, deriv_order=4
    )
    est_riem_scaled, lam_scaled, se_scaled = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4), q_hist_t, dt_hist_t, deriv_order=4
    )
    est_riem_mismatch_2p, _, _ = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4, c_K_mult=1.12), q_hist_t, dt_hist_t, deriv_order=4, force_2param=True
    )
    est_riem_mismatch_3p, lam_mismatch, se_mismatch = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4, c_K_mult=1.12), q_hist_t, dt_hist_t, deriv_order=4
    )

    scale_invariance_err = float((est_riem_1 - est_riem_scaled).abs().max().item())
    se_scale_invariance_err = float((se_1 - se_scaled).abs().max().item())
    kv_mismatch_invariance_err = float((est_riem_1 - est_riem_mismatch_3p).abs().max().item())
    kv_mismatch_lam_err = float((lam_mismatch - 1.12 * lam_1).abs().max().item())
    euclid_rmse = float((est_euclid_2p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    riem_deg2_rmse = float((est_riem_deg2_3p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    riem_rmse = float((est_riem_scaled.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    mismatch_2p_rmse = float((est_riem_mismatch_2p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    mismatch_3p_rmse = float((est_riem_mismatch_3p.squeeze(-1) - b_true_t).pow(2).mean().sqrt().item())
    euclid_b005_mean = float(est_euclid_2p.squeeze(-1)[b_true_t == 0.05].mean().item())
    riem_b005_mean = float(est_riem_scaled.squeeze(-1)[b_true_t == 0.05].mean().item())
    riem_b0_abs_max = float(est_riem_scaled.squeeze(-1)[b_true_t == 0.0].abs().max().item())

    # Test degenerate constant-V fallback to 2-param
    class ConstVPredictor(MockRiemPredictor):
        def V_net(self, qu):
            return torch.full((qu.shape[0],), 5.0, dtype=qu.dtype, device=qu.device)

    _, lam_fb, se_fb, info_fb = estimate_riemannian_history_damping(
        ConstVPredictor(use_riem=True), q_hist_t[:4], dt_hist_t[:4], deriv_order=4, return_info=True
    )
    assert bool(info_fb["fallback_2p"].all().item()), "Expected 2-param fallback on constant V_net"
    assert float((lam_fb - 1.0).abs().max().item()) == 0.0
    assert bool(torch.isfinite(se_fb).all().item())

    # Test SE gate and truncated-normal posterior mean stability across extreme z in [-60, +60]
    gated_mismatch = gate_damping_by_se(est_riem_mismatch_3p, se_mismatch, z_thresh=2.0).squeeze(-1)
    assert float(gated_mismatch[b_true_t == 0.0].abs().max().item()) < 1e-3
    assert bool((gated_mismatch[b_true_t >= 0.05] > 0.04).all().item())
    z_grid = torch.tensor([-60.0, -30.0, -25.0, -10.0, -1.0, 0.0, 1.0, 10.0, 60.0])
    se_grid = torch.full_like(z_grid, 0.02)
    pm_grid = gate_damping_posterior_mean(z_grid * se_grid, se_grid)
    assert bool(torch.isfinite(pm_grid).all().item()) and bool((pm_grid >= 0.0).all().item())
    assert abs(float(pm_grid[5].item()) - 0.02 * math.sqrt(2.0 / math.pi)) < 1e-14
    assert abs(float(pm_grid[0].item()) - 0.02 / 60.0) < 1e-6
    assert abs(float(pm_grid[-1].item()) - 1.2) < 1e-14

    # Test AR(1) SE scale/offset/K:V invariance, serial-correlation inflation, and Soft/Garrote gates
    _, _, se_ar1_base, info_ar1_base = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=1.0, c_0=0.0), q_hist_t, dt_hist_t, deriv_order=4, ar1_se=True, return_info=True
    )
    _, _, se_ar1_scaled, info_ar1_scaled = estimate_riemannian_history_damping(
        MockRiemPredictor(use_riem=True, c_E=7.3, c_0=-11.4, c_K_mult=1.12), q_hist_t, dt_hist_t, deriv_order=4, ar1_se=True, return_info=True
    )
    ar1_se_invariance_err = float((se_ar1_base - se_ar1_scaled).abs().max().item())
    assert ar1_se_invariance_err < 1e-13, f"ar1_se_invariance_err={ar1_se_invariance_err}"
    assert bool((info_ar1_base["ar1_infl"] >= 1.0 - 1e-15).all().item())
    assert bool((info_ar1_base["gamma_se_ar1"] >= info_ar1_base["gamma_se_ols"] - 1e-15).all().item())

    # Inject smooth cosine(2*theta) potential discrepancy => strongly positive lag-1 residual autocorrelation
    class SmoothBiasPredictor(MockRiemPredictor):
        def V_net(self, qu):
            q = qu[:, :d_sim]
            th = decode_theta_exact(q)
            return super().V_net(qu) + 0.08 * torch.cos(2.0 * th)

    _, _, _, info_corr = estimate_riemannian_history_damping(
        SmoothBiasPredictor(use_riem=True), q_hist_t, dt_hist_t, deriv_order=4, ar1_se=True, return_info=True
    )
    ar1_infl_median_smooth = float(info_corr["ar1_infl"].median().item())
    assert ar1_infl_median_smooth > 1.5, f"Expected AR(1) SE inflation > 1.5 on smooth bias, got {ar1_infl_median_smooth}"

    # Verify Soft-threshold & Garrote gates: exact zero at/below threshold, continuity, noiseless exactness, dispatcher
    g_test = torch.tensor([-0.5, 0.0, 0.015, 0.03, 0.06, 0.5, 1.0])
    s_test = torch.full_like(g_test, 0.02)
    soft_out = gate_damping_soft(g_test, s_test, z_thresh=1.5)
    gar_out = gate_damping_garrote(g_test, s_test, z_thresh=1.5)
    assert float(soft_out[:4].abs().max().item()) == 0.0
    assert float(gar_out[:4].abs().max().item()) == 0.0
    assert abs(float(soft_out[4].item()) - 0.03) < 1e-14
    assert abs(float(gar_out[4].item()) - 0.06 * (1.0 - 0.25)) < 1e-14
    # Garrote asymptotic unbiasedness at high SNR (gamma=1.0, se=0.02, z=1.5 => ratio=0.03 => 0.9991)
    assert float(gar_out[-1].item()) > 0.999
    # Exact noiseless recovery (se == 0)
    g_zero_se = torch.tensor([0.0, 0.05, 0.5])
    assert float((gate_damping_soft(g_zero_se, torch.zeros_like(g_zero_se), 1.5) - g_zero_se).abs().max().item()) == 0.0
    assert float((gate_damping_garrote(g_zero_se, torch.zeros_like(g_zero_se), 1.5) - g_zero_se).abs().max().item()) == 0.0
    assert float((apply_damping_gate(g_test, s_test, "soft1.5") - soft_out).abs().max().item()) == 0.0
    assert float((apply_damping_gate(g_test, s_test, "garrote1.5") - gar_out).abs().max().item()) == 0.0
    # Extreme float32 overflow safety (gamma = 1e-30, se = 1.0)
    gar_tiny32 = gate_damping_garrote(torch.tensor([1e-30], dtype=torch.float32), torch.tensor([1.0], dtype=torch.float32), 1.5)
    assert bool(torch.isfinite(gar_tiny32).all().item()) and float(gar_tiny32.item()) == 0.0

    results["history_damping_scale_offset_invariance_err"] = scale_invariance_err
    results["history_damping_se_scale_invariance_err"] = se_scale_invariance_err
    results["history_damping_ar1_se_invariance_err"] = ar1_se_invariance_err
    results["history_damping_ar1_infl_median_smooth_bias"] = ar1_infl_median_smooth
    results["history_damping_kv_mismatch_invariance_err"] = kv_mismatch_invariance_err
    results["history_damping_kv_mismatch_lam_err"] = kv_mismatch_lam_err
    results["history_damping_curved_euclid_rmse"] = euclid_rmse
    results["history_damping_curved_riem_deg2_rmse"] = riem_deg2_rmse
    results["history_damping_curved_riem_deg4_rmse"] = riem_rmse
    results["history_damping_kv12pct_2param_rmse"] = mismatch_2p_rmse
    results["history_damping_kv12pct_3param_rmse"] = mismatch_3p_rmse
    results["history_damping_curved_euclid_b005_mean"] = euclid_b005_mean
    results["history_damping_curved_riem_b005_mean"] = riem_b005_mean
    results["history_damping_curved_riem_b0_abs_max"] = riem_b0_abs_max

    assert scale_invariance_err < 1e-13, f"scale_invariance_err={scale_invariance_err}"
    assert se_scale_invariance_err < 1e-13, f"se_scale_invariance_err={se_scale_invariance_err}"
    assert kv_mismatch_invariance_err < 1e-13, f"kv_mismatch_invariance_err={kv_mismatch_invariance_err}"
    assert kv_mismatch_lam_err < 1e-13, f"kv_mismatch_lam_err={kv_mismatch_lam_err}"
    assert riem_rmse < 0.002 and euclid_rmse > 0.30, f"riem_rmse={riem_rmse}, euclid_rmse={euclid_rmse}"
    assert mismatch_3p_rmse < 0.002 and mismatch_2p_rmse > 0.02, f"m3={mismatch_3p_rmse}, m2={mismatch_2p_rmse}"

    out_path = Path(__file__).with_name("opr_theorem_verification.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    verify_all()
