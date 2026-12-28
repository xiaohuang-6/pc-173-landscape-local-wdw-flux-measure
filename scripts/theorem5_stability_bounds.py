"""Theorem 5: Controlled a posteriori error bounds for Local WDW probabilities
p = M^{-1} J under source-state uncertainty, CDL prefactor/rate uncertainty,
and rare-transition truncation — plus sharp contrast between controlled
(terminal-buffered alpha < 1) and uncontrolled (alpha -> 1^-) regimes, and
structured comparison of 8 landscape-measure frameworks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import flint

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arb_utils import arb_enclosure, enforce_assertions_active
from theorem3_bp_landscape import MODELS, _build_bp_graph, _solve_lwdw


def _l1_norm(v: list[flint.arb]) -> flint.arb:
    return sum((abs(x) for x in v), flint.arb(0))


def _weighted_d_err(D: list[flint.arb], p1: list[flint.arb], p2: list[flint.arb]) -> flint.arb:
    return sum((d * abs(a - b) for d, a, b in zip(D, p1, p2)), flint.arb(0))


def _check_source_positivity_bound(graph: dict[str, Any], sign: int, delta_str: str) -> dict[str, Any]:
    """Exact kappa-free componentwise M-matrix bound:
    If (1-delta) J_i <= J'_i <= (1+delta) J_i for all i, then since M^{-1} >= 0,
    (1-delta) p_i <= p'_i <= (1+delta) p_i for EVERY vacuum i!
    Verify across worst-case alternating sign corner perturbations."""
    nd = len(graph["ds_sites"])
    G = graph["G"]
    Gtot = graph["Gtot"]
    S = graph["S_ds"]
    deg = graph["deg"]
    delta = flint.arb(delta_str)
    S_ref = max(S, key=lambda a: float(a.mid())) if sign > 0 else min(S, key=lambda a: float(a.mid()))
    J = [flint.arb(deg[i]) * (flint.arb(sign) * (S[i] - S_ref)).exp() for i in range(nd)]
    M = flint.arb_mat(nd, nd)
    Jm = flint.arb_mat(nd, 1)
    for i in range(nd):
        Jm[i, 0] = J[i]
        for j in range(nd):
            M[i, j] = Gtot[i] if i == j else -G[j][i]
    p = [M.solve(Jm)[i, 0] for i in range(nd)]

    # Test 3 extremal corners: all +delta, all -delta, and alternating (-1)^i delta
    max_rel = flint.arb(0)
    all_inside = True
    for pattern in ("plus", "minus", "alt"):
        Jp = flint.arb_mat(nd, 1)
        for i in range(nd):
            if pattern == "plus":
                fac = flint.arb(1) + delta
            elif pattern == "minus":
                fac = flint.arb(1) - delta
            else:
                fac = flint.arb(1) + (delta if i % 2 == 0 else -delta)
            Jp[i, 0] = J[i] * fac
        pp = [M.solve(Jp)[i, 0] for i in range(nd)]
        for i in range(nd):
            rel = abs(pp[i] - p[i]) / p[i]
            max_rel = max_rel.max(rel)
            if not (rel <= delta + flint.arb("1e-70")):
                all_inside = False
    return {
        "delta": delta_str,
        "observed_max_componentwise_rel_err": arb_enclosure(max_rel, 80, 14),
        "exact_bound_delta": arb_enclosure(delta, 80, 14),
        "bound_holds_componentwise": bool(all_inside),
    }


def _check_gamma_perturbation_bound(
    alpha_target: str, eps_str: str, label: str
) -> dict[str, Any]:
    """Verify exact weighted M-matrix perturbation theorem on a 3-dS + 1-terminal system:
      Given (1-eps)*Gamma_{i->x} <= Gamma'_{i->x} <= (1+eps)*Gamma_{i->x} for every edge,
      let eta = B D^{-1}, alpha = ||eta||_1 = max_j (1 - Gamma_{j->T}/Gamma_j^tot) < 1.
      Then ||eta' - eta||_1 <= delta_eta := (2*eps/(1-eps))*alpha, and provided delta_eta < 1 - alpha:
        ||D' p' - D p||_1 / ||J||_1 <= delta_eta / ((1 - alpha) * (1 - alpha - delta_eta)).
    Contrast a controlled terminal-buffered network (alpha = 0.5) against a near-critical
    recycling-dominated network (alpha = 0.99)."""
    old_dps = flint.ctx.dps
    flint.ctx.dps = 120
    alpha = flint.arb(alpha_target)
    eps = flint.arb(eps_str)
    # Construct 3-dS chain with exact column sum alpha on all 3 columns:
    # 0 -> 1 (rate alpha), 1 -> 2 (rate alpha), 2 -> 0 (rate alpha); terminal rate (1 - alpha) on each!
    # Wait: make rates asymmetric across scales (1, 1e-4, 1e-8) to prove scale-free validity!
    scales = [flint.arb("1"), flint.arb("1e-4"), flint.arb("1e-8")]
    G = [[flint.arb(0) for _ in range(3)] for _ in range(3)]
    GT = [flint.arb(0) for _ in range(3)]
    G[0][1] = alpha * scales[0]
    G[1][2] = alpha * scales[1]
    G[2][0] = alpha * scales[2]
    for i in range(3):
        GT[i] = (flint.arb(1) - alpha) * scales[i]
    J = [flint.arb("10"), flint.arb("3"), flint.arb("1")]

    def solve_case(Gmat: list[list[flint.arb]], GTvec: list[flint.arb]) -> tuple[list[flint.arb], list[flint.arb]]:
        Gtot = [sum((Gmat[i][j] for j in range(3) if j != i), flint.arb(0)) + GTvec[i] for i in range(3)]
        M = flint.arb_mat(3, 3)
        Jm = flint.arb_mat(3, 1)
        for i in range(3):
            Jm[i, 0] = J[i]
            for j in range(3):
                M[i, j] = Gtot[i] if i == j else -Gmat[j][i]
        p = [M.solve(Jm)[i, 0] for i in range(3)]
        return p, Gtot

    p0, D0 = solve_case(G, GT)
    J_l1 = _l1_norm(J)
    # Worst-case corner perturbation: boost all inter-dS rates by (1+eps), shrink all terminal rates by (1-eps)!
    Gp = [[G[i][j] * (flint.arb(1) + eps) for j in range(3)] for i in range(3)]
    GTp = [t * (flint.arb(1) - eps) for t in GT]
    pp, Dp = solve_case(Gp, GTp)

    lhs = sum((abs(Dp[i] * pp[i] - D0[i] * p0[i]) for i in range(3)), flint.arb(0)) / J_l1
    delta_eta = (flint.arb(2) * eps / (flint.arb(1) - eps)) * alpha
    # Check exact amplification factor condition delta_eta < 1 - alpha
    in_certified_regime = bool(delta_eta < (flint.arb(1) - alpha))
    bound = (
        delta_eta / ((flint.arb(1) - alpha) * (flint.arb(1) - alpha - delta_eta))
        if in_certified_regime
        else None
    )
    # Also check componentwise relative shift in normalized p_hat
    p0_sum, pp_sum = sum(p0, flint.arb(0)), sum(pp, flint.arb(0))
    max_norm_rel = max(
        (abs((pp[i] / pp_sum) - (p0[i] / p0_sum)) / (p0[i] / p0_sum) for i in range(3)),
        key=lambda a: float(a.mid()),
    )
    bound_holds = (bound is not None) and bool(lhs <= bound)
    flint.ctx.dps = old_dps
    return {
        "label": label,
        "alpha": alpha_target,
        "eps_rate_perturbation": eps_str,
        "delta_eta": arb_enclosure(delta_eta, 80, 14),
        "in_certified_regime_delta_eta_lt_1_minus_alpha": in_certified_regime,
        "observed_Dweighted_rel_err": arb_enclosure(lhs, 80, 14),
        "certified_bound": arb_enclosure(bound, 80, 14) if bound is not None else None,
        "observed_max_phat_rel_err": arb_enclosure(max_norm_rel, 80, 14),
        "bound_holds": bool(bound_holds),
    }


def _check_rare_edge_truncation_model_a() -> dict[str, Any]:
    """Certify the exact truncation bound p - p_trunc = M^{-1} (M_trunc - M) p_trunc
    on Model A (J=2) by dropping all upward tunneling transitions (replacing
    Model A with its pure-downward DAG truncation!)."""
    old_dps = flint.ctx.dps
    flint.ctx.dps = 1100
    cfg = MODELS["Model_A_J2"]
    gf = _build_bp_graph(cfg["q"], cfg["Lambda_bare"], cfg["N_max"], folded=True)
    nd = len(gf["ds_sites"])
    G = gf["G"]
    GT = gf["GT"]
    L = gf["L_ds"]
    S = gf["S_ds"]
    deg = gf["deg"]

    # Build pure-downward DAG graph (zero out all upward transitions L_j > L_i)
    G_dag = [[G[i][j] if L[j] < L[i] else flint.arb(0) for j in range(nd)] for i in range(nd)]
    Gtot_full = [sum((G[i][j] for j in range(nd) if j != i), flint.arb(0)) + GT[i] for i in range(nd)]
    Gtot_dag = [sum((G_dag[i][j] for j in range(nd) if j != i), flint.arb(0)) + GT[i] for i in range(nd)]

    # Exact dropped-rate fraction max_i (Gtot_full - Gtot_dag)/Gtot_full
    max_drop_frac = max(
        ((Gtot_full[i] - Gtot_dag[i]) / Gtot_full[i] for i in range(nd)),
        key=lambda a: float(a.mid()),
    )

    M_full = flint.arb_mat(nd, nd)
    M_dag = flint.arb_mat(nd, nd)
    for i in range(nd):
        for j in range(nd):
            M_full[i, j] = Gtot_full[i] if i == j else -G[j][i]
            M_dag[i, j] = Gtot_dag[i] if i == j else -G_dag[j][i]
    dM = M_dag - M_full

    results = {}
    all_ok = True
    for label, sgn in (("LWDW_HH", +1), ("LWDW_LV", -1)):
        S_ref = max(S, key=lambda a: float(a.mid())) if sgn > 0 else min(S, key=lambda a: float(a.mid()))
        J = [flint.arb(deg[i]) * (flint.arb(sgn) * (S[i] - S_ref)).exp() for i in range(nd)]
        Jm = flint.arb_mat(nd, 1)
        for i in range(nd):
            Jm[i, 0] = J[i]
        pf = [M_full.solve(Jm)[i, 0] for i in range(nd)]
        pd = [M_dag.solve(Jm)[i, 0] for i in range(nd)]
        # Verify exact algebraic identity: p_full - p_dag == M_full^{-1} (M_dag - M_full) p_dag
        rhs_vec = flint.arb_mat(nd, 1)
        for i in range(nd):
            rhs_vec[i, 0] = sum((dM[i, j] * pd[j] for j in range(nd)), flint.arb(0))
        diff_id = [M_full.solve(rhs_vec)[i, 0] for i in range(nd)]
        id_err = max((abs((pf[i] - pd[i]) - diff_id[i]) / pf[i].max(pd[i]) for i in range(nd)), key=lambda a: float(a.mid()))
        # Max componentwise relative truncation error of p_dag vs p_full
        pf_s, pd_s = sum(pf, flint.arb(0)), sum(pd, flint.arb(0))
        max_comp_rel = max((abs((pf[i] / pf_s) - (pd[i] / pd_s)) / (pf[i] / pf_s) for i in range(nd)), key=lambda a: float(a.mid()))
        # Exact multi-step M-matrix bound in flux variables x = D p:
        # (I - eta_full) x_full = J, (I - eta_dag) x_dag = J => x_full - x_dag = (I - eta_full)^{-1} (eta_full - eta_dag) x_dag
        # Note: in Model A, some interior dS vacua have Gamma_{j->T}=0 (require multi-step paths to AdS),
        # so 1-step alpha_full = 1; use the exact finite induced L1 norm C_full = ||(I - eta_full)^{-1}||_1
        # (= max expected visits before entering a terminal vacuum)!
        I_minus_eta = flint.arb_mat(nd, nd)
        for i in range(nd):
            for j in range(nd):
                if i == j:
                    I_minus_eta[i, j] = flint.arb(1)
                else:
                    I_minus_eta[i, j] = -G[j][i] / Gtot_full[j]
        inv_I_minus_eta = I_minus_eta.inv()
        C_full = max(
            (sum((abs(inv_I_minus_eta[i, j]) for i in range(nd)), flint.arb(0)) for j in range(nd)),
            key=lambda a: float(a.mid()),
        )
        eta_diff_l1 = max(
            (sum((abs(G[j][i] / Gtot_full[j] - G_dag[j][i] / Gtot_dag[j]) for i in range(nd) if i != j), flint.arb(0)) for j in range(nd)),
            key=lambda a: float(a.mid()),
        )
        x_dag_l1 = sum((Gtot_dag[i] * pd[i] for i in range(nd)), flint.arb(0))
        lhs_x = sum((abs(Gtot_full[i] * pf[i] - Gtot_dag[i] * pd[i]) for i in range(nd)), flint.arb(0))
        rhs_x_bound = C_full * eta_diff_l1 * x_dag_l1
        ok_m = bool(id_err < flint.arb("1e-70") and lhs_x <= rhs_x_bound)
        all_ok = all_ok and ok_m
        results[label] = {
            "exact_identity_rel_err": arb_enclosure(id_err, 80, 12),
            "max_phat_rel_err_up_trunc": arb_enclosure(max_comp_rel, 80, 14),
            "max_expected_visits_C_full": arb_enclosure(C_full, 80, 16),
            "eta_diff_l1": arb_enclosure(eta_diff_l1, 80, 14),
            "flux_var_diff_l1": arb_enclosure(lhs_x / sum(J, flint.arb(0)), 80, 14),
            "certified_flux_var_bound": arb_enclosure(rhs_x_bound / sum(J, flint.arb(0)), 80, 14),
            "bound_holds": bool(lhs_x <= rhs_x_bound),
            "passed": ok_m,
        }
    flint.ctx.dps = old_dps
    return {
        "max_upward_rate_fraction": arb_enclosure(max_drop_frac, 80, 14),
        "results": results,
        "all_passed": all_ok,
    }


def _literature_matrix() -> list[dict[str, str]]:
    return [
        {
            "framework": "Vacuum-counting ensemble (Douglas; Ashok-Douglas; Denef-Douglas)",
            "refs": "arXiv:hep-th/0303194v4; hep-th/0307049v3; hep-th/0404116v2",
            "state_proposal": "Statistical ensemble of EFTs / quantized fluxes (no cosmological wave function)",
            "dynamics": "None (critical-point counting, index density det(-R-omega))",
            "terminals": "Included on equal footing",
            "initial_condition_dep": "No (prior weight = 1 per isolated vacuum)",
            "boltzmann_brains": "Not applicable (static counting)",
            "controlled_error": "Asymptotic K<<L flux-continuum approximation; diverges exponentially from dynamical measures",
        },
        {
            "framework": "Bousso-Polchinski 4-form discretuum",
            "refs": "arXiv:hep-th/0004134v3",
            "state_proposal": "Unspecified initial positive-Lambda state",
            "dynamics": "Sequential Brown-Teitelboim membrane nucleation (mainly downward)",
            "terminals": "Yes (Lambda <= 0 traps evolution)",
            "initial_condition_dep": "Yes (qualitative basin reachability)",
            "boltzmann_brains": "Not analyzed in original paper",
            "controlled_error": "Shell-volume spacing formula exact in continuum limit; no full transition measure",
        },
        {
            "framework": "Hartle-Hawking no-boundary / Vilenkin-Linde tunneling (minisuperspace)",
            "refs": "arXiv:2205.09772v4 Sect. 3 & 4.2 (citing HH 1983, Linde 1983, Vilenkin 1984)",
            "state_proposal": "Compact Euclidean saddle (e^{+S_dS}) vs outgoing wave at a=0 (e^{-S_dS})",
            "dynamics": "1D homogeneous WDW equation (Airy exact for p=-1)",
            "terminals": "Not built into single-vacuum minisuperspace",
            "initial_condition_dep": "Defines the birth weight J_i directly",
            "boltzmann_brains": "Not solved by birth amplitude alone",
            "controlled_error": "Exact 1D Airy asymptotics O(1/S_dS); inhomogeneous extension breaks homogeneity",
        },
        {
            "framework": "GSVW pocket-based measure",
            "refs": "arXiv:hep-th/0509184; SPV hep-th/0601162v2",
            "state_proposal": "None needed (attractor eigenvector of R)",
            "dynamics": "Comoving rate eq. df/dt = M f; dominant eigensolution R s = -q s",
            "terminals": "Required for finite late-time sink; p_j propto sum H_alpha^q kappa_{j alpha} s_alpha",
            "initial_condition_dep": "No (irreducible recyclable subgraph)",
            "boltzmann_brains": "Requires Gamma_D^tot > Gamma_i^BB (dominant vacuum fast enough)",
            "controlled_error": "Staggers exponentially near Lambda=0; sensitive to dominant-vacuum rate",
        },
        {
            "framework": "Bousso holographic / causal-patch measure",
            "refs": "arXiv:hep-th/0605263",
            "state_proposal": "Initial distribution P^(0) over starting vacua",
            "dynamics": "Absorbing Markov chain (I - eta) P = eta P^(0)",
            "terminals": "Required (absorbing sinks; exact algebraic dual of LWDW via M=(I-eta)D)",
            "initial_condition_dep": "Yes (linear in P^(0); approaches GSVW if dominated by single ancestor)",
            "boltzmann_brains": "Free iff Gamma_i^tot > Gamma_i^BB for accessible vacua",
            "controlled_error": "Exact matrix duality proved here; controlled when terminal branching 1-alpha bounded away from 0",
        },
        {
            "framework": "Scale-factor cutoff measure",
            "refs": "arXiv:0808.3770; arXiv:0808.3778",
            "state_proposal": "Late-time attractor (independent of initial state for irreducible landscape)",
            "dynamics": "Scale-factor geodesic weighting (beta=0); dual to causal diamond in expanding patches",
            "terminals": "Required for BB safety",
            "initial_condition_dep": "No (dominant-vacuum attractor)",
            "boltzmann_brains": "Free iff Gamma_D^tot > Gamma_i^BB for all i (0808.3778)",
            "controlled_error": "Free of youngness paradox; suffers exponentially strong Lambda preference (~Lambda^{-1})",
        },
        {
            "framework": "Local Wheeler-DeWitt measure (HH / LV)",
            "refs": "arXiv:2205.09772v4",
            "state_proposal": "Inhomogeneous WDW H Psi = chi with HH (e^{+S_i}) or LV (e^{-S_i}) source",
            "dynamics": "Stationary current balance M p = J on direct-sum static-patch Hilbert space",
            "terminals": "Logically required (pure-dS no-go for nonzero source flux)",
            "initial_condition_dep": "Yes (explicitly linear in J; overturned only by exponential Gamma_T hierarchy)",
            "boltzmann_brains": "Avoided when terminal decays exceed BB nucleation rates",
            "controlled_error": "Kappa-free componentwise J-bound; weighted Gamma-bound controlled iff delta_eta < 1-alpha; full H,chi remain open",
        },
        {
            "framework": "Bayesian accessibility framework",
            "refs": "arXiv:2205.11524v2 (Khoury & Wong)",
            "state_proposal": "Explicit first-person prior specification",
            "dynamics": "Stochastic accessibility on multiverse landscape (criticality hypothesis)",
            "terminals": "Handled via absorbing regions",
            "initial_condition_dep": "Yes (explicit Bayesian prior)",
            "boltzmann_brains": "Addressed through selection conditioning & vacuum metastability",
            "controlled_error": "Conceptual framework; shares terminal-decay rate dependence with Local WDW",
        },
    ]


def main() -> None:
    enforce_assertions_active()
    # Run source-positivity bound on Model A (high-dps)
    old_dps = flint.ctx.dps
    flint.ctx.dps = 1100
    gf_a = _build_bp_graph(MODELS["Model_A_J2"]["q"], MODELS["Model_A_J2"]["Lambda_bare"], MODELS["Model_A_J2"]["N_max"], folded=True)
    j_bound_hh = _check_source_positivity_bound(gf_a, +1, "0.05")
    j_bound_lv = _check_source_positivity_bound(gf_a, -1, "0.05")
    flint.ctx.dps = old_dps

    g_ctrl = _check_gamma_perturbation_bound("0.50", "0.05", "controlled_terminal_buffered")
    g_tight = _check_gamma_perturbation_bound("0.90", "0.01", "moderate_recycling")
    g_crit = _check_gamma_perturbation_bound("0.99", "0.05", "uncontrolled_near_critical")
    trunc_a = _check_rare_edge_truncation_model_a()

    all_passed = bool(
        j_bound_hh["bound_holds_componentwise"]
        and j_bound_lv["bound_holds_componentwise"]
        and g_ctrl["bound_holds"]
        and g_tight["bound_holds"]
        and (g_crit["in_certified_regime_delta_eta_lt_1_minus_alpha"] is False)
        and trunc_a["all_passed"]
    )
    analytic_ok = bool(
        j_bound_hh["bound_holds_componentwise"]
        and j_bound_lv["bound_holds_componentwise"]
        and g_ctrl["bound_holds"]
        and g_tight["bound_holds"]
        and trunc_a["all_passed"]
    )
    out = {
        "theorem": "Theorem 5: Controlled M-Matrix Perturbation Bounds, Rare-Edge Truncation, and Literature Comparison Matrix",
        "source_perturbation_bounds_Model_A": {
            "LWDW_HH": j_bound_hh,
            "LWDW_LV": j_bound_lv,
        },
        "gamma_perturbation_regime_comparison": {
            "controlled_alpha_050": g_ctrl,
            "moderate_alpha_090": g_tight,
            "uncontrolled_alpha_099": g_crit,
        },
        "rare_upward_edge_truncation_Model_A": trunc_a,
        "literature_comparison_matrix": _literature_matrix(),
        "analytic": analytic_ok,
        "all_passed": all_passed,
    }
    res_dir = SCRIPT_DIR.parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "theorem5_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"THEOREM5_PASS={all_passed} -> {out_path.name}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
