"""Theorem 5: Controlled a posteriori error bounds for Local WDW probabilities
p = M^{-1} J under source-state uncertainty, CDL prefactor/rate uncertainty,
and rare-transition truncation — distinguishing the N-independent sufficient
Neumann condition (delta_eta < 1 - alpha) from the alpha-independent
fixed-network Matrix-Tree Theorem bound — plus a structured comparison of
8 landscape-measure frameworks.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import flint
import sympy as sp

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
    """Verify the N-independent sufficient weighted M-matrix perturbation bound
    alongside the exact relative flux shift ||D'p'-Dp||_1 / ||Dp||_1, the norm
    amplification factor ||Dp||_1 / ||J||_1 (= 1/(1-alpha) here), and the
    alpha-independent fixed-network Matrix-Tree Theorem bounds on a 3-dS +
    1-terminal asymmetric chain:
      Given (1-eps)*Gamma_{i->x} <= Gamma'_{i->x} <= (1+eps)*Gamma_{i->x} for every edge,
      let eta = B D^{-1}, alpha = ||eta||_1 = max_j (1 - Gamma_{j->T}/Gamma_j^tot) < 1.
      Then ||eta' - eta||_1 <= delta_eta := (2*eps/(1-eps))*alpha, and provided delta_eta < 1 - alpha:
        ||D' p' - D p||_1 / ||J||_1 <= delta_eta / ((1 - alpha) * (1 - alpha - delta_eta)).
    Note: when alpha -> 1^-, ||Dp||_1 / ||J||_1 diverges as 1/(1-alpha), so only the
    sufficient condition of the N-independent bound fails; the relative shift of Dp,
    normalized p_hat, and every p_i remain bounded independently of alpha by the
    Matrix-Tree Theorem on any fixed N-vacuum network."""
    old_dps = flint.ctx.dps
    flint.ctx.dps = 120
    n = 3
    alpha = flint.arb(alpha_target)
    eps = flint.arb(eps_str)
    # Construct 3-dS chain with exact column sum alpha on all 3 columns:
    # 0 -> 1 (rate alpha), 1 -> 2 (rate alpha), 2 -> 0 (rate alpha); terminal rate (1 - alpha) on each!
    # Asymmetric across scales (1, 1e-4, 1e-8) to demonstrate scale-free validity.
    scales = [flint.arb("1"), flint.arb("1e-4"), flint.arb("1e-8")]
    G = [[flint.arb(0) for _ in range(n)] for _ in range(n)]
    GT = [flint.arb(0) for _ in range(n)]
    G[0][1] = alpha * scales[0]
    G[1][2] = alpha * scales[1]
    G[2][0] = alpha * scales[2]
    for i in range(n):
        GT[i] = (flint.arb(1) - alpha) * scales[i]
    J = [flint.arb("10"), flint.arb("3"), flint.arb("1")]

    def solve_case(Gmat: list[list[flint.arb]], GTvec: list[flint.arb]) -> tuple[list[flint.arb], list[flint.arb]]:
        Gtot = [sum((Gmat[i][j] for j in range(n) if j != i), flint.arb(0)) + GTvec[i] for i in range(n)]
        M = flint.arb_mat(n, n)
        Jm = flint.arb_mat(n, 1)
        for i in range(n):
            Jm[i, 0] = J[i]
            for j in range(n):
                M[i, j] = Gtot[i] if i == j else -Gmat[j][i]
        p = [M.solve(Jm)[i, 0] for i in range(n)]
        return p, Gtot

    p0, D0 = solve_case(G, GT)
    J_l1 = _l1_norm(J)
    x0 = [D0[i] * p0[i] for i in range(n)]
    Dp_l1 = _l1_norm(x0)
    Dp_over_J = Dp_l1 / J_l1

    # Corner perturbation maximizing ||eta' - eta||_1: boost inter-dS by (1+eps), shrink terminal by (1-eps)
    Gp = [[G[i][j] * (flint.arb(1) + eps) for j in range(n)] for i in range(n)]
    GTp = [t * (flint.arb(1) - eps) for t in GT]
    pp, Dp = solve_case(Gp, GTp)
    xp = [Dp[i] * pp[i] for i in range(n)]

    diff_x_l1 = sum((abs(xp[i] - x0[i]) for i in range(n)), flint.arb(0))
    lhs_over_J = diff_x_l1 / J_l1
    lhs_rel_to_Dp = diff_x_l1 / Dp_l1
    delta_eta = (flint.arb(2) * eps / (flint.arb(1) - eps)) * alpha
    in_certified_regime = bool(delta_eta < (flint.arb(1) - alpha))
    bound = (
        delta_eta / ((flint.arb(1) - alpha) * (flint.arb(1) - alpha - delta_eta))
        if in_certified_regime
        else None
    )
    # Componentwise relative shifts in normalized p_hat, unnormalized p, and flux x = Dp
    p0_sum, pp_sum = sum(p0, flint.arb(0)), sum(pp, flint.arb(0))
    max_norm_rel = flint.arb(0)
    p_ratio_min = pp[0] / p0[0]
    p_ratio_max = pp[0] / p0[0]
    phat_ratio_min = (pp[0] / pp_sum) / (p0[0] / p0_sum)
    phat_ratio_max = phat_ratio_min
    x_ratio_min = xp[0] / x0[0]
    x_ratio_max = x_ratio_min
    for i in range(n):
        ph0, php = p0[i] / p0_sum, pp[i] / pp_sum
        max_norm_rel = max_norm_rel.max(abs(php - ph0) / ph0)
        pr = pp[i] / p0[i]
        phr = php / ph0
        xr = xp[i] / x0[i]
        p_ratio_min = p_ratio_min.min(pr)
        p_ratio_max = p_ratio_max.max(pr)
        phat_ratio_min = phat_ratio_min.min(phr)
        phat_ratio_max = phat_ratio_max.max(phr)
        x_ratio_min = x_ratio_min.min(xr)
        x_ratio_max = x_ratio_max.max(xr)

    one_m = flint.arb(1) - eps
    one_p = flint.arb(1) + eps
    mt_p_lo = (one_m ** (n - 1)) / (one_p ** n)
    mt_p_hi = (one_p ** (n - 1)) / (one_m ** n)
    mt_phat_lo = (one_m / one_p) ** (n - 1)
    mt_phat_hi = (one_p / one_m) ** (n - 1)
    mt_x_lo = (one_m / one_p) ** n
    mt_x_hi = (one_p / one_m) ** n
    mt_ok = bool(
        mt_p_lo <= p_ratio_min and p_ratio_max <= mt_p_hi
        and mt_phat_lo <= phat_ratio_min and phat_ratio_max <= mt_phat_hi
        and mt_x_lo <= x_ratio_min and x_ratio_max <= mt_x_hi
    )
    sufficient_bound_holds = (bound is not None) and bool(lhs_over_J <= bound)
    flint.ctx.dps = old_dps
    return {
        "label": label,
        "alpha": alpha_target,
        "eps_rate_perturbation": eps_str,
        "delta_eta": arb_enclosure(delta_eta, 80, 14),
        "in_certified_regime_delta_eta_lt_1_minus_alpha": in_certified_regime,
        "Dp_l1_over_J_l1": arb_enclosure(Dp_over_J, 80, 14),
        "observed_Dweighted_diff_over_J_l1": arb_enclosure(lhs_over_J, 80, 14),
        "observed_Dweighted_rel_to_Dp": arb_enclosure(lhs_rel_to_Dp, 80, 14),
        "sufficient_bound_over_J_l1": arb_enclosure(bound, 80, 14) if bound is not None else None,
        "observed_max_phat_rel_err": arb_enclosure(max_norm_rel, 80, 14),
        "matrix_tree_p_ratio_range": [arb_enclosure(mt_p_lo, 80, 14), arb_enclosure(mt_p_hi, 80, 14)],
        "observed_p_ratio_range": [arb_enclosure(p_ratio_min, 80, 14), arb_enclosure(p_ratio_max, 80, 14)],
        "matrix_tree_phat_ratio_range": [arb_enclosure(mt_phat_lo, 80, 14), arb_enclosure(mt_phat_hi, 80, 14)],
        "observed_phat_ratio_range": [arb_enclosure(phat_ratio_min, 80, 14), arb_enclosure(phat_ratio_max, 80, 14)],
        "matrix_tree_x_ratio_range": [arb_enclosure(mt_x_lo, 80, 14), arb_enclosure(mt_x_hi, 80, 14)],
        "observed_x_ratio_range": [arb_enclosure(x_ratio_min, 80, 14), arb_enclosure(x_ratio_max, 80, 14)],
        "matrix_tree_bound_holds": mt_ok,
        "sufficient_bound_holds": bool(sufficient_bound_holds),
    }


def _check_matrix_tree_theorem_bound() -> dict[str, Any]:
    """Verify the alpha-independent fixed-network Matrix-Tree Theorem bound:
    1. Symbolically in SymPy for general N=2 and N=3 directed graphs with terminal
       sink T: det(M) is a sum of strictly positive monomials of homogeneous degree N
       (spanning in-arborescences rooted at T; 3 for N=2, 16 for N=3), and every
       entry of adj(M) is a sum of nonnegative monomials of homogeneous degree N-1
       (spanning 2-component in-forests rooted at T and i with j in i's tree).
       Hence for any fixed J_j >= 0 and (1-eps) <= Gamma'_e/Gamma_e <= (1+eps):
         (1-eps)^{N-1}/(1+eps)^N <= p'_i/p_i <= (1+eps)^{N-1}/(1-eps)^N,
         ((1-eps)/(1+eps))^{N-1} <= phat'_i/phat_i <= ((1+eps)/(1-eps))^{N-1},
         ((1-eps)/(1+eps))^N     <= (D'_i p'_i)/(D_i p_i) <= ((1+eps)/(1-eps))^N,
       completely independently of alpha (even as alpha -> 1^-).
    2. Numerically in 120-dps Arb across all 2^6 = 64 extreme edge-rate corners
       of the 3-dS asymmetric chain at alpha = 0.99, 0.9999, 0.999999 (eps = 0.05)."""
    sym_checks: dict[str, Any] = {}
    sym_all_ok = True
    expected_trees = {2: 3, 3: 16}  # Cayley's formula (N+1)^{N-1} for K_{N+1}
    for n in (2, 3):
        G = [[sp.Integer(0) if i == j else sp.Symbol(f"g_{i}_{j}", positive=True)
              for j in range(n)] for i in range(n)]
        GT = [sp.Symbol(f"t_{i}", positive=True) for i in range(n)]
        syms = [GT[i] for i in range(n)] + [G[i][j] for i in range(n) for j in range(n) if i != j]
        Gtot = [sum(G[i][j] for j in range(n) if j != i) + GT[i] for i in range(n)]
        M = sp.Matrix([[Gtot[i] if i == j else -G[j][i] for j in range(n)] for i in range(n)])
        det_poly = sp.Poly(sp.expand(M.det()), *syms)
        det_terms = det_poly.terms()
        det_ok = (
            len(det_terms) == expected_trees[n]
            and all(coeff == 1 and sum(exps) == n for exps, coeff in det_terms)
        )
        adj = M.adjugate()
        adj_ok = True
        for i in range(n):
            for j in range(n):
                apoly = sp.Poly(sp.expand(adj[i, j]), *syms)
                aterms = apoly.terms()
                if not (aterms and all(coeff > 0 and sum(exps) == n - 1 for exps, coeff in aterms)):
                    adj_ok = False
        # Verify homogeneity under Gamma_e -> (1+eps)*Gamma_e and D_i * adj[i,j] degree N
        d_adj_ok = True
        for i in range(n):
            for j in range(n):
                xpoly = sp.Poly(sp.expand(Gtot[i] * adj[i, j]), *syms)
                if not all(coeff > 0 and sum(exps) == n for exps, coeff in xpoly.terms()):
                    d_adj_ok = False
        ok_n = bool(det_ok and adj_ok and d_adj_ok)
        sym_all_ok = sym_all_ok and ok_n
        sym_checks[f"N={n}"] = {
            "spanning_in_trees_count": len(det_terms),
            "expected_cayley_count": expected_trees[n],
            "det_all_coeff_plus1_deg_N": bool(det_ok),
            "adj_all_pos_coeff_deg_N_minus_1": bool(adj_ok),
            "D_times_adj_all_pos_coeff_deg_N": bool(d_adj_ok),
            "analytic": ok_n,
        }

    # 64-corner adversarial stress test at alpha = 0.99, 0.9999, 0.999999 (eps = 0.05)
    old_dps = flint.ctx.dps
    flint.ctx.dps = 120
    n = 3
    eps = flint.arb("0.05")
    one_m, one_p = flint.arb(1) - eps, flint.arb(1) + eps
    mt_p_lo = (one_m ** (n - 1)) / (one_p ** n)
    mt_p_hi = (one_p ** (n - 1)) / (one_m ** n)
    mt_phat_lo = (one_m / one_p) ** (n - 1)
    mt_phat_hi = (one_p / one_m) ** (n - 1)
    mt_x_lo = (one_m / one_p) ** n
    mt_x_hi = (one_p / one_m) ** n
    scales = [flint.arb("1"), flint.arb("1e-4"), flint.arb("1e-8")]
    J = [flint.arb("10"), flint.arb("3"), flint.arb("1")]

    stress_results: dict[str, Any] = {}
    stress_all_ok = True
    for alpha_s in ("0.99", "0.9999", "0.999999"):
        alpha = flint.arb(alpha_s)
        edges0 = [
            alpha * scales[0], alpha * scales[1], alpha * scales[2],
            (flint.arb(1) - alpha) * scales[0],
            (flint.arb(1) - alpha) * scales[1],
            (flint.arb(1) - alpha) * scales[2],
        ]

        def solve_edges(ev: list[flint.arb]) -> tuple[list[flint.arb], list[flint.arb], list[flint.arb]]:
            g01, g12, g20, t0, t1, t2 = ev
            D = [g01 + t0, g12 + t1, g20 + t2]
            M = flint.arb_mat(3, 3)
            M[0, 0], M[0, 2] = D[0], -g20
            M[1, 1], M[1, 0] = D[1], -g01
            M[2, 2], M[2, 1] = D[2], -g12
            Jm = flint.arb_mat(3, 1)
            for i in range(3):
                Jm[i, 0] = J[i]
            pv = [M.solve(Jm)[i, 0] for i in range(3)]
            ps = sum(pv, flint.arb(0))
            return pv, [v / ps for v in pv], [D[i] * pv[i] for i in range(3)]

        p0, ph0, x0 = solve_edges(edges0)
        p_lo_obs, p_hi_obs = flint.arb("1e100"), flint.arb(0)
        ph_lo_obs, ph_hi_obs = flint.arb("1e100"), flint.arb(0)
        x_lo_obs, x_hi_obs = flint.arb("1e100"), flint.arb(0)
        max_ph_rel = flint.arb(0)
        max_x_rel_Dp = flint.arb(0)
        max_x_diff_J = flint.arb(0)
        x0_l1 = _l1_norm(x0)
        J_l1 = _l1_norm(J)

        for signs in itertools.product((-1, +1), repeat=6):
            ep = [edges0[k] * (one_p if signs[k] > 0 else one_m) for k in range(6)]
            pp, php, xp = solve_edges(ep)
            dx = sum((abs(xp[i] - x0[i]) for i in range(3)), flint.arb(0))
            max_x_rel_Dp = max_x_rel_Dp.max(dx / x0_l1)
            max_x_diff_J = max_x_diff_J.max(dx / J_l1)
            for i in range(3):
                p_lo_obs = p_lo_obs.min(pp[i] / p0[i])
                p_hi_obs = p_hi_obs.max(pp[i] / p0[i])
                ph_lo_obs = ph_lo_obs.min(php[i] / ph0[i])
                ph_hi_obs = ph_hi_obs.max(php[i] / ph0[i])
                x_lo_obs = x_lo_obs.min(xp[i] / x0[i])
                x_hi_obs = x_hi_obs.max(xp[i] / x0[i])
                max_ph_rel = max_ph_rel.max(abs(php[i] - ph0[i]) / ph0[i])

        ok_a = bool(
            mt_p_lo <= p_lo_obs and p_hi_obs <= mt_p_hi
            and mt_phat_lo <= ph_lo_obs and ph_hi_obs <= mt_phat_hi
            and mt_x_lo <= x_lo_obs and x_hi_obs <= mt_x_hi
        )
        stress_all_ok = stress_all_ok and ok_a
        stress_results[f"alpha_{alpha_s}"] = {
            "corners_checked": 64,
            "Dp_l1_over_J_l1": arb_enclosure(x0_l1 / J_l1, 80, 14),
            "max_Dweighted_diff_over_J_l1": arb_enclosure(max_x_diff_J, 80, 14),
            "max_Dweighted_rel_to_Dp": arb_enclosure(max_x_rel_Dp, 80, 14),
            "max_phat_rel_err": arb_enclosure(max_ph_rel, 80, 14),
            "observed_p_ratio_range": [arb_enclosure(p_lo_obs, 80, 14), arb_enclosure(p_hi_obs, 80, 14)],
            "observed_phat_ratio_range": [arb_enclosure(ph_lo_obs, 80, 14), arb_enclosure(ph_hi_obs, 80, 14)],
            "observed_x_ratio_range": [arb_enclosure(x_lo_obs, 80, 14), arb_enclosure(x_hi_obs, 80, 14)],
            "all_bounds_hold": ok_a,
        }
    flint.ctx.dps = old_dps
    return {
        "eps_rate_perturbation": "0.05",
        "symbolic_matrix_tree_checks": sym_checks,
        "N3_theoretical_bounds": {
            "p_ratio_range": [arb_enclosure(mt_p_lo, 80, 14), arb_enclosure(mt_p_hi, 80, 14)],
            "phat_ratio_range": [arb_enclosure(mt_phat_lo, 80, 14), arb_enclosure(mt_phat_hi, 80, 14)],
            "x_ratio_range": [arb_enclosure(mt_x_lo, 80, 14), arb_enclosure(mt_x_hi, 80, 14)],
            "Dp_rel_err_upper_bound": arb_enclosure(mt_x_hi - flint.arb(1), 80, 14),
        },
        "extreme_64_corner_stress_test": stress_results,
        "all_passed": bool(sym_all_ok and stress_all_ok),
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
            "refs": "arXiv:2205.09772v4 Sect. 3 & 5.2 (citing HH 1983, Linde 1983, Vilenkin 1984)",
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
            "refs": "arXiv:hep-th/0605263; cf. Garriga & Vilenkin arXiv:1210.7540v3 fn. 10",
            "state_proposal": "Initial distribution P^(0) over starting vacua",
            "dynamics": "Absorbing Markov chain (I - eta) P = eta P^(0)",
            "terminals": "Required (absorbing sinks; known equivalence to sourced watcher / LWDW, reformulated via M=(I-eta)D)",
            "initial_condition_dep": "Yes (linear in P^(0); approaches GSVW if dominated by single ancestor)",
            "boltzmann_brains": "Free iff Gamma_i^tot > Gamma_i^BB for accessible vacua",
            "controlled_error": "Reformulation of known relation (1210.7540v3 fn. 10; 2205.09772v4 Sect. 5.2); N-indep. bound when delta_eta < 1-alpha, alpha-indep. Matrix-Tree bound for fixed N",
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
            "refs": "arXiv:2205.09772v4 (Sect. 5.2-6.2); cf. arXiv:1210.7540v3",
            "state_proposal": "Inhomogeneous WDW H Psi = chi with HH (e^{+S_i}) or LV (e^{-S_i}) source",
            "dynamics": "Stationary current balance M p = J on direct-sum static-patch Hilbert space",
            "terminals": "Logically required (pure-dS no-go for nonzero source flux)",
            "initial_condition_dep": "Yes (explicitly linear in J; overturned only by exponential Gamma_T hierarchy)",
            "boltzmann_brains": "Avoided when terminal decays exceed BB nucleation rates",
            "controlled_error": "Kappa-free componentwise J-bound; N-indep. sufficient Gamma-bound when delta_eta < 1-alpha; alpha-indep. fixed-network Matrix-Tree bound; full H,chi remain open",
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
    g_crit = _check_gamma_perturbation_bound("0.99", "0.05", "sufficient_condition_fails_near_critical")
    mt_bound = _check_matrix_tree_theorem_bound()
    trunc_a = _check_rare_edge_truncation_model_a()

    all_passed = bool(
        j_bound_hh["bound_holds_componentwise"]
        and j_bound_lv["bound_holds_componentwise"]
        and g_ctrl["sufficient_bound_holds"]
        and g_tight["sufficient_bound_holds"]
        and (g_crit["in_certified_regime_delta_eta_lt_1_minus_alpha"] is False)
        and g_ctrl["matrix_tree_bound_holds"]
        and g_tight["matrix_tree_bound_holds"]
        and g_crit["matrix_tree_bound_holds"]
        and mt_bound["all_passed"]
        and trunc_a["all_passed"]
    )
    analytic_ok = bool(
        j_bound_hh["bound_holds_componentwise"]
        and j_bound_lv["bound_holds_componentwise"]
        and g_ctrl["sufficient_bound_holds"]
        and g_tight["sufficient_bound_holds"]
        and mt_bound["all_passed"]
        and trunc_a["all_passed"]
    )
    out = {
        "theorem": "Theorem 5: Controlled M-Matrix and Matrix-Tree Perturbation Bounds, Rare-Edge Truncation, and Literature Comparison Matrix",
        "source_perturbation_bounds_Model_A": {
            "LWDW_HH": j_bound_hh,
            "LWDW_LV": j_bound_lv,
        },
        "gamma_perturbation_regime_comparison": {
            "controlled_alpha_050": g_ctrl,
            "moderate_alpha_090": g_tight,
            "near_critical_alpha_099": g_crit,
        },
        "matrix_tree_alpha_independent_bound": mt_bound,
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
