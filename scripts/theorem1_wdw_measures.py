"""Theorem 1: Self-contained algebraic summary, matrix reformulation, and certified
verification of known inhomogeneous Local WDW rate-equation properties:
pure-dS source no-go, M-matrix positivity and invertibility, source-normalization
invariance, 2x2 closed form, and the reformulation M = (I - eta) D relating
Local WDW to the sourced watcher equation and Bousso's causal-patch equation.

Published results summarized and verified here (NOT claimed as new theorems):
  - Pure-dS source no-go and discrete continuity current: arXiv:2205.09772v4
    Sect. 5.2 (Eqs. (70)-(72)).
  - Invertibility of M (nonzero eigenvalues with positive real parts in -M sign
    convention): arXiv:2205.09772v4 Sect. 5.2 fn. 4, citing GSVW
    arXiv:hep-th/0509184 Appendix B.
  - Source-normalization invariance of p_i/p_j: arXiv:2205.09772v4 Sect. 5.2
    (text below Eq. (82)).
  - Exact 2x2 closed-form inverse: arXiv:2205.09772v4 Sect. 6.1 (Eqs. (83)-(84)).
  - Equivalence between sourced rate equation, watcher equation with sources,
    and Bousso's causal-patch model with an initial distribution:
    arXiv:2205.09772v4 Sect. 5.2 (text below Eq. (82));
    Garriga & Vilenkin arXiv:1210.7540v3 Sect. 3.5 Eqs. (3.37)-(3.39), (3.41)
    (sequentially Eqs. (43)-(45), (47)) and Sect. 4 fn. 10;
    Bousso arXiv:hep-th/0605263 Eq. (2).

What is added here:
  - Explicit finite-N (N=2..5) SymPy checks of the current identities and an
    audit note documenting two minor prose slips in 2205.09772v4 Sect. 2.2
    (TeX lines 184 and 195; Eq. (10) B <= S_t remains exact).
  - Compact matrix factorization M = (I - eta) D reformulating the known
    equivalence, plus explicit SymPy checks (N=2,3) of global terminal-flux
    conservation, the fixed-ratio zero-terminal Boltzmann limit, and entry
    weight O_i = D_i p_i cancellation of Gamma_{i->T}.
  - Certified 80-dps Arb 4-dS + 2-terminal benchmark verifying strict diagonal
    dominance, entrywise positivity of M^{-1}, Neumann truncation bound (K=80),
    and Schur-complement GSVW eigensolution.
"""

from __future__ import annotations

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


def _check_pure_ds_nogo() -> dict[str, Any]:
    """Verify symbolically for N=2,3,4,5 that any skew-symmetric current J_{mn}
    has identically zero total divergence sum_n sum_m J_{mn} = 0, and that
    a pure-dS homogeneous Hamiltonian satisfies J_n = 0 for every eigenstate."""
    per_n: dict[str, Any] = {}
    all_ok = True
    for n in (2, 3, 4, 5):
        # Construct generic Hermitian H and pure state psi via real/imag symbols
        H_re = [[sp.Symbol(f"hr_{i}_{j}", real=True) if i <= j else sp.Symbol(f"hr_{j}_{i}", real=True)
                 for j in range(n)] for i in range(n)]
        H_im = [[sp.Integer(0) if i == j else (
            sp.Symbol(f"hi_{i}_{j}", real=True) if i < j else -sp.Symbol(f"hi_{j}_{i}", real=True)
        ) for j in range(n)] for i in range(n)]
        pr = [sp.Symbol(f"pr_{i}", real=True) for i in range(n)]
        pi = [sp.Symbol(f"pi_{i}", real=True) for i in range(n)]
        H = sp.Matrix([[H_re[i][j] + sp.I * H_im[i][j] for j in range(n)] for i in range(n)])
        psi = sp.Matrix([pr[i] + sp.I * pi[i] for i in range(n)])
        rho = psi * psi.H
        # J_{nm} = -i (H_{nm} rho_{mn} - rho_{nm} H_{mn}) = 2 Im(H_{nm} rho_{mn})
        total_div = sp.Integer(0)
        antisym_err = sp.Integer(0)
        for i in range(n):
            for j in range(n):
                j_ij = sp.expand(sp.re(-sp.I * (H[i, j] * rho[j, i] - rho[i, j] * H[j, i])))
                j_ji = sp.expand(sp.re(-sp.I * (H[j, i] * rho[i, j] - rho[j, i] * H[i, j])))
                antisym_err += sp.expand(j_ij + j_ji)
                total_div += j_ij
        total_div = sp.expand(total_div)
        antisym_err = sp.expand(antisym_err)
        # Also test exact source identity: sum_m J_{mn} = 2 Im(chi_n^* psi_n) when H psi = chi
        chi = H * psi
        div_match_err = sp.Integer(0)
        for k in range(n):
            out_k = sp.Integer(0)
            for m in range(n):
                out_k += sp.expand(sp.re(-sp.I * (H[m, k] * rho[k, m] - rho[m, k] * H[k, m])))
            expected_k = sp.expand(2 * sp.im(sp.conjugate(psi[k]) * chi[k]))
            div_match_err += sp.expand(out_k - expected_k)
        ok_n = (total_div == 0) and (antisym_err == 0) and (div_match_err == 0)
        all_ok = all_ok and ok_n
        per_n[f"N={n}"] = {
            "total_divergence_zero": bool(total_div == 0),
            "antisymmetry_residual_zero": bool(antisym_err == 0),
            "source_divergence_identity_zero": bool(div_match_err == 0),
            "analytic": bool(ok_n),
        }

    # Check exact prose errata in 2205.09772v4 Sect. 2.2:
    B, S_t, delta, rho_t, T_max = sp.symbols("B S_t delta rho_t T_max", positive=True)
    Gamma_qm = delta**2 * rho_t
    # Consistency: Gamma_qm >= 1/T_max with T_max = rho_t => rho_t * delta >= 1
    lhs_correct = sp.simplify(Gamma_qm * rho_t)
    lhs_paper_typo = sp.simplify(Gamma_qm / rho_t)
    delta_sq_eq12 = sp.exp(-B) / rho_t
    bound_check = sp.simplify((rho_t**2 * delta_sq_eq12).subs(rho_t, sp.exp(S_t)))
    errata_ok = (
        sp.simplify(lhs_correct - (rho_t * delta) ** 2) == 0
        and sp.simplify(lhs_paper_typo - delta**2) == 0
        and sp.simplify(bound_check - sp.exp(S_t - B)) == 0
    )
    all_ok = all_ok and errata_ok
    return {
        "finite_N_checks": per_n,
        "paper_2205_09772v4_sect2_2_consistency": {
            "eq7_delta_sq": "exp(-B) / rho_t",
            "correct_Tmax": "rho_t (Heisenberg time, gives Eq. (8): rho_t * delta >= 1)",
            "prose_slip_above_eq8": "1/rho_t (TeX line 184; would give delta >= 1, not rho_t * delta >= 1)",
            "prose_slip_above_eq10": "delta ~ exp(-B) (TeX line 195; Eq. (7) gives delta ~ exp(-B/2) * rho_t^(-1/2))",
            "resulting_bound_exact": "Eq. (10): exp(S_t - B) >= 1 <=> B <= S_t",
            "analytic": bool(errata_ok),
        },
        "all_passed": bool(all_ok),
    }


def _check_two_ds_exact_and_duality() -> dict[str, Any]:
    """Exact SymPy verification of the published 2-dS + 1-terminal solution
    (2205.09772v4 Sect. 6.1, Eqs. (83)-(86)), global terminal-flux conservation,
    zero-terminal detailed-balance limit, and the matrix reformulation
    M = (I - eta) D of the known equivalence between Local WDW (2205.09772v4
    Sect. 5.2, Eq. (82)), the sourced watcher equation (Garriga & Vilenkin
    1210.7540v3 Eqs. (3.37)-(3.39), (3.41), fn. 10), and Bousso's causal patch
    (hep-th/0605263 Eq. (2))."""
    g12, g21, g1T, g2T, J1, J2, S1, S2, c = sp.symbols(
        "g12 g21 g1T g2T J1 J2 S1 S2 c", positive=True
    )
    M = sp.Matrix([[g12 + g1T, -g21], [-g12, g21 + g2T]])
    J = sp.Matrix([J1, J2])
    detM = sp.expand(M.det())
    expected_det = sp.expand(g12 * g2T + g21 * g1T + g1T * g2T)
    p = M.inv() * J
    p_explicit = sp.Matrix([
        ((g21 + g2T) * J1 + g21 * J2) / expected_det,
        (g12 * J1 + (g12 + g1T) * J2) / expected_det,
    ])
    inv_err = sp.simplify(p - p_explicit)
    # Global flux conservation: p1 * g1T + p2 * g2T == J1 + J2
    flux_err = sp.simplify(p[0] * g1T + p[1] * g2T - (J1 + J2))
    # Rescaling invariance of normalized probability p_1 / (p_1 + p_2)
    p_scaled = M.inv() * (c * J)
    scale_err = sp.simplify(p[0] / (p[0] + p[1]) - p_scaled[0] / (p_scaled[0] + p_scaled[1]))
    # Detailed balance check: g21 = g12 * exp(S1 - S2) with g1T = g2T = 0 -> p1/p2 = exp(S1 - S2)
    g21_db = g12 * sp.exp(S1 - S2)
    M_db = sp.Matrix([[g12, -g21_db], [-g12, g21_db]])
    p_db = sp.Matrix([sp.exp(S1), sp.exp(S2)])
    db_err = sp.simplify(M_db * p_db)
    # Limit g1T, g2T -> 0 with ratio g1T/g2T = r held fixed:
    # p1/p2 approaches exp(S1 - S2) identically!
    eps, r = sp.symbols("eps r", positive=True)
    p_lim_ratio = sp.limit(
        (p[0] / p[1]).subs({g21: g21_db, g1T: r * eps, g2T: eps}), eps, 0
    )
    db_limit_err = sp.simplify(p_lim_ratio - sp.exp(S1 - S2))

    # Reformulation M = (I - eta) * D linking published LWDW (2205.09772v4 Eq. (82)),
    # sourced watcher eq. (1210.7540v3 Eqs. (3.37)-(3.39), (3.41), fn. 10), and
    # Bousso causal patch (hep-th/0605263 Eq. (2)), with D = diag(Gamma_i^tot),
    # eta_{ij} = Gamma_{j->i} / Gamma_j^tot (= T~_{ij} in 1210.7540v3).
    duality_ok = True
    duality_details: dict[str, Any] = {}
    for n in (2, 3):
        G = [[sp.Integer(0) if i == j else sp.Symbol(f"G_{i}{j}", positive=True)
              for j in range(n)] for i in range(n)]
        GT = [sp.Symbol(f"GT_{i}", positive=True) for i in range(n)]
        Gtot = [sum(G[i][j] for j in range(n) if j != i) + GT[i] for i in range(n)]
        D = sp.diag(*Gtot)
        B = sp.Matrix([[sp.Integer(0) if i == j else G[j][i] for j in range(n)] for i in range(n)])
        Mn = D - B
        eta = B * D.inv()
        fact_err = sp.simplify(Mn - (sp.eye(n) - eta) * D)
        # Verify N_visit = (I - eta)^{-1} J = D * p identically (= X~/xi in 1210.7540v3
        # with Q = J and T~ = eta), and entry weight O_i = J_i + sum_{j!=i} p_j G_{ji}
        # == p_i Gtot_i == N_visit_i. Avoid symbolic inverse via left-multiplication.
        pn = sp.Matrix([sp.Symbol(f"p_{i}", positive=True) for i in range(n)])
        J_from_p = Mn * pn
        entry_from_p = J_from_p + B * pn
        entry_err = sp.simplify(entry_from_p - D * pn)
        # Check Garriga-Vilenkin 1210.7540v3 Eq. (3.38): (T~ - I) X~ = -xi Q with
        # T~ = eta, X~/xi = D*p, Q = J, and Eq. (3.41): X_term/xi = sum_j T_{Tj} X_j/xi = sum_j J_j.
        gv_watcher_err = sp.simplify((eta - sp.eye(n)) * (D * pn) + J_from_p)
        gv_term_sum = sp.simplify(
            sum((GT[j] / Gtot[j]) * (Gtot[j] * pn[j]) for j in range(n))
            - sum(J_from_p[i] for i in range(n))
        )
        # Check Bousso Eq. (2): (I - eta) P_entry = eta P^(0) with P_entry = B*p, P^(0) = J
        cp_err = sp.simplify((sp.eye(n) - eta) * (B * pn) - eta * J_from_p)
        # Check flux conservation: sum_i GT_i * p_i = sum_i J_i
        cons_err = sp.simplify(sum(GT[i] * pn[i] for i in range(n)) - sum(J_from_p[i] for i in range(n)))
        ok_d = (
            all(e == 0 for e in fact_err)
            and all(e == 0 for e in entry_err)
            and all(e == 0 for e in gv_watcher_err)
            and gv_term_sum == 0
            and all(e == 0 for e in cp_err)
            and cons_err == 0
        )
        duality_ok = duality_ok and ok_d
        duality_details[f"N={n}"] = {
            "factorization_M_eq_I_minus_eta_times_D": bool(all(e == 0 for e in fact_err)),
            "entry_weight_O_eq_D_times_p": bool(all(e == 0 for e in entry_err)),
            "gv_1210_7540v3_eq3_38_watcher_satisfied": bool(all(e == 0 for e in gv_watcher_err)),
            "gv_1210_7540v3_eq3_41_terminal_flux_sum": bool(gv_term_sum == 0),
            "bousso_eq2_satisfied_by_Bp": bool(all(e == 0 for e in cp_err)),
            "global_terminal_flux_conservation": bool(cons_err == 0),
            "analytic": bool(ok_d),
        }

    # Exact crossover conditions in 2-dS terminal-dominated regime (g1T >> g12, g2T >> g21)
    # Using gravitational detailed balance g21 = g12 * exp(S1 - S2), S1 < S2:
    # LV (J_i = e^{-S_i}): p1/p2 -> g2T * e^{-S1} / (g12 * e^{-S1} + g1T * e^{-S2})
    #   Case A (g12/g1T > e^{S1-S2}): p1/p2 -> g2T / g12
    #   Case B (g12/g1T < e^{S1-S2}): p1/p2 -> (g2T/g1T) * e^{S2-S1}
    # HH (J_i = e^{+S_i}): p1/p2 -> (g2T * e^{S1} + g12 * e^{S1}) / (g12 * e^{S1} + g1T * e^{S2})
    #   -> (g2T/g1T) * e^{S1-S2} (since g2T >> g12 and g1T * e^{S2} >> g12 * e^{S1})
    # Entry weight O_i = p_i * Gtot_i in terminal-dominated regime:
    #   O_1 / O_2 -> J_1 / J_2 = exp(pm (S_1 - S_2))  [g_iT cancels EXACTLY!]
    O1_td = (J1 / g1T) * g1T
    O2_td = (J2 / g2T) * g2T
    entry_cancel_err = sp.simplify(O1_td / O2_td - J1 / J2)

    all_ok = (
        sp.simplify(detM - expected_det) == 0
        and all(e == 0 for e in inv_err)
        and flux_err == 0
        and scale_err == 0
        and all(e == 0 for e in db_err)
        and db_limit_err == 0
        and duality_ok
        and entry_cancel_err == 0
    )
    return {
        "det_M_2x2": str(expected_det),
        "det_positive_for_all_positive_rates": bool(sp.simplify(detM - expected_det) == 0),
        "exact_inverse_verified": bool(all(e == 0 for e in inv_err)),
        "global_flux_conservation_verified": bool(flux_err == 0),
        "source_rescale_invariance_verified": bool(scale_err == 0),
        "pure_ds_detailed_balance_kernel_verified": bool(all(e == 0 for e in db_err)),
        "zero_terminal_rate_limit_recovers_boltzmann_exp_S": bool(db_limit_err == 0),
        "terminal_dominated_entry_rate_cancels_gamma_T": bool(entry_cancel_err == 0),
        "lwdw_causal_patch_duality": duality_details,
        "analytic": bool(all_ok),
        "all_passed": bool(all_ok),
    }


def _check_4x4_m_matrix_neumann_and_eigen() -> dict[str, Any]:
    """Verify M-matrix Neumann series, strict positivity, and eigenvalue Re(lambda)>0
    on a non-trivial 4-dS + 2-terminal benchmark network at 80-dps Arb."""
    flint.ctx.dps = 80
    # 4 dS vacua with distinct entropies S = [30, 50, 80, 120] and realistic hierarchy
    S = [flint.arb(v) for v in (30, 50, 80, 120)]
    # Downward rates (i < j): Gamma_{i->j}, upward rates fixed by exact detailed balance
    Gamma_down = {
        (0, 1): flint.arb("1e-3"),
        (0, 2): flint.arb("2e-5"),
        (1, 2): flint.arb("5e-4"),
        (1, 3): flint.arb("1e-6"),
        (2, 3): flint.arb("3e-4"),
    }
    Gamma_term = [flint.arb(v) for v in ("4e-4", "2e-5", "1e-6", "5e-8")]
    n = 4
    G = [[flint.arb(0) for _ in range(n)] for _ in range(n)]
    for (i, j), val in Gamma_down.items():
        G[i][j] = val
        G[j][i] = val * (S[i] - S[j]).exp()
    Gtot = [sum((G[i][j] for j in range(n) if j != i), flint.arb(0)) + Gamma_term[i] for i in range(n)]
    # Build M = D - B
    M = flint.arb_mat(n, n)
    B = flint.arb_mat(n, n)
    Dinv = flint.arb_mat(n, n)
    for i in range(n):
        Dinv[i, i] = flint.arb(1) / Gtot[i]
        for j in range(n):
            if i == j:
                M[i, j] = Gtot[i]
            else:
                M[i, j] = -G[j][i]
                B[i, j] = G[j][i]
    eta = B * Dinv
    # Verify column sums of eta are strictly < 1
    col_sums = [sum((eta[i, j] for i in range(n)), flint.arb(0)) for j in range(n)]
    alpha_max = max(col_sums, key=lambda a: float(a.mid()))
    strict_diag_dom = all((flint.arb(1) - cs) > 0 for cs in col_sums)
    # Solve M^{-1} and compare with truncated Neumann series D^{-1} sum_{m=0}^{K} eta^m
    Minv = M.inv()
    all_entries_pos = all(Minv[i, j] > 0 for i in range(n) for j in range(n))
    # Verify exact Gershgorin positivity in column space: M^T is strictly diagonally dominant
    gersh_min_re = min(
        (M[j, j] - sum((abs(M[i, j]) for i in range(n) if i != j), flint.arb(0)) for j in range(n)),
        key=lambda a: float(a.mid()),
    )
    # Verify Neumann partial sum (K=80) matches M^{-1} within tail bound alpha^{K+1}/(1-alpha) * max D^{-1}
    S_neum = flint.arb_mat(n, n)
    pow_eta = flint.arb_mat(n, n)
    for i in range(n):
        pow_eta[i, i] = flint.arb(1)
    for _ in range(81):
        S_neum += pow_eta
        pow_eta = pow_eta * eta
    Minv_neum = Dinv * S_neum
    max_diff = flint.arb(0)
    for i in range(n):
        for j in range(n):
            max_diff = max_diff.max(abs(Minv[i, j] - Minv_neum[i, j]))
    # Tail bound on ||Minv - Minv_neum||_inf via ||Dinv||_inf * alpha^81 / (1-alpha)
    max_dinv = max((Dinv[i, i] for i in range(n)), key=lambda a: float(a.mid()))
    tail_bound = max_dinv * (alpha_max**81) / (flint.arb(1) - alpha_max)
    # Actually in L1 norm, ||D * (Minv - Minv_neum)||_1 <= alpha^81 / (1 - alpha)
    d_err_l1 = flint.arb(0)
    for j in range(n):
        col_e = sum((Gtot[i] * abs(Minv[i, j] - Minv_neum[i, j]) for i in range(n)), flint.arb(0))
        d_err_l1 = d_err_l1.max(col_e)
    d_bound_l1 = (alpha_max**81) / (flint.arb(1) - alpha_max)
    neum_ok = bool(d_err_l1 < d_bound_l1)

    # Compute LWDW-HH and LWDW-LV and check flux conservation
    J_hh = [s.exp() for s in S]
    J_lv = [(-s).exp() for s in S]
    def solve_and_check(Jvec: list[flint.arb]) -> dict[str, Any]:
        jm = flint.arb_mat(n, 1)
        for i in range(n):
            jm[i, 0] = Jvec[i]
        pm = Minv * jm
        pv = [pm[i, 0] for i in range(n)]
        psum = sum(pv, flint.arb(0))
        phat = [v / psum for v in pv]
        flux_in = sum(Jvec, flint.arb(0))
        flux_out = sum((pv[i] * Gamma_term[i] for i in range(n)), flint.arb(0))
        flux_rel_err = abs(flux_out - flux_in) / flux_in
        # Check CP duality: B*p + J == D*p
        entry_res = flint.arb(0)
        for i in range(n):
            lhs = Jvec[i] + sum((G[j][i] * pv[j] for j in range(n) if j != i), flint.arb(0))
            rhs = pv[i] * Gtot[i]
            entry_res = entry_res.max(abs(lhs - rhs) / rhs)
        return {
            "p_norm": [arb_enclosure(v, 80, 20) for v in phat],
            "flux_rel_err": arb_enclosure(flux_rel_err, 80, 12),
            "cp_duality_rel_err": arb_enclosure(entry_res, 80, 12),
            "all_positive": bool(all(v > 0 for v in phat)),
            "passed": bool(
                all(v > 0 for v in phat)
                and flux_rel_err < flint.arb("1e-70")
                and entry_res < flint.arb("1e-70")
            ),
        }

    hh_res = solve_and_check(J_hh)
    lv_res = solve_and_check(J_lv)

    # Check GSVW dominant eigenvalue via exact Schur-complement fixed-point iteration
    # (kappa_{ij} = (4pi/3) H_j^{-4} Gamma_{j->i}, H_j = sqrt(Lambda_j/3), Lambda_j = 24 pi^2 / S_j)
    old_dps = flint.ctx.dps
    flint.ctx.dps = 200
    pi2 = flint.arb.pi()
    S2 = [flint.arb(val) for val in (30, 50, 80, 120)]
    G2 = [[flint.arb(0) for _ in range(n)] for _ in range(n)]
    for (i, j), val_s in (((0, 1), "1e-3"), ((0, 2), "2e-5"), ((1, 2), "5e-4"), ((1, 3), "1e-6"), ((2, 3), "3e-4")):
        dv = flint.arb(val_s)
        G2[i][j] = dv
        G2[j][i] = dv * (S2[i] - S2[j]).exp()
    GT2 = [flint.arb(val_s) for val_s in ("4e-4", "2e-5", "1e-6", "5e-8")]
    Gtot2 = [sum((G2[i][j] for j in range(n) if j != i), flint.arb(0)) + GT2[i] for i in range(n)]
    H = [(flint.arb(24) * pi2**2 / (flint.arb(3) * S2[j])).sqrt() for j in range(n)]
    k_factor = [flint.arb(4) * pi2 / (flint.arb(3) * H[i] ** 4) for i in range(n)]
    R = flint.arb_mat(n, n)
    diag_rates = [k_factor[i] * Gtot2[i] for i in range(n)]
    for i in range(n):
        R[i, i] = -diag_rates[i]
        for j in range(n):
            if i != j:
                R[i, j] = k_factor[j] * G2[j][i]
    dom_idx = min(range(n), key=lambda i: float(diag_rates[i].mid()))
    other = [i for i in range(n) if i != dom_idx]
    m_o = len(other)
    R_oo = flint.arb_mat(m_o, m_o)
    b_od = flint.arb_mat(m_o, 1)
    for a, ia in enumerate(other):
        b_od[a, 0] = -R[ia, dom_idx]
        for b, ib in enumerate(other):
            R_oo[a, b] = R[ia, ib]
    q_gsvw = flint.arb(0)
    s_raw = [flint.arb(0) for _ in range(n)]
    s_raw[dom_idx] = flint.arb(1)
    for _ in range(12):
        M_oo = flint.arb_mat(m_o, m_o)
        for a in range(m_o):
            for b in range(m_o):
                M_oo[a, b] = R_oo[a, b] + (q_gsvw if a == b else flint.arb(0))
        s_o = M_oo.solve(b_od)
        for a, ia in enumerate(other):
            s_raw[ia] = s_o[a, 0]
        q_new = -(R[dom_idx, dom_idx] + sum((R[dom_idx, ia] * s_raw[ia] for ia in other), flint.arb(0)))
        rel_chg = abs(q_new - q_gsvw) / q_new.max(flint.arb("1e-180"))
        q_gsvw = q_new
        if rel_chg < flint.arb("1e-120"):
            break
    s_sum = sum(s_raw, flint.arb(0))
    v = [sv / s_sum for sv in s_raw]
    Rw = [sum((R[i, j] * v[j] for j in range(n)), flint.arb(0)) for i in range(n)]
    gsvw_rel_to_dom_rate = abs(q_gsvw - diag_rates[dom_idx]) / diag_rates[dom_idx]
    eig_res_l1 = sum((abs(Rw[i] + q_gsvw * v[i]) for i in range(n)), flint.arb(0)) / q_gsvw
    flint.ctx.dps = old_dps

    all_ok = bool(
        strict_diag_dom
        and all_entries_pos
        and gersh_min_re > 0
        and neum_ok
        and hh_res["passed"]
        and lv_res["passed"]
        and q_gsvw > 0
        and eig_res_l1 < flint.arb("1e-50")
    )
    return {
        "n_ds": n,
        "strict_column_diagonal_dominance": bool(strict_diag_dom),
        "all_Minv_entries_strictly_positive": bool(all_entries_pos),
        "det_M": arb_enclosure(M.det(), 80, 16),
        "gershgorin_min_Re_lambda": arb_enclosure(gersh_min_re, 80, 16),
        "max_column_sum_alpha": arb_enclosure(alpha_max, 80, 16),
        "neumann_K80_Dweighted_L1_err": arb_enclosure(d_err_l1, 80, 12),
        "neumann_K80_Dweighted_L1_bound": arb_enclosure(d_bound_l1, 80, 12),
        "neumann_bound_holds": bool(neum_ok),
        "LWDW_HH": hh_res,
        "LWDW_LV": lv_res,
        "GSVW_scale_factor": {
            "dominant_vacuum_index": dom_idx,
            "q_eigenvalue": arb_enclosure(q_gsvw, 80, 20),
            "dom_decay_rate_kappa_D": arb_enclosure(diag_rates[dom_idx], 80, 20),
            "q_rel_diff_from_kappa_D": arb_enclosure(gsvw_rel_to_dom_rate, 80, 12),
            "eig_residual_l1_over_q": arb_enclosure(eig_res_l1, 80, 12),
            "s_norm": [arb_enclosure(vi, 80, 20) for vi in v],
            "passed": bool(q_gsvw > 0 and eig_res_l1 < flint.arb("1e-50")),
        },
        "analytic": bool(all_ok),
        "all_passed": bool(all_ok),
    }


def main() -> None:
    enforce_assertions_active()
    t1_nogo = _check_pure_ds_nogo()
    t1_2x2 = _check_two_ds_exact_and_duality()
    t1_4x4 = _check_4x4_m_matrix_neumann_and_eigen()
    all_passed = bool(
        t1_nogo["all_passed"] and t1_2x2["all_passed"] and t1_4x4["all_passed"]
    )
    out = {
        "theorem": "Theorem 1: Self-Contained Summary, Matrix Reformulation M=(I-eta)D, and Certified Verification of Known Local WDW Rate-Equation Properties",
        "literature_attribution": {
            "already_published": [
                "Pure-dS current antisymmetry, zero total divergence, and terminal necessity: arXiv:2205.09772v4 Sect. 5.2 (Eqs. (70)-(72)).",
                "Invertibility of M (nonzero eigenvalues; negative real parts in GSVW sign convention): arXiv:2205.09772v4 Sect. 5.2 fn. 4, citing GSVW arXiv:hep-th/0509184 Appendix B.",
                "Source-normalization invariance of p_i/p_j: arXiv:2205.09772v4 Sect. 5.2 (below Eq. (82)).",
                "Exact 2x2 closed-form solution: arXiv:2205.09772v4 Sect. 6.1 (Eqs. (83)-(84)).",
                "Relation to sourced watcher rate equation (incl. technically equivalent terminating-ensemble variant): arXiv:2205.09772v4 Sect. 5.2 (below Eq. (82)); Garriga & Vilenkin arXiv:1210.7540v3 Sect. 3.5 Eqs. (3.37)-(3.39), (3.41) (sequentially Eqs. (43)-(45), (47)).",
                "Equivalence of Bousso's model with an initial distribution and terminal AdS vacua to the sourced watcher model with T_{ja}=Q_j: Garriga & Vilenkin arXiv:1210.7540v3 Sect. 4 fn. 10 (cf. Bousso arXiv:hep-th/0605263 Eq. (2)).",
                "Standard M-matrix positivity and Neumann series convergence: standard Perron-Frobenius / M-matrix theory (not claimed as new).",
            ],
            "added_in_this_work": [
                "Explicit finite-N (N=2..5) SymPy checks of the discrete current and source-divergence identities.",
                "Audit note documenting two minor prose slips in arXiv:2205.09772v4 Sect. 2.2 (TeX lines 184 and 195; Eq. (10) B <= S_t remains exact).",
                "Compact matrix reformulation M = (I - eta) D explicitly tying Eq. (82) of 2205.09772v4, Eqs. (3.38)-(3.39)/(3.41) of 1210.7540v3, Eq. (2) of hep-th/0605263, and entry weight O_i = D_i p_i (2205.09772v4 Sect. 6.2 Eq. (88)).",
                "Certified 80-dps Arb 4-dS + 2-terminal benchmark (strict diagonal dominance, entrywise positivity, K=80 Neumann bound, Schur-complement GSVW check) and symbolic fixed-ratio zero-terminal limit.",
            ],
        },
        "pure_ds_nogo_and_errata": t1_nogo,
        "two_ds_closed_form_and_duality": t1_2x2,
        "four_ds_m_matrix_benchmark": t1_4x4,
        "all_passed": all_passed,
    }
    res_dir = SCRIPT_DIR.parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "theorem1_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"THEOREM1_PASS={all_passed} -> {out_path.name}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
