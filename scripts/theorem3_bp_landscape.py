"""Theorem 3: Exact Bousso-Polchinski multi-flux landscapes (Model A: J=2,
49 unfolded / 16 folded vacua; Model B: J=3, 125 unfolded / 27 folded vacua),
Z_2^J equivariant lumpability proof, and certified high-dps Arb comparison
across 7 probability measures: COUNT, DB, LWDW-HH, LWDW-LV, GSVW, CP-HH, CP-LV.

Primary references:
  - Bousso & Polchinski, arXiv:hep-th/0004134v3 (flux lattice).
  - Schwartz-Perlov & Vilenkin, arXiv:hep-th/0601162v2 (BPS tension, CDL, staggering).
  - Hassfeld et al., arXiv:2205.09772v4 (Local WDW measure, Eqs. (80)-(86)).
  - Garriga et al., arXiv:hep-th/0509184 (GSVW).
  - Bousso, arXiv:hep-th/0605263 (Causal Patch).
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import flint

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arb_utils import arb_enclosure, arb_log10, enforce_assertions_active
from theorem2_minisuperspace_cdl import cdl_parke_bounce_arb

# Clean exact rational parameters (8*pi*G = M_Pl^{-2} = 1, BPS branes tau_a = q_a / sqrt(2))
MODELS: dict[str, dict[str, Any]] = {
    "Model_A_J2": {
        "q": ["0.55", "0.70"],
        "Lambda_bare": "-0.65",
        "N_max": 3,
        "solve_dps": 1100,
    },
    "Model_B_J3": {
        "q": ["0.55", "0.68", "0.83"],
        "Lambda_bare": "-0.95",
        "N_max": 2,
        "solve_dps": 1700,
    },
}

CUTOFF_SWEEP_SPECS: dict[str, dict[str, Any]] = {
    "Model_A_J2": {
        "q": ["0.55", "0.70"],
        "Lambda_bare": "-0.65",
        "N_max_values": [2, 3, 4, 5, 6],
        "solve_dps": 1100,
    },
    "Model_B_J3": {
        "q": ["0.55", "0.68", "0.83"],
        "Lambda_bare": "-0.95",
        "N_max_values": [2, 3, 4, 5],
        "solve_dps": 1100,
    },
}


def _degeneracy(n: tuple[int, ...]) -> int:
    return 1 << sum(1 for v in n if v > 0)


def _lambda_of_flux(n: tuple[int, ...], q_arb: list[flint.arb], lb_arb: flint.arb) -> flint.arb:
    acc = flint.arb(0)
    for ni, qi in zip(n, q_arb):
        acc += (flint.arb(ni) * qi) ** 2
    return lb_arb + flint.arb("0.5") * acc


def _build_bp_graph(
    q_strs: list[str],
    lb_str: str,
    n_max: int,
    folded: bool,
    tau_scale_str: str = "1.0",
) -> dict[str, Any]:
    """Construct exact BP flux landscape graph (folded orbits or full unfolded lattice)."""
    J = len(q_strs)
    q_arb = [flint.arb(s) for s in q_strs]
    lb_arb = flint.arb(lb_str)
    tau_scale = flint.arb(tau_scale_str)
    pi = flint.arb.pi()
    sqrt2 = flint.arb(2).sqrt()

    if folded:
        all_sites = list(itertools.product(range(n_max + 1), repeat=J))
    else:
        all_sites = list(itertools.product(range(-n_max, n_max + 1), repeat=J))

    lam_map = {n: _lambda_of_flux(n, q_arb, lb_arb) for n in all_sites}
    ds_sites = [n for n in all_sites if lam_map[n] > 0]
    term_sites = [n for n in all_sites if lam_map[n] <= 0]
    # Sort dS sites deterministically by (Lambda ascending, tuple)
    ds_sites.sort(key=lambda n: (float(lam_map[n].mid()), n))
    idx = {n: i for i, n in enumerate(ds_sites)}
    nd = len(ds_sites)

    deg = [_degeneracy(n) if folded else 1 for n in ds_sites]
    L_ds = [lam_map[n] for n in ds_sites]
    S_ds = [flint.arb(24) * pi**2 / L for L in L_ds]
    H_ds = [(L / flint.arb(3)).sqrt() for L in L_ds]

    # Transition matrix rates Gamma[i][j] = rate from i -> j (orbit-lumped when folded=True!)
    G = [[flint.arb(0) for _ in range(nd)] for _ in range(nd)]
    GT = [flint.arb(0) for _ in range(nd)]
    B_down_list: list[flint.arb] = []
    kklt_all = True
    quenched_count = 0

    for i, n in enumerate(ds_sites):
        L1 = lam_map[n]
        for a in range(J):
            tau_a = tau_scale * q_arb[a] / sqrt2
            if folded:
                # Neighbor at n_a - 1 (mult 1) and n_a + 1 (mult 2 if n_a==0 else 1)
                moves: list[tuple[tuple[int, ...], int]] = []
                if n[a] >= 1:
                    m = list(n)
                    m[a] -= 1
                    moves.append((tuple(m), 1))
                if n[a] < n_max:
                    m = list(n)
                    m[a] += 1
                    mult = 2 if n[a] == 0 else 1
                    moves.append((tuple(m), mult))
            else:
                moves = []
                if n[a] - 1 >= -n_max:
                    m = list(n)
                    m[a] -= 1
                    moves.append((tuple(m), 1))
                if n[a] + 1 <= n_max:
                    m = list(n)
                    m[a] += 1
                    moves.append((tuple(m), 1))
            for nb, mult in moves:
                L2 = lam_map[nb]
                if L2 == L1:
                    continue
                res = cdl_parke_bounce_arb(L1, L2, tau_a)
                B_val = res["B"]
                if B_val >= S_ds[i]:
                    kklt_all = False
                if L1 > L2:
                    B_down_list.append(B_val)
                rate = flint.arb(mult) * (-B_val).exp()
                if L2 > 0:
                    j = idx[nb]
                    G[i][j] += rate
                else:
                    GT[i] += rate

    Gtot = [sum((G[i][j] for j in range(nd) if j != i), flint.arb(0)) + GT[i] for i in range(nd)]
    min_B_down = min(B_down_list, key=lambda a: float(a.mid()))
    max_B_down = max(B_down_list, key=lambda a: float(a.mid()))
    return {
        "J": J,
        "folded": folded,
        "all_sites": all_sites,
        "ds_sites": ds_sites,
        "term_sites": term_sites,
        "deg": deg,
        "L_ds": L_ds,
        "S_ds": S_ds,
        "H_ds": H_ds,
        "G": G,
        "GT": GT,
        "Gtot": Gtot,
        "min_B_down": min_B_down,
        "max_B_down": max_B_down,
        "kklt_all": kklt_all,
        "quenched_count": quenched_count,
        "unfolded_ds_count": sum(deg),
    }


def _solve_lwdw(graph: dict[str, Any], sign: int) -> dict[str, Any]:
    """Solve M p = J for LWDW-HH (sign=+1) or LWDW-LV (sign=-1).

    Returns normalized orbit occupation weights p_hat, normalized per-entry
    weights O_hat (proportional to p_i * Gamma_i^tot), and CP-entry weights
    P_CP (proportional to (B p)_i).
    """
    nd = len(graph["ds_sites"])
    G = graph["G"]
    GT = graph["GT"]
    Gtot = graph["Gtot"]
    S = graph["S_ds"]
    deg = graph["deg"]

    # Shift entropies by mean(S) to avoid unnecessary huge exponent strings while preserving ratios exactly
    S_ref = max(S, key=lambda a: float(a.mid())) if sign > 0 else min(S, key=lambda a: float(a.mid()))
    J_vec = [flint.arb(deg[i]) * (flint.arb(sign) * (S[i] - S_ref)).exp() for i in range(nd)]

    # Build M = D - B and solve via certified arb_mat.solve
    M = flint.arb_mat(nd, nd)
    Jm = flint.arb_mat(nd, 1)
    for i in range(nd):
        Jm[i, 0] = J_vec[i]
        for j in range(nd):
            M[i, j] = Gtot[i] if i == j else -G[j][i]
    pm = M.solve(Jm)
    pv = [pm[i, 0] for i in range(nd)]

    # Verify M p = J relative residual and global flux conservation
    res_max = flint.arb(0)
    for i in range(nd):
        lhs = sum((M[i, j] * pv[j] for j in range(nd)), flint.arb(0))
        res_max = res_max.max(abs(lhs - J_vec[i]) / J_vec[i].max(abs(M[i, i] * pv[i])))
    flux_in = sum(J_vec, flint.arb(0))
    flux_out = sum((pv[i] * GT[i] for i in range(nd)), flint.arb(0))
    flux_err = abs(flux_out - flux_in) / flux_in

    psum = sum(pv, flint.arb(0))
    p_hat = [v / psum for v in pv]

    # Exact entry weight O_i = p_i * Gtot_i = J_i + sum_{j!=i} p_j G_{ji}
    entry_raw = [pv[i] * Gtot[i] for i in range(nd)]
    entry_res = flint.arb(0)
    for i in range(nd):
        alt = J_vec[i] + sum((G[j][i] * pv[j] for j in range(nd) if j != i), flint.arb(0))
        entry_res = entry_res.max(abs(alt - entry_raw[i]) / entry_raw[i])
    esum = sum(entry_raw, flint.arb(0))
    O_hat = [v / esum for v in entry_raw]

    # Bousso Causal Patch pure-bubble-entry prior P_CP = B * p = entry_raw - J_vec
    cp_raw = [sum((G[j][i] * pv[j] for j in range(nd) if j != i), flint.arb(0)) for i in range(nd)]
    cpsum = sum(cp_raw, flint.arb(0))
    cp_hat = [v / cpsum for v in cp_raw]

    # Also verify exact positivity of every entry
    all_pos = all(v > 0 for v in p_hat) and all(v > 0 for v in cp_hat) and all(v > 0 for v in O_hat)
    return {
        "p_hat": p_hat,
        "O_hat": O_hat,
        "cp_hat": cp_hat,
        "solve_rel_res": res_max,
        "flux_rel_err": flux_err,
        "entry_duality_rel_err": entry_res,
        "all_positive": bool(all_pos),
    }


def _solve_gsvw(graph: dict[str, Any]) -> dict[str, Any]:
    """Solve GSVW scale-factor-time dominant right eigenvector R s = -q s
    and bubble-abundance prior p_j^{GSVW} propto sum_alpha H_alpha^q kappa_{j alpha} s_alpha.

    Uses shifted Perron-Frobenius iteration on R + shift * I, then verifies
    exact residual ||R s + q s||_1 / q < 1e-60.
    """
    nd = len(graph["ds_sites"])
    G = graph["G"]
    Gtot = graph["Gtot"]
    H = graph["H_ds"]
    pi = flint.arb.pi()
    k_fac = [flint.arb(4) * pi / (flint.arb(3) * H[i] ** 4) for i in range(nd)]

    R = flint.arb_mat(nd, nd)
    diag_rates = [k_fac[i] * Gtot[i] for i in range(nd)]
    max_diag = max(diag_rates, key=lambda a: float(a.mid()))
    dom_idx = min(range(nd), key=lambda i: float(diag_rates[i].mid()))
    shift = max_diag * flint.arb("1.05")
    for i in range(nd):
        R[i, i] = -diag_rates[i]
        for j in range(nd):
            if i != j:
                R[i, j] = k_fac[j] * G[j][i]

    A = flint.arb_mat(nd, nd)
    for i in range(nd):
        for j in range(nd):
            A[i, j] = R[i, j] + (shift if i == j else flint.arb(0))

    # Solve in high precision via inverse iteration with q_est = kappa_D!
    # Wait: since the dominant vacuum is almost decoupled from all others by exp(-Delta B),
    # (R + q I) s = 0 gives an almost-exact linear system for s_{i != dom} given s_{dom} = 1!
    # Use fixed-point Rayleigh-quotient / Schur-complement iteration (super fast quadratic convergence!)
    other = [i for i in range(nd) if i != dom_idx]
    m = len(other)
    R_oo = flint.arb_mat(m, m)
    b_od = flint.arb_mat(m, 1)
    for a, ia in enumerate(other):
        b_od[a, 0] = -R[ia, dom_idx]
        for b, ib in enumerate(other):
            R_oo[a, b] = R[ia, ib]
    # Initial guess q = 0 (first solve R_oo s_o = -R_{o,d})
    q = flint.arb(0)
    s = [flint.arb(0) for _ in range(nd)]
    s[dom_idx] = flint.arb(1)
    for _ in range(12):
        M_oo = flint.arb_mat(m, m)
        for a in range(m):
            for b in range(m):
                M_oo[a, b] = R_oo[a, b] + (q if a == b else flint.arb(0))
        s_o = M_oo.solve(b_od)
        for a, ia in enumerate(other):
            s[ia] = s_o[a, 0]
        # Exact update from dom row: -q = R_{d,d} + sum_{i!=d} R_{d,i} s_i
        q_new = -(R[dom_idx, dom_idx] + sum((R[dom_idx, ia] * s[ia] for ia in other), flint.arb(0)))
        rel_chg = abs(q_new - q) / abs(q_new).max(flint.arb("1e-300"))
        q = q_new
        if rel_chg < flint.arb("1e-120"):
            break

    # Verify exact eigenvector residual ||R s + q s||_1 / q
    s_sum = sum(s, flint.arb(0))
    s_norm = [v / s_sum for v in s]
    eig_res = sum(
        (abs(sum((R[i, j] * s_norm[j] for j in range(nd)), flint.arb(0)) + q * s_norm[i]) for i in range(nd)),
        flint.arb(0),
    ) / q
    # Note: bubble abundance prior p_j^{GSVW} propto sum_alpha H_alpha^q kappa_{j alpha} s_alpha
    # In scale-factor time, kappa_{j alpha} s_alpha = k_fac[alpha] * G[alpha][j] * s_alpha
    HQ = [H[a] ** q for a in range(nd)]
    p_raw = [
        sum((HQ[a] * k_fac[a] * G[a][j] * s_norm[a] for a in range(nd) if a != j), flint.arb(0))
        for j in range(nd)
    ]
    ps = sum(p_raw, flint.arb(0))
    p_hat = [v / ps for v in p_raw]
    # Note: s_norm is the scale-factor volume fraction (SFM), while p_hat is GSVW bubble abundance
    # Check strict positivity
    return {
        "dominant_idx": dom_idx,
        "q_eigenvalue": q,
        "kappa_dom": diag_rates[dom_idx],
        "q_rel_diff_kappa_dom": abs(q - diag_rates[dom_idx]) / diag_rates[dom_idx],
        "eig_residual_l1_over_q": eig_res,
        "s_sfm_hat": s_norm,
        "p_gsvw_hat": p_hat,
        "all_positive": bool(q > 0 and all(v > 0 for v in s_norm) and all(v > 0 for v in p_hat)),
    }


def _metrics_vs_count(p: list[flint.arb], p_count: list[flint.arb], L_list: list[flint.arb], deg: list[int]) -> dict[str, Any]:
    """Compute TV, KL (nats), N_eff/N_total, log10 dynamic range (per-vacuum!),
    fraction of vacua carrying 99% mass, and Spearman rank corr of log p_per_vac vs Lambda."""
    n = len(p)
    # Total variation distance on orbits (equals unfolded TV identically since folded weights sum over orbits!)
    tv = flint.arb("0.5") * sum((abs(pi - ci) for pi, ci in zip(p, p_count)), flint.arb(0))
    # KL(p || p_count) = sum_i p_i ln(p_i / p_count_i)  (per-vacuum equal across orbit!)
    kl = sum((pi * (pi / ci).log() for pi, ci in zip(p, p_count) if pi > 0), flint.arb(0))
    n_unfolded = sum(deg)
    # Effective support N_eff = exp(-sum_i D_i (p_i/D_i) ln(p_i/D_i)) = exp(ln(N_unfolded) - KL)
    n_eff_ratio = (-kl).exp()
    # Per-vacuum probability w_i = p_i / deg_i
    w = [pi / flint.arb(d) for pi, d in zip(p, deg)]
    w_max = max(w, key=lambda a: float(a.log().mid()))
    w_min = min(w, key=lambda a: float(a.log().mid()))
    dyn_decades = arb_log10(w_max / w_min)
    # Fraction of unfolded vacua carrying >= 99% of probability mass (sort descending by w_i)
    order = sorted(range(n), key=lambda i: float(w[i].log().mid()), reverse=True)
    cum = flint.arb(0)
    used_vac = 0
    for i in order:
        cum += p[i]
        used_vac += deg[i]
        if cum >= flint.arb("0.99"):
            break
    frac_99 = float(used_vac) / float(n_unfolded)
    # Spearman rank correlation between log(w_i) and Lambda_i across orbits (weighted? report unweighted orbit rank!)
    # Use float log(w_i) carefully via Arb .log().mid() to avoid underflow!
    lw_vals = [float(wi.log().mid()) for wi in w]
    L_vals = [float(Li.mid()) for Li in L_list]
    def ranks(xs: list[float]) -> list[float]:
        idx_s = sorted(range(len(xs)), key=lambda k: xs[k])
        r = [0.0] * len(xs)
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[idx_s[j + 1]] == xs[idx_s[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[idx_s[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(lw_vals), ranks(L_vals)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    spearman = num / den if den > 0 else 0.0
    # Wait: also report exact top vacuum flux tuple index
    return {
        "TV_vs_count": arb_enclosure(tv, 80, 16),
        "KL_nats_vs_count": arb_enclosure(kl, 80, 16),
        "N_eff_over_N_vac": arb_enclosure(n_eff_ratio, 80, 16),
        "log10_dynamic_range_per_vac": arb_enclosure(dyn_decades, 80, 16),
        "vac_count_for_99pct": used_vac,
        "vac_frac_for_99pct": round(frac_99, 6),
        "spearman_log_p_vs_Lambda": round(spearman, 6),
        "top_orbit_idx": order[0],
        "top_orbit_mass": arb_enclosure(p[order[0]], 80, 16),
    }


def _analyze_model(name: str, cfg: dict[str, Any], verify_unfolded: bool) -> dict[str, Any]:
    old_dps = flint.ctx.dps
    flint.ctx.dps = int(cfg["solve_dps"])
    try:
        gf = _build_bp_graph(cfg["q"], cfg["Lambda_bare"], cfg["N_max"], folded=True)
        nd = len(gf["ds_sites"])
        n_unf = gf["unfolded_ds_count"]
        p_count = [flint.arb(d) / flint.arb(n_unf) for d in gf["deg"]]
        S_max = max(gf["S_ds"], key=lambda a: float(a.mid()))
        db_raw = [(s - S_max).exp() * flint.arb(d) for s, d in zip(gf["S_ds"], gf["deg"])]
        db_sum = sum(db_raw, flint.arb(0))
        p_db = [v / db_sum for v in db_raw]

        hh = _solve_lwdw(gf, +1)
        lv = _solve_lwdw(gf, -1)
        gsvw = _solve_gsvw(gf)

        measures = {
            "COUNT": p_count,
            "DB": p_db,
            "LWDW_HH": hh["p_hat"],
            "LWDW_LV": lv["p_hat"],
            "GSVW_bubbles": gsvw["p_gsvw_hat"],
            "SFM_volume": gsvw["s_sfm_hat"],
            "CP_entry_HH": hh["cp_hat"],
            "CP_entry_LV": lv["cp_hat"],
            "LWDW_entry_O_HH": hh["O_hat"],
            "LWDW_entry_O_LV": lv["O_hat"],
        }

        divergences = {
            mname: _metrics_vs_count(mv, p_count, gf["L_ds"], gf["deg"])
            for mname, mv in measures.items()
        }

        # Check Z_2^J equivariant lumpability against FULL unfolded lattice (for Model A!)
        lump_check: dict[str, Any] = {"checked": False}
        lump_ok = True
        if verify_unfolded:
            gu = _build_bp_graph(cfg["q"], cfg["Lambda_bare"], cfg["N_max"], folded=False)
            hh_u = _solve_lwdw(gu, +1)
            lv_u = _solve_lwdw(gu, -1)
            gsvw_u = _solve_gsvw(gu)
            # Sum unfolded probabilities by orbit |n|
            orbit_idx = {n: i for i, n in enumerate(gf["ds_sites"])}
            def check_vec(u_vec: list[flint.arb], f_vec: list[flint.arb]) -> flint.arb:
                acc = [flint.arb(0) for _ in range(nd)]
                for ui, un in enumerate(gu["ds_sites"]):
                    orb = tuple(abs(v) for v in un)
                    acc[orbit_idx[orb]] += u_vec[ui]
                return max((abs(acc[i] - f_vec[i]) / f_vec[i] for i in range(nd)), key=lambda a: float(a.mid()))
            e_hh = check_vec(hh_u["p_hat"], hh["p_hat"])
            e_lv = check_vec(lv_u["p_hat"], lv["p_hat"])
            e_cp_hh = check_vec(hh_u["cp_hat"], hh["cp_hat"])
            e_gsvw = check_vec(gsvw_u["p_gsvw_hat"], gsvw["p_gsvw_hat"])
            e_sfm = check_vec(gsvw_u["s_sfm_hat"], gsvw["s_sfm_hat"])
            mx_e = max([e_hh, e_lv, e_cp_hh, e_gsvw, e_sfm], key=lambda a: float(a.mid()))
            lump_ok = bool(
                len(gu["ds_sites"]) == n_unf
                and mx_e < flint.arb("1e-70")
            )
            lump_check = {
                "checked": True,
                "unfolded_total_sites": len(gu["all_sites"]),
                "unfolded_ds_sites": len(gu["ds_sites"]),
                "folded_ds_orbits": nd,
                "max_rel_err_HH": arb_enclosure(e_hh, 80, 12),
                "max_rel_err_LV": arb_enclosure(e_lv, 80, 12),
                "max_rel_err_CP_HH": arb_enclosure(e_cp_hh, 80, 12),
                "max_rel_err_GSVW": arb_enclosure(e_gsvw, 80, 12),
                "max_rel_err_SFM": arb_enclosure(e_sfm, 80, 12),
                "passed": lump_ok,
            }

        # Export compact per-orbit table (log10 probabilities + exact enclosures for key weights)
        orbit_table = []
        for i, n in enumerate(gf["ds_sites"]):
            orbit_table.append({
                "idx": i,
                "flux": list(n),
                "degeneracy": gf["deg"][i],
                "Lambda": arb_enclosure(gf["L_ds"][i], 80, 20),
                "S_dS": arb_enclosure(gf["S_ds"][i], 80, 20),
                "Gamma_term_log10": arb_enclosure(arb_log10(gf["GT"][i]), 80, 16) if gf["GT"][i] > 0 else None,
                "Gamma_tot_log10": arb_enclosure(arb_log10(gf["Gtot"][i]), 80, 16),
                "log10_p_per_vac": {
                    mname: arb_enclosure(arb_log10(mv[i] / flint.arb(gf["deg"][i])), 80, 16)
                    for mname, mv in measures.items()
                },
            })

        # Verify numerical sanity assertions
        ok = bool(
            gf["kklt_all"]
            and gf["min_B_down"] > flint.arb(1)
            and hh["all_positive"] and lv["all_positive"] and gsvw["all_positive"]
            and hh["solve_rel_res"] < flint.arb("1e-70")
            and lv["solve_rel_res"] < flint.arb("1e-70")
            and hh["flux_rel_err"] < flint.arb("1e-70")
            and lv["flux_rel_err"] < flint.arb("1e-70")
            and hh["entry_duality_rel_err"] < flint.arb("1e-70")
            and lv["entry_duality_rel_err"] < flint.arb("1e-70")
            and gsvw["eig_residual_l1_over_q"] < flint.arb("1e-60")
            and lump_ok
        )
        return {
            "name": name,
            "parameters": cfg,
            "folded_total_sites": len(gf["all_sites"]),
            "unfolded_total_sites": (2 * cfg["N_max"] + 1) ** len(cfg["q"]),
            "folded_ds_orbits": nd,
            "unfolded_ds_vacua": n_unf,
            "folded_terminal_orbits": len(gf["term_sites"]),
            "min_B_down": arb_enclosure(gf["min_B_down"], 80, 16),
            "max_B_down": arb_enclosure(gf["max_B_down"], 80, 16),
            "all_B_gt_1_semiclassical": bool(gf["min_B_down"] > flint.arb(1)),
            "all_B_lt_S_kklt": bool(gf["kklt_all"]),
            "solver_diagnostics": {
                "LWDW_HH_solve_rel_res": arb_enclosure(hh["solve_rel_res"], 80, 12),
                "LWDW_LV_solve_rel_res": arb_enclosure(lv["solve_rel_res"], 80, 12),
                "LWDW_HH_flux_rel_err": arb_enclosure(hh["flux_rel_err"], 80, 12),
                "LWDW_LV_flux_rel_err": arb_enclosure(lv["flux_rel_err"], 80, 12),
                "LWDW_HH_entry_duality_err": arb_enclosure(hh["entry_duality_rel_err"], 80, 12),
                "LWDW_LV_entry_duality_err": arb_enclosure(lv["entry_duality_rel_err"], 80, 12),
                "GSVW_dom_orbit_idx": gsvw["dominant_idx"],
                "GSVW_dom_flux": list(gf["ds_sites"][gsvw["dominant_idx"]]),
                "GSVW_q_log10": arb_enclosure(arb_log10(gsvw["q_eigenvalue"]), 80, 16),
                "GSVW_q_rel_diff_kappa_dom": arb_enclosure(gsvw["q_rel_diff_kappa_dom"], 80, 12),
                "GSVW_eig_residual_l1_over_q": arb_enclosure(gsvw["eig_residual_l1_over_q"], 80, 12),
            },
            "lumpability_check": lump_check,
            "divergences_vs_count": divergences,
            "orbits": orbit_table,
            "passed": ok,
        }
    finally:
        flint.ctx.dps = old_dps


def _crossover_phase_sweep() -> dict[str, Any]:
    """Explicitly demonstrate the Hassfeld et al. (2205.09772v4 Sect. 6.1) crossover
    in a 2-dS + 1-terminal system where terminal-decay hierarchy overturns the
    creation-amplitude hierarchy for both LV (J_i = e^{-S_i}) and HH (J_i = e^{+S_i})."""
    old_dps = flint.ctx.dps
    flint.ctx.dps = 200
    S1, S2 = flint.arb(50), flint.arb(100)  # S1 < S2, so e^{S2 - S1} = e^{50} ~ 5.18e21
    # Choose g12 << g2T * exp(-(S2 - S1)) so terminal decay dominates over 1->2 across the HH flip!
    g12 = flint.arb("1e-32")
    g21 = g12 * (S1 - S2).exp()
    g2T = flint.arb("1e-6")
    # Sweep ratio R_T = log10(g1T / g2T) across the exact LV critical point log10(e^{S2-S1}) ~ 21.7147
    # and the exact HH critical point (g2T/g1T = e^{S2-S1} -> log10(g1T/g2T) ~ -21.7147)!
    lv_points = []
    hh_points = []
    for log_r in (-30, -25, -21, -15, 0, 15, 21, 25, 30):
        g1T = g2T * (flint.arb(10) ** flint.arb(log_r))
        M = flint.arb_mat(2, 2)
        M[0, 0] = g12 + g1T
        M[0, 1] = -g21
        M[1, 0] = -g12
        M[1, 1] = g21 + g2T
        for label, sgn, out in [("LV", -1, lv_points), ("HH", +1, hh_points)]:
            J = flint.arb_mat(2, 1)
            J[0, 0] = flint.arb(1)
            J[1, 0] = (flint.arb(sgn) * (S2 - S1)).exp()
            p = M.solve(J)
            log10_ratio = arb_log10(p[0, 0] / p[1, 0])
            # Also entry weight O_1 / O_2 = (p_1 Gtot_1) / (p_2 Gtot_2)
            o_ratio = arb_log10((p[0, 0] * (g12 + g1T)) / (p[1, 0] * (g21 + g2T)))
            out.append({
                "log10_Gamma1T_over_Gamma2T": log_r,
                "log10_p1_over_p2": arb_enclosure(log10_ratio, 80, 14),
                "log10_O1_over_O2": arb_enclosure(o_ratio, 80, 14),
                "vacuum_1_wins_occupation": bool(p[0, 0] > p[1, 0]),
            })
    # Check that LV flips from vac 1 winning (at log_r=0) to vac 2 winning (at log_r=25)
    lv_flips = (
        lv_points[4]["vacuum_1_wins_occupation"] is True
        and lv_points[7]["vacuum_1_wins_occupation"] is False
    )
    # Check that HH flips from vac 2 winning (at log_r=0) to vac 1 winning (at log_r=-25)
    hh_flips = (
        hh_points[4]["vacuum_1_wins_occupation"] is False
        and hh_points[1]["vacuum_1_wins_occupation"] is True
    )
    crit_log10 = arb_log10((S2 - S1).exp())
    flint.ctx.dps = old_dps
    return {
        "S1": "50",
        "S2": "100",
        "log10_exp_S2_minus_S1": arb_enclosure(crit_log10, 80, 16),
        "LV_sweep": lv_points,
        "HH_sweep": hh_points,
        "LV_overturned_by_terminal_hierarchy": bool(lv_flips),
        "HH_overturned_by_terminal_hierarchy": bool(hh_flips),
        "passed": bool(lv_flips and hh_flips),
    }


def _cutoff_dependence_sweep() -> dict[str, Any]:
    """Quantify dependence of all vacuum-counting comparison metrics (TV, D_KL,
    N_eff/N_vac, dynamic range, 99%-mass fraction, Spearman rho_S) on the lattice
    cutoff |n_a| <= N_max for BOTH Model A (N_max=2..6) and Model B (N_max=2..5).

    Also checks the exact asymptotic law TV -> 1 - D_top / N_dS when a measure
    concentrates onto a single Z_2^J orbit of multiplicity D_top, tracks whether
    each cutoff stays semiclassical (min B_down > 1), and measures the stability
    of relative weights restricted to the fixed N_max=2 core dS orbits.
    """
    sweep_measures = (
        "DB",
        "LWDW_HH",
        "LWDW_LV",
        "GSVW_bubbles",
        "SFM_volume",
        "CP_entry_HH",
        "CP_entry_LV",
        "LWDW_entry_O_HH",
        "LWDW_entry_O_LV",
    )
    core_check_measures = ("LWDW_HH", "LWDW_LV", "GSVW_bubbles", "SFM_volume")
    out_models: dict[str, Any] = {}
    all_ok = True

    for mname, spec in CUTOFF_SWEEP_SPECS.items():
        old_dps = flint.ctx.dps
        flint.ctx.dps = int(spec["solve_dps"])
        try:
            rows: list[dict[str, Any]] = []
            core_sites: list[tuple[int, ...]] | None = None
            core_ref: dict[str, list[flint.arb]] = {}
            model_ok = True

            for n_max in spec["N_max_values"]:
                gf = _build_bp_graph(spec["q"], spec["Lambda_bare"], n_max, folded=True)
                nd = len(gf["ds_sites"])
                n_unf = gf["unfolded_ds_count"]
                p_count = [flint.arb(d) / flint.arb(n_unf) for d in gf["deg"]]
                S_max = max(gf["S_ds"], key=lambda a: float(a.mid()))
                db_raw = [(s - S_max).exp() * flint.arb(d) for s, d in zip(gf["S_ds"], gf["deg"])]
                db_sum = sum(db_raw, flint.arb(0))
                p_db = [v / db_sum for v in db_raw]

                hh = _solve_lwdw(gf, +1)
                lv = _solve_lwdw(gf, -1)
                gsvw = _solve_gsvw(gf)

                measures = {
                    "DB": p_db,
                    "LWDW_HH": hh["p_hat"],
                    "LWDW_LV": lv["p_hat"],
                    "GSVW_bubbles": gsvw["p_gsvw_hat"],
                    "SFM_volume": gsvw["s_sfm_hat"],
                    "CP_entry_HH": hh["cp_hat"],
                    "CP_entry_LV": lv["cp_hat"],
                    "LWDW_entry_O_HH": hh["O_hat"],
                    "LWDW_entry_O_LV": lv["O_hat"],
                }

                # Track relative weights on the fixed N_max=2 core dS orbits
                orb_idx_map = {n: i for i, n in enumerate(gf["ds_sites"])}
                core_rel_diff: dict[str, Any] = {}
                if core_sites is None:
                    core_sites = list(gf["ds_sites"])
                    for ck in core_check_measures:
                        cv = [measures[ck][orb_idx_map[s]] for s in core_sites]
                        cs = sum(cv, flint.arb(0))
                        core_ref[ck] = [v / cs for v in cv]
                        core_rel_diff[ck] = arb_enclosure(flint.arb(0), 80, 12)
                else:
                    for ck in core_check_measures:
                        cv = [measures[ck][orb_idx_map[s]] for s in core_sites]
                        cs = sum(cv, flint.arb(0))
                        cn = [v / cs for v in cv]
                        mx_d = flint.arb(0)
                        for a_v, b_v in zip(cn, core_ref[ck]):
                            mx_d = mx_d.max(abs(a_v - b_v) / b_v)
                        core_rel_diff[ck] = arb_enclosure(mx_d, 80, 14)

                metrics_out: dict[str, Any] = {}
                for mk in sweep_measures:
                    mv = measures[mk]
                    met = _metrics_vs_count(mv, p_count, gf["L_ds"], gf["deg"])
                    top_i = int(met["top_orbit_idx"])
                    top_deg = int(gf["deg"][top_i])
                    asymp_tv = flint.arb(1) - flint.arb(top_deg) / flint.arb(n_unf)
                    tv_val = flint.arb("0.5") * sum((abs(pi - ci) for pi, ci in zip(mv, p_count)), flint.arb(0))
                    met["top_orbit_flux"] = list(gf["ds_sites"][top_i])
                    met["top_orbit_deg"] = top_deg
                    met["one_minus_Dtop_over_NdS"] = arb_enclosure(asymp_tv, 80, 16)
                    met["TV_minus_asymptotic_abs"] = arb_enclosure(abs(tv_val - asymp_tv), 80, 12)
                    metrics_out[mk] = met

                max_res = hh["solve_rel_res"].max(lv["solve_rel_res"])
                max_res = max_res.max(hh["flux_rel_err"]).max(lv["flux_rel_err"])
                max_res = max_res.max(hh["entry_duality_rel_err"]).max(lv["entry_duality_rel_err"])
                row_ok = bool(
                    gf["kklt_all"]
                    and hh["all_positive"] and lv["all_positive"] and gsvw["all_positive"]
                    and max_res < flint.arb("1e-60")
                    and gsvw["eig_residual_l1_over_q"] < flint.arb("1e-60")
                )
                model_ok = model_ok and row_ok
                rows.append({
                    "N_max": n_max,
                    "folded_total_sites": len(gf["all_sites"]),
                    "unfolded_total_sites": (2 * n_max + 1) ** len(spec["q"]),
                    "folded_ds_orbits": nd,
                    "unfolded_ds_vacua": n_unf,
                    "folded_terminal_orbits": len(gf["term_sites"]),
                    "min_B_down": arb_enclosure(gf["min_B_down"], 80, 16),
                    "max_B_down": arb_enclosure(gf["max_B_down"], 80, 16),
                    "all_B_gt_1_semiclassical": bool(gf["min_B_down"] > flint.arb(1)),
                    "all_B_lt_S_kklt": bool(gf["kklt_all"]),
                    "GSVW_dom_flux": list(gf["ds_sites"][gsvw["dominant_idx"]]),
                    "GSVW_q_log10": arb_enclosure(arb_log10(gsvw["q_eigenvalue"]), 80, 16),
                    "GSVW_eig_residual_l1_over_q": arb_enclosure(gsvw["eig_residual_l1_over_q"], 80, 12),
                    "LWDW_max_rel_res": arb_enclosure(max_res, 80, 12),
                    "core_Nmax2_max_rel_shift_vs_ref": core_rel_diff,
                    "metrics_vs_count": metrics_out,
                    "passed": row_ok,
                })

            # Verify monotone growth of TV_vs_count for DB, LWDW_HH, LWDW_LV, GSVW_bubbles
            mono_ok = True
            for mk in ("DB", "LWDW_HH", "LWDW_LV", "GSVW_bubbles"):
                tvs = [float(r["metrics_vs_count"][mk]["TV_vs_count"]["mid"]) for r in rows]
                if not all(tvs[i] < tvs[i + 1] for i in range(len(tvs) - 1)):
                    mono_ok = False
            model_ok = model_ok and mono_ok
            all_ok = all_ok and model_ok
            out_models[mname] = {
                "N_max_values": spec["N_max_values"],
                "solve_dps": spec["solve_dps"],
                "core_reference_N_max": spec["N_max_values"][0],
                "core_ds_orbit_count": len(core_sites) if core_sites is not None else 0,
                "tv_strictly_increasing_for_DB_HH_LV_GSVW": mono_ok,
                "rows": rows,
                "passed": model_ok,
            }
        finally:
            flint.ctx.dps = old_dps

    return {
        "note": (
            "TV_vs_count, KL_nats_vs_count, N_eff_over_N_vac, log10 dynamic range, "
            "99%-mass fraction, and Spearman rho_S all depend explicitly on the chosen "
            "lattice cutoff |n_a| <= N_max of the uniform counting ensemble and are NOT "
            "cutoff-independent properties of the dynamics. For measures concentrated on "
            "a single orbit of degeneracy D_top, TV -> 1 - D_top / N_dS -> 1, "
            "D_KL ~ ln(N_dS) -> inf, and N_eff/N_vac ~ O(1)/N_dS -> 0 as N_max grows."
        ),
        "models": out_models,
        "all_passed": all_ok,
    }


def main() -> None:
    enforce_assertions_active()
    mod_a = _analyze_model("Model_A_J2", MODELS["Model_A_J2"], verify_unfolded=True)
    mod_b = _analyze_model("Model_B_J3", MODELS["Model_B_J3"], verify_unfolded=False)
    sweep = _crossover_phase_sweep()
    cutoff_sweep = _cutoff_dependence_sweep()
    all_passed = bool(mod_a["passed"] and mod_b["passed"] and sweep["passed"] and cutoff_sweep["all_passed"])
    out = {
        "theorem": "Theorem 3: Exact Bousso-Polchinski Multi-Flux Landscapes (J=2 and J=3) Across 7 Measures and Lattice-Cutoff Dependence",
        "Model_A_J2": mod_a,
        "Model_B_J3": mod_b,
        "phase_crossover_sweep": sweep,
        "cutoff_dependence_sweep": cutoff_sweep,
        "all_passed": all_passed,
    }
    res_dir = SCRIPT_DIR.parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "theorem3_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"THEOREM3_PASS={all_passed} -> {out_path.name}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
