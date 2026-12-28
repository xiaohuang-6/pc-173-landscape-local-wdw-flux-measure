"""Theorem 2: Exact 1D minisuperspace WDW Airy solutions (Hartle-Hawking vs.
Vilenkin-Linde sign reversal) and exact thin-wall Coleman-De Luccia bounce
geometry, gravitational detailed balance, KKLT entropy bound, and BPS
non-quenching in Bousso-Polchinski flux landscapes.

Conventions: 8*pi*G = M_Pl^{-2} = 1, so H^2 = Lambda/3, S_dS = 24*pi^2/Lambda.
Primary references:
  - Hassfeld et al., arXiv:2205.09772v4 (Eqs. (11), (29)-(30), (80)).
  - Schwartz-Perlov & Vilenkin, arXiv:hep-th/0601162v2 (Eqs. (24)-(37), (42)-(43)).
  - Bousso & Polchinski, arXiv:hep-th/0004134v3 (Sect. 2-3).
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


def _check_minisuperspace_airy() -> dict[str, Any]:
    """Derive and verify the exact p=-1 closed-FLRW WDW Airy equation in 8*pi*G=1,
    compute the Euclidean S^4 action I_{S^4} = -24*pi^2/Lambda = -S_dS, and certify
    both Hartle-Hawking |Psi_HH|^2 ~ exp(+S_dS) and Vilenkin |Psi_V|^2 ~ exp(-S_dS)
    using python-flint 80-dps certified Airy functions Ai, Bi."""
    # Symbolic Euclidean action for full S^4: a(tau) = H^{-1} sin(H*tau)
    theta, H, L, a, u, z = sp.symbols("theta H L a u z", positive=True)
    # I_{S^4} = -12 pi^2 H^{-2} int_0^pi sin(theta) cos^2(theta) dtheta
    I_S4 = -12 * sp.pi**2 / H**2 * sp.integrate(sp.sin(theta) * sp.cos(theta) ** 2, (theta, 0, sp.pi))
    I_S4_L = sp.simplify(I_S4.subs(H**2, L / 3))
    S_dS = 24 * sp.pi**2 / L
    eucl_ok = (sp.simplify(I_S4_L + S_dS) == 0)

    # WKB action integral from a=0 to a=1/H: 12 pi^2 int_0^{1/H} a sqrt(1 - H^2 a^2) da
    S_wkb = 12 * sp.pi**2 * sp.integrate(a * sp.sqrt(1 - H**2 * a**2), (a, 0, 1 / H))
    S_wkb_L = sp.simplify(S_wkb.subs(H**2, L / 3))
    wkb_ok = (sp.simplify(2 * S_wkb_L - S_dS) == 0)

    # Exact p=-1 operator ordering reduction to Airy equation d^2 psi / dz^2 - z psi = 0
    psi = sp.Function("psi")
    z_of_u = (6 * sp.pi**2 / H**2) ** sp.Rational(2, 3) * (1 - H**2 * u)
    dz_du = sp.diff(z_of_u, u)
    # Substitute psi(u) = f(z(u)) into d^2 psi/du^2 - (6 pi^2)^2 (1 - H^2 u) psi = 0
    f = sp.Function("f")
    wdw_lhs = sp.diff(f(z_of_u), u, 2) - (6 * sp.pi**2) ** 2 * (1 - H**2 * u) * f(z_of_u)
    factor = (6 * sp.pi**2) ** 2 * (6 * sp.pi**2 / H**2) ** sp.Rational(-2, 3)
    airy_rhs = (sp.diff(f(z), z, 2) - z * f(z)).subs(z, z_of_u)
    airy_res = sp.simplify(wdw_lhs / factor - airy_rhs)
    # Check turning-point exponent (2/3) * z_0^{3/2} = S_dS / 2
    z0_sym = (6 * sp.pi**2 / H**2) ** sp.Rational(2, 3)
    exp_sym = sp.simplify(sp.Rational(2, 3) * z0_sym ** sp.Rational(3, 2) - S_wkb)
    airy_sym_ok = (airy_res == 0) and (exp_sym == 0)

    # Exact 80-dps certified Airy check across 4 values of Lambda in 8*pi*G=1
    old_dps = flint.ctx.dps
    flint.ctx.dps = 120
    pi = flint.arb.pi()
    cases = []
    num_ok = True
    for L_str in ("4.0", "2.0", "1.0", "0.5"):
        Lv = flint.arb(L_str)
        Hv2 = Lv / flint.arb(3)
        Sd = flint.arb(24) * pi**2 / Lv
        z0 = (flint.arb(6) * pi**2 / Hv2) ** (flint.arb(2) / flint.arb(3))
        # Wronskian check at z0 and z=0: Ai(z) Bi'(z) - Ai'(z) Bi(z) == 1/pi
        ai0, aip0, bi0, bip0 = z0.airy()
        ai_tp, aip_tp, bi_tp, bip_tp = flint.arb(0).airy()
        wronsk_err = abs((ai0 * bip0 - aip0 * bi0) - flint.arb(1) / pi)
        # Hartle-Hawking: real decaying-into-barrier wave normalized at a=0: psi_HH(z) = Ai(z)/Ai(z0)
        # |psi_HH(a=1/H) / psi_HH(0)|^2 == (Ai(0)/Ai(z0))^2
        hh_log_ratio = ((ai_tp / ai0) ** 2).log()
        hh_diff_from_S = abs(hh_log_ratio - Sd)
        # Wait: exact subleading correction is (1/2) ln(z0) + ln(4*pi*Ai(0)^2)
        asym_corr = (flint.arb(4) * pi * ai_tp**2).log() + flint.arb("0.5") * z0.log()
        hh_asym_err = abs((hh_log_ratio - Sd) - asym_corr)
        # Vilenkin outgoing-only wave: psi_V(z) = (Ai(z) + i Bi(z)) / (Ai(z0) + i Bi(z0))
        # Verified sign: expanding universe (adot > 0) has pi_a = -12 pi^2 a adot < 0
        # Check DeWitt current sign at z = -10 (classically allowed expanding region a > 1/H):
        z_out = flint.arb(-10)
        ai_o, aip_o, bi_o, bip_o = z_out.airy()
        # d/da = (dz/da) d/dz with dz/da < 0; psi ~ Ai + i Bi => -i (dpsi/dz)/psi has +Re -> pi_a < 0!
        # Specifically: Im(psi* dpsi/dz) = Ai * Bi' - Bi * Ai' = 1/pi > 0
        # So j_a = -Im(psi* dpsi/da) = (-dz/da) * Im(psi* dpsi/dz) > 0, and pi_a = (-i dpsi/da)/psi < 0!
        im_wronsk = ai_o * bip_o - bi_o * aip_o
        pi_a_sign_check = (im_wronsk > 0)  # implies pi_a = -(dz/da) * im_wronsk / |psi|^2 < 0!
        # |psi_V(z=0) / psi_V(z0)|^2 = (Ai(0)^2 + Bi(0)^2) / (Ai(z0)^2 + Bi(z0)^2)
        v_log_ratio = ((ai_tp**2 + bi_tp**2) / (ai0**2 + bi0**2)).log()
        v_asym_corr = (pi * (ai_tp**2 + bi_tp**2)).log() + flint.arb("0.5") * z0.log()
        v_asym_err = abs((v_log_ratio + Sd) - v_asym_corr)
        # Exact ratio |psi_HH(tp)/psi_HH(0)|^2 / |psi_V(tp)/psi_V(0)|^2 ~ exp(+2 S_dS)
        hh_over_v_log = hh_log_ratio - v_log_ratio
        # Notice asymptotic leading term of log|HH/V|^2 is 2 S_dS + ln(4 Ai(0)^2 / (Ai(0)^2 + Bi(0)^2)) = 2 S_dS (exact since Bi(0) = sqrt(3) Ai(0) -> factor 1)
        exact_bi_ai_ratio = abs(bi_tp / ai_tp - flint.arb(3).sqrt())
        hh_over_v_2S_err = abs(hh_over_v_log - flint.arb(2) * Sd)
        # Asymptotic discrepancy is O(1/z0^{3/2}) = O(1/S_dS)
        # Check that |hh_over_v_2S_err| * S_dS stays O(1) (actually 5/36 * 2 = 5/18? Wait: Ai coeff -5/48, Bi coeff +5/48 -> diff is 2*5/48 = 5/24 -> for squared ratio 5/12 * 1/(2/3 z0^{3/2}) = 5/12 / (S_dS/2) = 5/(6 S_dS)!)
        ok_c = bool(
            wronsk_err < flint.arb("1e-90")
            and pi_a_sign_check
            and exact_bi_ai_ratio < flint.arb("1e-100")
            and hh_asym_err < flint.arb("1") / Sd
            and v_asym_err < flint.arb("1") / Sd
            and hh_over_v_2S_err < flint.arb("2") / Sd
        )
        num_ok = num_ok and ok_c
        cases.append({
            "Lambda": L_str,
            "S_dS": arb_enclosure(Sd, 80, 20),
            "z0": arb_enclosure(z0, 80, 20),
            "wronskian_err": arb_enclosure(wronsk_err, 80, 12),
            "log_HH_tp_over_0_sq": arb_enclosure(hh_log_ratio, 80, 20),
            "log_V_tp_over_0_sq": arb_enclosure(v_log_ratio, 80, 20),
            "hh_minus_S_minus_sublead": arb_enclosure(hh_asym_err, 80, 12),
            "v_plus_S_minus_sublead": arb_enclosure(v_asym_err, 80, 12),
            "log_HH_over_V_minus_2S": arb_enclosure(hh_over_v_2S_err, 80, 12),
            "expanding_pi_a_negative": bool(pi_a_sign_check),
            "passed": bool(ok_c),
        })
    flint.ctx.dps = old_dps

    all_ok = bool(eucl_ok and wkb_ok and airy_sym_ok and num_ok)
    return {
        "euclidean_S4_action_eq_minus_SdS": bool(eucl_ok),
        "wkb_2x_action_eq_SdS": bool(wkb_ok),
        "exact_p_minus1_airy_reduction": bool(airy_sym_ok),
        "vilenkin_outgoing_combination": "Ai(z) + i Bi(z) (gives pi_a = -12 pi^2 a adot < 0 for expanding universe)",
        "airy_80dps_cases": cases,
        "analytic": bool(eucl_ok and wkb_ok and airy_sym_ok),
        "all_passed": bool(all_ok),
    }


def cdl_parke_bounce_arb(
    L_from: flint.arb, L_to: flint.arb, tau: flint.arb
) -> dict[str, flint.arb]:
    """Exact thin-wall CDL Euclidean action in 8*pi*G=1 (Parke 1983 / BT 1988).

    Works smoothly for L_from >= L_to across dS->dS, dS->Minkowski (L_to=0),
    and dS->AdS (L_to < 0) without removable-singularity division by zero.
    Also handles upward dS->dS (L_from < L_to) via exact symmetry of I_B.
    """
    pi = flint.arb.pi()
    if L_from > L_to:
        L_hi, L_lo = L_from, L_to
        is_down = True
    elif L_from < L_to:
        L_hi, L_lo = L_to, L_from
        is_down = False
    else:
        raise ValueError("L_from must differ from L_to")

    dL = L_hi - L_lo
    a1 = dL / (flint.arb(3) * tau) - tau / flint.arb(4)
    a2 = dL / (flint.arb(3) * tau) + tau / flint.arb(4)
    invR2 = a2**2 + L_lo / flint.arb(3)
    R = flint.arb(1) / invR2.sqrt()
    c1 = a1 * R  # signed cos(theta_hi)
    c2 = a2 * R  # > 0, cos(theta_lo)

    # Smooth analytic helper for (1 - c^3) / L = R^2 (3 - 3u + u^2) / (3 (1 + c^3)) when c >= 0
    # Wait: exact identity: (1 - c^3) / L for c = sqrt(1 - u), u = L R^2 / 3:
    # 1 - c^3 = (1 - c^6) / (1 + c^3) = (3u - 3u^2 + u^3) / (1 + c^3)
    # Divide by L = 3u / R^2 -> R^2 * (3 - 3u + u^2) / (3 * (1 + c^3))!
    # Check when c1 < 0: 1 + c1^3 = (1 - |c1|^3); compute directly since L_hi > 0!
    u2 = L_lo * R**2 / flint.arb(3)
    term_lo = (R**2) * (flint.arb(3) - flint.arb(3) * u2 + u2**2) / (flint.arb(3) * (flint.arb(1) + c2**3))
    # For dS high vacuum (L_hi > 0):
    # B_{hi->lo} = 2 pi^2 tau R^3 - 12 pi^2 * term_lo + 12 pi^2 * (1 - c1^3) / L_hi
    if L_hi > 0:
        u1 = L_hi * R**2 / flint.arb(3)
        if c1 >= 0:
            term_hi = (R**2) * (flint.arb(3) - flint.arb(3) * u1 + u1**2) / (flint.arb(3) * (flint.arb(1) + c1**3))
        else:
            term_hi = (flint.arb(1) - c1**3) / L_hi
        B_down = flint.arb(2) * pi**2 * tau * R**3 + flint.arb(12) * pi**2 * (term_hi - term_lo)
        S_hi = flint.arb(24) * pi**2 / L_hi
        I_B = B_down - S_hi
    else:
        raise ValueError("Minkowski/AdS false vacuum requires separate quenching branch")

    if is_down:
        B = B_down
        S_from = S_hi
    else:
        assert L_lo > 0, "Cannot up-tunnel from non-positive Lambda"
        S_lo = flint.arb(24) * pi**2 / L_lo
        B = I_B + S_lo
        S_from = S_lo

    return {"B": B, "I_B": I_B, "R": R, "S_from": S_from, "c1": c1, "c2": c2}


def spv_r_arb(x: flint.arb, y: flint.arb) -> flint.arb:
    """Schwartz-Perlov & Vilenkin (hep-th/0601162v2) Eq. (32) gravitational factor r(x,y)."""
    s = (flint.arb(1) + flint.arb(2) * x * y + x**2).sqrt()
    num = flint.arb(2) * ((flint.arb(1) + x * y) - s)
    den = x**2 * (y**2 - flint.arb(1)) * s
    return num / den


def _check_cdl_identities() -> dict[str, Any]:
    """Verify symbolically and at 80-dps Arb:
      1. Flat-space limit lim_{x->0} r(x,y) = 1 and B_flat = 27 pi^2 tau^4 / (2 dL^3).
      2. Large-Lambda asymptotic r(x, y>>1) ~ sqrt(2) (xy)^{-3/2} and SPV Eq. (43).
      3. Minkowski quenching limit r(x, y=-1) = (1 - x)^{-2} for 0 < x < 1.
      4. BPS non-quenching: for tau_a^2 = q_a^2/2 and n_a >= 1, x = 3/(8(n_a - 1/2)) <= 3/4 < 1.
      5. Exact equivalence between Parke thin-wall B_{1->2} and SPV B_flat * r(x,y) across dS->dS and dS->AdS.
      6. Exact gravitational detailed balance B_{2->1} - B_{1->2} = S_2 - S_1.
      7. Exact KKLT/entropy bound B_{1->2} < S_1 (i.e. I_B < 0) across all tested dS->dS/Mink/AdS steps.
    """
    x, y, L1, L2, q, tau = sp.symbols("x y L1 L2 q tau", positive=True)
    y_r = sp.symbols("y_r", real=True)
    s_expr = sp.sqrt(1 + 2 * x * y_r + x**2)
    r_expr = 2 * ((1 + x * y_r) - s_expr) / (x**2 * (y_r**2 - 1) * s_expr)

    lim_flat = sp.limit(r_expr, x, 0)
    # Minkowski limit y_r -> -1 for 0 < x < 1: evaluate at rational x = 1/4, 1/2, 3/4 to avoid symbolic |1-x| branch ambiguity
    mink_checks = []
    for xv in (sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(3, 4)):
        lv = sp.simplify(sp.limit(r_expr.subs(x, xv), y_r, -1))
        mink_checks.append(bool(sp.simplify(lv - 1 / (1 - xv) ** 2) == 0))
    # Large y asymptotic: check limit of r(x,y) * (x*y)^{3/2} as y -> +oo
    r_pos = r_expr.subs(y_r, y)
    lead_y = sp.simplify(sp.limit(r_pos * (x * y) ** sp.Rational(3, 2), y, sp.oo))
    # Check SPV Eq. (43): B_flat * sqrt(2) * (xy)^{-3/2} with tau^2 = q^2/2, x = 3 q^2/(8 dL), y = 2 L/dL - 1 ~ 2 L/dL
    dL_pos = sp.symbols("dL_pos", positive=True)
    B_flat_bps = sp.Rational(27, 2) * sp.pi**2 * (q**2 / 2) ** 2 / dL_pos**3
    xy_big = (3 * q**2 / (8 * dL_pos)) * (2 * L1 / dL_pos)
    B_large_L = sp.simplify(B_flat_bps * lead_y * xy_big ** sp.Rational(-3, 2))
    # SPV Eq. (43) visually verified on hep-th/0601162v2 p. 10: (27 pi^2 / 2) * q * (2 / (3 L1))^{3/2}
    spv_eq43 = sp.Rational(27, 2) * sp.pi**2 * q * (sp.Integer(2) / (3 * L1)) ** sp.Rational(3, 2)
    large_L_ratio = sp.simplify(B_large_L / spv_eq43)

    # Check invR2 identity
    invR2_hi = ((L1 - L2) / (3 * tau) - tau / 4) ** 2 + L1 / 3
    invR2_lo = ((L1 - L2) / (3 * tau) + tau / 4) ** 2 + L2 / 3
    invR2_ok = (sp.simplify(invR2_hi - invR2_lo) == 0)

    # Check BPS x(n_a) = 3 / (8*(n_a - 1/2)) <= 3/4 < 1 for all n_a >= 1
    bps_x_n1 = sp.Rational(3, 8) / (sp.Integer(1) - sp.Rational(1, 2))
    bps_ok = (bps_x_n1 == sp.Rational(3, 4)) and (bps_x_n1 < 1)

    # Exact 80-dps Arb tests across dS->dS, dS->Minkowski, and dS->AdS
    old_dps = flint.ctx.dps
    flint.ctx.dps = 100
    pi = flint.arb.pi()
    test_cases = [
        ("dS_to_dS_moderate", "1.2", "0.7", "0.5"),
        ("dS_to_dS_small_step", "0.5", "0.45", "0.2"),
        ("dS_to_dS_large_drop", "2.0", "0.1", "0.8"),
        ("dS_to_dS_tiny_Lambda", "0.5", "0.01", "0.3"),
        ("dS_to_Minkowski", "0.6", "0.0", "0.5"),
        ("dS_to_AdS_shallow", "0.5", "-0.3", "0.4"),
        ("dS_to_AdS_deep", "0.4", "-1.2", "0.6"),
    ]
    arb_results = []
    arb_all_ok = True
    for label, l1s, l2s, qs in test_cases:
        l1 = flint.arb(l1s)
        l2 = flint.arb(l2s)
        qv = flint.arb(qs)
        tauv = qv / flint.arb(2).sqrt()
        dl = l1 - l2
        bf = flint.arb(27) / flint.arb(2) * pi**2 * tauv**4 / dl**3
        xv = flint.arb(3) * tauv**2 / (flint.arb(4) * dl)
        yv = flint.arb(2) * l1 / dl - flint.arb(1)
        down = cdl_parke_bounce_arb(l1, l2, tauv)
        B_p = down["B"]
        I_B = down["I_B"]
        S1 = flint.arb(24) * pi**2 / l1
        kklt_ok = bool(B_p < S1 and I_B < 0)
        entry: dict[str, Any] = {
            "case": label,
            "Lambda_from": l1s,
            "Lambda_to": l2s,
            "q": qs,
            "B_flat": arb_enclosure(bf, 80, 18),
            "B_parke": arb_enclosure(B_p, 80, 18),
            "I_B": arb_enclosure(I_B, 80, 18),
            "S_from": arb_enclosure(S1, 80, 18),
            "kklt_B_lt_S": kklt_ok,
        }
        ok_c = kklt_ok and bool(B_p > 0)
        if l2 != 0:
            B_spv = bf * spv_r_arb(xv, yv)
            spv_rel_err = abs(B_p - B_spv) / B_p
            entry["spv_rel_err"] = arb_enclosure(spv_rel_err, 80, 12)
            ok_c = ok_c and bool(spv_rel_err < flint.arb("1e-80"))
        else:
            # At Lambda_to = 0, compare with smooth limit y -> 1 + 1e-30
            B_spv_lim = bf * spv_r_arb(xv, flint.arb(1) + flint.arb("1e-30"))
            spv_lim_err = abs(B_p - B_spv_lim) / B_p
            entry["spv_y1_limit_rel_err"] = arb_enclosure(spv_lim_err, 80, 12)
            ok_c = ok_c and bool(spv_lim_err < flint.arb("1e-25"))
        if l2 > 0:
            up = cdl_parke_bounce_arb(l2, l1, tauv)
            S2 = flint.arb(24) * pi**2 / l2
            db_err = abs((up["B"] - B_p) - (S2 - S1)) / (S2 - S1)
            entry["B_up"] = arb_enclosure(up["B"], 80, 18)
            entry["detailed_balance_rel_err"] = arb_enclosure(db_err, 80, 12)
            ok_c = ok_c and bool(db_err < flint.arb("1e-80"))
        entry["passed"] = bool(ok_c)
        arb_all_ok = arb_all_ok and ok_c
        arb_results.append(entry)

    # Also test non-BPS quenching at Minkowski y=-1 (tau = sqrt(4/3 * dL) -> x = 1)
    # Check x = 0.99 gives huge enhancement r(0.99, -1) = 10000
    r_q = spv_r_arb(flint.arb("0.99"), flint.arb(-1) + flint.arb("1e-30"))
    quench_ok = bool(abs(r_q - flint.arb(10000)) < flint.arb("1e-18"))
    # Verify exact large-Lambda factor sqrt(2)*(xy)^{-3/2} numerically (SPV Eq. (42))
    y_big = flint.arb("1e24")
    x_test = flint.arb("0.3")
    lead_num = spv_r_arb(x_test, y_big) * (x_test * y_big) ** (flint.arb(3) / flint.arb(2))
    lead_err = abs(lead_num - flint.arb(2).sqrt())
    large_y_num_ok = bool(lead_err < flint.arb("1e-10"))
    flint.ctx.dps = old_dps

    # SPV Eq. (43) matches exact limit to ratio == 1 (visually verified on hep-th/0601162v2 p. 10)
    sym_ok = bool(
        lim_flat == 1
        and all(mink_checks)
        and sp.simplify(lead_y - sp.sqrt(2)) == 0
        and sp.simplify(large_L_ratio - 1) == 0
        and invR2_ok
        and bps_ok
    )
    all_ok = bool(sym_ok and arb_all_ok and quench_ok and large_y_num_ok)
    return {
        "flat_space_limit_eq_1": bool(lim_flat == 1),
        "minkowski_quenching_1_over_1_minus_x_sq": bool(all(mink_checks)),
        "large_y_coeff_sqrt2": bool(sp.simplify(lead_y - sp.sqrt(2)) == 0),
        "large_y_num_err": arb_enclosure(lead_err, 80, 12),
        "exact_over_SPV_eq43_factor": str(sp.simplify(large_L_ratio)),
        "SPV_eq43_exact_match": bool(sp.simplify(large_L_ratio - 1) == 0),
        "thin_wall_radius_consistency": bool(invR2_ok),
        "bps_x_n1_equals_3_over_4_no_quenching": bool(bps_ok),
        "non_bps_quenching_r_at_x099": arb_enclosure(r_q, 80, 16),
        "arb_80dps_cdl_cases": arb_results,
        "analytic": bool(sym_ok),
        "all_passed": bool(all_ok),
    }


def main() -> None:
    enforce_assertions_active()
    t2_airy = _check_minisuperspace_airy()
    t2_cdl = _check_cdl_identities()
    all_passed = bool(t2_airy["all_passed"] and t2_cdl["all_passed"])
    out = {
        "theorem": "Theorem 2: Exact 1D WDW Airy State Proposals (HH vs LV) and Thin-Wall CDL Bounce Geometry",
        "minisuperspace_airy": t2_airy,
        "cdl_thin_wall_geometry": t2_cdl,
        "all_passed": all_passed,
    }
    res_dir = SCRIPT_DIR.parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "theorem2_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"THEOREM2_PASS={all_passed} -> {out_path.name}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
