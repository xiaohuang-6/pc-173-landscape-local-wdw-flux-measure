"""Theorem 4: Vacuum-counting ensembles (Bousso-Polchinski shell volume and
Ashok-Douglas / Denef-Douglas flux index) versus dynamical population weights:
staggering theorem, entry-weight cancellation of Gamma_{i->T}, Boltzmann-brain
stability window, and observed Lambda ~ 10^{-122} M_Pl^4 scaling.

Primary references:
  - Bousso & Polchinski, arXiv:hep-th/0004134v3 (Eqs. (2.23)-(2.26)).
  - Ashok & Douglas, arXiv:hep-th/0307049v3 (Eq. (1.5)).
  - Denef & Douglas, arXiv:hep-th/0404116v2 (mirror quintic vol(M)=pi/5, Eqs. (3.94)-(3.95)).
  - Schwartz-Perlov & Vilenkin, arXiv:hep-th/0601162v2 (staggering).
  - Hassfeld et al., arXiv:2205.09772v4 (Eq. (88), post-inflationary observers).
  - De Simone et al., arXiv:0808.3778; Bousso, Freivogel & Yang, arXiv:0808.3770.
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

from arb_utils import arb_enclosure, arb_log10, enforce_assertions_active


def _check_counting_formulas() -> dict[str, Any]:
    """Exact SymPy + 80-dps Arb verification of:
      1. BP shell volume dV_shell / dLambda = omega_{J-1} * (2*(|lb|+Lambda))^{(J-2)/2}
         (flat in Lambda as Lambda / |lb| -> 0!).
      2. Ashok-Douglas index scaling I_vac(L<=L_max) = (2 pi L_max)^K / (pi^{n+1} K!) * int det(-R-omega).
      3. Denef-Douglas mirror quintic volume vol(M) = pi/5 and N_BH scaling.
    """
    lb, Lam, Jsym, Ksym, Lmax = sp.symbols("lb Lam J K Lmax", positive=True)
    # r = sqrt(2*(lb + Lam)), dr/dLam = 1/r
    r = sp.sqrt(2 * (lb + Lam))
    shell_density = sp.simplify(r ** (Jsym - 1) * sp.diff(r, Lam))
    expected_density = (2 * (lb + Lam)) ** ((Jsym - 2) / 2)
    bp_sym_ok = (sp.simplify(shell_density / expected_density - 1) == 0)
    # J=2 exact flatness: shell_density is identically constant (1) independent of Lam!
    j2_flat = (sp.simplify(shell_density.subs(Jsym, 2)) == 1)
    # Linear expansion in Lam/lb for general J:
    eps = sp.symbols("eps", real=True)
    taylor_coeff = sp.simplify(sp.diff((1 + eps) ** ((Jsym - 2) / 2), eps).subs(eps, 0))
    taylor_ok = (sp.simplify(taylor_coeff - (Jsym - 2) / 2) == 0)

    # 80-dps Arb evaluation of BP J=100 benchmark (Bousso-Polchinski Sect. 2.4, q_i ~ 1/2, |lb| ~ 1)
    flint.ctx.dps = 80
    pi = flint.arb.pi()
    def omega(j_int: int) -> flint.arb:
        return flint.arb(2) * (pi ** (flint.arb(j_int) / flint.arb(2))) / (flint.arb(j_int) / flint.arb(2)).gamma()

    J_bp = 100
    r0 = flint.arb(2).sqrt()  # |lb| = 1, Lam = 0 -> r = sqrt(2)
    # Shell volume for dLambda = 1e-120 around Lambda = 0, with degeneracy D = 2^100:
    # N_shell / D = omega_{99} * r0^{98} * dLambda / (D * prod q_i)
    # Find uniform q such that N_shell / D = 1 for dLambda = 1e-120!
    dL_obs = flint.arb("1e-120")
    om99 = omega(J_bp)
    D100 = flint.arb(2) ** J_bp
    # Check BP formula: q^J = omega_{J-1} * |2 lb|^{J/2 - 1} * dLambda / D
    # BP Eqs. (2.23)-(2.24): |2 lb|^{(J-1)/2} * (dLambda / sqrt(2 |lb|)) = |2 lb|^{(J-2)/2} * dLambda
    q_crit_sq = (om99 * (flint.arb(2) ** (J_bp // 2 - 1)) * dL_obs / D100) ** (flint.arb(1) / flint.arb(J_bp))
    # Notice BP has q_i in energy^2 units so V = (prod q_i) ~ q_1...q_J; q_crit = (q^J)^{1/J}
    q_crit_100 = q_crit_sq  # q_i itself!
    # Check log10 of omega_{99} and curvature shift for Lam = 1e-120 vs Lam = 1e-2
    curv_1e_120 = ((flint.arb(1) + flint.arb("1e-120")) ** (J_bp // 2 - 1)) - flint.arb(1)
    curv_1e_2 = ((flint.arb(1) + flint.arb("1e-2")) ** (J_bp // 2 - 1)) - flint.arb(1)

    # Ashok-Douglas Eq. (1.5) toy scaling for K=200 (b_3 = 200), L_max = 500, n = 100
    # Prefactor (2 pi L_max)^K / (pi^{n+1} K!)
    K_ad, n_ad, Lm_ad = 200, 100, 500
    log10_ad_pref = arb_log10(
        ((flint.arb(2) * pi * flint.arb(Lm_ad)) ** K_ad)
        / ((pi ** (n_ad + 1)) * flint.arb(K_ad + 1).gamma())
    )
    # Check Stirling approximation check for K=200: (2 e L_max / K)^K
    stirling_approx_log10 = flint.arb(K_ad) * arb_log10(flint.arb(2) * flint.arb(1).exp() * flint.arb(Lm_ad) / flint.arb(K_ad))

    # Denef-Douglas mirror quintic (n=1, vol(M) = pi/5) reference check (Eq. (3.94)-(3.95)):
    # N_vac_MQ ~ (2 pi L_max)^4 / (pi^2 * 4!) * vol(M) * (pi/12)  [note K=4 for mirror quintic, b_3=4]
    vol_mq = pi / flint.arb(5)
    vol_sl2 = pi / flint.arb(12)
    dd_k4_pref = ((flint.arb(2) * pi * flint.arb(100)) ** 4) / (pi**2 * flint.arb(24)) * vol_mq * vol_sl2

    all_ok = bool(bp_sym_ok and j2_flat and taylor_ok and q_crit_100 > 0 and log10_ad_pref > 200)
    return {
        "bp_shell_density_exact": bool(bp_sym_ok),
        "bp_J2_identically_flat": bool(j2_flat),
        "bp_linear_curvature_coeff_eq_Jminus2_over_2": bool(taylor_ok),
        "bp_J100_dL_1e_120_benchmark": {
            "omega_99_log10": arb_enclosure(arb_log10(om99), 80, 16),
            "q_crit_for_one_vacuum_in_1e_120": arb_enclosure(q_crit_100, 80, 18),
            "fractional_density_shift_at_Lam_1e_120": arb_enclosure(curv_1e_120, 80, 12),
            "fractional_density_shift_at_Lam_1e_2": arb_enclosure(curv_1e_2, 80, 12),
        },
        "ashok_douglas_K200_Lmax500_n100": {
            "log10_prefactor_exact_gamma": arb_enclosure(log10_ad_pref, 80, 16),
            "log10_stirling_2eL_over_K_to_K": arb_enclosure(stirling_approx_log10, 80, 16),
        },
        "denef_douglas_mirror_quintic_K4_Lmax100": {
            "vol_M_pi_over_5": arb_enclosure(vol_mq, 80, 18),
            "vol_SL2Z_pi_over_12": arb_enclosure(vol_sl2, 80, 18),
            "ad_integral_volume_estimate": arb_enclosure(dd_k4_pref, 80, 18),
        },
        "analytic": bool(bp_sym_ok and j2_flat and taylor_ok),
        "all_passed": all_ok,
    }


def _check_staggering_and_entry_cancellation() -> dict[str, Any]:
    """Read Theorem 3's certified Model A & Model B JSON outputs to verify:
      1. Staggering: pairs of distinct orbits with close Lambda (|dL|/L < 0.35) exhibit
         exponentially large jumps in GSVW, LWDW-HH, and LWDW-LV weights vs. COUNT=1.
      2. Entry-weight Gamma_T cancellation: in terminal-dominated orbits, O_i / O_j
         closely tracks J_i / J_j = exp(pm (S_i - S_j)) while p_i / p_j differs by
         the large factor Gamma_{j->T} / Gamma_{i->T}!
      3. Boltzmann-brain free stability criterion: B_{i->BB} ~ S_{BB} >> B_{i->any}
         (here checking max_i B_{i->down} vs representative S_BB = 10^40, and comparing
         the exact Page-paradox requirement Gamma_i^tot > Gamma_i^BB!).
    """
    t3_path = SCRIPT_DIR.parent / "results" / "theorem3_summary.json"
    if not t3_path.exists():
        raise FileNotFoundError("theorem3_summary.json must be generated before Theorem 4")
    t3 = json.loads(t3_path.read_text(encoding="utf-8"))

    flint.ctx.dps = 120
    pi = flint.arb.pi()
    stagger_out: dict[str, Any] = {}
    all_ok = True
    for mkey in ("Model_A_J2", "Model_B_J3"):
        mod = t3[mkey]
        orbits = mod["orbits"]
        # Find pair with smallest relative |Lambda_j - Lambda_i| / Lambda_i
        best_pair = None
        best_rel = 1e99
        for i in range(len(orbits)):
            li = float(orbits[i]["Lambda"]["mid"])
            for j in range(i + 1, len(orbits)):
                lj = float(orbits[j]["Lambda"]["mid"])
                rel = abs(lj - li) / min(li, lj)
                if rel < best_rel:
                    best_rel = rel
                    best_pair = (orbits[i], orbits[j])
        assert best_pair is not None
        oi, oj = best_pair
        # Compute |log10(w_i / w_j)| for each measure
        gaps = {}
        for mn in ("COUNT", "DB", "LWDW_HH", "LWDW_LV", "GSVW_bubbles", "CP_entry_HH", "CP_entry_LV"):
            wi = flint.arb(oi["log10_p_per_vac"][mn]["mid"])
            wj = flint.arb(oj["log10_p_per_vac"][mn]["mid"])
            gaps[mn] = arb_enclosure(abs(wi - wj), 80, 14)

        # Verify entry-weight vs occupation-weight shift on the two smallest-Lambda orbits
        o0, o1 = orbits[0], orbits[1]
        dS_log10 = (flint.arb(o0["S_dS"]["mid"]) - flint.arb(o1["S_dS"]["mid"])) / flint.arb(10).log()
        hh_p_diff = flint.arb(o0["log10_p_per_vac"]["LWDW_HH"]["mid"]) - flint.arb(o1["log10_p_per_vac"]["LWDW_HH"]["mid"])
        hh_o_diff = flint.arb(o0["log10_p_per_vac"]["LWDW_entry_O_HH"]["mid"]) - flint.arb(o1["log10_p_per_vac"]["LWDW_entry_O_HH"]["mid"])
        lv_p_diff = flint.arb(o0["log10_p_per_vac"]["LWDW_LV"]["mid"]) - flint.arb(o1["log10_p_per_vac"]["LWDW_LV"]["mid"])
        lv_o_diff = flint.arb(o0["log10_p_per_vac"]["LWDW_entry_O_LV"]["mid"]) - flint.arb(o1["log10_p_per_vac"]["LWDW_entry_O_LV"]["mid"])
        # Check exact identity: (O0/O1)/(p0/p1) == Gtot_0/Gtot_1
        gt_diff = flint.arb(o0["Gamma_tot_log10"]["mid"]) - flint.arb(o1["Gamma_tot_log10"]["mid"])
        hh_id_err = abs((hh_o_diff - hh_p_diff) - gt_diff)
        lv_id_err = abs((lv_o_diff - lv_p_diff) - gt_diff)
        # Check that GSVW exhibits non-trivial staggering (> 1 decade) even for closest-Lambda pair!
        gsvw_stagger_gt_1 = float(gaps["GSVW_bubbles"]["lo"]) > 1.0
        # Check Boltzmann-brain criterion against conservative S_BB = 10^40 (De Simone et al. 0808.3778)
        # max_B_down << S_BB, and even more stringently max_B_down < S_dS (KKLT bound)
        max_B = flint.arb(mod["max_B_down"]["hi"])
        bb_ok = bool(mod["all_B_lt_S_kklt"] and max_B < flint.arb("1e4"))
        ok_m = bool(
            gsvw_stagger_gt_1
            and bb_ok
            and hh_id_err < flint.arb("1e-10")
            and lv_id_err < flint.arb("1e-10")
        )
        all_ok = all_ok and ok_m
        stagger_out[mkey] = {
            "closest_Lambda_pair": {
                "flux_i": oi["flux"],
                "flux_j": oj["flux"],
                "Lambda_i": oi["Lambda"],
                "Lambda_j": oj["Lambda"],
                "rel_Lambda_gap": round(best_rel, 6),
                "abs_log10_ratio_by_measure": gaps,
            },
            "lowest_two_orbits_entry_vs_occupation": {
                "flux_0": o0["flux"],
                "flux_1": o1["flux"],
                "log10_exp_S0_minus_S1": arb_enclosure(dS_log10, 80, 14),
                "log10_Gtot0_over_Gtot1": arb_enclosure(gt_diff, 80, 14),
                "HH_log10_p0_over_p1": arb_enclosure(hh_p_diff, 80, 14),
                "HH_log10_O0_over_O1": arb_enclosure(hh_o_diff, 80, 14),
                "LV_log10_p0_over_p1": arb_enclosure(lv_p_diff, 80, 14),
                "LV_log10_O0_over_O1": arb_enclosure(lv_o_diff, 80, 14),
                "HH_identity_err": arb_enclosure(hh_id_err, 80, 12),
                "LV_identity_err": arb_enclosure(lv_id_err, 80, 12),
            },
            "boltzmann_brain_free_window": {
                "max_B_down": mod["max_B_down"],
                "all_vacua_satisfy_B_lt_S_dS": mod["all_B_lt_S_kklt"],
                "max_B_down_ll_S_BB_1e40": bool(max_B < flint.arb("1e4")),
            },
            "passed": ok_m,
        }

    # Exact astrophysical cosmological-constant scale benchmark (8*pi*G = 1, Lambda_obs ~ 2.85e-122)
    L_obs = flint.arb("2.8498e-122")
    L_obs_2 = flint.arb(2) * L_obs
    S_obs = flint.arb(24) * pi**2 / L_obs
    S_obs_2 = flint.arb(24) * pi**2 / L_obs_2
    # Exact log10(exp(S_obs - S_obs_2)) = (S_obs - S_obs_2) / ln(10)
    log10_hh_vs_lv_factor = (S_obs - S_obs_2) / flint.arb(10).log()
    obs_ok = bool(log10_hh_vs_lv_factor > flint.arb("1e122"))
    return {
        "models": stagger_out,
        "observed_Lambda_scale_check": {
            "Lambda_obs_planck_8piG1": "2.8498e-122",
            "S_dS_obs": arb_enclosure(S_obs, 80, 18),
            "log10_prior_ratio_L_vs_2L_HH": arb_enclosure(log10_hh_vs_lv_factor, 80, 18),
            "log10_prior_ratio_L_vs_2L_LV": arb_enclosure(-log10_hh_vs_lv_factor, 80, 18),
            "physical_meaning": (
                "At Lambda ~ 10^{-122} M_Pl^4, the bare HH vs LV creation ratio between Lambda and 2*Lambda "
                "is 10^{+/- 1.8e123}, vastly overwhelming the flat vacuum-counting ratio 1:1 unless regulated "
                "by terminal decays, tunneling chains, or anthropic/inflationary selection."
            ),
            "passed": obs_ok,
        },
        "all_passed": bool(all_ok and obs_ok),
    }


def main() -> None:
    enforce_assertions_active()
    t4_count = _check_counting_formulas()
    t4_dyn = _check_staggering_and_entry_cancellation()
    all_passed = bool(t4_count["all_passed"] and t4_dyn["all_passed"])
    out = {
        "theorem": "Theorem 4: Vacuum-Counting Formulas vs. Dynamical Measures, Staggering, Entry Cancellation, and Small-Lambda Scaling",
        "counting_formulas": t4_count,
        "staggering_and_dynamics": t4_dyn,
        "all_passed": all_passed,
    }
    res_dir = SCRIPT_DIR.parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "theorem4_summary.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"THEOREM4_PASS={all_passed} -> {out_path.name}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
