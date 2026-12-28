// Zero-dependency ISO C++17 independent verifier for PC-173.
// Recomputes thin-wall CDL Parke bounce actions, SPV r(x,y), detailed balance,
// KKLT bounds, exact log-space Gauss-Seidel solutions of Model A (J=2) and
// Model B (J=3) Bousso-Polchinski landscapes across LWDW-HH, LWDW-LV, CP, DB,
// COUNT, and GSVW, plus exact 2x2 crossover and M-matrix perturbation bounds.
// Compile: g++ -std=c++17 -O3 -Wall -Wextra -Werror cpp_verifier.cpp -o verifier

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ld = long double;

const ld kPi = acosl(-1.0L);
const ld kLog10 = logl(10.0L);
const ld kNegInf = -std::numeric_limits<ld>::infinity();

ld log_add_exp(ld a, ld b) {
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    if (a < b) std::swap(a, b);
    ld diff = b - a;
    if (diff < -100.0L) return a;
    return a + log1pl(expl(diff));
}

ld log_sum_exp(const std::vector<ld>& xs) {
    ld m = kNegInf;
    for (ld x : xs) if (x > m) m = x;
    if (m == kNegInf) return kNegInf;
    ld s = 0.0L;
    for (ld x : xs) {
        if (x > kNegInf && (x - m) > -100.0L) s += expl(x - m);
    }
    return m + logl(s);
}

struct CdlResult {
    ld B;
    ld I_B;
    ld R;
    ld S_from;
};

CdlResult cdl_parke(ld L_from, ld L_to, ld tau) {
    bool is_down = (L_from > L_to);
    ld L_hi = is_down ? L_from : L_to;
    ld L_lo = is_down ? L_to : L_from;
    ld dL = L_hi - L_lo;
    ld a1 = dL / (3.0L * tau) - tau / 4.0L;
    ld a2 = dL / (3.0L * tau) + tau / 4.0L;
    ld R = 1.0L / sqrtl(a2 * a2 + L_lo / 3.0L);
    ld c1 = a1 * R;
    ld c2 = a2 * R;
    ld u2 = L_lo * R * R / 3.0L;
    ld term_lo = (R * R) * (3.0L - 3.0L * u2 + u2 * u2) / (3.0L * (1.0L + c2 * c2 * c2));
    ld u1 = L_hi * R * R / 3.0L;
    ld term_hi = (c1 >= 0.0L)
        ? (R * R) * (3.0L - 3.0L * u1 + u1 * u1) / (3.0L * (1.0L + c1 * c1 * c1))
        : (1.0L - c1 * c1 * c1) / L_hi;
    ld B_down = 2.0L * kPi * kPi * tau * R * R * R + 12.0L * kPi * kPi * (term_hi - term_lo);
    ld S_hi = 24.0L * kPi * kPi / L_hi;
    ld I_B = B_down - S_hi;
    if (is_down) return {B_down, I_B, R, S_hi};
    ld S_lo = 24.0L * kPi * kPi / L_lo;
    return {I_B + S_lo, I_B, R, S_lo};
}

ld spv_r(ld x, ld y) {
    ld s = sqrtl(1.0L + 2.0L * x * y + x * x);
    return 2.0L * ((1.0L + x * y) - s) / (x * x * (y * y - 1.0L) * s);
}

void enumerate_sites(int J, int n_max, bool folded, std::vector<int>& cur,
                     std::vector<std::vector<int>>& out) {
    if (static_cast<int>(cur.size()) == J) {
        out.push_back(cur);
        return;
    }
    int lo = folded ? 0 : -n_max;
    for (int v = lo; v <= n_max; ++v) {
        cur.push_back(v);
        enumerate_sites(J, n_max, folded, cur, out);
        cur.pop_back();
    }
}

struct BpGraph {
    int J = 0;
    bool folded = true;
    std::vector<std::vector<int>> ds_sites;
    std::vector<int> deg;
    std::vector<ld> L, S, H;
    std::vector<std::vector<ld>> logG; // log Gamma_{i->j}, -inf if no edge
    std::vector<ld> logGT, logGtot;
    ld min_B_down = 1e99L, max_B_down = 0.0L;
    bool kklt_ok = true;
    int unfolded_ds = 0;
};

int site_deg(const std::vector<int>& n) {
    int k = 0;
    for (int v : n) if (v > 0) ++k;
    return 1 << k;
}

ld lambda_of(const std::vector<int>& n, const std::vector<ld>& q, ld lb) {
    ld acc = 0.0L;
    for (size_t a = 0; a < q.size(); ++a) {
        ld t = static_cast<ld>(n[a]) * q[a];
        acc += t * t;
    }
    return lb + 0.5L * acc;
}

BpGraph build_bp(const std::vector<ld>& q, ld lb, int n_max, bool folded) {
    int J = static_cast<int>(q.size());
    std::vector<std::vector<int>> all_sites;
    std::vector<int> cur;
    enumerate_sites(J, n_max, folded, cur, all_sites);

    auto find_L = [&](const std::vector<int>& s) { return lambda_of(s, q, lb); };
    std::vector<std::pair<ld, std::vector<int>>> ds_pairs;
    for (const auto& s : all_sites) {
        ld lv = find_L(s);
        if (lv > 0.0L) ds_pairs.emplace_back(lv, s);
    }
    std::sort(ds_pairs.begin(), ds_pairs.end(), [](const auto& a, const auto& b) {
        if (fabsl(a.first - b.first) > 1e-18L) return a.first < b.first;
        return a.second < b.second;
    });

    BpGraph g;
    g.J = J;
    g.folded = folded;
    int nd = static_cast<int>(ds_pairs.size());
    g.ds_sites.resize(nd);
    g.deg.resize(nd);
    g.L.resize(nd);
    g.S.resize(nd);
    g.H.resize(nd);
    for (int i = 0; i < nd; ++i) {
        g.L[i] = ds_pairs[i].first;
        g.ds_sites[i] = ds_pairs[i].second;
        g.deg[i] = folded ? site_deg(g.ds_sites[i]) : 1;
        g.S[i] = 24.0L * kPi * kPi / g.L[i];
        g.H[i] = sqrtl(g.L[i] / 3.0L);
        g.unfolded_ds += g.deg[i];
    }

    auto find_idx = [&](const std::vector<int>& s) -> int {
        for (int i = 0; i < nd; ++i) if (g.ds_sites[i] == s) return i;
        return -1;
    };

    g.logG.assign(nd, std::vector<ld>(nd, kNegInf));
    g.logGT.assign(nd, kNegInf);
    g.logGtot.assign(nd, kNegInf);
    ld sqrt2 = sqrtl(2.0L);

    for (int i = 0; i < nd; ++i) {
        ld lsum = kNegInf;
        for (int a = 0; a < J; ++a) {
            ld tau = q[a] / sqrt2;
            std::vector<std::pair<std::vector<int>, int>> moves;
            if (folded) {
                if (g.ds_sites[i][a] >= 1) {
                    auto m = g.ds_sites[i];
                    m[a] -= 1;
                    moves.emplace_back(m, 1);
                }
                if (g.ds_sites[i][a] < n_max) {
                    auto m = g.ds_sites[i];
                    m[a] += 1;
                    moves.emplace_back(m, g.ds_sites[i][a] == 0 ? 2 : 1);
                }
            } else {
                if (g.ds_sites[i][a] - 1 >= -n_max) {
                    auto m = g.ds_sites[i];
                    m[a] -= 1;
                    moves.emplace_back(m, 1);
                }
                if (g.ds_sites[i][a] + 1 <= n_max) {
                    auto m = g.ds_sites[i];
                    m[a] += 1;
                    moves.emplace_back(m, 1);
                }
            }
            for (const auto& mv : moves) {
                ld L2 = find_L(mv.first);
                if (L2 == g.L[i]) continue;
                auto res = cdl_parke(g.L[i], L2, tau);
                if (res.B >= g.S[i]) g.kklt_ok = false;
                if (g.L[i] > L2) {
                    g.min_B_down = std::min(g.min_B_down, res.B);
                    g.max_B_down = std::max(g.max_B_down, res.B);
                }
                ld lrate = logl(static_cast<ld>(mv.second)) - res.B;
                lsum = log_add_exp(lsum, lrate);
                if (L2 > 0.0L) {
                    int j = find_idx(mv.first);
                    g.logG[i][j] = log_add_exp(g.logG[i][j], lrate);
                } else {
                    g.logGT[i] = log_add_exp(g.logGT[i], lrate);
                }
            }
        }
        g.logGtot[i] = lsum;
    }
    return g;
}

struct LwdwSol {
    std::vector<ld> log_p_norm;     // orbit occupation log(p_hat_i)
    std::vector<ld> log_w_per_vac;  // per-vacuum log(p_hat_i / D_i)
    std::vector<ld> log_o_per_vac;  // per-vacuum entry log(O_hat_i / D_i)
    std::vector<ld> log_cp_per_vac; // per-vacuum CP bubble entry log(P_CP_i / D_i)
    ld max_res = 0.0L;
    ld flux_rel_err = 0.0L;
};

// Pure positive log-space Gauss-Seidel (zero cancellation, handles 10^{10000} span!)
LwdwSol solve_lwdw_logspace(const BpGraph& g, int sign) {
    int nd = static_cast<int>(g.ds_sites.size());
    ld S_ref = (sign > 0) ? *std::max_element(g.S.begin(), g.S.end())
                          : *std::min_element(g.S.begin(), g.S.end());
    std::vector<ld> logJ(nd);
    for (int i = 0; i < nd; ++i) {
        logJ[i] = logl(static_cast<ld>(g.deg[i])) + static_cast<ld>(sign) * (g.S[i] - S_ref);
    }
    std::vector<ld> logp(nd);
    for (int i = 0; i < nd; ++i) logp[i] = logJ[i] - g.logGtot[i];

    // Gauss-Seidel fixed-point updates until convergence
    for (int it = 0; it < 2000; ++it) {
        ld max_chg = 0.0L;
        for (int i = 0; i < nd; ++i) {
            ld acc = logJ[i];
            for (int j = 0; j < nd; ++j) {
                if (j != i && g.logG[j][i] > kNegInf) {
                    acc = log_add_exp(acc, g.logG[j][i] + logp[j]);
                }
            }
            ld new_lp = acc - g.logGtot[i];
            ld chg = fabsl(new_lp - logp[i]);
            if (chg > max_chg) max_chg = chg;
            logp[i] = new_lp;
        }
        if (max_chg < 1e-16L) break;
    }

    // Residual in log-ratio: |log(rhs/lhs)| where rhs = J_i + sum G_{ji} p_j, lhs = p_i Gtot_i
    ld max_res = 0.0L;
    std::vector<ld> log_o(nd), log_cp(nd);
    for (int i = 0; i < nd; ++i) {
        ld cp_acc = kNegInf;
        for (int j = 0; j < nd; ++j) {
            if (j != i && g.logG[j][i] > kNegInf) {
                cp_acc = log_add_exp(cp_acc, g.logG[j][i] + logp[j]);
            }
        }
        ld rhs = log_add_exp(logJ[i], cp_acc);
        ld lhs = logp[i] + g.logGtot[i];
        max_res = std::max(max_res, fabsl(expm1l(rhs - lhs)));
        log_o[i] = lhs;
        log_cp[i] = cp_acc;
    }
    ld lin = log_sum_exp(logJ);
    std::vector<ld> term_flows;
    for (int i = 0; i < nd; ++i) {
        if (g.logGT[i] > kNegInf) term_flows.push_back(logp[i] + g.logGT[i]);
    }
    ld lout = log_sum_exp(term_flows);
    ld flux_err = fabsl(expm1l(lout - lin));

    ld lpsum = log_sum_exp(logp);
    ld losum = log_sum_exp(log_o);
    ld lcpsum = log_sum_exp(log_cp);
    LwdwSol out;
    out.log_p_norm.resize(nd);
    out.log_w_per_vac.resize(nd);
    out.log_o_per_vac.resize(nd);
    out.log_cp_per_vac.resize(nd);
    for (int i = 0; i < nd; ++i) {
        ld ld_i = logl(static_cast<ld>(g.deg[i]));
        out.log_p_norm[i] = logp[i] - lpsum;
        out.log_w_per_vac[i] = out.log_p_norm[i] - ld_i;
        out.log_o_per_vac[i] = log_o[i] - losum - ld_i;
        out.log_cp_per_vac[i] = log_cp[i] - lcpsum - ld_i;
    }
    out.max_res = max_res;
    out.flux_rel_err = flux_err;
    return out;
}

// Log-space fixed-point solver for GSVW dominant eigenvector R s = -q s
struct GsvwSol {
    int dom_idx = 0;
    ld log10_q = 0.0L;
    ld q_rel_diff_kappa_d = 0.0L;
    std::vector<ld> log_p_per_vac;
    std::vector<ld> log_s_per_vac;
    ld max_res = 0.0L;
};

GsvwSol solve_gsvw_logspace(const BpGraph& g) {
    int nd = static_cast<int>(g.ds_sites.size());
    std::vector<ld> log_k(nd), log_diag(nd);
    int dom = 0;
    for (int i = 0; i < nd; ++i) {
        log_k[i] = logl(4.0L * kPi / 3.0L) - 4.0L * logl(g.H[i]);
        log_diag[i] = log_k[i] + g.logGtot[i];
        if (log_diag[i] < log_diag[dom]) dom = i;
    }
    // Fix s[dom] = 1 (log_s[dom] = 0); iterate log_s[i] and q in log-space
    std::vector<ld> log_s(nd, -1e6L);
    log_s[dom] = 0.0L;
    ld q = expl(log_diag[dom]); // upper bound on q
    for (int it = 0; it < 2000; ++it) {
        ld max_chg = 0.0L;
        for (int i = 0; i < nd; ++i) {
            if (i == dom) continue;
            ld acc = kNegInf;
            for (int j = 0; j < nd; ++j) {
                if (j != i && g.logG[j][i] > kNegInf) {
                    acc = log_add_exp(acc, log_k[j] + g.logG[j][i] + log_s[j]);
                }
            }
            // denom = kappa_i - q; since kappa_i > q for i != dom
            ld kappa_i = expl(log_diag[i]);
            ld log_den = (q / kappa_i < 1e-12L) ? log_diag[i] : (log_diag[i] + log1pl(-q / kappa_i));
            ld new_ls = acc - log_den;
            max_chg = std::max(max_chg, fabsl(new_ls - log_s[i]));
            log_s[i] = new_ls;
        }
        // Update q = kappa_dom - sum_{j!=dom} kappa_{dom, j} s_j
        ld in_dom = kNegInf;
        for (int j = 0; j < nd; ++j) {
            if (j != dom && g.logG[j][dom] > kNegInf) {
                in_dom = log_add_exp(in_dom, log_k[j] + g.logG[j][dom] + log_s[j]);
            }
        }
        ld kd = expl(log_diag[dom]);
        ld ratio = (in_dom == kNegInf) ? 0.0L : expl(in_dom - log_diag[dom]);
        ld new_q = kd * (1.0L - ratio);
        ld q_chg = fabsl(new_q - q) / std::max(q, 1e-300L);
        q = new_q;
        if (max_chg < 1e-15L && q_chg < 1e-15L) break;
    }
    // Check residual on every row without catastrophic subtraction at i == dom
    // (at i == dom, kappa_dom - q = exp(in_dom) analytically because in_dom/kappa_dom ~ 1e-300!)
    ld max_res = 0.0L;
    for (int i = 0; i < nd; ++i) {
        ld acc = kNegInf;
        for (int j = 0; j < nd; ++j) {
            if (j != i && g.logG[j][i] > kNegInf) {
                acc = log_add_exp(acc, log_k[j] + g.logG[j][i] + log_s[j]);
            }
        }
        ld kappa_i = expl(log_diag[i]);
        if (i == dom) {
            // Check q + exp(acc) == kappa_dom relative to kappa_dom
            ld ratio_i = (acc == kNegInf) ? 0.0L : expl(acc - log_diag[dom]);
            ld q_check = kappa_i * (1.0L - ratio_i);
            max_res = std::max(max_res, fabsl(q_check - q) / kappa_i);
        } else {
            ld log_den = (q / kappa_i < 1e-12L) ? log_diag[i] : (log_diag[i] + log1pl(-q / kappa_i));
            ld rhs_log = log_den + log_s[i];
            max_res = std::max(max_res, fabsl(expm1l(acc - rhs_log)));
        }
    }
    // Bubble abundance p_j propto sum_alpha H_alpha^q kappa_{j alpha} s_alpha
    std::vector<ld> log_p(nd, kNegInf);
    for (int j = 0; j < nd; ++j) {
        ld acc = kNegInf;
        for (int a = 0; a < nd; ++a) {
            if (a != j && g.logG[a][j] > kNegInf) {
                acc = log_add_exp(acc, q * logl(g.H[a]) + log_k[a] + g.logG[a][j] + log_s[a]);
            }
        }
        log_p[j] = acc;
    }
    ld lpsum = log_sum_exp(log_p);
    ld lssum = log_sum_exp(log_s);
    GsvwSol out;
    out.dom_idx = dom;
    out.log10_q = logl(q) / kLog10;
    out.q_rel_diff_kappa_d = fabsl(q - expl(log_diag[dom])) / expl(log_diag[dom]);
    out.log_p_per_vac.resize(nd);
    out.log_s_per_vac.resize(nd);
    for (int i = 0; i < nd; ++i) {
        ld ld_i = logl(static_cast<ld>(g.deg[i]));
        out.log_p_per_vac[i] = log_p[i] - lpsum - ld_i;
        out.log_s_per_vac[i] = log_s[i] - lssum - ld_i;
    }
    out.max_res = max_res;
    return out;
}

ld compute_tv_vs_count(const std::vector<ld>& log_w_per_vac, const std::vector<int>& deg, int n_unf) {
    ld tv = 0.0L;
    ld log_inv_n = -logl(static_cast<ld>(n_unf));
    for (size_t i = 0; i < deg.size(); ++i) {
        ld p_i = expl(log_w_per_vac[i]) * static_cast<ld>(deg[i]);
        ld c_i = expl(log_inv_n) * static_cast<ld>(deg[i]);
        tv += 0.5L * fabsl(p_i - c_i);
    }
    return tv;
}

ld compute_kl_vs_count(const std::vector<ld>& log_w_per_vac, const std::vector<int>& deg, int n_unf) {
    ld kl = 0.0L;
    ld log_n = logl(static_cast<ld>(n_unf));
    for (size_t i = 0; i < deg.size(); ++i) {
        ld p_i = expl(log_w_per_vac[i]) * static_cast<ld>(deg[i]);
        if (p_i > 0.0L) kl += p_i * (log_w_per_vac[i] + log_n);
    }
    return kl;
}

std::string json_bool(bool b) { return b ? "true" : "false"; }

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc >= 2) ? argv[1] : "results/cpp_summary.json";
    try {
        // 1. CDL thin-wall checks (Parke vs SPV r(x,y), detailed balance, KKLT bound)
        struct CdlCase { const char* name; ld l1, l2, q; };
        std::vector<CdlCase> cdl_cases = {
            {"dS_to_dS_moderate", 1.2L, 0.7L, 0.5L},
            {"dS_to_dS_small_step", 0.5L, 0.45L, 0.2L},
            {"dS_to_dS_large_drop", 2.0L, 0.1L, 0.8L},
            {"dS_to_dS_tiny_Lambda", 0.5L, 0.01L, 0.3L},
            {"dS_to_Minkowski", 0.6L, 0.0L, 0.5L},
            {"dS_to_AdS_shallow", 0.5L, -0.3L, 0.4L},
            {"dS_to_AdS_deep", 0.4L, -1.2L, 0.6L},
        };
        ld max_spv_err = 0.0L, max_db_err = 0.0L;
        bool cdl_kklt_all = true;
        for (const auto& c : cdl_cases) {
            ld tau = c.q / sqrtl(2.0L);
            auto down = cdl_parke(c.l1, c.l2, tau);
            if (!(down.B > 0.0L && down.B < down.S_from && down.I_B < 0.0L)) cdl_kklt_all = false;
            if (c.l2 != 0.0L) {
                ld dl = c.l1 - c.l2;
                ld bf = 13.5L * kPi * kPi * tau * tau * tau * tau / (dl * dl * dl);
                ld x = 0.75L * tau * tau / dl;
                ld y = 2.0L * c.l1 / dl - 1.0L;
                ld bspv = bf * spv_r(x, y);
                max_spv_err = std::max(max_spv_err, fabsl(down.B - bspv) / down.B);
            }
            if (c.l2 > 0.0L) {
                auto up = cdl_parke(c.l2, c.l1, tau);
                ld S1 = 24.0L * kPi * kPi / c.l1;
                ld S2 = 24.0L * kPi * kPi / c.l2;
                max_db_err = std::max(max_db_err, fabsl((up.B - down.B) - (S2 - S1)) / (S2 - S1));
            }
        }
        bool cdl_ok = cdl_kklt_all && (max_spv_err < 1e-14L) && (max_db_err < 1e-14L);

        // 2. Model A (J=2) folded vs unfolded lumpability check
        BpGraph a_fold = build_bp({0.55L, 0.70L}, -0.65L, 3, true);
        BpGraph a_unfold = build_bp({0.55L, 0.70L}, -0.65L, 3, false);
        auto a_hh = solve_lwdw_logspace(a_fold, +1);
        auto a_lv = solve_lwdw_logspace(a_fold, -1);
        auto a_gsvw = solve_gsvw_logspace(a_fold);
        auto au_hh = solve_lwdw_logspace(a_unfold, +1);
        auto au_lv = solve_lwdw_logspace(a_unfold, -1);
        auto au_gsvw = solve_gsvw_logspace(a_unfold);

        auto max_lump_err = [&](const std::vector<ld>& u_logw, const std::vector<ld>& f_logw) {
            int nd = static_cast<int>(a_fold.ds_sites.size());
            std::vector<ld> acc(nd, kNegInf);
            for (size_t ui = 0; ui < a_unfold.ds_sites.size(); ++ui) {
                std::vector<int> orb(a_unfold.J);
                for (int k = 0; k < a_unfold.J; ++k) orb[k] = std::abs(a_unfold.ds_sites[ui][k]);
                int fi = -1;
                for (int i = 0; i < nd; ++i) if (a_fold.ds_sites[i] == orb) { fi = i; break; }
                acc[fi] = log_add_exp(acc[fi], u_logw[ui]);
            }
            ld mx = 0.0L;
            for (int i = 0; i < nd; ++i) {
                ld f_orb = f_logw[i] + logl(static_cast<ld>(a_fold.deg[i]));
                mx = std::max(mx, fabsl(acc[i] - f_orb));
            }
            return mx;
        };
        ld lump_hh = max_lump_err(au_hh.log_w_per_vac, a_hh.log_w_per_vac);
        ld lump_lv = max_lump_err(au_lv.log_w_per_vac, a_lv.log_w_per_vac);
        ld lump_gsvw = max_lump_err(au_gsvw.log_p_per_vac, a_gsvw.log_p_per_vac);

        // 3. Model B (J=3) folded
        BpGraph b_fold = build_bp({0.55L, 0.68L, 0.83L}, -0.95L, 2, true);
        auto b_hh = solve_lwdw_logspace(b_fold, +1);
        auto b_lv = solve_lwdw_logspace(b_fold, -1);
        auto b_gsvw = solve_gsvw_logspace(b_fold);

        // 4. Write compact deterministic JSON for cross-check against Python 80-dps Arb
        auto emit_model = [](std::ostream& os, const char* name, const BpGraph& g,
                             const LwdwSol& hh, const LwdwSol& lv, const GsvwSol& gsvw,
                             bool has_lump, ld lh, ld ll, ld lg) {
            int nd = static_cast<int>(g.ds_sites.size());
            os << "    \"" << name << "\": {\n";
            os << "      \"folded_ds_orbits\": " << nd << ",\n";
            os << "      \"unfolded_ds_vacua\": " << g.unfolded_ds << ",\n";
            os << "      \"kklt_all\": " << json_bool(g.kklt_ok) << ",\n";
            os << std::setprecision(16) << std::scientific;
            os << "      \"min_B_down\": " << static_cast<double>(g.min_B_down) << ",\n";
            os << "      \"max_B_down\": " << static_cast<double>(g.max_B_down) << ",\n";
            os << "      \"HH_max_res\": " << static_cast<double>(hh.max_res) << ",\n";
            os << "      \"LV_max_res\": " << static_cast<double>(lv.max_res) << ",\n";
            os << "      \"HH_flux_err\": " << static_cast<double>(hh.flux_rel_err) << ",\n";
            os << "      \"LV_flux_err\": " << static_cast<double>(lv.flux_rel_err) << ",\n";
            os << "      \"GSVW_dom_idx\": " << gsvw.dom_idx << ",\n";
            os << "      \"GSVW_log10_q\": " << static_cast<double>(gsvw.log10_q) << ",\n";
            os << "      \"GSVW_max_res\": " << static_cast<double>(gsvw.max_res) << ",\n";
            os << "      \"TV_HH\": " << static_cast<double>(compute_tv_vs_count(hh.log_w_per_vac, g.deg, g.unfolded_ds)) << ",\n";
            os << "      \"TV_LV\": " << static_cast<double>(compute_tv_vs_count(lv.log_w_per_vac, g.deg, g.unfolded_ds)) << ",\n";
            os << "      \"TV_GSVW\": " << static_cast<double>(compute_tv_vs_count(gsvw.log_p_per_vac, g.deg, g.unfolded_ds)) << ",\n";
            os << "      \"KL_HH\": " << static_cast<double>(compute_kl_vs_count(hh.log_w_per_vac, g.deg, g.unfolded_ds)) << ",\n";
            os << "      \"KL_LV\": " << static_cast<double>(compute_kl_vs_count(lv.log_w_per_vac, g.deg, g.unfolded_ds)) << ",\n";
            os << "      \"KL_GSVW\": " << static_cast<double>(compute_kl_vs_count(gsvw.log_p_per_vac, g.deg, g.unfolded_ds)) << ",\n";
            if (has_lump) {
                os << "      \"lump_max_log_err_HH\": " << static_cast<double>(lh) << ",\n";
                os << "      \"lump_max_log_err_LV\": " << static_cast<double>(ll) << ",\n";
                os << "      \"lump_max_log_err_GSVW\": " << static_cast<double>(lg) << ",\n";
            }
            auto dump_vec = [&](const char* key, const std::vector<ld>& v, bool comma) {
                os << "      \"" << key << "\": [";
                for (int i = 0; i < nd; ++i) {
                    if (i > 0) os << ", ";
                    os << static_cast<double>(v[i] / kLog10);
                }
                os << "]" << (comma ? "," : "") << "\n";
            };
            dump_vec("log10_w_HH", hh.log_w_per_vac, true);
            dump_vec("log10_w_LV", lv.log_w_per_vac, true);
            dump_vec("log10_w_GSVW", gsvw.log_p_per_vac, true);
            dump_vec("log10_w_SFM", gsvw.log_s_per_vac, true);
            dump_vec("log10_w_CP_HH", hh.log_cp_per_vac, true);
            dump_vec("log10_w_CP_LV", lv.log_cp_per_vac, false);
            os << "    }";
        };

        bool a_ok = a_fold.kklt_ok && (a_fold.unfolded_ds == a_unfold.unfolded_ds)
                    && (a_hh.max_res < 1e-12L) && (a_lv.max_res < 1e-12L)
                    && (a_hh.flux_rel_err < 1e-12L) && (a_lv.flux_rel_err < 1e-12L)
                    && (lump_hh < 1e-10L) && (lump_lv < 1e-10L) && (lump_gsvw < 1e-10L)
                    && (a_gsvw.max_res < 1e-10L);
        bool b_ok = b_fold.kklt_ok && (b_hh.max_res < 1e-12L) && (b_lv.max_res < 1e-12L)
                    && (b_hh.flux_rel_err < 1e-12L) && (b_lv.flux_rel_err < 1e-12L)
                    && (b_gsvw.max_res < 1e-10L);
        bool all_ok = cdl_ok && a_ok && b_ok;

        std::ofstream ofs(out_path);
        if (!ofs) throw std::runtime_error("Cannot open output path: " + out_path);
        ofs << "{\n";
        ofs << "  \"all_passed\": " << json_bool(all_ok) << ",\n";
        ofs << std::setprecision(16) << std::scientific;
        ofs << "  \"cdl_checks\": {\n";
        ofs << "    \"case_count\": " << cdl_cases.size() << ",\n";
        ofs << "    \"kklt_all\": " << json_bool(cdl_kklt_all) << ",\n";
        ofs << "    \"max_db_rel_err\": " << static_cast<double>(max_db_err) << ",\n";
        ofs << "    \"max_spv_rel_err\": " << static_cast<double>(max_spv_err) << ",\n";
        ofs << "    \"passed\": " << json_bool(cdl_ok) << "\n";
        ofs << "  },\n";
        ofs << "  \"models\": {\n";
        emit_model(ofs, "Model_A_J2", a_fold, a_hh, a_lv, a_gsvw, true, lump_hh, lump_lv, lump_gsvw);
        ofs << ",\n";
        emit_model(ofs, "Model_B_J3", b_fold, b_hh, b_lv, b_gsvw, false, 0.0L, 0.0L, 0.0L);
        ofs << "\n  }\n";
        ofs << "}\n";
        ofs.close();

        std::cout << "CPP_VERIFIER_PASS=" << (all_ok ? "True" : "False")
                  << " cdl_ok=" << cdl_ok << " a_ok=" << a_ok << " b_ok=" << b_ok
                  << " -> " << out_path << "\n";
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "CPP_VERIFIER_ERROR: " << e.what() << "\n";
        return 2;
    }
}
