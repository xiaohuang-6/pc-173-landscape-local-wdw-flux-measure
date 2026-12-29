# PC-173 — A Local Wheeler–DeWitt and Thin-Wall Tunneling Measure on Bousso–Polchinski Flux Landscapes

**Status:** Partial result for [PC-173 (`PC-000173`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-173) — *A prior probability measure for vacuum selection in the string landscape*.

This repository derives exact algebraic, minisuperspace, thin-wall Coleman–De Luccia (CDL), multi-flux numerical, and *a posteriori* error-bound theorems connecting vacuum-counting ensembles (`arXiv:hep-th/0303194v4`, `hep-th/0307049v3`, `hep-th/0404116v2`, `hep-th/0004134v3`) to dynamical population weights from stated cosmological boundary proposals (`arXiv:2205.09772v4`, `hep-th/0509184`, `hep-th/0601162v2`, `hep-th/0605263`, `0808.3770`, `0808.3778`).

It does **not** derive the microscopic UV-complete Hamiltonian $H$ or source vector $\chi$ of full string theory, nor does it select between Hartle–Hawking and Linde/Vilenkin boundary proposals from first principles.

## Contents

- [`proof.md`](proof.md) — Complete write-up of Theorems 1–5 (with explicit attribution of published results in Theorem 1), exact citations, and honest scope.
- [`log.md`](log.md) — Chronological engineering, debugging, and verification log.
- [`scripts/arb_utils.py`](scripts/arb_utils.py) — Outward-rounded 80-dps `python-flint` Arb enclosure helper (`mid - rad <= lo <= hi <= mid + rad`) and `exit 2` optimization-mode guard.
- [`scripts/theorem1_wdw_measures.py`](scripts/theorem1_wdw_measures.py) — Self-contained verification and attribution of published inhomogeneous Local WDW properties (`2205.09772v4` Sect. 5.2 & 6.1, `hep-th/0509184` App. B, `1210.7540v3` Sect. 3.5 & fn. 10, `hep-th/0605263` Eq. (2)): finite-$N$ current checks (`N=2..5`), `2205.09772v4` Sect. 2.2 prose-slip audit, $M$-matrix positivity/Neumann benchmark, and matrix reformulation `M = (I - eta) D` of the known LWDW/watcher/causal-patch relation.
- [`scripts/theorem2_minisuperspace_cdl.py`](scripts/theorem2_minisuperspace_cdl.py) — Exact $p=-1$ closed-FLRW WDW Airy solutions (HH vs. Vilenkin outgoing-only sign reversal), Parke thin-wall CDL vs. SPV $r(x,y)$, detailed balance, KKLT bound, and BPS non-quenching.
- [`scripts/theorem3_bp_landscape.py`](scripts/theorem3_bp_landscape.py) — Model A ($J=2$, 49 unfolded / 16 folded sites) and Model B ($J=3$, 125 unfolded / 27 folded sites) across 7 probability measures at high-dps Arb (`1100`/`1700` dps), $\mathbb{Z}_2^J$ equivariant lumpability proof, terminal-hierarchy crossover sweep, and $|n_a|\le N_{\max}$ lattice-cutoff dependence sweep (`Model A`: $N_{\max}=2\text{–}6$; `Model B`: $N_{\max}=2\text{–}5$; showing counting-distance metrics depend explicitly on the chosen cutoff).
- [`scripts/theorem4_counting_vs_dynamics.py`](scripts/theorem4_counting_vs_dynamics.py) — BP shell density, Ashok–Douglas/Denef–Douglas scaling, staggering, entry-weight $\Gamma_T$ cancellation, Boltzmann-brain window, and $\Lambda_{\rm obs}\approx 2.85\times 10^{-122}$ scaling.
- [`scripts/theorem5_stability_bounds.py`](scripts/theorem5_stability_bounds.py) — $\kappa$-free componentwise $J$-perturbation bound, $N$-independent sufficient weighted $M$-matrix $\Gamma$-perturbation bound, $\alpha$-independent fixed-network Matrix-Tree Theorem bound (symbolic $N=2,3$ + 64-corner Arb stress test), rare-edge truncation bound, and 8-framework comparison matrix.
- [`scripts/cpp_verifier.cpp`](scripts/cpp_verifier.cpp) — Independent zero-dependency ISO C++17 verifier (`-std=c++17 -O3 -Wall -Wextra -Werror`) with cancellation-free log-space Gauss–Seidel solvers.
- [`scripts/audit_sources.py`](scripts/audit_sources.py) — Dynamic primary-source calculation audit (`14` checks, zero hardcoded verdict booleans).
- [`scripts/check_all.py`](scripts/check_all.py) — Orchestrator, `29/29` test suite (incl. `26` adversarial manifest-tamper rejections), and `pc-manifest/1` writer/verifier.
- [`verify.sh`](verify.sh) — End-to-end deterministic reproduction script (refuses `PYTHONOPTIMIZE` / `python3 -O` with exit code `2`).
- [`results/`](results/) — Deterministic JSON summaries and certified outward-rounded Arb enclosures.
- [`manifest.json`](manifest.json) — SHA-256 integrity manifest (`pc-manifest/1`).
- [`trace/events.jsonl`](trace/events.jsonl) — Redacted provenance trace (`pc-trace/1`).

## Reproduction

```bash
./verify.sh
```

Requires Python `3.13` with `sympy`, `python-flint`, and `g++` (ISO C++17). All result JSON files are deterministic and byte-identical across repeated runs and fresh clones.

## License

Code is licensed under **Apache-2.0**; proofs, text, tables, and derived data are licensed under **CC BY 4.0**. See [`LICENSE`](LICENSE). No third-party PDFs or LaTeX sources are redistributed.
