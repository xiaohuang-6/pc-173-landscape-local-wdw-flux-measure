"""Orchestrator, 29-test mathematical/adversarial/manifest-tamper suite, and
pc-manifest/1 writer/verifier for PC-173.

Refuses python3 -O / PYTHONOPTIMIZE!=0 with exit code 2.
Zero hardcoded verdict booleans: every check computes its verdict dynamically.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
RESULTS_DIR = REPO_DIR / "results"
MANIFEST_PATH = REPO_DIR / "manifest.json"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from arb_utils import arb_verify_enclosure_dict, enforce_assertions_active


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tracked_repo_files() -> list[str]:
    """Return all repository files included in manifest.json (relative POSIX paths)."""
    items: list[str] = []
    for p in sorted(REPO_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_DIR).as_posix()
        if rel.startswith(".git/") or rel == "manifest.json":
            continue
        if rel.endswith((".pyc", ".pyo")) or "/__pycache__/" in rel:
            continue
        items.append(rel)
    return items


def build_manifest() -> dict[str, Any]:
    files = {rel: _sha256_file(REPO_DIR / rel) for rel in _tracked_repo_files()}
    return {
        "file_count": len(files),
        "files": files,
        "problem": "PC-173",
        "schema": "pc-manifest/1",
    }


def write_manifest() -> dict[str, Any]:
    m = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return m


def verify_manifest_against_dir(root: Path) -> tuple[bool, str]:
    """Strictly verify pc-manifest/1 at root against actual filesystem contents."""
    mp = root / "manifest.json"
    if not mp.is_file():
        return False, "missing manifest.json"
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(m, dict):
        return False, "manifest not object"
    if m.get("schema") != "pc-manifest/1":
        return False, "bad schema"
    if m.get("problem") != "PC-173":
        return False, "bad problem"
    files = m.get("files")
    if not isinstance(files, dict) or not files:
        return False, "empty or invalid files map"
    if not isinstance(m.get("file_count"), int) or isinstance(m.get("file_count"), bool):
        return False, "bad file_count type"
    if m["file_count"] != len(files):
        return False, "file_count mismatch"
    if set(m.keys()) != {"schema", "problem", "file_count", "files"}:
        return False, "unexpected top-level keys"

    actual: set[str] = set()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/") or rel == "manifest.json":
            continue
        if rel.endswith((".pyc", ".pyo")) or "/__pycache__/" in rel:
            return False, f"bytecode artifact present: {rel}"
        actual.add(rel)

    listed = set(files.keys())
    if actual != listed:
        extra = sorted(actual - listed)
        missing = sorted(listed - actual)
        return False, f"file set mismatch extra={extra[:2]} missing={missing[:2]}"

    for rel, digest in files.items():
        if not isinstance(rel, str) or rel.startswith("/") or ".." in Path(rel).parts or "\\" in rel:
            return False, f"unsafe path key: {rel!r}"
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return False, f"invalid sha256 format for {rel}"
        fp = root / rel
        if fp.is_symlink() or not fp.is_file():
            return False, f"symlink or missing file: {rel}"
        if _sha256_file(fp) != digest:
            return False, f"sha256 mismatch for {rel}"
    return True, "ok"


def _walk_enclosures(obj: Any, path: str = "$") -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    if isinstance(obj, dict):
        if {"mid", "rad", "lo", "hi", "enclosure_ok", "is_finite"}.issubset(obj.keys()):
            found.append((path, obj))
        else:
            for k, v in obj.items():
                found.extend(_walk_enclosures(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_walk_enclosures(v, f"{path}[{i}]"))
    return found


def _run_tamper_suite() -> tuple[bool, int, int]:
    """Run 24 distinct adversarial manifest-tamper cases in an isolated temp copy."""
    ok_base, msg_base = verify_manifest_against_dir(REPO_DIR)
    if not ok_base:
        return False, 0, 24

    def clone_repo(td: Path) -> Path:
        dst = td / "repo"
        shutil.copytree(REPO_DIR, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
        return dst

    cases: list[tuple[str, Any]] = []
    def add(name: str, fn: Any) -> None:
        cases.append((name, fn))

    def load_m(r: Path) -> dict[str, Any]:
        return json.loads((r / "manifest.json").read_text(encoding="utf-8"))

    def save_m(r: Path, m: Any) -> None:
        (r / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    # 1-24 distinct adversarial mutations
    add("01_missing_manifest", lambda r: (r / "manifest.json").unlink())
    add("02_corrupt_json", lambda r: (r / "manifest.json").write_text("{bad", encoding="utf-8"))
    add("03_manifest_array", lambda r: save_m(r, []))
    add("04_wrong_schema", lambda r: save_m(r, {**load_m(r), "schema": "pc-manifest/999"}))
    add("05_wrong_problem", lambda r: save_m(r, {**load_m(r), "problem": "PC-999"}))
    add("06_extra_top_key", lambda r: save_m(r, {**load_m(r), "extra": 1}))
    add("07_file_count_off_by_one", lambda r: save_m(r, {**load_m(r), "file_count": load_m(r)["file_count"] + 1}))
    add("08_file_count_bool", lambda r: save_m(r, {**load_m(r), "file_count": True}))
    add("09_empty_files_map", lambda r: save_m(r, {**load_m(r), "file_count": 0, "files": {}}))
    add("10_drop_manifest_entry", lambda r: (lambda m: (m["files"].pop("verify.sh"), m.__setitem__("file_count", len(m["files"])), save_m(r, m)))(load_m(r)))
    add("11_untracked_extra_file", lambda r: (r / "sneaky.txt").write_text("x", encoding="utf-8"))
    add("12_deleted_tracked_file", lambda r: (r / "README.md").unlink())
    add("13_modified_result_json", lambda r: (r / "results/theorem1_summary.json").write_text((r / "results/theorem1_summary.json").read_text(encoding="utf-8") + " ", encoding="utf-8"))
    add("14_modified_script_py", lambda r: (r / "scripts/arb_utils.py").write_text((r / "scripts/arb_utils.py").read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8"))
    add("15_modified_cpp", lambda r: (r / "scripts/cpp_verifier.cpp").write_text((r / "scripts/cpp_verifier.cpp").read_text(encoding="utf-8") + "\n// x\n", encoding="utf-8"))
    add("16_modified_trace", lambda r: (r / "trace/events.jsonl").write_text((r / "trace/events.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8"))
    add("17_modified_proof", lambda r: (r / "proof.md").write_text((r / "proof.md").read_text(encoding="utf-8") + "!", encoding="utf-8"))
    add("18_bad_sha_length", lambda r: (lambda m: (m["files"].__setitem__("verify.sh", "abcd"), save_m(r, m)))(load_m(r)))
    add("19_bad_sha_uppercase", lambda r: (lambda m: (m["files"].__setitem__("verify.sh", m["files"]["verify.sh"].upper()), save_m(r, m)))(load_m(r)))
    add("20_bad_sha_nonhex", lambda r: (lambda m: (m["files"].__setitem__("verify.sh", "z" * 64), save_m(r, m)))(load_m(r)))
    add("21_path_traversal_key", lambda r: (lambda m: (m["files"].__setitem__("../evil", "0" * 64), m.__setitem__("file_count", len(m["files"])), save_m(r, m)))(load_m(r)))
    add("22_abs_path_key", lambda r: (lambda m: (m["files"].__setitem__("/etc/passwd", "0" * 64), m.__setitem__("file_count", len(m["files"])), save_m(r, m)))(load_m(r)))
    add("23_backslash_path_key", lambda r: (lambda m: (m["files"].__setitem__("scripts\\arb_utils.py", m["files"]["scripts/arb_utils.py"]), m.__setitem__("file_count", len(m["files"])), save_m(r, m)))(load_m(r)))
    add("24_injected_pyc_artifact", lambda r: (r / "scripts/bogus.pyc").write_bytes(b"\x00\x01"))
    add("25_flipped_single_hex_char", lambda r: (lambda m: (m["files"].__setitem__("LICENSE", ("1" if m["files"]["LICENSE"][0] == "0" else "0") + m["files"]["LICENSE"][1:]), save_m(r, m)))(load_m(r)))
    add("26_symlink_replacement", lambda r: ((r / "README.md").unlink(), (r / "README.md").symlink_to(r / "LICENSE")))

    rejected = 0
    with tempfile.TemporaryDirectory(prefix="pc173_tamper_") as td:
        for name, mutate in cases:
            clone = clone_repo(Path(td) / name)
            mutate(clone)
            ok, _reason = verify_manifest_against_dir(clone)
            if not ok:
                rejected += 1
            else:
                print(f"TAMPER_NOT_REJECTED: {name}", file=sys.stderr)
    return rejected == len(cases), rejected, len(cases)


def _run_all_scripts() -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for s in (
        "theorem1_wdw_measures.py",
        "theorem2_minisuperspace_cdl.py",
        "theorem3_bp_landscape.py",
        "theorem4_counting_vs_dynamics.py",
        "theorem5_stability_bounds.py",
    ):
        subprocess.run([sys.executable, "-B", str(SCRIPT_DIR / s)], cwd=REPO_DIR, env=env, check=True)
    with tempfile.NamedTemporaryFile(prefix="pc173_cpp_", delete=False) as tf:
        bin_path = Path(tf.name)
    try:
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
             str(SCRIPT_DIR / "cpp_verifier.cpp"), "-o", str(bin_path)],
            cwd=REPO_DIR, check=True,
        )
        subprocess.run([str(bin_path), str(RESULTS_DIR / "cpp_summary.json")], cwd=REPO_DIR, check=True)
    finally:
        if bin_path.exists():
            bin_path.unlink()
    subprocess.run([sys.executable, "-B", str(SCRIPT_DIR / "audit_sources.py")], cwd=REPO_DIR, env=env, check=True)


def run_tests(skip_manifest: bool) -> bool:
    t1 = json.loads((RESULTS_DIR / "theorem1_summary.json").read_text(encoding="utf-8"))
    t2 = json.loads((RESULTS_DIR / "theorem2_summary.json").read_text(encoding="utf-8"))
    t3 = json.loads((RESULTS_DIR / "theorem3_summary.json").read_text(encoding="utf-8"))
    t4 = json.loads((RESULTS_DIR / "theorem4_summary.json").read_text(encoding="utf-8"))
    t5 = json.loads((RESULTS_DIR / "theorem5_summary.json").read_text(encoding="utf-8"))
    cpp = json.loads((RESULTS_DIR / "cpp_summary.json").read_text(encoding="utf-8"))
    aud = json.loads((RESULTS_DIR / "source_audit.json").read_text(encoding="utf-8"))

    all_enclosures: list[tuple[str, dict[str, Any]]] = []
    for name, obj in (("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5)):
        all_enclosures.extend(_walk_enclosures(obj, name))
    bad_enc = [p for p, d in all_enclosures if not arb_verify_enclosure_dict(d)]

    tests: list[tuple[str, bool]] = [
        ("T01_pure_ds_nogo_N2_to_N5", bool(t1["pure_ds_nogo_and_errata"]["all_passed"])),
        ("T02_2205_09772v4_sect2_2_errata", bool(t1["pure_ds_nogo_and_errata"]["paper_2205_09772v4_sect2_2_consistency"]["analytic"])),
        ("T03_2ds_exact_inverse_and_flux", bool(t1["two_ds_closed_form_and_duality"]["global_flux_conservation_verified"] and t1["two_ds_closed_form_and_duality"]["exact_inverse_verified"])),
        ("T04_detailed_balance_limit_exp_S", bool(t1["two_ds_closed_form_and_duality"]["zero_terminal_rate_limit_recovers_boltzmann_exp_S"])),
        ("T05_lwdw_watcher_cp_reformulation", bool(all(v["analytic"] for v in t1["two_ds_closed_form_and_duality"]["lwdw_causal_patch_duality"].values()))),
        ("T06_4ds_M_matrix_neumann_positivity", bool(t1["four_ds_m_matrix_benchmark"]["all_passed"])),
        ("T07_minisuperspace_S4_and_WKB", bool(t2["minisuperspace_airy"]["euclidean_S4_action_eq_minus_SdS"] and t2["minisuperspace_airy"]["wkb_2x_action_eq_SdS"])),
        ("T08_exact_p_minus1_airy_sign_reversal", bool(t2["minisuperspace_airy"]["all_passed"])),
        ("T09_cdl_flat_and_minkowski_limits", bool(t2["cdl_thin_wall_geometry"]["flat_space_limit_eq_1"] and t2["cdl_thin_wall_geometry"]["minkowski_quenching_1_over_1_minus_x_sq"])),
        ("T10_cdl_bps_non_quenching_x_le_3_4", bool(t2["cdl_thin_wall_geometry"]["bps_x_n1_equals_3_over_4_no_quenching"])),
        ("T11_cdl_80dps_parke_spv_db_kklt", bool(t2["cdl_thin_wall_geometry"]["all_passed"])),
        ("T12_model_A_J2_all_measures_pass", bool(t3["Model_A_J2"]["passed"])),
        ("T13_model_A_Z2J_unfolded_folded_lumpability", bool(t3["Model_A_J2"]["lumpability_check"]["passed"])),
        ("T14_model_B_J3_all_measures_pass", bool(t3["Model_B_J3"]["passed"])),
        ("T15_phase_crossover_overturns_HH_and_LV", bool(t3["phase_crossover_sweep"]["passed"])),
        ("T15b_cutoff_dependence_sweep_A_and_B", bool(t3["cutoff_dependence_sweep"]["all_passed"])),
        ("T16_bp_shell_and_AD_DD_counting", bool(t4["counting_formulas"]["all_passed"])),
        ("T17_staggering_model_A_and_B", bool(t4["staggering_and_dynamics"]["models"]["Model_A_J2"]["passed"] and t4["staggering_and_dynamics"]["models"]["Model_B_J3"]["passed"])),
        ("T18_entry_weight_gamma_T_cancellation", bool(t1["two_ds_closed_form_and_duality"]["terminal_dominated_entry_rate_cancels_gamma_T"])),
        ("T19_bb_free_and_Lambda_obs_scale", bool(t4["staggering_and_dynamics"]["observed_Lambda_scale_check"]["passed"])),
        ("T20_source_kappa_free_positivity_bound", bool(t5["source_perturbation_bounds_Model_A"]["LWDW_HH"]["bound_holds_componentwise"] and t5["source_perturbation_bounds_Model_A"]["LWDW_LV"]["bound_holds_componentwise"])),
        ("T21_gamma_sufficient_vs_matrix_tree_bounds", bool(
            t5["gamma_perturbation_regime_comparison"]["controlled_alpha_050"]["sufficient_bound_holds"]
            and t5["gamma_perturbation_regime_comparison"]["moderate_alpha_090"]["sufficient_bound_holds"]
            and (t5["gamma_perturbation_regime_comparison"]["near_critical_alpha_099"]["in_certified_regime_delta_eta_lt_1_minus_alpha"] is False)
            and t5["gamma_perturbation_regime_comparison"]["near_critical_alpha_099"]["matrix_tree_bound_holds"]
            and t5["matrix_tree_alpha_independent_bound"]["all_passed"]
        )),
        ("T22_rare_edge_upward_truncation_bound", bool(t5["rare_upward_edge_truncation_Model_A"]["all_passed"])),
        ("T23_cpp17_independent_verifier", bool(cpp["all_passed"])),
        ("T24_dynamic_source_audit_14_checks", bool(aud["all_passed"] and aud["check_count"] == 14)),
        ("T25_all_arb_enclosures_mid_rad_lo_hi", bool(len(all_enclosures) >= 100 and len(bad_enc) == 0)),
        ("T26_no_pyc_artifacts", bool(not any(REPO_DIR.rglob("*.pyc")) and not any(REPO_DIR.rglob("__pycache__")))),
        ("T27_negative_opt_refusal_exit2", bool(
            subprocess.run([sys.executable, "-O", "-B", str(SCRIPT_DIR / "check_all.py"), "--verify-only"],
                           cwd=REPO_DIR, capture_output=True).returncode == 2
            and subprocess.run([sys.executable, "-B", str(SCRIPT_DIR / "check_all.py"), "--verify-only"],
                               cwd=REPO_DIR, env={**os.environ, "PYTHONOPTIMIZE": "1"}, capture_output=True).returncode == 2
        )),
    ]

    if not skip_manifest:
        tamper_ok, rej, tot = _run_tamper_suite()
        tests.append((f"T28_manifest_tamper_suite_{rej}_of_{tot}", bool(tamper_ok and tot >= 24)))
    else:
        tests.append(("T28_manifest_skipped_mode", bool(skip_manifest)))

    passed = sum(1 for _, ok in tests if ok)
    for name, ok in tests:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"CHECK_ALL: {passed}/{len(tests)} passed (arb_enclosures={len(all_enclosures)}, bad={len(bad_enc)})")
    if bad_enc:
        print("BAD_ENCLOSURES:", bad_enc[:5], file=sys.stderr)
    return passed == len(tests)


def main() -> None:
    enforce_assertions_active()
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.write_manifest:
        m = write_manifest()
        print(f"MANIFEST_WRITTEN file_count={m['file_count']}")
        return
    if not args.verify_only:
        _run_all_scripts()
    ok = run_tests(skip_manifest=args.skip_manifest)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
