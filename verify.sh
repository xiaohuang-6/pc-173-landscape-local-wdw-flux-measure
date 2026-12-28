#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHONOPTIMIZE:-}" && "${PYTHONOPTIMIZE}" != "0" ]]; then
  echo "ERROR: Refusing PYTHONOPTIMIZE=${PYTHONOPTIMIZE}; assertions must stay active." >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

TMPBIN="$(mktemp -t pc173_cpp_XXXXXX)"
trap 'rm -f "${TMPBIN}"' EXIT

echo "[1/4] Compiling zero-dependency ISO C++17 verifier..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror scripts/cpp_verifier.cpp -o "${TMPBIN}"

echo "[2/4] Running Theorems 1-5, ISO C++17 verifier, and dynamic primary-source audit..."
python3 -B scripts/theorem1_wdw_measures.py
python3 -B scripts/theorem2_minisuperspace_cdl.py
python3 -B scripts/theorem3_bp_landscape.py
python3 -B scripts/theorem4_counting_vs_dynamics.py
python3 -B scripts/theorem5_stability_bounds.py
"${TMPBIN}" results/cpp_summary.json
python3 -B scripts/audit_sources.py

echo "[3/4] Running verification & adversarial manifest-tamper suite..."
python3 -B scripts/check_all.py --verify-only

echo "[4/4] Checking hygiene (PYC_COUNT=0)..."
PYC_COUNT=$(find . -name '*.pyc' -o -name '__pycache__' | wc -l)
if [[ "${PYC_COUNT}" -ne 0 ]]; then
  echo "ERROR: Found ${PYC_COUNT} bytecode artifacts." >&2
  exit 1
fi
echo "VERIFY_SH_PASS PYC_COUNT=0"
