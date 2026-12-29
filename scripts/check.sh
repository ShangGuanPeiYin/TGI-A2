#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 运行选定的 CPU 契约测试。用法见下方参数检查。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
case "${1:-quick}" in
  delivery)
    # Fail if a clean checkout would miss local Python files or tracked edits.
    missing=$(git ls-files --others --exclude-standard -- src agents scripts tests tools | grep -E '\.py$' || test "$?" -eq 1)
    if [[ -n "$missing" ]]; then
      printf 'Untracked Python sources or tests:\n%s\n' "$missing" >&2
      exit 1
    fi
    git diff --exit-code --name-only -- src agents scripts tests tools .github/workflows
    git ls-files --error-unmatch -- tests/test_a2_v6_metrics.py tests/test_a2_integration_contract.py >/dev/null
    ;;
  quick|cpu) ;;
  *) echo "Usage: bash scripts/check.sh [quick|cpu|delivery]" >&2; exit 2 ;;
esac
exec python -B -m pytest -q -p no:cacheprovider tests/test_a2_v6_metrics.py tests/test_a2_integration_contract.py
