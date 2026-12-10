#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Avoid OpenMP/BLAS thread contention on small CPU tensors during unit tests.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# In a git worktree without its own .venv, reuse the main checkout virtualenv.
if [[ -z "${UV_PROJECT_ENVIRONMENT:-}" && ! -d .venv ]]; then
  common_dir="$(git rev-parse --git-common-dir 2>/dev/null || true)"
  if [[ -n "$common_dir" ]]; then
    main_root="$(cd "$common_dir/.." 2>/dev/null && pwd || true)"
    if [[ -n "$main_root" && -d "$main_root/.venv" ]]; then
      export UV_PROJECT_ENVIRONMENT="$main_root/.venv"
    fi
  fi
fi

usage() {
  echo "Usage: $0 [<unittest target>...]" >&2
  echo "  Default:     run ruff check and tests/." >&2
  echo "  <target>...: run ruff check and specific unittest files/modules." >&2
}

targets=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Error: unknown argument: $1" >&2
      usage
      exit 2
      ;;
    *)
      targets+=("$1")
      shift
      ;;
  esac
done

echo "==> ruff check"
uv run ruff check

if [[ ${#targets[@]} -gt 0 ]]; then
  echo "==> unittest: ${targets[*]}"
  PYTHONPATH=. uv run python -m unittest "${targets[@]}"
  exit 0
fi

echo "==> unittest: tests/"
PYTHONPATH=. uv run python -m unittest discover -s tests
