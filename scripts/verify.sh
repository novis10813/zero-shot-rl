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
  echo "Usage: $0 [--legacy-tasks | --task <task> | <unittest target>...]" >&2
  echo "  Default:        run ruff check and tests/." >&2
  echo "  --legacy-tasks: also run all frozen tasks/*/tests." >&2
  echo "  --task <task>:  run ruff check and only tasks/<task>/tests (if present)." >&2
  echo "  <target>...:    run ruff check and specific unittest files/modules." >&2
}

task=""
legacy_tasks=0
targets=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      if [[ $# -lt 2 ]]; then
        echo "Error: --task requires an argument." >&2
        usage
        exit 2
      fi
      task="$2"
      shift 2
      ;;
    --legacy-tasks)
      legacy_tasks=1
      shift
      ;;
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

if [[ -n "$task" ]]; then
  task="${task#tasks/}"
  task="${task%/}"
  task_dir="tasks/$task"
  if [[ ! -d "$task_dir" ]]; then
    echo "Error: task directory not found: $task_dir" >&2
    exit 1
  fi
  if [[ -d "$task_dir/tests" ]]; then
    echo "==> unittest: $task_dir/tests"
    PYTHONPATH=".:$task_dir" MUJOCO_GL=egl uv run python -m unittest discover -s "$task_dir/tests" -t "$task_dir"
  else
    echo "==> no tests directory at $task_dir/tests; skipping"
  fi
  exit 0
fi

if [[ ${#targets[@]} -gt 0 ]]; then
  echo "==> unittest: ${targets[*]}"
  PYTHONPATH=. uv run python -m unittest "${targets[@]}"
  exit 0
fi

echo "==> unittest: tests/"
PYTHONPATH=. uv run python -m unittest discover -s tests

if [[ "$legacy_tasks" -eq 1 ]]; then
  shopt -s nullglob
  for d in tasks/*/tests; do
    t="${d%/tests}"
    echo "==> unittest: $d"
    PYTHONPATH=".:$t" MUJOCO_GL=egl uv run python -m unittest discover -s "$d" -t "$t"
  done
fi
