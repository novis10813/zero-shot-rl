"""Generate DiCOS TSV task lists from lab sweep YAML files.

Usage (repo root):
    PYTHONPATH=. uv run --no-sync python tasks/T6.5-more-env/dicos/make_tasks.py
"""

from argparse import ArgumentParser
from pathlib import Path
import shlex
from typing import Iterable, List, Tuple

import yaml

DICOS_BASE = "/ceph/work/IDLAB/zhizhongz895253"


def _rewrite_paths(cmd: str) -> str:
    return (
        cmd.replace("$HOME/zsrl-artifacts", f"{DICOS_BASE}/zsrl-artifacts")
        .replace("$HOME/zsrl-datasets", f"{DICOS_BASE}/zsrl-datasets")
    )


def _extract_after_python(cmd: str) -> Tuple[str, str]:
    tokens = shlex.split(cmd)
    for idx, tok in enumerate(tokens):
        if tok == "python":
            args = tokens[idx + 1 :]
            break
    else:
        raise ValueError(f"Could not find 'python' token in command: {cmd!r}")

    out_name = None
    for idx, tok in enumerate(args):
        if tok == "--out_dir" and idx + 1 < len(args):
            out_dir = args[idx + 1]
            out_name = Path(out_dir).name
            break
    if not out_name:
        raise ValueError(f"Could not find --out_dir in command: {cmd!r}")

    return out_name, " ".join(shlex.quote(a) for a in args)


def expand_sweeps(sweep_paths: Iterable[Path]) -> List[str]:
    lines: List[str] = []
    for path in sweep_paths:
        cfg = yaml.safe_load(path.read_text())
        template = str(cfg["command"])
        seeds = cfg["grid"]["ft_seed"]
        for ft_seed in seeds:
            cmd = _rewrite_paths(template.format(ft_seed=ft_seed))
            out_name, py_args = _extract_after_python(cmd)
            lines.append(f"{out_name}\t{py_args}")
    return lines


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--t65_configs_dir",
        type=Path,
        default=Path("tasks/T6.5-more-env/configs"),
    )
    parser.add_argument(
        "--optibfm_configs_dir",
        type=Path,
        default=Path("/mnt/raid1/novis/zero-shot-rl/.worktrees/T6.5.3-opti-bfm/tasks/T6.5-more-env/configs"),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("tasks/T6.5-more-env/dicos"),
    )
    parser.add_argument(
        "--sweeps",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit sweep YAML files to expand into --out (leaves default TSVs untouched).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output TSV path when --sweeps is given.",
    )
    args = parser.parse_args()

    if (args.sweeps is None) != (args.out is None):
        parser.error("--sweeps and --out must be given together")

    if args.sweeps is not None and args.out is not None:
        lines = expand_sweeps(args.sweeps)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n")
        print(f"Wrote {len(lines)} lines to {args.out}")
        return

    rela_sweeps = [args.t65_configs_dir / "sweep_rela_z_point_mass_maze_clean.yaml"]
    optibfm_sweeps = [
        args.optibfm_configs_dir / f"sweep_{algo}_z_{domain}_clean.yaml"
        for algo in ("optibfm", "optibfm_ts")
        for domain in ("walker", "quadruped", "point_mass_maze")
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rela_lines = expand_sweeps(rela_sweeps)
    optibfm_lines = expand_sweeps(optibfm_sweeps)

    (args.out_dir / "tasks_rela_maze.tsv").write_text("\n".join(rela_lines) + "\n")
    (args.out_dir / "tasks_optibfm.tsv").write_text("\n".join(optibfm_lines) + "\n")
    print(f"Wrote {len(rela_lines)} lines to tasks_rela_maze.tsv")
    print(f"Wrote {len(optibfm_lines)} lines to tasks_optibfm.tsv")


if __name__ == "__main__":
    main()
