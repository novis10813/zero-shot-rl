"""Run directories: one folder per training run with its provenance, metrics and checkpoints.

    <run>/run.json        kind, creation time, command line, git commit and dirty flag, config
    <run>/metrics.jsonl   one JSON object per logged step: {"step": ..., <metric>: ...}
    <run>/checkpoints/<step>.pt
"""

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

RUN_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"
REPO = Path(__file__).resolve().parents[1]


def git_state(repo: Path = REPO) -> Optional[Dict[str, Any]]:
    """Commit and dirty flag of ``repo``, or None outside a git checkout."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


@dataclass(frozen=True)
class RunDir:
    path: Path

    @classmethod
    def create(cls, path, *, kind: str, config: Mapping[str, Any]) -> "RunDir":
        """Make a new run directory and write its run.json. Refuses an existing directory."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        info = {
            "kind": kind,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "argv": sys.argv,
            "git": git_state(),
            "config": dict(config),
        }
        (path / RUN_FILE).write_text(json.dumps(info, indent=2, default=str) + "\n")
        return cls(path)

    @classmethod
    def open(cls, path) -> "RunDir":
        path = Path(path)
        if not (path / RUN_FILE).is_file():
            raise FileNotFoundError(f"{path} is not a run directory (no {RUN_FILE})")
        return cls(path)

    @property
    def info(self) -> Dict[str, Any]:
        return json.loads((self.path / RUN_FILE).read_text())

    def checkpoint(self, step: int) -> Path:
        return self.path / "checkpoints" / f"{step}.pt"

    def checkpoints(self) -> Dict[int, Path]:
        """Saved checkpoints by step, in step order."""
        found = {int(p.stem): p for p in (self.path / "checkpoints").glob("*.pt") if p.stem.isdigit()}
        return dict(sorted(found.items()))

    def log(self, step: int, metrics: Mapping[str, Any]) -> None:
        """Append one line of metrics for ``step`` to metrics.jsonl."""
        with open(self.path / METRICS_FILE, "a") as stream:
            stream.write(json.dumps({"step": step, **{k: float(v) for k, v in metrics.items()}}) + "\n")

    def metrics(self) -> List[Dict[str, Any]]:
        path = self.path / METRICS_FILE
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]
