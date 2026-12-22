"""Checkpoint loading and publication helpers shared by the Priority 1 entry points."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
import torch

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.analysis.anfis_p1.config import Domain, anfis_ckpt
from zero_shot_rl.latent.anfis import ANFIS, load_anfis
from zero_shot_rl.provenance import no_clobber, sha256


def load_fb(domain: Domain, device: torch.device = torch.device("cpu")):
    """The domain's frozen FB agent, after verifying its sha256."""
    digest = sha256(domain.fb_ckpt)
    if digest != domain.fb_sha256:
        raise ValueError(f"FB checkpoint sha256 mismatch for {domain.name}: got {digest}, expected {domain.fb_sha256}")
    return load_agent(domain.fb_ckpt, device).eval()


def load_rule_model(domain: Domain, task: str, ft_seed: int, path: Path | None = None) -> Tuple[ANFIS, dict]:
    path = anfis_ckpt(domain.name, task, ft_seed) if path is None else path
    model, meta = load_anfis(path)
    if tuple(model.sensor_names) != domain.sensor_names:
        raise ValueError(f"{path}: sensors {model.sensor_names} differ from {domain.sensor_names}")
    return model, meta


def publish_text(path: Path, text: str) -> None:
    """Write ``text`` once. Rewriting identical content is a no-op; differing content is refused."""
    path = Path(path)
    if path.exists():
        if path.read_text() == text:
            return
        raise FileExistsError(f"Refusing to overwrite: {path} (use a fresh --out)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with no_clobber(path) as temporary:
        temporary.write_text(text)


def publish_json(path: Path, value: Any) -> None:
    publish_text(path, json.dumps(value, indent=1, sort_keys=True) + "\n")


def csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    import pandas as pd

    return pd.DataFrame(list(rows)).to_csv(index=False)


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    def cell(v: Any) -> str:
        return f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)

    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(out)


def git_state() -> dict:
    """Commit and dirty flag of the checkout that holds this code."""
    here = Path(__file__).parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=False).stdout.strip()

    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
