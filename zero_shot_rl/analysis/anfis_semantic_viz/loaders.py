"""Checkpoint loaders for the ANFIS semantic-visualization analysis."""
import hashlib
from pathlib import Path

import torch

from zero_shot_rl.agents.base import load_agent
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.analysis.anfis_semantic_viz.paths import FB_CKPT, FB_SHA256, FT_SEEDS, TASKS, anfis_ckpt
from zero_shot_rl.latent.anfis import load_anfis


def load_all_anfis(device: torch.device = torch.device("cpu")) -> dict:
    """Load the best-tag ANFIS for every (task, ft_seed) pair."""
    out = {}
    for task in TASKS:
        for seed in FT_SEEDS:
            out[(task, seed)] = load_anfis(anfis_ckpt(task, seed), device)
    return out


def _sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fb_agent(device: torch.device = torch.device("cpu")) -> FB:
    """Load the frozen FB checkpoint after verifying its sha256."""
    digest = _sha256(FB_CKPT)
    if digest != FB_SHA256:
        raise ValueError(f"FB checkpoint sha256 mismatch: got {digest}, expected {FB_SHA256}")
    agent = load_agent(FB_CKPT, device)
    if not isinstance(agent, FB):
        raise ValueError(f"Expected FB checkpoint, got {type(agent).__name__}")
    return agent.eval()
