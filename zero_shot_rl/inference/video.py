"""Render, encode and verify rollout videos."""

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from zero_shot_rl.inference.rollout import make_envs, rollout
from zero_shot_rl.provenance import no_clobber

FPS = 30


def render(agent, z, *, domain: str = "walker", seed: int = 0, frame_stride: int = 2) -> np.ndarray:
    """Frames [F, H, W, 3] of one deterministic episode from environment seed ``seed``,
    after the action of every frame_stride-th step.

    Rendering does not work in forked workers. A single-env batch can differ numerically
    from a batched evaluation, so this need not reproduce an evaluated episode exactly.
    """
    envs = make_envs(domain, [seed])
    try:
        z = torch.as_tensor(z, dtype=torch.float32)
        return rollout(agent, envs, z, record=("frames",), frame_stride=frame_stride).frames[0]
    finally:
        envs[0].close()


def write_video(frames: np.ndarray, path, *, overwrite: bool = False) -> None:
    """Encode ``frames`` [F, H, W, 3] as an h264 mp4 at FPS frames per second, check the
    result with ffprobe, then publish it at ``path``. Refuses an existing ``path`` unless
    ``overwrite``."""
    path = Path(path)
    if overwrite:
        path.unlink(missing_ok=True)
    frames = np.asarray(frames)
    with no_clobber(path) as temporary:
        h, w = frames.shape[1:3]
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", str(temporary)],
            input=np.ascontiguousarray(frames).tobytes(), check=True,
        )
        verify_video(temporary, frames=len(frames), width=w, height=h)


def verify_video(path, *, frames: int, width: int, height: int) -> None:
    """Raise ValueError unless ``path`` is an h264 video of the given size, frame count and FPS."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,nb_read_frames,r_frame_rate",
         "-of", "json", str(path)], capture_output=True, text=True, check=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    got = (stream["codec_name"], stream["width"], stream["height"], stream["nb_read_frames"], stream["r_frame_rate"])
    if got != ("h264", width, height, str(frames), f"{FPS}/1"):
        raise ValueError(f"Unexpected video format: {path}: {stream}")
