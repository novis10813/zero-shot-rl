"""Episode arrays on disk: one compressed ``.npz`` with a JSON manifest, readable without pickle."""

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple, Union

import numpy as np

from zero_shot_rl.provenance import no_clobber


def save_episode(
    path: Union[str, Path], arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any], *, overwrite: bool = False
) -> None:
    """Write ``arrays`` and the JSON ``manifest`` to a compressed ``.npz``. Refuses an existing
    ``path`` unless ``overwrite``."""
    if "manifest" in arrays:
        raise ValueError("'manifest' is reserved for the JSON manifest entry")
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"episode files end in .npz, got {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        path.unlink(missing_ok=True)
    with no_clobber(path) as temporary:
        np.savez_compressed(temporary, **arrays, manifest=np.array(json.dumps(manifest)))


def load_episode(path: Union[str, Path]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Inverse of :func:`save_episode`: returns ``(arrays, manifest)``."""
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(data["manifest"].item())
        arrays = {k: data[k] for k in data.files if k != "manifest"}
    return arrays, manifest
