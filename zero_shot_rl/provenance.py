"""File hashes and no-clobber publication for generated data."""

from contextlib import contextmanager
import hashlib
import os


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def no_clobber(path):
    """Yield a temporary path to write; then hard-link it to `path`, which fails if
    `path` exists, even when another process creates it meanwhile."""
    temporary = path.with_name(f"{path.stem}.partial{path.suffix}")
    try:
        yield temporary
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
