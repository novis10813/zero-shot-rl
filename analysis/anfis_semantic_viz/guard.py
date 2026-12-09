"""AST guard that forbids RND-dataset sampling in the semantic-visualization analysis."""
import ast
from pathlib import Path

FORBIDDEN = frozenset({"collect_reference_set", "FBReplayBuffer", "_load_cov_observations", "dataset_path"})
_SELF = Path(__file__).resolve()


def _hits(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            for alias in node.names:
                name = alias.name.split(".")[-1]
                if name in FORBIDDEN or (alias.asname in FORBIDDEN):
                    yield node, name
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN:
            yield node, node.id
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN:
            yield node, node.attr
        elif isinstance(node, ast.keyword) and node.arg in FORBIDDEN:
            yield node, node.arg


def find_rnd_references(source_paths) -> list[tuple[str, int, str]]:
    """Return (path, lineno, name) for every forbidden reference in the given sources."""
    findings = []
    for p in source_paths:
        p = Path(p)
        if p.resolve() == _SELF:
            continue
        tree = ast.parse(p.read_text(), filename=str(p))
        for node, name in _hits(tree):
            findings.append((str(p), node.lineno, name))
    return findings
