"""Repository layout rules. Each failure message says where the code belongs instead.

The rules keep one copy of the inference pipeline: environment loops, IQM and video encoding
were rewritten in many scripts before zero_shot_rl/inference existed.
"""

import ast
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "zero_shot_rl"

# A package may import only packages of a strictly lower layer (and itself).
LAYERS = {
    "utils": 0, "provenance": 0,
    "envs": 1, "runs": 1, "cli": 1,
    "inference": 2,
    "agents": 3,
    "latent": 4, "data": 4,
    "adapt": 5,
    "train": 6, "eval": 6, "finetune": 6, "analysis": 6,
}

# Files outside inference/ and envs/ that step or reset environments, and why.
ENV_LOOP_EXCEPTIONS = {
    "zero_shot_rl/adapt/candidates.py": "lookahead rollouts from stored physics states",
    "zero_shot_rl/adapt/lola.py": "LoLA updates the latent between short rollouts from stored states",
    "zero_shot_rl/adapt/rela.py": "ReLA trains its critics between environment steps",
    "zero_shot_rl/adapt/optibfm/updater.py": "OpTI-BFM updates its belief after every step",
    "zero_shot_rl/finetune/online_inference.py": "OpTI-BFM updates its belief after every step",
}
ENV_METHODS = {"step", "reset", "render"}

# Only one module may contain these.
SINGLE_HOME = {
    "trim_mean": ("zero_shot_rl/inference/metrics.py", "use zero_shot_rl.inference.metrics.iqm"),
    "ffmpeg": ("zero_shot_rl/inference/video.py", "use zero_shot_rl.inference.video.write_video"),
}


def sources():
    for path in sorted(PKG.rglob("*.py")):
        yield path.relative_to(REPO).as_posix(), path.read_text()


def package_of(rel: str) -> str:
    parts = Path(rel).with_suffix("").parts
    return parts[1] if len(parts) > 1 else parts[0]


def imported_modules(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.lineno, node.module


def env_calls(src: str, tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ENV_METHODS:
            receiver = ast.get_source_segment(src, node.func.value) or ""
            if re.search(r"env|physics", receiver, re.I):
                yield node.lineno, f"{receiver}.{node.func.attr}"


class LayoutTest(unittest.TestCase):
    def test_every_package_has_a_layer(self):
        packages = {package_of(rel) for rel, _ in sources()} - {"__init__", "__main__"}
        self.assertEqual(sorted(packages - set(LAYERS)), [], "add new packages to LAYERS in tests/test_layout.py")

    def test_imports_follow_layers(self):
        errors = []
        for rel, src in sources():
            here = package_of(rel)
            if here not in LAYERS:
                continue
            for line, module in imported_modules(ast.parse(src)):
                if not module.startswith("zero_shot_rl.") or package_of(module.replace(".", "/") + ".py") == here:
                    continue
                there = module.split(".")[1]
                if there in LAYERS and LAYERS[there] >= LAYERS[here]:
                    errors.append(f"{rel}:{line}: {here} (layer {LAYERS[here]}) imports {module} (layer {LAYERS[there]}); "
                                  "move the shared code down to a lower layer")
        self.assertEqual(errors, [], "\n".join(errors))

    def test_environment_loops_live_in_inference(self):
        errors, used = [], set()
        for rel, src in sources():
            if rel.startswith(("zero_shot_rl/inference/", "zero_shot_rl/envs/")):
                continue
            calls = list(env_calls(src, ast.parse(src)))
            if calls and rel in ENV_LOOP_EXCEPTIONS:
                used.add(rel)
                continue
            errors += [f"{rel}:{line}: {call}; use zero_shot_rl.inference (rollout, replay, restore_state, video)"
                       for line, call in calls]
        stale = sorted(set(ENV_LOOP_EXCEPTIONS) - used)
        errors += [f"{rel} no longer touches environments; remove it from ENV_LOOP_EXCEPTIONS" for rel in stale]
        self.assertEqual(errors, [], "\n".join(errors))

    def test_single_homes(self):
        errors = []
        for rel, src in sources():
            for word, (home, fix) in SINGLE_HOME.items():
                if word in src and rel != home:
                    errors.append(f"{rel}: contains {word!r}; {fix}")
        self.assertEqual(errors, [], "\n".join(errors))

    def test_analysis_packages_name_a_topic(self):
        topics = {p.name.replace("-", "_") for root in ("docs", "configs") for p in (REPO / root).iterdir() if p.is_dir()}
        packages = [p.name for p in (PKG / "analysis").iterdir() if (p / "__init__.py").exists()]
        self.assertEqual(sorted(set(packages) - topics), [],
                         "name each zero_shot_rl/analysis/<package> after its docs/<topic> or configs/<topic>")

    def test_checker_flags_planted_violations(self):
        src = "def f(envs):\n    envs[0].step(a)\n    self._env.reset()\n    opt.step()\n"
        self.assertEqual([c for _, c in env_calls(src, ast.parse(src))], ["envs[0].step", "self._env.reset"])


if __name__ == "__main__":
    unittest.main()
