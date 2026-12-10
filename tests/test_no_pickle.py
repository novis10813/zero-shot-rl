"""AST-based enforcement of the checkpoint safety rule across zero_shot_rl/.

Checkpoints must be saved as structured dicts / state_dicts (via AbstractAgent.save
or equivalent dict payloads) rather than pickling whole objects, and loaded with
torch.load(..., weights_only=True).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = REPO_ROOT / "zero_shot_rl"

FORBIDDEN_MODULES: Set[str] = {
    "pickle",
    "_pickle",
    "cPickle",
    "cloudpickle",
    "dill",
    "joblib",
}

WHOLE_OBJECT_NAMES: Set[str] = {
    "self",
    "agent",
    "model",
    "module",
    "net",
    "network",
    "ensemble",
}


def _is_state_dict_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "state_dict"
    )


def _is_dict_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
    )


def _dict_contains_whole_object(node: ast.Dict) -> Optional[str]:
    for val in node.values:
        if isinstance(val, ast.Name) and val.id in WHOLE_OBJECT_NAMES:
            return val.id
    return None


def _is_safe_torch_save_arg(
    arg: ast.AST, local_bindings: Dict[str, ast.AST]
) -> Optional[str]:
    """Return an error reason if arg to torch.save is unsafe, else None."""
    if isinstance(arg, ast.Dict):
        bad = _dict_contains_whole_object(arg)
        if bad is not None:
            return f"torch.save dict stores whole object {bad!r}"
        return None

    if _is_dict_call(arg) or _is_state_dict_call(arg):
        return None

    if isinstance(arg, ast.Name):
        if arg.id in WHOLE_OBJECT_NAMES:
            return f"torch.save called on whole object {arg.id!r}"
        bound = local_bindings.get(arg.id)
        if bound is not None:
            if isinstance(bound, ast.Dict):
                bad = _dict_contains_whole_object(bound)
                if bad is not None:
                    return f"torch.save payload {arg.id!r} dict stores whole object {bad!r}"
                return None
            if _is_dict_call(bound) or _is_state_dict_call(bound):
                return None
        return (
            f"torch.save argument {arg.id!r} is not a dict literal or state_dict() "
            "(save structured dicts/state_dict, never whole objects)"
        )

    return (
        f"torch.save first argument ({type(arg).__name__}) must be a dict or state_dict() "
        "(never pickle whole objects)"
    )


def _collect_scope_bindings(body: List[ast.stmt]) -> Dict[str, ast.AST]:
    bindings: Dict[str, ast.AST] = {}
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                bindings[target.id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.value is not None:
                bindings[stmt.target.id] = stmt.value
    return bindings


def _is_torch_save_call(node: ast.Call, torch_aliases: Set[str], save_aliases: Set[str]) -> bool:
    if isinstance(node.func, ast.Attribute):
        return (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in torch_aliases
            and node.func.attr == "save"
        )
    if isinstance(node.func, ast.Name):
        return node.func.id in save_aliases
    return False


def check_source(source: str, filename: str = "<string>") -> List[str]:
    """Return a list of checkpoint-safety violations found in Python source."""
    tree = ast.parse(source, filename=filename)
    violations: List[str] = []

    torch_aliases: Set[str] = {"torch"}
    torch_save_aliases: Set[str] = set()
    pickle_aliases: Set[str] = set(FORBIDDEN_MODULES)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    violations.append(
                        f"{filename}:{node.lineno}: forbidden pickle-family import {alias.name!r}"
                    )
                    pickle_aliases.add(alias.asname or root)
                if alias.name == "torch" and alias.asname:
                    torch_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if root in FORBIDDEN_MODULES:
                violations.append(
                    f"{filename}:{node.lineno}: forbidden pickle-family import from {module!r}"
                )
            if module == "torch":
                for alias in node.names:
                    if alias.name == "save":
                        torch_save_aliases.add(alias.asname or "save")

    def visit_block(stmts: List[ast.stmt], inherited: Dict[str, ast.AST]) -> None:
        bindings = dict(inherited)
        bindings.update(_collect_scope_bindings(stmts))
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit_block(stmt.body, bindings)
                continue

            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    if (
                        isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in pickle_aliases
                        and sub.func.attr in {"dump", "dumps"}
                    ):
                        violations.append(
                            f"{filename}:{sub.lineno}: forbidden call "
                            f"{sub.func.value.id}.{sub.func.attr}()"
                        )
                    elif (
                        isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id in torch_aliases
                        and sub.func.attr == "load"
                        and not any(
                            kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                            for kw in sub.keywords
                        )
                    ):
                        violations.append(f"{filename}:{sub.lineno}: torch.load() must pass weights_only=True")
                    elif _is_torch_save_call(sub, torch_aliases, torch_save_aliases):
                        arg: Optional[ast.AST] = None
                        if sub.args:
                            arg = sub.args[0]
                        else:
                            for kw in sub.keywords:
                                if kw.arg == "obj":
                                    arg = kw.value
                                    break
                        if arg is None:
                            violations.append(
                                f"{filename}:{sub.lineno}: torch.save() missing object argument"
                            )
                        else:
                            reason = _is_safe_torch_save_arg(arg, bindings)
                            if reason is not None:
                                violations.append(f"{filename}:{sub.lineno}: {reason}")

    visit_block(tree.body, {})
    return violations


class TestNoPickle(unittest.TestCase):
    def test_zero_shot_rl_has_no_pickle_or_whole_object_saves(self) -> None:
        py_files = sorted(TARGET_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "Expected Python files under zero_shot_rl/")
        all_violations: List[str] = []
        for path in py_files:
            rel = path.relative_to(REPO_ROOT)
            all_violations.extend(check_source(path.read_text(encoding="utf-8"), str(rel)))
        self.assertEqual(
            all_violations,
            [],
            "Checkpoint safety violations found:\n" + "\n".join(all_violations),
        )

    def test_checker_rejects_pickle_and_whole_object_torch_save(self) -> None:
        bad_cases = [
            "import pickle\npickle.dump(obj, f)\n",
            "from cloudpickle import dumps\n",
            "import torch\ndef save(self, p):\n    torch.save(self, p)\n",
            "import torch\ndef f(agent, p):\n    torch.save(agent, p)\n",
            "import torch\ndef save(self, p):\n    torch.save({\"model\": self}, p)\n",
            "import torch\nblob = torch.load(p)\n",
            "import torch\nblob = torch.load(p, weights_only=False)\n",
        ]
        for snippet in bad_cases:
            with self.subTest(snippet=snippet):
                self.assertTrue(check_source(snippet), f"Expected violation for:\n{snippet}")

    def test_checker_accepts_structured_dict_and_state_dict_saves(self) -> None:
        good_cases = [
            (
                "import torch\n"
                "def save(self, p):\n"
                "    torch.save({\"config\": self.config, \"state_dict\": self.state_dict()}, p)\n"
            ),
            (
                "import torch\n"
                "def save(self, p):\n"
                "    payload = {\"state_dict\": self.state_dict()}\n"
                "    torch.save(payload, p)\n"
            ),
            (
                "import torch\n"
                "def save(self, p):\n"
                "    torch.save(self.state_dict(), p)\n"
            ),
            "import torch\nblob = torch.load(p, map_location=\"cpu\", weights_only=True)\n",
        ]
        for snippet in good_cases:
            with self.subTest(snippet=snippet):
                self.assertEqual(check_source(snippet), [])


if __name__ == "__main__":
    unittest.main()
