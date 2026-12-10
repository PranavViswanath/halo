"""The grader sandbox ships SANDBOX_SOURCES only: every trainium_rl module run_kernel imports, at any depth, is in it."""
import ast
from pathlib import Path

from trainium_rl.grader.grade import SANDBOX_SOURCES

ROOT = Path(__file__).resolve().parents[2]


def _imports(rel: str) -> set[str]:
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("trainium_rl"):
            mods.add(node.module)
            mods.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names if a.name.startswith("trainium_rl"))
    out = set()
    for m in mods:
        p = m.replace(".", "/")
        if (ROOT / f"{p}.py").is_file():
            out.add(f"{p}.py")
    return out


def test_every_module_run_kernel_imports_is_shipped():
    seen, todo = set(), ["trainium_rl/grader/run_kernel.py"]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        todo.extend(_imports(rel) - seen)
    missing = sorted(seen - set(SANDBOX_SOURCES))
    assert not missing, f"run_kernel imports modules the sandbox does not ship: {missing}"
