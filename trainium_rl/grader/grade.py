"""Grade a model-written kernel: G0 lint, then a sandboxed subprocess for G1/G2 simulate-and-check and G3/G4
compile-and-predict, then the score.

score s = clip(log(t_naive / t) / log(t_naive / T), 0, 1): the share of the log-distance from the task's naive
template to the roofline T that the kernel covers. T uses NeuronCore-v3 (trn2, one core) spec-sheet peaks.
objective = correct * (CORRECT_WEIGHT + (1 - CORRECT_WEIGHT) * s).
"""

import ast
import functools
import json
import math
from pathlib import Path

from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from trainium_rl.tasks.families import FAMILIES

REPO_ROOT = Path(__file__).resolve().parents[2]
CORRECT_WEIGHT = 0.6
# NeuronCore-v3 (Trainium2), one physical core at LNC=1. Sources: NKI Trainium2 architecture guide (79 / 20 dense
# TFLOPS bf16 / fp32 per core; 2.9 TB/s HBM per 8-core chip); vector = Vector engine 0.96 GHz x 512 (16-bit) or
# 256 (fp32) lanes plus Scalar engine 1.2 GHz x 128 lanes.
PEAK = {
    "mm": {"bfloat16": 79e12, "float32": 20e12},
    "vec": {"bfloat16": 0.96e9 * 512 + 1.2e9 * 128, "float32": 0.96e9 * 256 + 1.2e9 * 128},
    "hbm_bytes_per_s": 2.9e12 / 8,
}
DTYPE_BYTES = {"float32": 4, "bfloat16": 2}
FORBIDDEN_NAMES = {
    "exec",
    "eval",
    "open",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "isinstance",
    "type",
    "hasattr",
    "__builtins__",
}
ALLOWED_IMPORTS = {"nki", "numpy", "math"}
TIMEOUT_S = {"run": 90, "submit": 240}
SANDBOX_MEMORY_MB = 6144  # nki's MLIR compile of a large kernel needs several GiB of address space
# The grader modules the sandboxed program imports, shipped into its working directory.
SANDBOX_SOURCES = (
    "trainium_rl/__init__.py",
    "trainium_rl/grader/__init__.py",
    "trainium_rl/grader/run_kernel.py",
    "trainium_rl/tasks/__init__.py",
    "trainium_rl/tasks/families.py",
    "trainium_rl/tasks/generate.py",
)
LAUNCHER = (
    "import os\nos.environ['NEURON_LOGICAL_NC_CONFIG'] = '1'\nfrom trainium_rl.grader.run_kernel import main\nmain()\n"
)


def roofline_ns(task: dict, dims: dict) -> float:
    fam = FAMILIES[task["family"]]
    mm, vec, elems = fam.work(dims)
    dt = task["dtype"]
    t = max(mm / PEAK["mm"][dt], vec / PEAK["vec"][dt], elems * DTYPE_BYTES[dt] / PEAK["hbm_bytes_per_s"])
    return t * 1e9


def _is_local_store(node: ast.AST) -> bool:
    """Subscript stores into a tensor view (out[i] = ...) are kernel code; attribute stores never are."""
    return isinstance(node, ast.Subscript)


def lint(src: str) -> str | None:
    """G0: None if the source passes, else the reason. Static only; the compile gate catches what tracing rejects."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    kernels = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel"]
    if not kernels:
        return "define a top-level function named `kernel` decorated with @nki.jit"
    if not any(ast.unparse(d).endswith("jit") for d in kernels[0].decorator_list):
        return "`kernel` must be decorated with @nki.jit"
    for stmt in tree.body:
        if (
            not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            and not (
                isinstance(stmt, ast.Assign)
                and all(isinstance(t, ast.Name) for t in stmt.targets)
                and isinstance(stmt.value, (ast.Constant, ast.Tuple, ast.BinOp, ast.UnaryOp))
            )
            and not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
        ):
            return "module level may hold only imports, function definitions and constant assignments"
        if isinstance(stmt, ast.Assign) and any(isinstance(n, ast.Call) for n in ast.walk(stmt.value)):
            return "module-level constants may not call functions"
        if isinstance(stmt, ast.FunctionDef) and any(
            ast.unparse(d) not in ("nki.jit", "jit") for d in stmt.decorator_list
        ):
            return "the only decorator allowed is @nki.jit"
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Attribute, ast.Subscript))
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and not _is_local_store(node)
        ):
            return "assigning to an attribute is not allowed"
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global / nonlocal are not allowed"
        if isinstance(node, ast.While):
            return "while loops are not allowed: loop with nl.affine_range / nl.sequential_range / nl.static_range"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import of `{m}` is not allowed (only nki, numpy, math)"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"`{node.id}` is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"dunder attribute `{node.attr}` is not allowed"
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id in ("np", "numpy"):
                return "numpy is not allowed inside functions: compute with nki.isa / nki.language"
    return None


@functools.cache
def _sandbox():
    """Backend from HALO_SANDBOX_BACKEND (bubblewrap without network for RL; local where namespaces are refused)."""
    sandbox = build_sandbox(memory_limit_mb=SANDBOX_MEMORY_MB)
    warn_if_unisolated(sandbox, "trainium_rl grader")
    return sandbox


@functools.cache
def _sources() -> dict[str, str]:
    return {rel: (REPO_ROOT / rel).read_text(encoding="utf8") for rel in SANDBOX_SOURCES}


def execute(kernel_src: str, task: dict, cases: list[dict], compile_: bool = True, timeout: int = 240) -> dict:
    """Raises SandboxInfraError when the backend, not the kernel, failed, so the episode leaves the GRPO baseline."""
    req = json.dumps(
        {"kernel_src": kernel_src, "task": task, "cases": cases, "compile": compile_, "stop_on_fail": True}
    )
    r = _sandbox().run(LAUNCHER, stdin=req, timeout=timeout, language="python", files=_sources())
    if r.error:
        raise SandboxInfraError(f"grader sandbox failed: {r.error}")
    if r.timed_out:
        return {"stage": "timeout", "error": f"kernel run exceeded {timeout} s"}
    marker = r.stdout.rfind("@@RESULT@@")
    if marker < 0:
        return {"stage": "crash", "error": (r.error or r.agent_fault or r.stderr or r.stdout)[-1500:]}
    return json.loads(r.stdout[marker + len("@@RESULT@@") :])


_NAIVE_CACHE: dict[str, float] = {}


def naive_ns(task: dict) -> float | None:
    key = json.dumps([task["family"], task["variant"], task["dtype"], task["cases"][0]["dims"]], sort_keys=True)
    if key not in _NAIVE_CACHE:
        r = execute(task["template"], task, task["cases"][:1], compile_=True)
        _NAIVE_CACHE[key] = r.get("pred_ns")
    return _NAIVE_CACHE[key]


def score(task: dict, result: dict) -> dict:
    correct = bool(result.get("correct")) and bool(result.get("compiled"))
    out = {"correct": correct, "s": 0.0, "pct_roofline": 0.0}
    if not correct:
        out["objective"] = 0.0
        return out
    t = float(result["pred_ns"])
    T = roofline_ns(task, task["cases"][0]["dims"])
    tn = naive_ns(task) or t
    s = 0.0 if tn <= T * 1.0001 else math.log(tn / t) / math.log(tn / T)
    out.update(s=max(0.0, min(1.0, s)), pct_roofline=min(1.0, T / t), pred_ns=t, naive_ns=tn, roofline_ns=T)
    out["objective"] = CORRECT_WEIGHT + (1 - CORRECT_WEIGHT) * out["s"]
    return out


def grade(task: dict, kernel_src: str, mode: str = "submit") -> dict:
    """mode 'run' checks the visible case only (the model's tool); 'submit' checks every case (the reward)."""
    reason = lint(kernel_src)
    if reason:
        return {"stage": "lint", "error": reason, "correct": False, "objective": 0.0, "s": 0.0, "pct_roofline": 0.0}
    cases = task["cases"][:1] if mode == "run" else task["cases"]
    result = execute(kernel_src, task, cases, compile_=True, timeout=TIMEOUT_S[mode])
    return {**result, **score(task, result)}
