"""Seeded task generator. `generate(split, n)` returns JSON-serializable tasks; `build_case` turns a task case into
kernel inputs and the float64 reference.

Splits are disjoint by construction, not only by seed: a task's key (family, variant, dtype, visible shape) hashes to a
bucket and each split draws only from its own SPLIT_BUCKETS, so no train prompt equals a dev or eval prompt. Within a
split every key appears once. The smallest family (softmax) has 256 keys: about 25 per held-out split.

A task carries a visible case (shown to the model, used by the `run` tool) and hidden cases (other shapes of the
same family and other value regimes) that only grading sees.
"""

import hashlib
import json

import numpy as np

from trainium_rl.tasks.families import FAMILIES, VARIANT_TABLES, instantiate, np_dtype

SEED_RANGES = {"train": (0, 10**8), "dev": (10**8, 2 * 10**8), "eval": (2 * 10**8, 3 * 10**8)}
TOL = {"float32": 1e-4, "bfloat16": 3e-2}  # fp32 kernels reach ~1e-7; 1e-4 blocks a silent bf16 downgrade (~3e-3)
# value regimes: (scale, offset, negate). offset 100 overflows exp in fp32/bf16 (past ~88) unless the max is subtracted.
REGIMES = {
    "randn": (1.0, 0.0, False),
    "large": (8.0, 0.0, False),
    "small": (1e-2, 0.0, False),
    "negated": (1.0, 0.0, True),
    "offset": (1.0, 100.0, False),
}
FAMILY_REGIMES = {
    "act_unary": ("randn", "large", "small", "negated"),
    "softmax": ("randn", "large", "negated", "offset"),
}
DEFAULT_REGIMES = ("randn", "large", "small", "negated")
N_HIDDEN_SHAPES = 2
N_BUCKETS = 100
SPLIT_BUCKETS = {"dev": frozenset(range(10)), "eval": frozenset(range(10, 20)), "train": frozenset(range(20, 100))}


def _task(rng: np.random.Generator, family_name: str, uid: str) -> dict:
    fam = FAMILIES[family_name]
    variant = None
    if family_name in VARIANT_TABLES:
        choices = list(VARIANT_TABLES[family_name])
        variant = choices[int(rng.integers(len(choices)))]
    torch_src, template, _ = instantiate(fam, variant)
    dtype = fam.dtypes[int(rng.integers(len(fam.dtypes)))]
    dims = [fam.sample_dims(rng) for _ in range(1 + N_HIDDEN_SHAPES)]
    regimes = FAMILY_REGIMES.get(family_name, DEFAULT_REGIMES)
    cases = [{"name": "visible", "dims": dims[0], "regime": "randn", "seed": int(rng.integers(2**31))}]
    for i, d in enumerate(dims[1:]):
        cases.append({"name": f"hidden_shape{i}", "dims": d, "regime": "randn", "seed": int(rng.integers(2**31))})
    for r in regimes[1:]:
        cases.append({"name": f"hidden_{r}", "dims": dims[0], "regime": r, "seed": int(rng.integers(2**31))})
    return {
        "id": uid,
        "family": family_name,
        "variant": variant,
        "level": fam.level,
        "dtype": dtype,
        "inputs": list(fam.inputs),
        "torch_src": torch_src,
        "template": template,
        "tol": TOL[dtype],
        "target": "trn2",
        "cases": cases,
    }


def task_key(task: dict) -> str:
    """What the model is shown: two tasks with one key render the same prompt."""
    return json.dumps([task["family"], task["variant"], task["dtype"], task["cases"][0]["dims"]], sort_keys=True)


def task_bucket(task: dict) -> int:
    return int(hashlib.sha256(task_key(task).encode()).hexdigest()[:8], 16) % N_BUCKETS


def generate(split: str, n: int, families: list[str] | None = None) -> list[dict]:
    """``n`` tasks of ``split`` with distinct keys, families in rotation; raises if a family runs out of keys."""
    names = families or sorted(FAMILIES)
    seed = SEED_RANGES[split][0]
    rng = np.random.default_rng(seed)
    buckets = SPLIT_BUCKETS[split]
    tasks, seen = [], set()
    for i in range(n):
        for _ in range(10_000):
            task = _task(rng, names[i % len(names)], f"{split}-{i}")
            key = task_key(task)
            if task_bucket(task) in buckets and key not in seen:
                break
        else:
            raise ValueError(f"family {names[i % len(names)]!r} has no unused {split} key left after {i} tasks")
        seen.add(key)
        tasks.append(task)
    return tasks


def build_case(task: dict, case: dict) -> tuple[list[np.ndarray], np.ndarray]:
    """Inputs in the task's dtype (in argument order) and the float64 reference computed from those exact values."""
    fam = FAMILIES[task["family"]]
    _, _, ref_fn = instantiate(fam, task["variant"])
    rng = np.random.default_rng(case["seed"])
    scale, offset, neg = REGIMES[case["regime"]]
    dt = np_dtype(task["dtype"])
    shapes = fam.shapes(case["dims"])
    args = []
    for name in task["inputs"]:
        a = rng.standard_normal(shapes[name]) * scale + offset
        if neg:
            a = -a
        args.append(a.astype(dt))
    ref = ref_fn(*[a.astype(np.float64) for a in args])
    return args, ref
