"""Seeded task generator. `generate(seed, n)` returns JSON-serializable tasks; `build_case` turns a task case into
kernel inputs and the float64 reference. Train and eval draw from disjoint seed ranges (see SEED_RANGES).

A task carries a visible case (shown to the model, used by the `run` tool) and hidden cases (other shapes of the
same family and other value regimes) that only grading sees.
"""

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


def generate(seed: int, n: int, families: list[str] | None = None) -> list[dict]:
    names = families or sorted(FAMILIES)
    rng = np.random.default_rng(seed)
    return [_task(rng, names[i % len(names)], f"s{seed}-{i}") for i in range(n)]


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
