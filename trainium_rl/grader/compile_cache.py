"""Compiled-program cache for the grader: one compile per (kernel source, argument shapes and dtypes, toolchain).

The key hashes the source's AST (comments and formatting do not count), the shapes and dtypes the kernel is traced at,
LNC, the compiler options and the neuronx-cc and nki versions. Off unless HALO_COMPILE_CACHE names a directory. Every
lookup appends {raw, norm, hit, compile_sec} to <dir>/lookups.jsonl, so exact and near-duplicate hit rates and the
compile time are measured, not assumed."""
import ast
import hashlib
import json
import os
import shutil
import tempfile
import time
from importlib import metadata

import numpy as np

_VERSIONS = "|".join(f"{p}={metadata.version(p)}" for p in ("neuronx-cc", "nki"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _norm(src: str) -> str:
    try:
        return ast.dump(ast.parse(src), annotate_fields=False)
    except SyntaxError:
        return src


def _sig(args, lnc: int, opts: str) -> str:
    return json.dumps([[list(np.shape(a)), str(np.asarray(a).dtype)] for a in args] + [lnc, opts, _VERSIONS])


def compiled(src: str | None, args, lnc: int, opts: str, compile_into) -> tuple[str, bool, float]:
    """A fresh artifacts directory holding the kernel's compiled program: copied from the cache on a hit, else filled by
    compile_into(art) and stored. Returns (art, hit, compile_sec); the caller owns and removes art."""
    root = os.environ.get("HALO_COMPILE_CACHE")
    art = tempfile.mkdtemp(prefix="nkic_")
    if not root or src is None:
        t0 = time.time()
        compile_into(art)
        return art, False, round(time.time() - t0, 3)
    sig = _sig(args, lnc, opts)
    raw, norm = _sha(src + sig), _sha(_norm(src) + sig)
    entry = os.path.join(root, norm[:2], norm)
    hit = os.path.isdir(entry)
    t0 = time.time()
    if hit:
        shutil.rmtree(art)
        shutil.copytree(entry, art)
    else:
        compile_into(art)
        tmp = tempfile.mkdtemp(prefix=".put_", dir=root)
        shutil.copytree(art, os.path.join(tmp, "a"))
        os.makedirs(os.path.dirname(entry), exist_ok=True)
        try:
            os.rename(os.path.join(tmp, "a"), entry)  # atomic publish: a concurrent writer of the same key loses the race
        except OSError:
            pass
        shutil.rmtree(tmp, ignore_errors=True)
    sec = round(time.time() - t0, 3)
    with open(os.path.join(root, "lookups.jsonl"), "a") as f:
        f.write(json.dumps({"raw": raw[:16], "norm": norm[:16], "hit": hit, "compile_sec": None if hit else sec,
                            "when": time.time()}) + "\n")
    return art, hit, sec
