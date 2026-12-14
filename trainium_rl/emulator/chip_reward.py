"""The reward's time for one compiled kernel on the digital Trainium2 (the 2zw chip: functional engine + timing engine,
bundled from halo/emulator into ./chipbundle by tools/bundle_chip.py; MANIFEST.json holds every file's sha256).

chip_time(art_dir, fn, args) -> one of
  {"ns": float, "chip": {...}}                      the kernel ran: emulated time on the main core, plus the contract
  {"alarm": reason, "chip": {...}}                  the chip lacks a law (refusal) or a bundle piece: UNSCORED, never 0
  {"undefined": {key: reason}, "chip": {...}}       the program is undefined on silicon (race / uninitialised read /
                                                    out-of-bounds / hang): the grader's undefined-behaviour failure
  {"mismatch": verdict, "chip": {...}}              the compiled program's own outputs fail the grader's judge (check)
The contract ("chip"): status, brackets touched (every bracket-bearing registry value the run read, with the end used),
profile (per-engine busy time and the share of time on extrapolated laws / working values), refusals, the bundle id.
Inputs: the kernel's own arguments (the production case where the grader has it), matched to the NEFF's inputs by the
kernel parameter names in the NEFF's tensor_map.json.
"""

import glob
import hashlib
import importlib
import inspect
import json
import os
import sys

import numpy as np

BUNDLE = os.environ.get("HALO_CHIP_BUNDLE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "chipbundle")
PWP_SERVER = os.path.join(BUNDLE, "tests", "diff", "pwp", "bin", "pwp_server")
NUMBA_PIN = "0.64.0"  # the fast chip engine's numba (eval/run_eval.sh installs it)
# numpy's AVX-512 kernels (exp / log / power) and OpenBLAS's AVX-512 dot / matmul round differently in the last bit from
# the AVX2 ones, so a kernel's time depended on the host. numpy 2.4 dispatches on grouped targets, and only those names can
# be disabled; OpenBLAS picks its kernels by CPU outside numpy. Under both pins an AVX-512 host computes every op the chip
# uses bit for bit as an AMD AVX2 host does, and an AVX2 host is unchanged. Set before numpy loads, in every grading process.
NUMPY_PIN = "2.4."  # the numpy whose dispatch targets SIMD_PIN_ENV names (the grading image's)
SIMD_PIN_ENV = {"NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR", "OPENBLAS_CORETYPE": "Haswell"}
PHASES = 8  # throttle.phase: the PE throttle grid is free-running, so the reward is the mean over 8 evenly spaced phases
UB_KEYS = {"RACE": "race", "UNINIT_READ": "uninitialized_read", "OOB": "out_of_bounds", "HANG": "race",
           "PSUM_ACCUMULATE_UNINIT": "uninitialized_read"}


def bundle_chip_hash() -> str:
    """the chip hash the bundle was built at (MANIFEST.json chip_hash), or 'missing'."""
    try:
        with open(os.path.join(BUNDLE, "MANIFEST.json"), encoding="utf-8") as fh:
            return json.load(fh).get("chip_hash") or "unstamped"
    except (OSError, ValueError):
        return "missing"


def verify_chip_runtime() -> None:
    """Raises unless the chip can time a kernel here: numba installed at NUMBA_PIN (the public Halo image has only the
    numba-cuda namespace, where `import numba` succeeds empty and every kernel's time becomes a chip error, so every
    episode would be held out with no gradient) and the bundle intact against its manifest."""
    numba = sys.modules.get("numba") or importlib.import_module("numba")
    version = getattr(numba, "__version__", None)
    if version != NUMBA_PIN:
        raise RuntimeError(f"the chip needs numba=={NUMBA_PIN}, found {version or 'only the numba-cuda namespace package'}:"
                           f" pip install numba=={NUMBA_PIN} (eval/run_eval.sh does)")
    faults = find_bundle_faults()
    if faults:
        raise RuntimeError(f"the chip bundle differs from its MANIFEST ({'; '.join(faults[:5])}): rebuild it with "
                           "tools/bundle_chip.py")


def find_bundle_faults() -> list[str]:
    """every way the bundle on disk differs from its manifest (bytecode caches aside)"""
    with open(os.path.join(BUNDLE, "MANIFEST.json"), encoding="utf-8") as f:
        files = json.load(f)["files"]
    on = {os.path.relpath(os.path.join(d, n), BUNDLE).replace(os.sep, "/") for d, _, ns in os.walk(BUNDLE) for n in ns
          if "__pycache__" not in d}
    faults = [f"extra file {x}" for x in sorted(on - set(files) - {"MANIFEST.json"})]
    faults += [f"missing file {x}" for x in sorted(set(files) - on)]
    for rel, sha in files.items():
        if rel in on:
            with open(os.path.join(BUNDLE, rel), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != sha:
                    faults.append(f"changed file {rel}")
    return faults


def _pwp_tables() -> str | None:
    """the neuronx-cc pwp tables where the chip's ACT server runs natively: HALO_PWP_TABLES, else the installed package's."""
    t = os.environ.get("HALO_PWP_TABLES")
    if t:
        return t
    try:
        import neuronxcc  # noqa: PLC0415 - present only in the compiler image
    except ImportError:
        return None
    p = os.path.join(os.path.dirname(neuronxcc.__file__), "pwp", "pwp_jsons")
    return p if os.path.isdir(p) else None


def verify_numpy_dispatch() -> None:
    """raises where numpy or OpenBLAS can dispatch an AVX-512 kernel: the chip's numerics (and so a kernel's time) would
    depend on the host"""
    if not np.__version__.startswith(NUMPY_PIN):
        raise RuntimeError(f"numpy {np.__version__}: the SIMD pins were verified on numpy {NUMPY_PIN} (its dispatch target "
                           f"names); install numpy=={NUMPY_PIN}.* in the grading image")
    feats = np._core._multiarray_umath.__cpu_features__
    if not (feats.get("AVX2") and feats.get("FMA3")):
        raise RuntimeError("this host has no AVX2 + FMA3: the chip's numerics were verified only on x86-64-v3 hosts")
    live = sorted(k for k in SIMD_PIN_ENV["NPY_DISABLE_CPU_FEATURES"].split() if feats.get(k))
    blas = os.environ.get("OPENBLAS_CORETYPE")
    if live or blas != SIMD_PIN_ENV["OPENBLAS_CORETYPE"]:
        raise RuntimeError(f"numpy dispatch targets {live} live, OPENBLAS_CORETYPE={blas!r}: the chip's results would depend on "
                           f"the host CPU. Set {SIMD_PIN_ENV} before numpy loads in the grading process")


def _chip():
    verify_numpy_dispatch()
    faults = find_bundle_faults()
    if faults:
        raise RuntimeError(f"the chip bundle differs from its MANIFEST ({'; '.join(faults[:5])}): rebuild it with tools/bundle_chip.py")
    if BUNDLE not in sys.path:
        sys.path.insert(0, BUNDLE)
    from chip import pwp as PWP  # noqa: PLC0415
    tables = _pwp_tables()
    if tables:
        PWP.TABLES = tables
    if not os.environ.get("HALO_PWP_LOCAL") and os.path.isfile(PWP_SERVER):
        # the ACT numerics server runs as a child process beside the chip (its binary ships in the bundle; a checkout can
        # drop the executable bit, and the jail binds the bundle read-only, so eval/run_eval.sh restores it before)
        if not os.access(PWP_SERVER, os.X_OK):
            raise PermissionError(f"{PWP_SERVER} is not executable: chmod +x it (trainium_rl/eval/run_eval.sh does)")
        os.environ["HALO_PWP_LOCAL"] = PWP_SERVER
    from chip import frontend as F  # noqa: PLC0415
    from chip import timing as T  # noqa: PLC0415
    from chip import version as V  # noqa: PLC0415
    if V.CHIP_HASH != bundle_chip_hash():
        raise RuntimeError(f"loaded chip {V.CHIP_HASH[:16]} differs from the bundle manifest {bundle_chip_hash()[:16]}: rebuild the bundle")
    from chip.fast import timing_bridge as TB  # noqa: PLC0415  (identity-verified fast engine; raises on any fallback)
    return F, T, TB


def _inputs(n, fn, args) -> dict:
    tm = {}
    for k, v in n.members.items():
        if k.endswith("tensor_map.json"):
            tm.update(json.loads(v))
    try:
        names = list(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        names = []
    byname = dict(zip(names, args))
    out = {}
    for var, m in tm.items():
        if m.get("kind") != "input":
            continue
        p = (m.get("kernel_param_name") or var).replace(".must_alias_input", "")
        if p not in byname:
            raise KeyError(f"NEFF input {var!r} (kernel parameter {p!r}) has no matching argument among {names}")
        out[var] = np.ascontiguousarray(byname[p])
    return out


def _held_out(F, n) -> str | None:
    """the scope rule for raw instruction bytes (a kernel calling inline_asm_bytes; `raw`): a row with an opcode, form or
    field value never observed from the compiler is rejected with its reason. A kernel without raw bytes is compiler output
    and is never checked here: the check's observed sets are not complete enough to judge compiler output (979 compiled
    NEFFs: 79 flagged, every one a stale list, a missing Pool form or a deliberate fault test)."""
    s = F.scope(n)
    if s.status == "in":
        return None
    c, e, i, op, why = s.reasons[0]
    return (f"instruction {i} on {c}/{e} (opcode {op:#04x}): {why}" if isinstance(op, int) and op >= 0 else str(why))[:300]


def _kernel_outputs(outs: dict):
    """the NEFF's output tensors in the kernel's return order (output_0, output_1, ...): one array, or a tuple."""
    keys = sorted((k for k in outs if k.startswith("output_")), key=lambda k: int(k.split("_")[1]))
    if not keys or len(keys) != len(outs):
        raise KeyError(f"NEFF outputs {sorted(outs)} are not output_0..output_k")
    vals = tuple(outs[k] for k in keys)
    return vals[0] if len(vals) == 1 else vals


THROTTLE_PERIOD_NS = 8192 / 2.4      # throttle.period: 8,192 PE cycles at 2.4 GHz
EDGE = (0.45, 0.60)                  # scoring.THROTTLE_EDGE


def throttle_edge_windows(res: dict) -> int:
    """Audit input (10 Dec): throttle windows on the main core's phase-0 grid that END with the PE throttled and its
    utilization (issue occupancy of PE instances: issue to the next PE issue, capped by the end, over one window) inside
    EDGE, where the release decision sits on silicon's uncertain edge. Counts only; the reward never reads it."""
    pe = sorted((o["x"], o["end"]) for o in (res.get("instances") or []) if o.get("engine") == "PE" and o.get("core") == "sg00")
    if not pe:
        return 0
    occ = [(x, min(e, pe[i + 1][0]) if i + 1 < len(pe) else e) for i, (x, e) in enumerate(pe)]
    ham = sorted((t, str(s).startswith("8/8")) for t, s in (res.get("ham") or []))
    P = THROTTLE_PERIOD_NS
    n = 0
    k = int(occ[0][0] // P) + 1
    last = occ[-1][1]
    while (k - 1) * P < last:
        g = k * P
        hi = False
        for t, h in ham:
            if t <= g + 1e-6:
                hi = h
        if not hi:
            u = sum(max(0.0, min(e, g) - max(x, g - P)) for x, e in occ) / P
            n += EDGE[0] <= u <= EDGE[1]
        k += 1
    return n


def chip_time(art_dir: str, fn, args, check=None, raw=False) -> dict:
    """check: f(kernel outputs) -> {"ok": bool, ...}, the grader's judge on the same inputs. A compiled program whose
    own outputs fail it returns {"mismatch": verdict}: the kernel is wrong on the hardware whatever the simulator said."""
    info = {"bundle": bundle_chip_hash()}
    neffs = sorted(glob.glob(os.path.join(art_dir, "**", "*.neff"), recursive=True))
    if not neffs:
        return {"alarm": "no_neff", "chip": info}
    try:
        F, T, TB = _chip()
    except Exception as e:  # noqa: BLE001
        return {"alarm": f"chip bundle unavailable: {type(e).__name__}: {str(e)[:160]}", "chip": info}
    nf = next((p for p in neffs if os.path.basename(p) == "kernel.neff"), neffs[0])
    try:
        n = F.load(nf)
        held = _held_out(F, n) if raw else None
        if held:
            return {"held_out": held, "chip": info}
        inputs = _inputs(n, fn, args)
        T.RUNTIME = None                                   # the pinned runtime's working values
        # HALO_BRACKETS (sensitivity runs only, never the reward): pin registry brackets to an end, e.g. {"sbuf.dma_compute": "none"}
        pin = json.loads(os.environ.get("HALO_BRACKETS") or "{}") or None
        res = TB.predict(n, inputs, brackets=pin, phases=PHASES)
    except Exception as e:  # noqa: BLE001 - a chip defect is the chip's gap: unscored, logged
        return {"alarm": f"chip error: {type(e).__name__}: {str(e)[:200]}", "chip": info}
    info.update(brackets=res.get("brackets_touched") or {}, law_use=res.get("law_use"), working_use=res.get("working_use"),
                hbm_peak_B_per_ns=res.get("hbm_peak_B_per_ns"), hbm_over_cap_ns=res.get("hbm_over_cap_ns"), phase_totals=res.get("phase_totals"),
                engine=res.get("engine"), chip_hash=res.get("chip_hash"), corner_totals=res.get("corner_totals"),
                corner_design=res.get("corner_design"), total_ns_working=res.get("total_ns_working"))
    if res.get("refused"):
        r0 = res["refused"][0]
        status = r0.get("id", "")
        info["refused"] = res["refused"][:20]
        if status in ("func.hang", "func.step_limit"):   # the engine's run status: a deadlock or a runaway loop is the kernel's
            return {"undefined": {"race": f"hang: {r0.get('reason', '')[:200]}"}, "chip": info}
        if status == "func.OOB" or "OOB" in str(r0.get("reason", ""))[:40]:
            return {"undefined": {"out_of_bounds": str(r0.get("reason", ""))[:200]}, "chip": info}
        return {"alarm": f"no law: {status}: {str(r0.get('reason', ''))[:160]}", "chip": info}
    ub = {}
    for e in res.get("events") or []:
        key = UB_KEYS.get(e.get("kind"))
        if key and key not in ub:
            ub[key] = f"{e.get('kind')}: {e.get('reason', '')}"[:200]
    busy = {}
    for o in res.get("instances") or []:
        busy[o["engine"]] = busy.get(o["engine"], 0.0) + (o["end"] - o["x"])
    # DMA: per queue, the 16 engines' idle share over the queue's active span (first packet start .. last packet end)
    dq = {}
    for q, pk in (res.get("dma") or {}).items():
        if q.endswith("-desc") or not pk: continue
        name = q.rsplit("-E", 1)[0]
        d = dq.setdefault(name, [float("inf"), 0.0, 0.0])
        for s_, e_, _ in pk:
            d[0] = min(d[0], s_); d[1] = max(d[1], e_); d[2] += e_ - s_
    dma_idle = {q: round(1 - b_ / (16 * (e_ - s_)), 3) for q, (s_, e_, b_) in dq.items() if e_ > s_}
    info.update(status="done", profile={k: round(v, 1) for k, v in busy.items()}, dma_idle=dma_idle,
                events=[e.get("kind") for e in (res.get("events") or [])][:20],
                throttle_edge_windows=throttle_edge_windows(res),
                dma_transpose_share=round(float((res.get("working_use") or {}).get("dma.transpose_rate", 0.0)), 4))
    if ub:
        return {"undefined": ub, "chip": info}
    if res.get("outputs_unknown") and res.get("unknown_kinds") == ["rng"]:
        # every UNKNOWN came from the hardware PRNG: the output is not a function of the kernel and its inputs on silicon
        return {"undefined": {"nondeterministic_output": f"PRNG values reach outputs {res['outputs_unknown']}"}, "chip": info}
    if check is not None and res.get("outputs_unknown"):
        # an output depends on an instruction whose numerics the chip lacks: the chip's gap, unscored, never a verdict
        return {"alarm": f"unsourced numerics reach outputs {res['outputs_unknown']}: {res.get('unknowns')}"[:300], "chip": info}
    if check is not None:
        try:
            verdict = check(_kernel_outputs(res.get("outputs") or {}))
        except Exception as e:  # noqa: BLE001 - a shape / dtype the judge cannot read is the program's failure
            verdict = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        info["compiled_check"] = verdict
        if not verdict.get("ok"):
            return {"mismatch": verdict, "chip": info}
    if res.get("total_ns") is None:
        return {"alarm": "chip returned no total", "chip": info}
    return {"ns": float(res["total_ns"]), "chip": info}


def _inplace_vars(n, fn, inplace) -> list[tuple[str, str, dict]]:
    """(kernel parameter name, program HBM variable, tensor_map entry) of each input at positions ``inplace``, matched
    through the compiled function's own signature."""
    names = list(inspect.signature(fn).parameters)
    tm = {}
    for k, v in n.members.items():
        if k.endswith("tensor_map.json"):
            tm.update(json.loads(v))
    by_param = {(meta.get("kernel_param_name") or var).replace(".must_alias_input", ""): var
                for var, meta in tm.items() if meta.get("kind") == "input"}
    return [(names[i], by_param[names[i]], tm[by_param[names[i]]]) for i in inplace]


def _inplace_finals(m, vars_) -> tuple[list, dict]:
    """(final contents of the in-place inputs ``vars_`` (_inplace_vars), {name: race words}) after the run: the bytes the
    program left in those input tensors, read as the host would at kernel end, and how many of them were last written
    with no happens-before edge to the end of every engine (the race rule chip.func Machine.outputs applies to outputs)."""
    tmap_dt = importlib.import_module("chip.func").TMAP_DT
    if m.hb.end is None:
        m.hb.analyze()
    finals, races = [], {}
    for name, var, meta in vars_:
        v = m.hbm[var]
        a = v.b.copy().view(tmap_dt.get(meta.get("dtype"), np.uint8))
        shape = meta.get("tf_shape") or v.meta.get("shape")
        finals.append(a.reshape(shape) if shape and int(np.prod(shape)) == a.size else a)
        sh = m.hb.sh.get(id(v))
        if sh is None:
            continue                                   # never written: nothing to race
        wa = sh["wa"]
        hit = wa >= 0
        bad = hit.copy()
        bad[hit] = m.hb.end[wa[hit]] < sh["wc"][hit]
        for wd, rec in sh["split"].items():
            bad[wd] = any(int(rec[b, 0]) >= 0 and m.hb.end[int(rec[b, 0])] < rec[b, 1] for b in range(4))
        if bad.any():
            races[name] = int(bad.sum())
    return finals, races


def chip_outputs(art_dir: str, fn, args, check, raw=False, inplace=()) -> dict:
    """The compiled program's results on one input, functional engine only (no timing): {"ok": verdict} when ``check``
    passes, else {"mismatch": verdict} / {"undefined": ...} / {"alarm": reason}, as chip_time. ``inplace``: positions
    of inputs the kernel updates in place; their final contents follow the kernel's outputs into ``check``, and a write
    to them with no happens-before edge to kernel end is a race."""
    info = {"bundle": bundle_chip_hash()}
    neffs = sorted(glob.glob(os.path.join(art_dir, "**", "*.neff"), recursive=True))
    if not neffs:
        return {"alarm": "no_neff", "chip": info}
    try:
        F, T, TB = _chip()
        nf = next((p for p in neffs if os.path.basename(p) == "kernel.neff"), neffs[0])
        n = F.load(nf)
        held = _held_out(F, n) if raw else None
        if held:
            return {"held_out": held, "chip": info}
        m = TB.executed(n, _inputs(n, fn, [np.array(a, copy=True) for a in args]), False)  # never the caller's buffers
        vars_ = _inplace_vars(n, fn, inplace) if inplace else []
    except Exception as e:  # noqa: BLE001 - a refusal or chip defect: the same classes as chip_time's
        reason = f"{type(e).__name__}: {str(e)[:200]}"
        if any(k in reason for k in ("HANG", "hang", "STEP_LIMIT")):
            return {"undefined": {"race": f"hang: {reason}"}, "chip": info}
        if "OOB" in reason:
            return {"undefined": {"out_of_bounds": reason}, "chip": info}
        return {"alarm": f"chip error: {reason}", "chip": info}
    ub = {}
    for e in m.events:
        key = UB_KEYS.get(e.kind)
        if key and key not in ub:
            ub[key] = f"{e.kind}: {getattr(e, 'reason', '')}"[:200]
    if ub:
        return {"undefined": ub, "chip": info}
    judged = {var for _, var, _ in vars_}  # outputs and the inputs updated in place
    unknown = sorted(k for k, v in m.hbm.items() if (v.type == "output" or k in judged) and v.u.any())
    kinds = sorted({u.get("kind", "unsourced") for u in getattr(m, "unknowns", [])})
    if unknown and kinds == ["rng"]:
        return {"undefined": {"nondeterministic_output": f"PRNG values reach outputs {unknown}"}, "chip": info}
    if unknown:
        return {"alarm": f"unsourced numerics reach outputs {unknown}: {list(getattr(m, 'unknowns', []))[:3]}"[:300], "chip": info}
    finals = []
    if inplace:
        try:
            finals, races = _inplace_finals(m, vars_)
        except Exception as e:  # noqa: BLE001 - the readback is the grader's: its failure is unscored, never the kernel's
            return {"alarm": f"in-place readback: {type(e).__name__}: {str(e)[:200]}", "chip": info}
        if races:
            return {"undefined": {"race": f"in-place input words last written with no happens-before edge to kernel end: "
                                          f"{races}"[:200]}, "chip": info}
    try:
        outs = _kernel_outputs(m.outputs(check=False))
        verdict = check((*(outs if isinstance(outs, tuple) else (outs,)), *finals) if inplace else outs)
    except Exception as e:  # noqa: BLE001
        verdict = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    return {"ok": verdict, "chip": info} if verdict.get("ok") else {"mismatch": verdict, "chip": info}
