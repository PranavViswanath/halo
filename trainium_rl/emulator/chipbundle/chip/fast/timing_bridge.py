"""timing.predict through the fast engine. chip/timing.py consumes the functional engine's EXECUTED trace through
timing.executed(neff, inputs, proposed) (a chip.func.Machine with trace = []). predict() here runs chip.timing.predict
itself (whatever its current code) with that one function bound to the fast machine for the duration of the call;
nothing else in timing changes. The fast machine produces the same trace records (tests/fast/test_identity.py --trace).
The event engine: chip.timing.Sim is bound to chip.fast.sim.FastSim for the call when sim.sim_ok() (the reference Sim
source equals the one verified by tests/fast/test_sim.py), else the reference Sim runs."""
import threading

from chip import func as FN, timing as T, frontend as F
from chip.fast import engine as E, drift, sim as SIM
from chip.version import CHIP_HASH

FAST_SIM = True          # tests/fast/test_sim.py toggles this (and FORCE_SIM) to compare against the reference Sim
PARALLEL_PHASES = True   # phase re-runs in forked workers (Linux; HALO_SIM_WORKERS, default min(7, cpus - 1))
FORCE_SIM = False        # use FastSim even if the Sim source is not the verified one (identity tests only)

_LOCK = threading.RLock()


ORIG_EXECUTED = T.executed


def executed(neff, inputs, proposed):
    """chip.timing.executed with chip.fast.engine.FastMachine (same refusals, same order)."""
    from chip import pinned as P
    prog = E.program(neff, proposed)
    if prog['faults']: raise T.Refuse('func.load', f"load error: {prog['faults'][0]}")
    if prog['unmodeled']: raise T.Refuse('func.translation', f"{prog['unmodeled'][0]}")
    pre = prog['prescan']
    if pre: raise T.Refuse('func.not_modeled', f"{pre[0]['opcode']} {pre[0]['field']}: {pre[0]['reason']}")
    m = E.FastMachine(neff, inputs, proposed=proposed, policy='eager', prog=prog); m.trace = []
    try:
        st = m.run()
    except (FN.NotModeled, E.FastLimit) as x:
        FALLBACKS.append(f'{type(x).__name__}: {x}'[:200])
        # a form the fast engine does not execute (unsourced numerics run access-only, with UNKNOWN-value tracking, in
        # the reference machine only), or a representation limit of the fast race detector (FastLimit: split records /
        # clock width): the whole kernel runs on the reference engine, which IS the chip (the fast engine only mirrors it)
        return ORIG_EXECUTED(neff, inputs, proposed)
    if st != 'done': raise T.Refuse('func.' + st, '; '.join(e.reason for e in m.events if e.kind in ('HANG', 'STEP_LIMIT'))[:300])
    bad = [e for e in m.events if e.kind in ('OOB', 'LOAD_ERROR')]
    if bad: raise T.Refuse('func.fault', f'{bad[0].kind} {bad[0].opcode} row {bad[0].index}: {bad[0].reason}')
    # undefined behaviour on the SCORED path: happens-before race detection over the logged pass (exact semaphore edges)
    # and the end-of-kernel output checks (output bytes never written / last write not ordered before kernel end)
    try:
        m.hb.analyze(); m.outputs(check=True)
    except E.FastLimit as x:
        FALLBACKS.append(f'{type(x).__name__}: {x}'[:200])
        # the fast detector's representation limit can also be hit while analysing (split records / clock width): the
        # whole kernel runs on the reference engine, which IS the chip
        return ORIG_EXECUTED(neff, inputs, proposed)
    return m


FALLBACKS = []     # reasons the current predict's functional pass left the fast engine (under _LOCK)


def predict(neff, inputs=None, brackets=None, proposed=False, phases=None):
    tags = []
    if E.NUMBA is None: tags.append(drift.fallback('numba unavailable (functional execution)'))
    elif E.DELEGATE_ON_DRIFT and drift.changed(): tags.append(drift.fallback(f'reference pieces changed ({", ".join(drift.changed())})'))
    fast_exec = not tags
    fast_sim = FAST_SIM and SIM.FastSim is not None and (FORCE_SIM or SIM.sim_ok())
    if FAST_SIM and not fast_sim: tags.append(drift.fallback('FastSim not verified against the current chip.timing.Sim (sim_ok False)'))
    engine = dict(exec='fast' if fast_exec else tags[0], sim='fast' if fast_sim else ('reference (FAST_SIM off)' if not FAST_SIM else tags[-1]))
    if not fast_exec and not fast_sim:
        res = T.predict(neff, inputs, brackets=brackets, proposed=proposed, phases=phases); res['engine'] = engine; res['chip_hash'] = CHIP_HASH; return res
    with _LOCK:
        orig, orig_sim = T.executed, T.Sim
        if fast_exec: T.executed = executed
        if fast_sim:
            T.Sim = SIM.FastSim
            neff_ = F.load(neff) if isinstance(neff, str) else neff
            SIM.CTX.update(on=True, built=0, phases=phases, phase_bracket='throttle.phase' in (brackets or {}),
                           workers=SIM._workers() if PARALLEL_PHASES else 0,
                           main='sg00' if 'sg00' in neff_.cores else sorted(neff_.cores)[0])
            neff = neff_
        def _corner_reset():          # a new corner = other cost values: FastSim's phase shortcut / workers must not carry over
            SIM._reap(); SIM.CTX.update(on=False)
        T.CORNER_HOOK = _corner_reset if fast_sim else None
        try:
            FALLBACKS.clear()
            res = T.predict(neff, inputs, brackets=brackets, proposed=proposed, phases=phases)
            if FALLBACKS:     # the functional pass ran on the reference engine (correct, slower): a counted status
                engine = dict(engine, exec='reference (fast-engine fallback)', fallback=sorted(set(FALLBACKS))[:4])
            res['engine'] = engine; res['chip_hash'] = CHIP_HASH; return res
        finally:
            T.executed, T.Sim = orig, orig_sim; T.CORNER_HOOK = None
            SIM._reap()
