"""Drift guard. The fast engine reproduces specific reference code (copied handlers, replaced memory / detector / PE
paths). chip/func.py, chip/pe.py and chip/timing.py are edited concurrently by the coordinator: if any reproduced piece
changes, the fast path is no longer verified against it. VERIFIED holds the sha256 of each piece's source as it was when
tests/fast/test_identity.py last passed; changed() lists the pieces whose source differs now. chip.fast.engine.run and
chip.fast.timing_bridge.predict then DELEGATE to the reference (never a silent difference) and warn once.
Record after a passing identity run: python -m chip.fast.drift --record"""
import hashlib, inspect, json, os, sys, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, 'verified.json')


def _closure_fn(wrapper, name):
    for c in (wrapper.__closure__ or ()):
        if callable(c.cell_contents) and getattr(c.cell_contents, '__name__', '') == name:
            return c.cell_contents
    return wrapper


def pieces():
    from chip import func as FN, pe as PE, timing as T
    M = FN.Machine
    out = {
        'func.Machine.issue': _closure_fn(M.issue, 'issue'), 'func.Machine.waits': _closure_fn(M.waits, 'waits'),
        'func.Machine.complete_dma': _closure_fn(M.complete_dma, 'complete_dma'),
        'func.Machine': M, 'func.Event': FN.Event, 'func._chip_index': FN._chip_index, 'func._bytes_index': FN._bytes_index,
        'func.enqueue': FN.enqueue, 'func.ap_offsets': FN.ap_offsets,
        'func.HB': FN.HB, 'func.h_02': FN.h_02, 'func.h_d4': FN.h_d4, 'func.h_c1': FN.h_c1,
        'func._side_read': FN._side_read, 'func._side_write': FN._side_write, 'func._patch_last': FN._patch_last,
        'func.run': FN.run, 'func._one': FN._one, 'pe.matmul_pass': PE.matmul_pass, 'timing.executed': T.executed,
    }
    return {k: hashlib.sha256(inspect.getsource(v).encode()).hexdigest() for k, v in out.items()}


_STATE = {}
REFERENCE_OK = os.environ.get('HALO_CHIP_REFERENCE_OK') == '1'


class Unverified(RuntimeError):
    """the fast path cannot run as verified and no explicit opt-in to the reference engine was given."""


def fallback(why):
    """every place the fast path would hand a call to the reference calls this first. Default: raise (a silent fallback
    once made a reference result read as a fast-path identity, 2zw-FAM review). HALO_CHIP_REFERENCE_OK=1: allowed, and the
    caller records engine='reference: <why>' in its result so no report can read it as the fast path."""
    if REFERENCE_OK: return f'reference: {why}'
    raise Unverified(f'chip.fast: {why}: refusing to fall back to the reference engine silently. Re-run '
                     'tests/fast/test_identity.py + python -m chip.fast.drift --record, or set HALO_CHIP_REFERENCE_OK=1 '
                     'to run the reference engine explicitly (recorded in the result)')


def changed():
    if 'changed' not in _STATE:
        try: ver = json.load(open(PATH))
        except Exception: ver = {}
        now = pieces()
        _STATE['changed'] = sorted(k for k in now if ver.get(k) != now[k])
    return _STATE['changed']


if __name__ == '__main__':
    if '--record' in sys.argv:
        json.dump(pieces(), open(PATH, 'w'), indent=1, sort_keys=True); print('recorded', PATH)
    else:
        print(json.dumps(changed()))
