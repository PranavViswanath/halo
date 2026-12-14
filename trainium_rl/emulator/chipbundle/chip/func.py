"""FUNCTIONAL ENGINE of the digital Trainium2 (finish-the-chip step 2; LEDGER 2zx-F, sub-builder: unverified until reproduced).

Executes a compiled NEFF on explicit state, per core, in an order the synchronization allows. NO timing anywhere.

ENTRY POINT (coordinator contract):
    run(neff_path, inputs: {name: np.ndarray}, runtime='pin', orders=('eager',), proposed=False)
      -> {'outputs': {name: array}, 'events': [Event dict], 'not_modeled': [NotModeled dict], 'notes': [...],
          'brackets': {...}, 'orders': {policy: {'steps': n, 'status': ...}}}
  events: UB / hang / fault records {kind, core, engine, index, opcode, reason}; kinds:
    LOAD_ERROR (chip/pinned faults), UNINIT_READ (SBUF / PSUM / HBM / REG never written), OOB (address outside SBUF / PSUM /
    the HBM tensor), PSUM_ACCUMULATE_UNINIT (matmul accumulate on a PSUM element no matmul wrote: api-nki-isa-tensor.md:173-186),
    HANG (no engine can issue, no DMA pending, rows left; every blocked wait listed), RACE (two accesses with no
    happens-before order, class HB; or outputs differ between two requested orders), STEP_LIMIT (runaway loop guard).
  not_modeled: {core, engine, index, opcode, field, reason}: an opcode / field value without a sourced meaning. The run stops
    at the first one met during execution (outputs then partial, status 'not_modeled'); a static pre-scan lists every row
    whose opcode / enum / dtype is unsupported before execution.

STATE per core: SBUF 128 x 229,376 B (meaning.SBUF_PART_BYTES; trainium2_arch.rst:39), PSUM 128 x 16 KiB (8 banks x 2 KiB;
trainium_inferentia2_arch.rst:78, :790), 64 x 32-bit registers per engine (api-nki-isa-misc.md:1100), semaphores (u8 id, u32
value; LEDGER 2e), PE weights. HBM: def.json vars, shared by the cores of the NEFF (one rank). Every byte carries a written bit
(uninitialized reads are reported, never given a value: ARCHITECTURE section 8).

ORDER (ARCHITECTURE section 4): each engine runs its kernel stream in order; a row's header wait (bytes 4-11, LEDGER 2e: u8@4 wait
mode, @5 id, @6 update mode, @7 id, u32@8 value) blocks ISSUE; the update happens at RETIREMENT. Rows execute atomically
(issue = retire: a functional engine has no durations). DMAs (d4, c1) are queued at issue and complete later, in issue order
within one queue (nki-dma-overview.md:23), in ANY order across queues; completion moves the data and increments the completion
semaphore. Policies: 'eager' (a DMA completes as soon as it is queued), 'lazy' (DMAs complete only when no engine can issue),
'rN' (seeded random choice among all enabled actions). DEFAULT = one eager pass: the happens-before detector (class HB:
exact semaphore edges, analyze() after the pass) reports RACE; orders=('eager', 'lazy', 'r1', ...) stays available as a
cross-check (two policies whose outputs differ -> RACE event).
The runtime pre / postamble (chip/pinned wrapper ops) is not executed: it carries no kernel-data semantics (notes list it).

SEMANTICS SOURCES (tier order: AWS docs, nki.simulate at the API level, BIRSim, traces). nki.simulate = nki 0.8.0 source copied
read-only from halo-nki:cc229 to tests/func_2zx/nki_sim_src/ (simulator/*.py, language_operators.py). Activation function
numerics are nki.simulate's numpy functions (language_operators.py _NUMPY_FUNC_MAP), NOT the hardware pwp tables (arch/pwp:
compiler data exists, evaluator not built: open). Every handler cites its source in its docstring.

PROPOSED readings (proposed=True only; default False = NotModeled): field readings not in tests/decode_table.json, inferred
from compiled programs; listed with evidence in tests/func_2zx/DECODE_ISSUES.md for the coordinator. Never used by default.
Proposed now: a7 move_source 0 / a8 form 0 (register forms of P2-P3), d4 0x2c (P5); ACCEPTED 2zw: a7 move_source 1, a8 form 1; P4 runs only for nibble 0xa. Coordinator-ACCEPTED 2zw: a9 codes 1 / 5 (P1), 6c / 6d / 6e (D1, MoE
router differential tests), fp32 two-pass matmul (working split, LEDGER 2zw-F32). Also ACCEPTED (default, under
the exact compiled conditions only, cells/2zw/p6p8_diff.txt): 92 fill register + byte 13 dst nibble, bc byte 14 reduce_cmd.
"""
import io, collections, json, os, random, struct, weakref
from dataclasses import dataclass, field

import numpy as np
import ml_dtypes

from chip import frontend as F, decode as D
from chip import pwp as PWP, pe as PE, fp8 as FP8

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = 128
SBUF_BYTES = 224 * 1024          # trainium2_arch.rst:39; meaning.SBUF_PART_BYTES
PSUM_BYTES = 16 * 1024           # trainium_inferentia2_arch.rst:78
PSUM_BANK = 2048                 # :790
PSUM_MARK = 0x2000000            # LEDGER 2j (partition field 128)
PSUM_SHIFT = 15                  # compute-engine PSUM partition field (2zw psum_shift.py; see Machine.space)
NREG = 64                        # api-nki-isa-misc.md:1100
ENGINES = ('SP', 'Activation', 'PE', 'DVE', 'Pool')
WAIT_GE = 0x05                   # LEDGER 2e: sem-ge-imm
UPD_INC = 0x13                   # LEDGER 2e: sem-inc (+1)
STEP_LIMIT = 200_000_000

# BE Dtype codes (decode_table domains.DT) -> numpy. FP8 (13-15), FP32R (11), 64-bit ints: no sourced numerics here.
NP_DT = {2: np.dtype(np.int8), 3: np.dtype(np.uint8), 4: np.dtype(np.int16), 5: np.dtype(np.uint16),
         6: np.dtype(ml_dtypes.bfloat16), 7: np.dtype(np.float16), 8: np.dtype(np.int32), 9: np.dtype(np.uint32),
         10: np.dtype(np.float32)}
TMAP_DT = {'float32': np.float32, 'bfloat16': ml_dtypes.bfloat16, 'float16': np.float16, 'int32': np.int32,
           'uint32': np.uint32, 'int8': np.int8, 'uint8': np.uint8, 'int16': np.int16, 'uint16': np.uint16}


class NotModeled(Exception):
    def __init__(self, opcode, fld, reason):
        super().__init__(f'{opcode} {fld}: {reason}')
        self.opcode, self.field, self.reason = opcode, fld, reason


class ValueDependency(NotModeled):
    """an UNKNOWN value reached something that steers execution or timing (branch, dynamic address, DMA index):
    never guessed; the kernel is refused naming the dependency."""


class Fault(Exception):
    """A modeled outcome that stops the operation (OOB address): reported as an event."""
    def __init__(self, kind, reason):
        super().__init__(reason); self.kind, self.reason = kind, reason


# fp8 (2zw criterion 3): the module's fp8_conversion_config (def.json) selects the e4m3 encoding and the overflow rule;
# storage carriers are the ml_dtypes types whose bit -> value table equals BIRSim's decode; every fp8 WRITE goes through
# chip/fp8.encode (tier 2, BIRSim; tests/test_fp8.py), every read decodes through the carrier.
FP8_CFG = dict(FP8.DEFAULT_CFG)
FP8_CARRIERS = {}                      # carrier dtype -> fp8 format name


def set_fp8_config(cfg):
    global FP8_CFG
    FP8_CFG = dict(FP8.DEFAULT_CFG, **(cfg or {}))
    FP8_CARRIERS.clear()
    for code, fmt in FP8.CODE_FMT.items():
        d = FP8.carrier(fmt, FP8_CFG); NP_DT[code] = d; FP8_CARRIERS[d] = fmt
    TMAP_DT['float8e4'] = NP_DT[14]; TMAP_DT['float8e5'] = NP_DT[15]; TMAP_DT['float8e3'] = NP_DT[13]


def is_fp8(dt):
    return np.dtype(dt) in FP8_CARRIERS


set_fp8_config(None)     # import-time default (config B); Machine() sets the module's own


def npdt(code, op, fld):
    if code not in NP_DT:
        raise NotModeled(op, fld, f'dtype code {code}: no sourced numerics (FP32R / 64-bit: none)')
    return NP_DT[code]


# ------------------------------------------------------------------ numerics (nki.simulate dtype_cast.py)
def to_f32(a):
    """API docs: engines cast inputs to float32 (api-nki-isa-tensor.md:1360, :1030, :852); int -> fp32 RNE
    (nki.api.shared.md:51-55)."""
    return a if a.dtype == np.float32 else a.astype(np.float32)


def from_f32(x, dt):
    """fp32 -> dst dtype. Float: RNE (rounding-modes.rst:29; nki_sim dtype_cast.py:31-47 astype). Integer: RNE, saturate,
    NaN -> int max (nki_sim dtype_cast.py:50-78, 'matching observed behavior on hardware (trn2/trn3)')."""
    x = np.asarray(x, dtype=np.float32)
    if is_fp8(dt):
        return FP8.encode(x, FP8_CARRIERS[np.dtype(dt)], FP8_CFG).view(dt)
    if np.issubdtype(dt, np.integer):
        with np.errstate(invalid='ignore'):
            r = np.clip(np.rint(x).astype(np.float64), float(np.iinfo(dt).min), float(np.iinfo(dt).max))
            r = np.where(np.isnan(x), float(np.iinfo(dt).max), r)
        return r.astype(dt)
    return x.astype(dt)


def _hw_reciprocal(x):   # nki_sim language_operators.py _hw_reciprocal_impl (verbatim logic)
    x = np.asarray(x, dtype=np.float32); a = np.abs(x)
    with np.errstate(divide='ignore', over='ignore'):
        r = np.float32(1.0) / x
    r = np.where(a < np.float32(2.0 ** -42), np.copysign(np.float32(1e7), x), r)
    r = np.where(a >= np.float32(2.0 ** 42), np.copysign(np.float32(0.0), x), r)
    r = np.where(x == 0, np.uint32(0x7F7F0000).view(np.float32), r)
    return np.where(np.isinf(x), np.float32(0.0), r).astype(np.float32)


def _erf_approx(x):      # nki_sim language_operators.py _erf_approx
    import math
    x2 = x * x
    return np.sign(x) * np.sqrt(1 - np.exp(-x2 * (4 / math.pi + 0.147 * x2) / (1 + 0.147 * x2)))


# Activate function code (21 byte 35) -> numpy fn. Code -> name: the compiler's own pwp tables (arch/pwp/pwp_jsons/*.json
# 'neuron_id'); name -> numerics: nki.simulate _NUMPY_FUNC_MAP (language_operators.py:1258-1324).
def _act_table():
    import math
    return {
        1: ('identity', lambda x: x), 128: ('copy', lambda x: x.copy()), 2: ('relu', lambda x: np.maximum(0, x)),
        5: ('sigmoid', lambda x: 1.0 / (1.0 + np.exp(-x))), 6: ('tanh', np.tanh), 7: ('exp', np.exp), 8: ('sqrt', np.sqrt),
        9: ('softplus', lambda x: np.logaddexp(np.float32(0.0), x)), 10: ('ln', np.log),
        21: ('erf', _erf_approx), 23: ('gelu', lambda x: x * 0.5 * (1.0 + _erf_approx(x / np.sqrt(2.0)))),
        24: ('mish', lambda x: x * np.tanh(np.log(1.0 + np.exp(x)))),
        25: ('gelu_apprx_tanh', lambda x: 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))),
        26: ('gelu_apprx_sigmoid', lambda x: x / (1.0 + np.exp(-1.702 * x))), 28: ('arctan', np.arctan),
        29: ('reciprocal_sqrt', lambda x: 1.0 / np.sqrt(x)), 30: ('square', np.square), 31: ('sign', np.sign),
        33: ('abs', np.abs), 35: ('is_finite', np.isfinite), 36: ('silu', lambda x: x / (1.0 + np.exp(-x))),
        129: ('reciprocal', _hw_reciprocal),
        # function codes from the sweep's compiled kernels (sw_act__*_{sin,erf_dx,gelu_dx,silu_dx,gelu_apprx_sigmoid_dx});
        # the math below is the definition (tests/test_pwp.py name check); the numerics are libpwp_sim, table ON
        19: ('sin', np.sin),
        22: ('erf_dx', lambda x: (2.0 / math.sqrt(math.pi)) * np.exp(-x * x)),
        32: ('gelu_dx', lambda x: 0.5 * (1.0 + _erf_approx(x / np.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)),
        # silu_dx: AWS's function is x*s + s*(1 - s)*(1 - x), s = sigmoid(x) (libpwp_sim Derivative_silu, table off: all
        # probe points; NOT the textbook silu' = s + x*s*(1 - s)); table ON = BIRSim byte-exact (cells/unrefuse/silu_dx_probe.py)
        37: ('silu_dx', lambda x: x / (1.0 + np.exp(-x)) + (1.0 / (1.0 + np.exp(-x))) * (1.0 - 1.0 / (1.0 + np.exp(-x))) * (1.0 - x)),
        38: ('gelu_apprx_sigmoid_dx', lambda x: (1.0 / (1.0 + np.exp(-1.702 * x))) * (1.0 + 1.702 * x * (1.0 - 1.0 / (1.0 + np.exp(-1.702 * x)))))}


ACT = _act_table()
# GpSimd ACTIVATE function code -> libpwp_sim name (codes read from compiled kernels, one per nl function; 7 is unused by the
# 8 functions the compiler accepts on GpSimd: exp, log, log1p, rsqrt, sigmoid, silu, softplus, sqrt)
GP_ACT = {0: 'Silu', 1: 'Sqrt', 2: 'Rsqrt', 3: 'Sigmoid', 4: 'Exp', 5: 'Ln', 6: 'log1p', 8: 'Softplus'}


# ALU (BE IsaAluOp, decode_table domains.ALU) -> numpy, from nki_sim _NUMPY_FUNC_MAP (max / min = fmax / fmin, NaN-ignoring
# 'to match ISA Max'); comparisons give 1.0 / 0.0 (bool astype float32, tensor_ops.py:68). Arithmetic in fp32 on DVE / Act.
ALU_ARITH = {4: np.add, 5: np.subtract, 6: np.multiply, 7: np.divide, 8: np.fmax, 9: np.fmin, 18: np.equal, 19: np.greater,
             20: np.greater_equal, 21: np.less_equal, 22: np.less, 24: np.not_equal, 26: lambda a, b: _powf(a, b),
             13: np.logical_and, 14: np.logical_or, 15: np.logical_xor, 23: lambda a, b: np.abs(a - b)}
ALU_BITVEC = {10: np.bitwise_and, 11: np.bitwise_or, 12: np.bitwise_xor, 16: np.left_shift, 17: np.right_shift}
# int ops (NIR names, decode_table ALU domain 196-212): native 32-bit integer math
ALU_INT = {196: np.add, 197: np.multiply, 198: np.subtract, 207: np.maximum, 208: np.minimum, 201: np.equal,
           202: np.not_equal, 209: np.greater, 210: np.greater_equal, 211: np.less_equal, 212: np.less}
# the unsigned 32-bit forms, 213-218 = MaxUint, MinUint, IsGtUint, IsGeUint, IsLeUint, IsLtUint: the order of the signed
# block 207-212 (MaxInt ... IsLtInt) and the names libwalrus carries for the Uint variants; each code is the one nki's
# maximum / minimum / greater / greater_equal / less_equal / less compiles to on uint32 GpSimd data (tests/sweep wave 3
# sw_zgi__uint32_tt_*, BIRSim bit-exact)
ALU_UINT = {213: np.maximum, 214: np.minimum, 215: np.greater, 216: np.greater_equal, 217: np.less_equal, 218: np.less}


def _glibc_powf():
    import ctypes, ctypes.util
    name = ctypes.util.find_library('m')
    if not name: return None
    lib = ctypes.CDLL(name)
    if not hasattr(lib, 'powf') or 'libm.so' not in str(lib._name) and 'libm-' not in str(lib._name): return None
    f = lib.powf; f.restype = ctypes.c_float; f.argtypes = [ctypes.c_float, ctypes.c_float]
    return np.frompyfunc(lambda x, y: f(x, y), 2, 1)


_POWF = _glibc_powf()


def _powf(a, b):
    """ALU power = glibc powf (BIRSim sweep sw_tt__float32_{vector,gpsimd}_power: 0 / 65536 vs glibc powf in the pinned
    container; numpy's fp32 power is host-dependent: its AVX-512 SIMD path on the EC2 host differs on 13,803 / 65,536)."""
    if _POWF is None: raise NotModeled('alu', 'power', 'power needs glibc powf (the library BIRSim matches); this host has none')
    a32, b32 = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(b, np.float32))
    return _POWF(a32, b32).astype(np.float32)


def alu_apply(op, a, b, opc, fld, *, ints=False):
    if op == 0:
        return a                                         # Bypass
    if ints:
        if op in ALU_INT:
            with np.errstate(over='ignore'):
                return ALU_INT[op](a.astype(np.int64), np.asarray(b).astype(np.int64)).astype(np.int64)
        if op in ALU_UINT:          # operands read as unsigned 32-bit whatever their declared signedness
            return ALU_UINT[op](a.astype(np.int64) & 0xFFFFFFFF, np.asarray(b).astype(np.int64) & 0xFFFFFFFF).astype(np.int64)
        if op == 199:
            # integer divide: truncation toward zero, exact (BIRSim cells/unrefuse/sweep_idiv.py, full-range int32:
            # 0 / 8192 vs floor 4121, fp32-then-trunc 661; = nki.isa.scalar_alu 'integer division rounded toward zero')
            a64, b64 = a.astype(np.int64), np.broadcast_to(np.asarray(b).astype(np.int64), np.shape(a))
            if (b64 == 0).any(): raise NotModeled(opc, fld, 'integer divide by zero: result not sourced')
            return np.sign(a64) * np.sign(b64) * (np.abs(a64) // np.abs(b64))
        raise NotModeled(opc, fld, f'ALU code {op} on integer data: no sourced integer semantics')
    if op in ALU_ARITH:
        with np.errstate(all='ignore'):
            return np.asarray(ALU_ARITH[op](a, b)).astype(np.float32)
    raise NotModeled(opc, fld, f'ALU code {op}: no sourced arithmetic semantics in this engine')


# tensor_scalar unary op0 (operand ignored): nki_sim language_ops.py TENSOR_SCALAR_UNARY_OPS (abs, rsqrt, square, relu);
# ALU codes by BE IsaAluOp name: AbsoluteValue 25 = abs, Rsqrt 29 = rsqrt (_NUMPY_FUNC_MAP: abs, 1 / sqrt)
ALU_UNARY = {25: np.abs, 29: lambda x: 1.0 / np.sqrt(x)}


def ts_op(op, x, v, rev, opc, fld):
    """tensor_scalar stage: bypass / unary / binary with the reverse flag (nki_sim tensor_ops.py:134-149)."""
    if op == 0: return x
    if op in ALU_UNARY:
        with np.errstate(all='ignore'):
            return np.asarray(ALU_UNARY[op](x)).astype(np.float32)
    return alu_apply(op, v, x, opc, fld) if rev else alu_apply(op, x, v, opc, fld)


# reduce ops (nki_sim language_ops.py get_numpy_reduce_op: add sum, multiply prod, maximum nanmax, minimum nanmin) and the
# accumulate step (get_numpy_binary_op: add, multiply, fmax, fmin); reset values (misc.py _get_reduce_reset_value)
def seq_reduce(uf, x, axis):
    """left-to-right fp32 reduction (BIRSim tensor_reduce add: sequential accumulation, sweep sw_tr__float32_vector_0_add;
    numpy's ufunc.reduce sums pairwise)"""
    x = np.asarray(x, np.float32)
    if x.shape[axis] == 0: return uf.reduce(x, axis=axis)
    with np.errstate(all='ignore'):
        return np.take(uf.accumulate(x, axis=axis, dtype=np.float32), -1, axis=axis)


REDUCE = {4: (lambda x, axis: seq_reduce(np.add, x, axis), np.add, 0.0), 6: (lambda x, axis: seq_reduce(np.multiply, x, axis), np.multiply, 1.0),
          8: (np.nanmax, np.fmax, -np.inf), 9: (np.nanmin, np.fmin, np.inf)}


def accumulate(m, ctx, regs, regw, p0, P, cmd, data, red_op, init=None):
    """accumulator registers (one fp32 per partition): BE AccumCmd (LEDGER 2zt / 2062: idle 0, reset 1, reduce 2,
    reset_reduce 3, load_reduce 4 = Idle / Zero / Accumulate / ZeroAccumulate / LoadAccumulate) with the semantics of
    nki_sim misc.py _dve_reduce_and_accumulate:59-131: reset / reset_reduce set the op's reset value, load_reduce sets
    init, then reduce / reset_reduce / load_reduce combine the per-partition reduction of data."""
    if cmd == 0: return
    if red_op not in REDUCE: raise NotModeled(ctx['op'], 'reduce_op', f'reduce op {red_op}: no sourced reduction')
    rf, af, rv = REDUCE[red_op]
    if cmd in (1, 3, 4): ctx['core'].acc_u.discard(ctx['eng'])        # reset / load: the register no longer holds unknowns
    elif ctx['eng'] in ctx['core'].acc_u: m.taint = True
    if cmd in (1, 3):
        regs[p0:p0 + P] = rv; regw[p0:p0 + P] = True
    elif cmd == 4:
        if init is None: raise NotModeled(ctx['op'], 'accum_cmd', 'LoadAccumulate without a sourced init operand')
        regs[p0:p0 + P] = np.asarray(init, np.float32).reshape(-1); regw[p0:p0 + P] = True
    elif cmd == 2:
        if not regw[p0:p0 + P].all():
            m.ev('UNINIT_READ', ctx['core'].name, ctx['eng'], ctx['idx'], ctx['op'], 'accumulator register never written')
    else:
        raise NotModeled(ctx['op'], 'accum_cmd', f'AccumCmd {cmd}')
    if cmd in (2, 3, 4):
        with np.errstate(all='ignore'):
            red = rf(np.asarray(data, np.float32).reshape(P, -1), axis=1).astype(np.float32)
            regs[p0:p0 + P] = af(regs[p0:p0 + P], red).astype(np.float32)


def alu_bitvec(op, a, b, opc, fld):
    if op == 0:
        return a
    if op == 17 and a.dtype.kind == 'i':
        # right_shift is LOGICAL on the bit pattern (BIRSim, sweep sw_tt__int32_vector_right_shift: -19 >> 3 = 536870909)
        # narrower ints are sign-extended to the 32-bit lane first, then truncated back (sweep sw_tt__int16_*_right_shift:
        # 0 / 65536 vs logical-16 28583; = arithmetic for int16 shifts < 16)
        w = a.astype(np.int32).view(np.uint32) if a.dtype.itemsize < 4 else a.view(np.dtype(f'u{a.dtype.itemsize}'))
        r = np.right_shift(w, np.asarray(b).astype(w.dtype))
        return r.view(a.dtype) if a.dtype.itemsize >= 4 else r.astype(np.dtype(f'u{a.dtype.itemsize}')).view(a.dtype)
    if op in ALU_BITVEC:
        return ALU_BITVEC[op](a, b.astype(a.dtype) if hasattr(b, 'astype') else b)
    if op == 1:
        return np.invert(a)
    raise NotModeled(opc, fld, f'bitvec ALU code {op}: no sourced semantics')


# ------------------------------------------------------------------ access patterns
# 2zw ENGINE RESOURCE LIMITS (not semantics; a run that hits one is NotModeled naming the limit). Found by the decode
# mutation sweep: a corrupted num field made the engine expand a 256 GiB pattern before any bounds check. Each limit
# is above what an in-bounds access without repeated addresses can need (SBUF partition 192 KiB; the largest static /
# DGE transfer in the references is far below 32 MiB); only heavy address repetition (step 0 x huge num) can reach it.
CAP_AP_ELEMS = 1 << 30            # elements expanded for one access pattern
PER_RANK_TYPES = ('input', 'output', 'file', 'state-buffer', 'remote')   # shared by the rank's cores (not per core)
CAP_PART_BYTES = 1 << 18          # bytes per partition for one compute-engine access (256 KiB > 192 KiB SBUF partition)
CAP_DMA_BYTES = 1 << 30           # bytes for one DMA side (1 GiB: above any task tensor)


def ap_extent(steps, nums):
    """(lowest, highest) element offset of a pattern WITHOUT expanding it; None when it is empty."""
    steps = list(steps) if isinstance(steps, (tuple, list)) else [steps]
    nums = list(nums) if isinstance(nums, (tuple, list)) else [nums]
    lo = hi = 0
    for s_, n_ in zip(steps, nums):
        if n_ == 0: return None
        d = (n_ - 1) * s_; lo += min(0, d); hi += max(0, d)
    return lo, hi


def ap_count(nums):
    nums = list(nums) if isinstance(nums, (tuple, list)) else [nums]
    c = 1
    for n_ in nums: c *= int(n_)
    return c


def ap_offsets(steps, nums):
    """element offsets of a tensor access pattern in traversal order; dim 0 = INNERMOST (arch/FIELDS_2z.md 2zs: 'Row dim 0 =
    the INNERMOST dim', REC). The address is the traversal's first element; negative steps go down (2zr address rule)."""
    steps = list(steps) if isinstance(steps, (tuple, list)) else [steps]
    nums = list(nums) if isinstance(nums, (tuple, list)) else [nums]
    if ap_count(nums) > CAP_AP_ELEMS:
        raise NotModeled('-', 'access pattern', f'{ap_count(nums)} elements > engine resource limit CAP_AP_ELEMS {CAP_AP_ELEMS} (not a semantic)')
    off = np.zeros(1, dtype=np.int64)
    for s, n in reversed(list(zip(steps, nums))):
        off = (off[:, None] + np.arange(n, dtype=np.int64)[None, :] * s).ravel()
    return off


@dataclass
class Event:
    kind: str
    core: str
    engine: str
    index: int
    opcode: str
    reason: str


class Space:
    """one on-chip memory (SBUF or PSUM) of one core: bytes + written bits (+ matmul-written bits for PSUM)."""
    def __init__(self, name, nbytes):
        self.name = name; self.n = nbytes
        self.b = np.zeros((PARTS, nbytes), np.uint8); self.w = np.zeros((PARTS, nbytes), bool)
        self.u = np.zeros((PARTS, nbytes), bool)      # UNKNOWN value bytes (written by an instruction with unsourced numerics)
        self.mm = np.zeros((PARTS, nbytes), bool) if name == 'psum' else None
        self.z = np.zeros((PARTS, nbytes), bool) if name == 'psum' else None   # PSUM: bank group begun after this byte's last write


class Core:
    def __init__(self, name):
        self.name = name
        self.sbuf = Space('sbuf', SBUF_BYTES); self.psum = Space('psum', PSUM_BYTES)
        self.sem = {}
        self.regs = {e: np.zeros(NREG, np.uint32) for e in ENGINES}
        self.regw = {e: np.zeros(NREG, bool) for e in ENGINES}
        self.regu = {e: np.zeros(NREG, bool) for e in ENGINES}     # register holds an UNKNOWN value
        self.acc_u = set()                                          # engines whose accumulator registers hold UNKNOWN values
        self.weights = {}             # (row_grp, col_grp) -> dict (PE stationary)
        self.dve_acc = np.zeros(PARTS, np.float32); self.dve_acc_w = np.zeros(PARTS, bool)   # Vector accumulator registers
        self.act_acc = np.zeros(PARTS, np.float32); self.act_acc_w = np.zeros(PARTS, bool)   # Scalar reduce_regs (api-nki-isa-scalar.md:256-257)
        self.match8 = np.zeros((PARTS, 8), np.float32); self.match8_w = np.zeros(PARTS, bool)  # 6d MatchValueLoad slots
        self.def_ = {}


class HbmVar:
    def __init__(self, name, meta):
        self.name = name; self.meta = meta; self.type = meta.get('type')
        size = meta.get('size') or 0
        self.b = np.zeros(size, np.uint8); self.w = np.zeros(size, bool); self.u = np.zeros(size, bool)


class HB:
    """happens-before race detector, EXACT semaphore edges (coordinator rule, 7 Dec 2026). The execution logs its
    synchronisation and accesses; analyze() runs after the pass:
    - actors = engines (per core) and DMA queues (in order within a queue: nki-dma-overview.md:23); program order per
      actor; d5 barrier joins every engine of the core; DMA trigger -> its queue; DMA completion / engine retirement /
      d8 WRITE = an INCREMENT of a semaphore; b0 clear / d8 decrement = a new semaphore epoch.
    - a wait S >= v happens-after increment i iff i is GUARANTEED to precede the condition in every legal order: the
      increments of the same epoch that are NOT happens-after the waiter, without i, sum to less than v (the waiter cannot
      be satisfied without i). Increments counted include those later in this pass's order (other orders may run them
      first). HB-after-the-waiter depends on the edges, so the edge set is the greatest fixpoint, reached from the
      over-join (every earlier increment) downward: fewer edges -> fewer increments HB-after the waiter -> fewer
      guaranteed increments; monotone, so it converges (iterations reported). [SUPERSEDED 2zw by the coordinator: the
      rule also excludes increments happens-after j, and the fixpoint is the LEAST one, built up from no semaphore edges;
      see _joins / analyze.]
    - two accesses to one word, at least one a write, with no happens-before order = RACE when the order is observable
      (a write that changes the word, or a read of a word an unordered write changed), FastTrack-style epochs at 4-byte
      words (ARCHITECTURE section 8)."""
    MAXA = 1024

    def __init__(self, m):
        self.m = weakref.proxy(m); self.ids = {}; self.names = []; self.log = []; self.sh = {}; self.ntid = 0
        self.iterations = 0; self.end = None

    def actor(self, key):
        if key not in self.ids:
            if len(self.names) >= self.MAXA: raise NotModeled('-', 'race', f'more than {self.MAXA} actors')
            self.ids[key] = len(self.names); self.names.append(key)
        return self.ids[key]

    # ---- logging (online, O(1) per event; accesses keep the compressed word list)
    def tick(self, a): self.log.append(('t', a))

    def wait(self, a, core, s, v): self.log.append(('w', a, core, s, int(v)))

    def release(self, a, core, s, amount=1, split=False):
        # split: a DMA transfer's completion lands per descriptor (one unit per DMA engine lane), the units unordered
        self.log.append(('r', a, core, s, int(amount), bool(split)))

    def reset(self, core, s): self.log.append(('z', core, s))

    def barrier(self, a, members, jk): self.log.append(('b', a, tuple(members), jk))

    def enq(self, a):
        self.ntid += 1; self.log.append(('e', a, self.ntid)); return self.ntid

    def deq(self, a, tid): self.log.append(('q', a, tid))

    def access(self, obj, nwords, bb, kind, chg_b=None):
        """bb: flat BYTE addresses of the access (2zw: byte-precise; word bookkeeping + a 4-bit byte mask per word, so two
        writers of different bytes of one 4-byte word are not a race - const_max bf16 rows 16640 / 16642)."""
        a = self.m.cur
        bb = np.asarray(bb).ravel()
        if a is None or bb.size == 0: return
        wb = bb // 4; mk = np.left_shift(np.uint8(1), (bb % 4).astype(np.uint8)).astype(np.uint8)
        st = np.flatnonzero(np.concatenate(([True], wb[1:] != wb[:-1])))      # runs of one word, no sort (O(n))
        msk = np.bitwise_or.reduceat(mk, st)
        chg = np.bitwise_or.reduceat(np.where(np.asarray(chg_b).ravel(), mk, np.uint8(0)).astype(np.uint8), st) if kind == 'w' else None
        w = self.m.cur_where or {}
        core = w['core'].name if hasattr(w.get('core'), 'name') else w.get('core', '-')
        self.log.append(('a', a, (core, w.get('eng', '-'), w.get('idx', -1), w.get('op', '-')), obj, nwords, wb[st], kind, chg, msk))

    # ---- analysis
    def _structure(self):
        """per wait: (log position, actor, (core, s), v, epoch); per increment: (position, (core, s), amount, epoch)."""
        ep = collections.defaultdict(int); waits = []; incs = []
        for i, e in enumerate(self.log):
            if e[0] == 'w': waits.append((i, e[1], (e[2], e[3]), e[4], ep[(e[2], e[3])]))
            elif e[0] == 'r': incs.append((i, (e[2], e[3]), e[4], ep[(e[2], e[3])], e[1], e[5] if len(e) > 5 else False))
            elif e[0] == 'z': ep[(e[1], e[2])] += 1
        by = collections.defaultdict(list)
        for j, (i, key, amt, epn, _act, _sp) in enumerate(incs): by[(key, epn)].append(j)
        return waits, incs, by

    def _pass(self, joins, check):
        n = max(1, len(self.names)); vc = np.zeros((n, n), np.int64); vc[np.arange(n), np.arange(n)] = 1
        rel = {}; wep = {}; tvc = {}; J = {}; pos_rel = {}
        incpos = {i: j for j, (i, *_rest) in enumerate(self._incs)}
        wpos = {i: k for k, (i, *_rest) in enumerate(self._waits)}
        for i, e in enumerate(self.log):
            t = e[0]
            if t == 't': vc[e[1], e[1]] += 1
            elif t == 'w':
                a = e[1]; k = wpos[i]; wep[k] = vc[a, a]
                if joins[k]: np.maximum(vc[a], np.max(np.stack([rel[j] for j in joins[k]]), axis=0), out=vc[a])
            elif t == 'r': rel[incpos[i]] = vc[e[1]].copy()
            elif t == 'b':
                if e[3] not in J: J[e[3]] = np.max(vc[list(e[2])], axis=0)
                np.maximum(vc[e[1]], J[e[3]], out=vc[e[1]])
            elif t == 'e': tvc[e[2]] = vc[e[1]].copy()
            elif t == 'q':
                np.maximum(vc[e[1]], tvc[e[2]], out=vc[e[1]]); vc[e[1], e[1]] += 1
            elif t == 'a' and check: self._check(vc, e)
        return vc, rel, wep

    def _joins(self, rel, wep, base=False):
        """2zw coordinator fix: increment j is GUARANTEED to precede a wait S >= v iff the increments of the same epoch
        that are happens-after NEITHER the waiter NOR j itself sum, without j, to less than v (an increment that can only
        follow j cannot stand in for it: same-engine program order, same-queue order, or any derived edge).
        base=True: no semaphore edges (the least fixpoint starts there)."""
        out = []; G = {}
        for k, (i, a, key, v, epn) in enumerate(self._waits):
            cand = self._by.get((key, epn), [])
            if base or not cand: out.append([]); continue
            g = G.get((key, epn))
            if g is None:
                idx = np.array(cand); pos = np.array([self._incs[j][0] for j in cand]); amt = np.array([self._incs[j][2] for j in cand])
                act = np.array([self._incs[j][4] for j in cand])
                # per-descriptor completion: a split increment's writes are ordered before the waiter only when the waiter
                # needs EVERY unit of it (others + amt - 1 < v); an atomic increment: any unit (others < v)
                slack = np.array([(self._incs[j][2] - 1) if self._incs[j][5] else 0 for j in cand])
                R = np.stack([rel[j] for j in cand]); own = R[np.arange(len(cand)), act]   # j's own clock component
                g = G[(key, epn)] = (idx, pos, amt, act, R, own, slack)
            idx, pos, amt, act, R, own, slack = g
            prior = pos < i
            nw = R[:, a] < wep[k]                                   # not happens-after the waiter
            T = int(amt[nw].sum())
            ok = prior & (T - amt + slack < v)                       # guaranteed even counting every other increment
            hard = np.flatnonzero(prior & ~ok & nw)
            for j in hard:                                           # exclude increments happens-after j
                after_j = R[:, act[j]] >= own[j]
                C = int(amt[nw & ~after_j].sum()) - (0 if after_j[j] else int(amt[j]))
                if C + slack[j] < v: ok[j] = True
            out.append(idx[ok].tolist())
        return out

    def analyze(self, max_iter=512):
        """least fixpoint: start with no semaphore edges (program order, queues, barriers only), add every guaranteed edge,
        repeat until no edge is added (edges only grow: more edges -> more increments happens-after a waiter or an
        increment -> smaller counts -> more guarantees). Never assumes an edge it cannot derive."""
        self._waits, self._incs, self._by = self._structure()
        joins = self._joins(None, None, base=True); it = 0
        while True:
            it += 1
            _, rel, wep = self._pass(joins, False)
            nj = self._joins(rel, wep)
            if nj == joins or it >= max_iter: break
            joins = nj
        self.iterations = it; self.converged = nj == joins
        if not self.converged: raise NotModeled('-', 'race', f'happens-before fixpoint did not converge in {max_iter} iterations')
        vc, _, _ = self._pass(joins, True)
        eng = [self.ids[k] for k in self.m.streams if k in self.ids]
        self.end = np.max(vc[eng], axis=0) if eng else np.zeros(len(self.names), np.int64)
        self.joins = joins; self.nlog = len(self.log); self.log = []          # the log is not kept after the analysis

    def shadow(self, obj, nwords):
        s = self.sh.get(id(obj))
        if s is None:
            s = self.sh[id(obj)] = dict(wa=np.full(nwords, -1, np.int16), wc=np.zeros(nwords, np.int64),
                                        ra=np.full(nwords, -1, np.int16), rc=np.zeros(nwords, np.int64),
                                        wx=np.zeros(nwords, np.uint8), wm=np.zeros(nwords, np.uint8), rm=np.zeros(nwords, np.uint8),
                                        split={}, obj=obj)
        return s

    def _check(self, vc, e):
        """byte-precise conflict check. Word arrays hold the LAST writer (wa, wc, its bytes wm, its changed bytes wx) and the
        LAST reader (ra, rc, its bytes rm); a word whose bytes belong to different actors moves to a per-byte record
        (split: word -> int64 [4, 5] rows of (wa, wc, wx, ra, rc) per byte) until one write covers all 4 bytes again."""
        _, a, where, obj, nwords, words, kind, chg, msk = e
        s = self.shadow(obj, nwords); v = vc[a]; sp = s['split']
        if sp:
            isp = np.fromiter((int(x) in sp for x in words), bool, len(words))
        else:
            isp = np.zeros(len(words), bool)
        nwd = words[~isp]; m = msk[~isp]; c_ = chg[~isp] if chg is not None else None
        bad_w = np.zeros(len(nwd), bool); bad_r = np.zeros(len(nwd), bool)
        oa = s['wa'][nwd]; oc = s['wc'][nwd]
        hb_w = (oa >= 0) & (oa != a)
        if hb_w.any(): hb_w &= v[np.where(oa >= 0, oa, 0)] < oc
        if kind == 'w':
            bad_w = hb_w & ((c_ & s['wm'][nwd]) != 0)
            ra_ = s['ra'][nwd]; rc_ = s['rc'][nwd]
            hb_r = (ra_ >= 0) & (ra_ != a)
            if hb_r.any(): hb_r &= v[np.where(ra_ >= 0, ra_, 0)] < rc_
            bad_r = hb_r & ((c_ & s['rm'][nwd]) != 0)
        else:
            bad_w = hb_w & ((m & s['wx'][nwd]) != 0)
        nbad_w = int(bad_w.sum()); nbad_r = int(bad_r.sum()); first_w = int(oa[bad_w][0]) if nbad_w else None
        first_r = int(s['ra'][nwd][bad_r][0]) if nbad_r else None
        # per-byte path for split words
        for idx in np.flatnonzero(isp):
            wd = int(words[idx]); mm = int(msk[idx]); cc = int(chg[idx]) if chg is not None else 0
            if wd not in sp:
                # the same word met again in this access after a full write merged it back (fast-path review, 8 Dec):
                # this actor owns it; no race against itself; extend the plain record
                if kind == 'w': s['wm'][wd] |= mm; s['wx'][wd] |= (cc & mm)
                else:
                    if s['ra'][wd] != a: s['rm'][wd] = 0
                    s['ra'][wd] = a; s['rc'][wd] = v[a]; s['rm'][wd] |= mm
                continue
            rec = sp[wd]
            for b in range(4):
                if not (mm >> b) & 1: continue
                wa_, wc_, wx_, ra_, rc_ = (int(x) for x in rec[b])
                if wa_ >= 0 and wa_ != a and v[wa_] < wc_ and ((kind == 'w' and (cc >> b) & 1) or (kind == 'r' and wx_)):
                    nbad_w += 1; first_w = first_w if first_w is not None else wa_
                if kind == 'w' and ra_ >= 0 and ra_ != a and v[ra_] < rc_ and (cc >> b) & 1:
                    nbad_r += 1; first_r = first_r if first_r is not None else ra_
                if kind == 'w': rec[b] = (a, v[a], (cc >> b) & 1, -1, 0)
                else: rec[b, 3] = a; rec[b, 4] = v[a]
            if kind == 'w' and mm == 15:                                # one writer owns the word again: plain record
                del sp[wd]
                s['wa'][wd] = a; s['wc'][wd] = v[a]; s['wm'][wd] = 15; s['wx'][wd] = cc & 15; s['ra'][wd] = -1; s['rm'][wd] = 0
        for n_, f_, what in ((nbad_w, first_w, 'write'), (nbad_r, first_r, 'read')):
            if n_:
                self.m.ev('RACE', where[0], where[1], where[2], where[3],
                          f'{"write" if kind == "w" else "read"} of {getattr(obj, "name", "?")} races with an earlier '
                          f'{what} by {self.names[f_]} (no happens-before order; {n_} words)')
        # update word records; words whose bytes would then belong to two actors become split
        if kind == 'w':
            keep = (s['wa'][nwd] >= 0) & (s['wa'][nwd] != a) & ((s['wm'][nwd] & ~m) != 0)
            keepr = (s['ra'][nwd] >= 0) & ((s['rm'][nwd] & ~m) != 0)
            for wd in np.unique(nwd[keep | keepr]):
                wd = int(wd); rec = np.zeros((4, 5), np.int64); rec[:, 0] = -1; rec[:, 3] = -1
                for b in range(4):
                    if (int(s['wm'][wd]) >> b) & 1: rec[b, 0:3] = (int(s['wa'][wd]), int(s['wc'][wd]), (int(s['wx'][wd]) >> b) & 1)
                    if (int(s['rm'][wd]) >> b) & 1: rec[b, 3:5] = (int(s['ra'][wd]), int(s['rc'][wd]))
                sp[wd] = rec
            for wd, mm, cc in zip(nwd[keep | keepr], m[keep | keepr], c_[keep | keepr]):
                rec = sp[int(wd)]
                for b in range(4):
                    if (int(mm) >> b) & 1: rec[b] = (a, v[a], (int(cc) >> b) & 1, -1, 0)
            plain = ~(keep | keepr); pw = nwd[plain]
            s['wa'][pw] = a; s['wc'][pw] = v[a]; s['wm'][pw] = m[plain]; s['wx'][pw] = c_[plain]; s['ra'][pw] = -1; s['rm'][pw] = 0
        else:
            other = (s['ra'][nwd] >= 0) & (s['ra'][nwd] != a) & ((s['rm'][nwd] & ~m) != 0)
            for wd in np.unique(nwd[other]):
                wd = int(wd); rec = np.zeros((4, 5), np.int64); rec[:, 0] = -1; rec[:, 3] = -1
                for b in range(4):
                    if (int(s['wm'][wd]) >> b) & 1: rec[b, 0:3] = (int(s['wa'][wd]), int(s['wc'][wd]), (int(s['wx'][wd]) >> b) & 1)
                    if (int(s['rm'][wd]) >> b) & 1: rec[b, 3:5] = (int(s['ra'][wd]), int(s['rc'][wd]))
                sp[wd] = rec
            for wd, mm in zip(nwd[other], m[other]):
                rec = sp[int(wd)]
                for b in range(4):
                    if (int(mm) >> b) & 1: rec[b, 3] = a; rec[b, 4] = v[a]
            pr = nwd[~other]; s['ra'][pr] = a; s['rc'][pr] = v[a]; s['rm'][pr] = m[~other]


# ------------------------------------------------------------------ machine
class Machine:
    def __init__(self, neff, inputs, proposed=False, policy='eager', seed=0):
        self.neff = neff; self.proposed = proposed; self.policy = policy; self.rng = random.Random(seed)
        self.events = []; self.nm = None; self.steps = 0; self._ev_seen = set()
        self.cores = {c: Core(c) for c in neff.cores}
        self.hbm = {}; self.var_by_id = {}; self.hbm_key = {}
        # a var that SEVERAL cores declare themselves (no 'remote' link: the compiler marks real sharing with a 'remote'
        # var in the other core, e.g. a1 'nki_shared_scratch_0_sg0000{0}') is one allocation PER CORE (c2 template: both
        # cores declare static-tmp 'inst__I-7-0:_mem_0_sg0000', 4 MiB each); kernel I/O and read-only constant files are
        # the rank's shared tensors
        decl = collections.Counter(name for c in neff.cores
                                   for name, meta in (json.loads(neff.members[f'{c}/def.json']).get('var') or {}).items()
                                   if isinstance(meta, dict) and meta.get('type') not in PER_RANK_TYPES)
        cfgs = {json.dumps(json.loads(neff.members[f'{c}/def.json']).get('fp8_conversion_config'), sort_keys=True) for c in neff.cores}
        if len(cfgs) > 1: raise NotModeled('neff', 'fp8_conversion_config', f'cores carry different fp8 configs {cfgs}')
        set_fp8_config(json.loads(cfgs.pop()) if cfgs else None)
        for c in neff.cores:
            d = json.loads(neff.members[f'{c}/def.json'])
            self.cores[c].def_ = d
            ids = {}
            for name, meta in (d.get('var') or {}).items():
                if not isinstance(meta, dict): continue
                key = f'{name}@{c}' if decl[name] > 1 else name
                if key != name: self.hbm_key[(c, name)] = key
                if meta.get('type') != 'state-buffer' and key not in self.hbm:
                    self.hbm[key] = HbmVar(key, meta)
                ids[meta.get('var_id')] = name          # declared names; the HBM access maps a per-core var to its key
            self.var_by_id[c] = ids
        # 2zw: def.json type 'virtual' (compiler SSA clones of a kernel HBM tensor, e.g. score_hbm_SsaClone0/1: size given,
        # backing_variable_off 0, no backing name) = its own HBM buffer, uninitialised like static-tmp. If the program relied
        # on two clones aliasing, a read through one of bytes written through the other reports UNINIT_READ (never silent).
        # 2zw: NEFF constants (def.json var type 'file', e.g. compiler identity matrices): contents = the named NEFF member
        # (an .npy array); its bytes are the var's bytes. Size must match the var exactly (no padding guessed).
        for c in neff.cores:
            for name, meta in (json.loads(neff.members[f'{c}/def.json']).get('var') or {}).items():
                if not isinstance(meta, dict) or meta.get('type') != 'file' or name not in self.hbm: continue
                mem = f"{c}/{meta.get('file_name')}"
                if mem not in neff.members: raise NotModeled('neff', 'file_var', f'{name}: member {mem} missing')
                arr = np.load(io.BytesIO(neff.members[mem]), allow_pickle=False)
                raw = np.ascontiguousarray(arr).view(np.uint8).ravel(); v = self.hbm[name]
                if raw.size != v.b.size: raise NotModeled('neff', 'file_var', f'{name}: {raw.size} B in {mem} vs var size {v.b.size}')
                v.b[:] = raw; v.w[:] = True
        tmap = {}
        for c in neff.cores:
            if f'{c}/tensor_map.json' in neff.members:
                tmap.update(json.loads(neff.members[f'{c}/tensor_map.json']))
        self.tmap = tmap
        for name, arr in (inputs or {}).items():
            if name not in self.hbm: raise KeyError(f'input {name!r} is not a def.json var: {sorted(self.hbm)}')
            tm = tmap.get(name) or {}; v = self.hbm[name]; dt = TMAP_DT.get(tm.get('dtype'))
            arr = np.asarray(arr)
            if dt is not None and is_fp8(dt) and arr.dtype.itemsize == 1: a = np.ascontiguousarray(arr).view(dt)   # fp8 input = its bytes
            elif dt is not None and arr.dtype.itemsize == 2 * np.dtype(dt).itemsize and list(tm.get('tf_shape') or []) == [*arr.shape, 2]:
                # a 64-bit kernel input the compiler declares as its two 32-bit words (tensor_map dtype int32, tf_shape the
                # input's shape + [2]; tests/sweep wave 3 sw_zfo__offset64*): the input's own bytes, little-endian
                a = np.ascontiguousarray(arr).view(np.uint8)
            else: a = np.ascontiguousarray(arr.astype(dt) if dt is not None else arr)
            raw = a.view(np.uint8).ravel()
            if raw.size != v.b.size: raise ValueError(f'input {name}: {raw.size} B, var size {v.b.size} B')
            v.b[:] = raw; v.w[:] = True
        # streams: kernel rows only (the pinned translation's wrapper ops carry no kernel-data semantics)
        self.streams = {k: rows for k, rows in neff.streams.items()}
        self.pc = {k: 0 for k in self.streams}
        # cc label: u16 at byte 12 (decode_table cc.label; wave-3 sweep zlb: 64 sequential loops put label 933 at bytes 12-13,
        # the a9 target, which is u32; the u8 reading aliased every label past 255)
        self.labels = {k: {_f(r, 'label'): i for i, r in enumerate(rows) if r.opcode == 0xcc} for k, rows in self.streams.items()}
        self.d5_count = {k: 0 for k in self.streams}
        self.d8_phase = {}                                   # (core, engine, index) -> 1 after the WRITE half
        self.queues = {}                                     # (core, queue key) -> [transfer]
        self.qorder = []
        self.hb = HB(self); self.cur = None; self.cur_where = None; self.d5_join = {}
        # executed trace for chip/timing (None = off): one record per executed row instance, in issue order
        self.trace = None; self._rec = None
        self.taint = False                                   # the current instruction / transfer read an UNKNOWN byte
        self.unknowns = []                                   # instructions executed access-only (numerics unsourced)
        for k in sorted(self.streams): self.hb.actor(k)

    def race(self, reason):
        w = self.cur_where or {}
        core = w['core'].name if hasattr(w.get('core'), 'name') else w.get('core', '-')
        self.ev('RACE', core, w.get('eng', '-'), w.get('idx', -1), w.get('op', '-'), reason)

    # ---------------- events
    def ev(self, kind, core, eng, idx, op, reason, once=True):
        key = (kind, core, eng, idx, reason[:60])
        if once and key in self._ev_seen: return
        self._ev_seen.add(key); self.events.append(Event(kind, core, eng, idx, op, reason))

    # ---------------- memory access (compute frames)
    def space(self, core, addr, opc, fld):
        """address -> (Space, start partition, byte offset). SBUF: LEDGER 2i (partition << 18) | offset. PSUM (from
        0x2000000): (partition << PSUM_SHIFT) | offset, PSUM_SHIFT = 15 (2zw, cells/2zw/psum_shift.py: every Matmul with
        col_grp 2 / 4 / 8 / 12 (712 rows, 34 NEFFs) starts at partition 32 / 64 / 96 / 64 = the group's first PE column
        under 15; under 18 it would start at 4 / 8 / 12, against the compiler's 0/32/64/96 start rule (LEDGER 2i, t2))."""
        if addr >= PSUM_MARK:
            w = addr - PSUM_MARK; p = w >> PSUM_SHIFT; off = w & ((1 << PSUM_SHIFT) - 1)
            if p >= PARTS: raise Fault('OOB', f'{fld}: address {addr:#x} beyond PSUM partitions')
            if off >= PSUM_BYTES: raise Fault('OOB', f'{fld}: PSUM offset {off:#x} beyond the {PSUM_BYTES} B partition')
            return core.psum, p, off
        p = addr >> 18
        if p >= PARTS: raise Fault('OOB', f'{fld}: address {addr:#x} beyond SBUF partitions')
        return core.sbuf, p, addr & 0x3ffff

    def resolve_addr(self, ctx, a, fld):
        """tensor start address; AddrReg4 form (byte 3 bit 7, register in byte 0: arch/FIELDS_2z.md 2zs L2) = register value."""
        if (a >> 24) & 0x80:
            r = a & 0xff
            if r >= NREG: raise Fault('OOB', f'{fld}: register {r} >= {NREG}')
            t0 = self.taint; self.taint = False; v = self.reg_read(ctx, r)
            if self.taint: raise ValueDependency(ctx['op'], 'value.address', f'{fld}: dynamic address from register {r} holds an UNKNOWN value')
            self.taint = t0
            return v
        return a

    def tread(self, ctx, a, steps, nums, parts, dt, fld):
        """read a tensor: (parts, elements) array of dt."""
        core = ctx['core']; a = self.resolve_addr(ctx, a, fld)
        sp, p0, off = self.space(core, a, ctx['op'], fld)
        es = dt.itemsize
        if p0 + parts > PARTS: raise Fault('OOB', f'{fld}: partitions {p0}+{parts} > {PARTS}')
        ext = ap_extent(steps, nums)
        if ext is not None and (off + es * ext[0] < 0 or off + es * ext[1] + es > sp.n):
            raise Fault('OOB', f'{fld}: bytes [{off + es * ext[0]}, {off + es * ext[1] + es}) outside {sp.name} 0..{sp.n}')
        if ap_count(nums) * es > CAP_PART_BYTES:
            raise NotModeled(ctx['op'], fld, f'{ap_count(nums) * es} B per partition > engine resource limit CAP_PART_BYTES {CAP_PART_BYTES} (not a semantic)')
        eo = off + es * ap_offsets(steps, nums)
        if eo.size and (eo.min() < 0 or eo.max() + es > sp.n):
            raise Fault('OOB', f'{fld}: bytes [{eo.min()}, {eo.max() + es}) outside {sp.name} 0..{sp.n}')
        idx = (eo[:, None] + np.arange(es)[None, :]).ravel()
        if self._rec is not None and sp is core.psum and eo.size:
            self._rec['psum'].append(('r', p0, parts, tuple(np.unique(eo // PSUM_BANK).tolist())))
        self.hb.access(sp, PARTS * (sp.n // 4), (np.arange(p0, p0 + parts)[:, None] * sp.n + idx[None, :]).ravel(), 'r')
        blk = sp.b[p0:p0 + parts][:, idx]
        if sp.u[p0:p0 + parts][:, idx].any(): self.taint = True
        if not sp.w[p0:p0 + parts][:, idx].all():
            self.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], ctx['op'], f'{fld}: {sp.name} bytes never written')
        return np.ascontiguousarray(blk).view(dt).reshape(parts, -1)

    def twrite(self, ctx, a, steps, nums, parts, dt, val, fld, mm=False):
        core = ctx['core']; a = self.resolve_addr(ctx, a, fld)
        sp, p0, off = self.space(core, a, ctx['op'], fld)
        es = dt.itemsize
        if p0 + parts > PARTS: raise Fault('OOB', f'{fld}: partitions {p0}+{parts} > {PARTS}')
        ext = ap_extent(steps, nums)
        if ext is not None and (off + es * ext[0] < 0 or off + es * ext[1] + es > sp.n):
            raise Fault('OOB', f'{fld}: bytes [{off + es * ext[0]}, {off + es * ext[1] + es}) outside {sp.name} 0..{sp.n}')
        if ap_count(nums) * es > CAP_PART_BYTES:
            raise NotModeled(ctx['op'], fld, f'{ap_count(nums) * es} B per partition > engine resource limit CAP_PART_BYTES {CAP_PART_BYTES} (not a semantic)')
        eo = off + es * ap_offsets(steps, nums)
        if eo.size and (eo.min() < 0 or eo.max() + es > sp.n):
            raise Fault('OOB', f'{fld}: bytes [{eo.min()}, {eo.max() + es}) outside {sp.name} 0..{sp.n}')
        val = np.asarray(val)
        if is_fp8(dt) and val.dtype != np.dtype(dt): val = from_f32(val.astype(np.float32), dt)   # one fp8 encoder (chip/fp8)
        v = np.ascontiguousarray(val.astype(dt)).reshape(parts, -1)
        if v.shape[1] != eo.size:
            raise NotModeled(ctx['op'], fld, f'result has {v.shape[1]} elements per partition, destination pattern {eo.size}')
        idx = (eo[:, None] + np.arange(es)[None, :]).ravel()
        if self._rec is not None and sp is core.psum and eo.size:
            self._rec['psum'].append(('w', p0, parts, tuple(np.unique(eo // PSUM_BANK).tolist())))
        rows = np.arange(p0, p0 + parts)[:, None]
        nb = v.view(np.uint8).reshape(parts, -1); wd = rows * sp.n + idx[None, :]
        self.hb.access(sp, PARTS * (sp.n // 4), wd, 'w', (sp.b[rows, idx[None, :]] != nb) | ~sp.w[rows, idx[None, :]])
        sp.b[rows, idx[None, :]] = nb
        sp.w[rows, idx[None, :]] = True
        sp.u[rows, idx[None, :]] = self.taint
        if sp.mm is not None:
            sp.mm[rows, idx[None, :]] = mm; sp.z[rows, idx[None, :]] = False

    def reg_read(self, ctx, r):
        e = ctx['eng']; core = ctx['core']
        if not core.regw[e][r]:
            self.ev('UNINIT_READ', core.name, e, ctx['idx'], ctx['op'], f'register {r} never written')
        if core.regu[e][r]: self.taint = True
        return int(core.regs[e][r])

    def reg_write(self, ctx, r, v):
        if r >= NREG: raise Fault('OOB', f'register {r} >= {NREG}')
        ctx['core'].regs[ctx['eng']][r] = np.uint32(int(v) & 0xffffffff); ctx['core'].regw[ctx['eng']][r] = True
        ctx['core'].regu[ctx['eng']][r] = self.taint

    # ---------------- header
    def waits(self, core, r):
        """[(sem id, value)] the row needs before issue (LEDGER 2e; a0 second wait u8@32 / @33 / u32@36)."""
        out = []
        if r.opcode == 0xda: return out                                   # extension row: different layout (2zt-D)
        wm = _h(r, 'wait_mode')
        if wm:
            if wm != WAIT_GE: raise NotModeled(f'{r.opcode:02x}', 'header.wait_mode', f'wait mode {wm:#x}: only 0x05 (sem >= imm) is sourced (LEDGER 2e)')
            out.append((_h(r, 'wait_sem'), _h(r, 'value')))
        if r.opcode == 0xa0:
            w2 = _f(r, 'wait2_mode')
            if w2:
                if w2 != WAIT_GE: raise NotModeled('a0', 'wait2_mode', f'wait mode {w2:#x}: only 0x05 sourced')
                out.append((_f(r, 'wait2_sem'), _f(r, 'wait2_value')))
        return out

    def retire(self, core, r):
        if r.opcode == 0xda: return
        um = _h(r, 'update_mode')
        if not um: return
        if um != UPD_INC: raise NotModeled(f'{r.opcode:02x}', 'header.update_mode', f'update mode {um:#x}: only 0x13 (sem += 1) is sourced (LEDGER 2e)')
        us = _h(r, 'update_sem')
        core.sem[us] = core.sem.get(us, 0) + 1
        if self.cur is not None: self.hb.release(self.cur, core.name, us, 1)

    # ---------------- issue check
    def can_issue(self, k):
        rows = self.streams[k]; i = self.pc[k]
        if i >= len(rows): return False
        core = self.cores[k[0]]; r = rows[i]
        for s, v in self.waits(core, r):
            if core.sem.get(s, 0) < v: return False
        if r.opcode == 0xd5:      # all-engine barrier: REGISTRY ctl.d5_semantics / chip.semantics.PSEUDO['d5']
            n = self.d5_count[k]
            for k2 in self.streams:
                if k2[0] != k[0] or k2 == k: continue
                if self.d5_count[k2] > n: continue
                rr = self.streams[k2]; j = self.pc[k2]
                if not (j < len(rr) and rr[j].opcode == 0xd5 and self.d5_count[k2] == n): return False
        if r.opcode == 0xd8 and self.d8_phase.get((k, i)) == 1:
            if core.sem.get(_f(r, 'engine_id'), 0) < 1: return False
        if r.opcode == 0xbf and self.d8_phase.get((k, i)) == 1:
            if core.sem.get(BF_SEM, 0) < 1: return False
        return True

    def blocked_reason(self, k):
        rows = self.streams[k]; i = self.pc[k]; r = rows[i]; core = self.cores[k[0]]
        w = [f'S[{s}]={core.sem.get(s, 0)} < {v}' for s, v in self.waits(core, r) if core.sem.get(s, 0) < v]
        if r.opcode == 0xd5: w.append('d5 barrier: not all engines at their matching d5')
        if r.opcode == 0xd8 and self.d8_phase.get((k, i)) == 1: w.append(f"d8: own S[{_f(r, 'engine_id')}] < 1 (peer WRITE missing)")
        if r.opcode == 0xbf and self.d8_phase.get((k, i)) == 1: w.append('bf: the peer core has not reached its matching sendrecv')
        return '; '.join(w) or 'unknown'

    # ---------------- step
    def issue(self, k):
        core = self.cores[k[0]]; rows = self.streams[k]; i = self.pc[k]; r = rows[i]
        op = f'{r.opcode:02x}'
        ctx = dict(core=core, eng=k[1], idx=r.index, op=op, row=r, key=k)
        a = self.hb.actor(k); self.cur = a; self.cur_where = ctx; self.hb.tick(a)
        for s_, v_ in self.waits(core, r): self.hb.wait(a, core.name, s_, v_)
        if r.opcode == 0xd5:      # the barrier releases with every engine of the core at its matching d5: join taken then
            self.hb.barrier(a, [self.hb.actor(k2) for k2 in self.streams if k2[0] == k[0]], (k[0], self.d5_count[k]))
        if r.opcode == 0xd8 and self.d8_phase.get((k, i)) == 1: self.hb.wait(a, core.name, _f(r, 'engine_id'), 1)
        if r.opcode == 0xbf and self.d8_phase.get((k, i)) == 1: self.hb.wait(a, core.name, BF_SEM, 1)
        if self.trace is not None:
            self._rec = dict(key=k, pos=i, row=r, op=r.opcode, waits=self.waits(core, r), psum=[], dma=[],
                             d8_half=1 if (r.opcode in (0xd8, 0xbf) and self.d8_phase.get((k, i)) != 1) else 0)
        h = HANDLERS.get(r.opcode)
        self.taint = False
        try:
            if h is None:
                raise NotModeled(op, 'opcode', f'opcode {op} ({F.opcode_classes().get(r.opcode, ("?", "?"))[1]}) has no sourced functional semantics in chip/func.py')
            nxt = h(self, ctx)
        except ValueDependency:
            raise
        except NotModeled as x:
            nxt = access_only(self, ctx, x)
        if self._rec is not None:
            self.trace.append(self._rec); self._rec = None
        if nxt == 'stay':                       # d8 first half: stays at this row for its second half
            return
        if r.opcode == 0xd5: self.d5_count[k] += 1
        self.retire(core, r)
        self.pc[k] = nxt if isinstance(nxt, int) else i + 1

    def enabled_dma(self):
        return [q for q in self.qorder if self.queues.get(q)]

    def complete_dma(self, q):
        t = self.queues[q].pop(0)
        core = self.cores[t['core']]
        a = self.hb.actor(('dmaq',) + tuple(q)); self.hb.deq(a, t['tid'])
        self.cur = a; self.cur_where = t; self.taint = False
        try:
            t['fn']()
        except Fault as f:
            self.ev(f.kind, t['core'], t['eng'], t['idx'], t['op'], f.reason)
        core.sem[t['sem']] = core.sem.get(t['sem'], 0) + t['inc']
        self.hb.release(a, core.name, t['sem'], t['inc'], split=True); self.cur = None

    def run(self):
        keys = sorted(self.streams)
        rr = 0
        while True:
            ready = [k for k in keys if self.can_issue(k)]
            dmas = self.enabled_dma()
            if not ready and not dmas:
                left = [k for k in keys if self.pc[k] < len(self.streams[k])]
                for k in left:
                    r = self.streams[k][self.pc[k]]
                    self.ev('HANG', k[0], k[1], r.index, f'{r.opcode:02x}', 'no engine can issue and no DMA is pending: ' + self.blocked_reason(k), once=False)
                return 'hang' if left else 'done'
            self.steps += 1
            if self.steps > STEP_LIMIT:
                self.ev('STEP_LIMIT', '-', '-', -1, '-', f'more than {STEP_LIMIT} actions (runaway loop?)'); return 'step_limit'
            if self.policy == 'eager' and dmas:
                self.complete_dma(dmas[0]); continue
            if self.policy == 'lazy' or self.policy == 'eager':
                if ready:
                    k = ready[rr % len(ready)]; rr += 1; self._issue_guard(k); continue
                self.complete_dma(dmas[0]); continue
            acts = [('e', k) for k in ready] + [('d', q) for q in dmas]
            kind, x = acts[self.rng.randrange(len(acts))]
            if kind == 'e': self._issue_guard(x)
            else: self.complete_dma(x)

    def _issue_guard(self, k):
        r = self.streams[k][self.pc[k]]
        try:
            self.issue(k)
        except Fault as f:
            self._rec = None
            self.ev(f.kind, k[0], k[1], r.index, f'{r.opcode:02x}', f.reason)
            self.retire(self.cores[k[0]], r); self.pc[k] += 1

    def outputs(self, check=True):
        """check: end-of-kernel UB checks (skipped when the run stopped early at NotModeled: outputs are partial)."""
        out = {}
        for name, v in self.hbm.items():
            if v.type != 'output': continue
            tm = self.tmap.get(name) or {}
            dt = TMAP_DT.get(tm.get('dtype'), np.uint8); shape = tm.get('tf_shape') or v.meta.get('shape')
            a = v.b.copy().view(dt)
            out[name] = a.reshape(shape) if shape and int(np.prod(shape)) == a.size else a
            if not check: continue
            if not v.w.all():
                self.ev('UNINIT_READ', '-', '-', -1, '-', f'output {name}: {int((~v.w).sum())} of {v.w.size} bytes never written')
            # the host reads outputs at kernel end. Kernel end = every engine stream finished; the runtime postamble is not
            # executed and no source says it waits on the DMA queues, so a write is ordered before the read only through
            # an engine (its own write, or a wait on the write's completion semaphore). An output byte whose last writer is
            # not happens-before the end of every engine is a RACE (the host may read it before or after the write lands).
            if self.hb.end is None: self.hb.analyze()
            sh = self.hb.sh.get(id(v))
            if sh is not None:
                end = self.hb.end
                wa = sh['wa']; hit = wa >= 0
                bad = hit.copy(); bad[hit] = end[wa[hit]] < sh['wc'][hit]
                for wd, rec in sh['split'].items():       # split words: the per-byte writers decide (fast-path review)
                    bad[wd] = any(int(rec[b, 0]) >= 0 and end[int(rec[b, 0])] < rec[b, 1] for b in range(4))
                if bad.any():
                    wa_eff = wa.copy()
                    for wd, rec in sh['split'].items():
                        ws_ = [int(rec[b, 0]) for b in range(4) if int(rec[b, 0]) >= 0 and end[int(rec[b, 0])] < rec[b, 1]]
                        if ws_: wa_eff[wd] = ws_[0]
                    who = self.hb.names[int(wa_eff[bad][0])]
                    self.ev('RACE', '-', '-', -1, '-', f'output {name}: {int(bad.sum())} words last written by {who} with no '
                            'happens-before edge to kernel end (no engine waits on that write completion)')
        return out


# ------------------------------------------------------------------ DMA
def _pair_ok(sa, sb):
    """the src / dst element pairing must not depend on the unsourced traversal order of 2-D DMA patterns: True when the
    patterns have the same shape (pairing by index) or one dimension is trivial on both sides."""
    return sa == sb or (sa[1] == 1 and sb[1] == 1) or (sa[0] == 1 and sb[0] == 1)


def _dma_side(m, core, eng, row, o, opc, ctx):
    """one d4 address descriptor (src at 16, dst at 40): arch/FIELDS_2z.md 2zs d4 + LEDGER 2e. Returns
    (kind, target, offset, (s0, s1), (n0, n1), elem_bytes)."""
    side = {16: 'src', 40: 'dst'}[o]
    g = lambda n: _f(row, f'{side}_{n}')        # noqa: E731  decode_table d4 {side}_addr / _ref / _mode / _pstride / _stride1 / _num / _bytes
    off, ref, mode = g('addr'), g('ref'), g('mode')
    s0, s1 = g('pstride'), g('stride1')
    n0, n1 = g('num')
    el = g('bytes') or 65536                    # 0 encodes 65,536 (LEDGER 2e)
    regn = off & 0xff                           # table_reg modes: the register number is the address field's low byte
    if mode & 0x40:
        # DGE shape slot (Stage 1 ind_gn__* + cells/valuepath/gathern.py, BIRSim): mode 0x60, the stride0 field = slot id,
        # counts (0, 0); the pattern is the preceding b2 row's: chunk @32, partition stride @36, chunk stride (in chunks)
        # @40, counts nb @48 and partitions @52 -> row k at partition k // nb, chunk k % nb
        slot = (getattr(m, 'dge_slots', {}) or {}).get((core.name, s0))
        if slot is None: raise NotModeled(opc, f'{side}_mode', f'mode {mode:#x}: shape slot {s0} with no preceding b2 row on this core')
        s0, s1 = slot['cstride'] * slot['chunk'], slot['pstride']          # ap_offsets: first dim innermost (the chunk)
        n0, n1 = slot['nb'], slot['parts']; el = slot['chunk']
        mode = mode & ~0x40
    base = mode & 0xf0
    if mode & 0x08:      # D4MODE table_reg (0x28): table {offset = rN} (2zt-D NIR join, decode_table D4MODE source)
        if mode == 0x28:
            t0 = m.taint; m.taint = False
            off = m.reg_read(ctx, regn)
            if m.taint: raise ValueDependency(opc, 'value.address', f'd4 {side}: register r{regn} (dynamic offset) holds an UNKNOWN value')
            m.taint = t0
        elif mode == 0x2c and m.proposed:
            off = m.reg_read(ctx, regn) | (m.reg_read(ctx, regn + 1) << 32)    # PROPOSED P5
        else:
            raise NotModeled(opc, f'{side}_mode', f'mode {mode:#x}: register-pair (wide) offset reading not sourced')
    if base == 0x10:
        name = m.var_by_id[core.name].get(ref)
    elif base == 0x20:
        tabs = [v for v in core.def_.get('var', {}).values() if isinstance(v, dict) and v.get('type') == 'dge-table']
        if len(tabs) != 1: raise NotModeled(opc, f'{side}_ref', f'{len(tabs)} dge-table vars: table choice not sourced')
        lst = tabs[0].get('list') or []
        if ref >= len(lst): raise Fault('OOB', f'd4 {side}: table index {ref} outside {lst}')
        name = m.var_by_id[core.name].get(lst[ref])
    else:
        raise NotModeled(opc, f'{side}_mode', f'address mode {mode:#x} not in the sourced set')
    if name is None: raise Fault('OOB', f'd4 {side}: var id not in def.json')
    meta = core.def_['var'][name]
    if meta.get('type') == 'remote' and '{' in name and not name.startswith('SB{'):
        name, meta = _remote_owner(m, name, meta, opc, f'{side}_ref')
    if meta.get('type') == 'state-buffer':
        return ('chip', None, off, (s0, s1), (n0, n1), el)
    name = m.hbm_key.get((core.name, name), name)                  # this core's own allocation of a per-core var
    if name not in m.hbm or meta.get('type') not in ('input', 'output', 'static-tmp', 'file', 'virtual'):
        raise NotModeled(opc, f'{side}_ref', f'HBM var {name!r} of type {meta.get("type")!r}: contents not modeled')
    if meta.get('type') == 'file' and side == 'dst':
        raise NotModeled(opc, 'dst_ref', f'write into NEFF constant {name!r} (type file): not sourced')
    return ('hbm', m.hbm[name], off, (s0, s1), (n0, n1), el)


def _bytes_index(off, steps, nums, el):
    if ap_count(nums) * el > CAP_DMA_BYTES:
        raise NotModeled('-', 'dma pattern', f'{ap_count(nums) * el} B > engine resource limit CAP_DMA_BYTES {CAP_DMA_BYTES} (not a semantic)')
    base = off + ap_offsets(steps, nums)
    return (base[:, None] + np.arange(el)[None, :]).ravel()


def _side_read(m, core, desc, fld):
    kind, tgt, off, st, nm, el = desc
    if kind == 'hbm':
        idx = _bytes_index(off, st, nm, el)
        if idx.size and (idx.min() < 0 or idx.max() >= tgt.b.size):
            raise Fault('OOB', f'{fld}: HBM bytes outside {tgt.name} ({tgt.b.size} B)')
        m.hb.access(tgt, tgt.b.size // 4 + 1, idx, 'r')
        if not tgt.w[idx].all():
            m.ev('UNINIT_READ', core.name, '-', -1, 'dma', f'{fld}: HBM {tgt.name} bytes never written')
        if tgt.u[idx].any(): m.taint = True
        return tgt.b[idx].copy()
    sp, part, o2, idx = _chip_index(core, off, st, nm, el, fld)
    m.hb.access(sp, PARTS * (sp.n // 4), part * sp.n + o2, 'r')
    if not sp.w[part, o2].all():
        m.ev('UNINIT_READ', core.name, '-', -1, 'dma', f'{fld}: {sp.name} bytes never written')
    if sp.u[part, o2].any(): m.taint = True
    return sp.b[part, o2].copy()


def _chip_index(core, off, st, nm, el, fld):
    """on-chip DMA address: (partition << 18) | offset (LEDGER 2e: 'partition p adds p x 0x40000'); PSUM from 0x2000000."""
    a = _bytes_index(off, st, nm, el)
    sp = core.psum if off >= PSUM_MARK else core.sbuf
    a = a - (PSUM_MARK if sp is core.psum else 0)
    if sp is core.psum and a.size and (a >> 18).max() > 0:
        # 2zw: the compute-engine PSUM partition field is << 15 (Machine.space); for DMA no PSUM access past partition 0
        # occurs in any NEFF, so its encoding is not sourced
        raise NotModeled('dma', fld, 'DMA PSUM access beyond partition 0: DMA PSUM address encoding not sourced')
    part = a >> 18; o2 = a & 0x3ffff
    if a.size and (part.min() < 0 or part.max() >= PARTS or o2.max() >= sp.n):
        raise Fault('OOB', f'{fld}: {sp.name} address outside {PARTS} x {sp.n} B')
    return sp, part, o2, a


def _side_write(m, core, desc, data, fld):
    kind, tgt, off, st, nm, el = desc
    if kind == 'hbm':
        idx = _bytes_index(off, st, nm, el)
        if idx.size and (idx.min() < 0 or idx.max() >= tgt.b.size):
            raise Fault('OOB', f'{fld}: HBM bytes outside {tgt.name} ({tgt.b.size} B)')
        m.hb.access(tgt, tgt.b.size // 4 + 1, idx, 'w', (tgt.b[idx] != data) | ~tgt.w[idx])
        tgt.b[idx] = data; tgt.w[idx] = True; tgt.u[idx] = m.taint; return
    sp, part, o2, _ = _chip_index(core, off, st, nm, el, fld)
    wd = part * sp.n + o2
    m.hb.access(sp, PARTS * (sp.n // 4), wd, 'w', (sp.b[part, o2] != data) | ~sp.w[part, o2])
    sp.b[part, o2] = data; sp.w[part, o2] = True; sp.u[part, o2] = m.taint
    if sp.mm is not None: sp.mm[part, o2] = False; sp.z[part, o2] = False


def dma_convert(data, sdt, ddt, opc):
    """DMA dtype conversion: 'first casting from src.dtype to float32, then from float32 to dst.dtype'
    (api-nki-isa-memory.md:61-62; nki-dma-overview.rst:19)."""
    if sdt == ddt: return data
    s = npdt(sdt, opc, 'src_dtype'); d = npdt(ddt, opc, 'dst_dtype')
    return from_f32(to_f32(data.view(s)), d).view(np.uint8)


def enqueue(m, ctx, qk, sem, inc, fn):
    if m._rec is not None: m._rec['dma'].append(dict(qk=qk, sem=sem, inc=inc))
    if qk not in m.queues: m.queues[qk] = []; m.qorder.append(qk)
    m.queues[qk].append(dict(core=ctx['core'].name, eng=ctx['eng'], idx=ctx['idx'], op=ctx['op'], sem=sem, inc=inc, fn=fn,
                             tid=m.hb.enq(m.cur)))


def h_d4(m, ctx):
    """d4 PseudoDmaDirect2d (DGE): copy src pattern -> dst pattern; completion += u8@14 on semaphore u8@13 (LEDGER 2e,
    translate._row_touches: 612 / 612 traced). Fields: arch/FIELDS_2z.md 2zs d4. dge_op != 0: d4_extended (indirect /
    transpose / gather-transpose); bound-check bytes 38 / 39: the dynamic-address form only (d4_direct)."""
    return d4_direct(m, ctx, _dma_side, _side_read, _side_write)


def d4_direct(m, ctx, dma_side, side_read, side_write):
    """h_d4's body, shared by chip.func and chip.fast (each passes its own side accessors): one d4 semantics."""
    r = ctx['row']; core = ctx['core']; opc = 'd4'
    if _f(r, 'dge_op') != 0:
        return d4_extended(m, ctx, dma_side, side_read, side_write)
    nxt = m.streams[ctx['key']][m.pc[ctx['key']] + 1] if m.pc[ctx['key']] + 1 < len(m.streams[ctx['key']]) else None
    sreg, dreg = _f(r, 'src_shape_reg'), _f(r, 'dst_shape_reg')
    bounds = {}
    if sreg or dreg:
        # dynamic-address DMA (Stage 1, tests/sweep/decode dyn_*: 12 / 12 variants): the dynamic side's mode has 0x08
        # (offset from a register), its byte 38 (src) / 39 (dst) = 0x80 | the index register, the other side's byte 0, and a
        # da row follows with the bound bytes (@12 src / @16 dst = the whole tensor). dma_copy (t1): 'out-of-bound address
        # checking is turned on automatically' in the dynamic modes -> OOB fault past the bound.
        if nxt is None or nxt.opcode != 0xda or bool(sreg) == bool(dreg) or not ((sreg or dreg) & 0x80):
            raise NotModeled(opc, 'src_shape_reg/dst_shape_reg', f'bound-check bytes {sreg:#x} / {dreg:#x} outside the dynamic-address form')
        side = 'src' if sreg else 'dst'
        if not (_f(r, f'{side}_mode') & 0x08): raise NotModeled(opc, f'{side}_mode', 'bound-check byte on a side without a register address')
        bounds[side] = _f(nxt, 'x_src_bound_bytes' if sreg else 'x_dst_bound_bytes')
    elif nxt is not None and nxt.opcode == 0xda:
        raise NotModeled(opc, 'da', 'd4 followed by a da extension with dge_op 0 (dma_compute / chaining): not built')
    src = dma_side(m, core, ctx['eng'], r, 16, opc, ctx); dst = dma_side(m, core, ctx['eng'], r, 40, opc, ctx)
    for side, bnd in bounds.items():
        dsc = src if side == 'src' else dst
        b = _bytes_index(dsc[2], dsc[3], dsc[4], dsc[5])
        if b.size and (b.min() < 0 or b.max() >= bnd):
            raise Fault('OOB', f'd4 {side}: dynamic offset bytes {b.min()}..{b.max()} past the bound {bnd} (bound check on)')
    sdt, ddt = _f(r, 'src_dtype'), _f(r, 'dst_dtype')
    if sdt == ddt:
        if src[4][0] * src[4][1] * src[5] != dst[4][0] * dst[4][1] * dst[5]:
            raise NotModeled(opc, 'src_bytes/dst_bytes', f'byte counts differ: src {src[4]} x {src[5]}, dst {dst[4]} x {dst[5]} (no sourced meaning)')
        if not _pair_ok((src[4][0], src[4][1], src[5]), (dst[4][0], dst[4][1], dst[5])):
            raise NotModeled(opc, 'src_num/dst_num', f'2-D patterns of different shape (src {src[4]} x {src[5]} B, dst {dst[4]} x {dst[5]} B): traversal order (which dim is inner) not sourced')
    else:
        es, ed = npdt(sdt, opc, 'src_dtype').itemsize, npdt(ddt, opc, 'dst_dtype').itemsize
        if src[4] != dst[4] or src[5] * ed != dst[5] * es:
            raise NotModeled(opc, 'src_num/dst_num', 'casting DMA whose patterns do not pair element by element: pairing not sourced')
    sem, inc = _f(r, 'sem'), _f(r, 'sem_inc')

    def fn():
        data = side_read(m, core, src, 'd4 src')
        if sdt != ddt:
            data = dma_convert(data, sdt, ddt, opc)
        side_write(m, core, dst, data, 'd4 dst')
    # d4 transfers go to the DMA queue of their trigger engine (nki-dma-overview.md:23: 'The queue ID is typically tied to
    # the trigger engine and the method of descriptor generation' (DGE_PATH: one method per engine) ... 'DMA transfers
    # within a queue on the same DMA engine are executed in order'): one FIFO per (core, trigger engine), whatever the
    # completion semaphore. Closes OPEN-F1. Evidence the compiler relies on it: AWS moe_cte (c1 expert) PE Ldweights #34
    # reads Pool d4 #3's block (sem 12) ordered only through Pool d4 #21 (sem 11, issued later on Pool).
    enqueue(m, ctx, dge_queue(core, ctx), sem, inc, fn)
    record_dma_sides(m, src, dst)


def record_dma_sides(m, src, dst):
    """the executed transfer's sides on its func record, for every d4 form (direct, indirect, transposes): without them the
    timing would price an extended DMA as one HBM crossing with no SBUF side, whatever it moves"""
    if m._rec is None:
        return
    # dma.engines_per_transfer: the SBUF start partition of the on-chip side, as executed (register-relative addresses
    # resolved): 'each DMA engine corresponds to 8 partition lanes' (nki-dma-overview.md:27,70) -> chip.timing lanes
    chip = dst if dst[0] == 'chip' else (src if src[0] == 'chip' else None)
    p0 = None if chip is None or not np.size(chip[2]) else int(np.min(chip[2])) >> 18
    m._rec['dma'][-1]['p0'] = p0 if p0 is not None and p0 < PARTS else None     # >= PARTS: PSUM (engine map not sourced)
    m._rec['dma'][-1]['hbm'] = src[0] == 'hbm' or dst[0] == 'hbm'      # hbm.pair_share: only HBM traffic shares the stack
    m._rec['dma'][-1]['hbm_sides'] = int(src[0] == 'hbm') + int(dst[0] == 'hbm')   # an HBM -> HBM move crosses it twice


def dge_queue(core, ctx):
    """the DMA queue a DGE row (d4) of this engine submits to: one per (core, trigger engine), FIFO (see h_d4)."""
    return (core.name, 'dge', ctx['eng'])


def _remote_owner(m, name, meta, opc, fld):
    """def.json type 'remote' = a buffer owned by the other core of the LNC pair, named '<owner's var name>{<owner core
    index>}' with the owner's var_id, size and backing offset (a1 attention_cte: sg01 'nki_shared_scratch_0_sg0000{0}' =
    sg00's static-tmp 'nki_shared_scratch_0_sg0000'): the same HBM memory, read and written through either name."""
    base, sep, k = name.rpartition('{')
    cs = sorted(m.cores)
    if sep and k.endswith('}') and k[:-1].isdigit() and int(k[:-1]) < len(cs):
        base = m.hbm_key.get((cs[int(k[:-1])], base), base)        # the OWNER core's allocation of a per-core var
    own = m.hbm.get(base) if sep and k.endswith('}') else None
    if own is None or own.type not in ('static-tmp', 'input', 'output', 'virtual') or int(own.meta.get('size') or -1) != int(meta.get('size') or -2):
        raise NotModeled(opc, fld, f'remote var {name!r}: no owner buffer {base!r} of the same size')
    return base, own.meta


# static DMA descriptor compute ops: nki.isa.dma_compute ('fma', sources summed at scale 1) and nki.isa.sendrecv_compute
# ('add' / 'min' / 'max': reduce_op(src, peer) into dst, api-nki-isa-local-collective.md sendrecv_compute; DOC_FACTS desc.op
# set {fma, cast, add, min, max, transpose, copy}). 'The DMA engines perform all computations in float32 precision
# internally' (dma_compute doc): each source cast to fp32, combined in list order, the result cast to the destination dtype.
DESC_REDUCE = {'fma': np.add, 'add': np.add, 'min': np.minimum, 'max': np.maximum}


def desc_reduce(m, core, plan_row, read):
    """run one ('F', sources, to, to_dtype, op) row: read every source from the core that owns it, combine in fp32"""
    _, ss, t, tdt, op = plan_row
    acc = None
    for (x, a) in ss:
        owner = x[1] if x[0] == 'chip' and x[1] is not None else core
        v = to_f32(np.frombuffer(np.ascontiguousarray(read(m, owner, (x[0], x[1], x[2], x[3], x[4], 1), f'c1 {op} from')).tobytes(), npdt(a, 'c1', 'from_dtype')))
        acc = v.astype(np.float32) if acc is None else DESC_REDUCE[op](acc, v).astype(np.float32)
    return t, np.ascontiguousarray(from_f32(acc, npdt(tdt, 'c1', 'to_dtype'))).view(np.uint8)


def static_hbm_bytes(plan):
    """bytes one c1 block moves across the HBM interface: every HBM-side source read plus the HBM-side destination write
    (hbm.pair_share demand: an HBM -> HBM copy crosses it twice, an fma with k HBM sources k + 1 times)"""
    n = 0
    for p_ in plan:
        sides = [x for x, _ in p_[1]] + [p_[2]] if p_[0] == 'F' else [p_[1], p_[2]]
        n += sum(int(np.prod(x[4])) for x in sides if x[0] == 'hbm')
    return n


def _static_side(m, core, d, pre):
    name = d[pre]; meta = (core.def_.get('var') or {}).get(name)
    if meta is None: raise Fault('OOB', f'c1 descriptor: var {name!r} not in def.json')
    if meta.get('type') == 'remote' and '{' in name and not name.startswith('SB{'):
        name, meta = _remote_owner(m, name, meta, 'c1', 'desc.' + pre)
    if meta.get('type') == 'remote' and name.startswith('SB{') and name.endswith('}'):
        # the peer core's state buffer (nki.isa.sendrecv dma_engine=dma: each rank's static copy reads 'SB{peer}' at
        # from_off into its own SB; BIRSim = the swap, cells/unrefuse/sweep_sr.py): side ('chip', <that core>, ...)
        k = int(name[3:-1]); cs = sorted(m.cores)
        if not 0 <= k < len(cs): raise Fault('OOB', f'c1 descriptor: {name!r} names core {k} of {cs}')
        return ('chip', m.cores[cs[k]], d[pre + '_off'], tuple(d[pre + '_steps']), tuple(d[pre + '_sizes']))
    sizes, steps, off = d[pre + '_sizes'], d[pre + '_steps'], d[pre + '_off']
    # descriptor sizes / steps in BYTES, index 0 innermost (static_dma fixture: from_sizes [2048, 127], from_steps [1, 4096])
    if meta.get('type') == 'state-buffer':
        return ('chip', None, off, tuple(steps), tuple(sizes))
    name = m.hbm_key.get((core.name, name), name)                  # this core's own allocation of a per-core var
    if name not in m.hbm or meta.get('type') not in ('input', 'output', 'static-tmp', 'file', 'virtual'):
        raise NotModeled('c1', 'desc.' + pre, f'HBM var {name!r} type {meta.get("type")!r}: contents not modeled')
    return ('hbm', m.hbm[name], off, tuple(steps), tuple(sizes))


def h_c1(m, ctx):
    """c1 PseudoDMATrigger: run descriptor block u16@48 of static queue bytes 12-31 (<Engine>.json 'dma' list: FIELDS_2z 2zs,
    meaning.gate_row M-LABEL); completion on the block's 'semaphore' (LEDGER 2e) += 16 (nki-dma-overview.md:159: each of
    the 16 DMA engines adds 4 B / 1; static_dma fixture: the next c1 waits S[8] >= 16 after one block)."""
    r = ctx['row']; core = ctx['core']; q = bytes.fromhex(_f(r, 'queue_name')).split(b'\0')[0].decode('latin1')
    # block id = u16 @48 (decode_table c1.dbg_sem_index, FIELDS_2z.md:215 + 2zt-D, block ids 0..8191). 2zw bug fix: this read
    # u8 raw[48], so block 256 ran block 0's descriptors (same semaphore, other addresses): the attention 'races' at S >= 3072
    bid = _f(r, 'dbg_sem_index')
    blocks = [d for d in m.neff.dma.get((core.name, ctx['eng']), []) if d.get('id') == bid and (d.get('queue') or d.get('instance_name')) == q]
    if len(blocks) != 1:
        raise Fault('OOB', f'c1: queue {q!r} block {bid}: {len(blocks)} descriptor lists (load error, meaning M-LABEL)')
    blk = blocks[0]
    descs = blk.get('desc') or []
    plan = []
    for d in descs:
        if 'transpose_op' in d:
            # 2zw coordinator (prereg/2zw_dma_transpose.md + add1): the only compiled transpose descriptor form, 'WZXY' on
            # transpose_shape [1, 1, Y, Z], is a 2-D transpose [Y, Z] -> [Z, Y] of the source traversal's elements, block by
            # block of Y * Z, written in the destination traversal order (api dma_transpose; nki_sim transpose.py:91).
            ts = list(d.get('transpose_shape') or []); E = d.get('transpose_element_size')
            if d['transpose_op'] != 'WZXY' or len(ts) != 4 or ts[:2] != [1, 1] or E not in (1, 2, 4):
                raise NotModeled('c1', 'desc.transpose', f"transpose_op {d['transpose_op']!r} shape {ts} element {E}: only 'WZXY' on [1, 1, Y, Z] is read")
            if d.get('from_dtype') != d.get('to_dtype'): raise NotModeled('c1', 'desc.dtype', 'transpose with a dtype change')
            s = _static_side(m, core, d, 'from'); t = _static_side(m, core, d, 'to')
            nb = int(np.prod(s[4])); blk_b = ts[2] * ts[3] * E
            if nb != int(np.prod(t[4])) or nb % blk_b:
                raise NotModeled('c1', 'desc.sizes', f'transpose: {nb} B vs to {int(np.prod(t[4]))} B, block {blk_b} B')
            plan.append(('T', s, t, ts[2], ts[3], E)); continue
        if d.get('op') in DESC_REDUCE:
            # dma_compute fma (BIRSim bit-exact, cells/unrefuse/sweep_dmac.py) and sendrecv_compute add / min / max: DESC_REDUCE
            srcs = d.get('from_arr') or []
            if not (1 <= len(srcs) <= 16) or any(float(x.get('scale', 1)) != 1.0 for x in srcs):
                raise NotModeled('c1', 'desc.fma', f'fma with {len(srcs)} sources / scales {[x.get("scale") for x in srcs]}: the doc allows 1-16 sources at scale 1.0')
            sdt = {'float32': 10, 'bfloat16': 6, 'float16': 7, 'int32': 8, 'uint32': 9, 'int8': 2, 'uint8': 3, 'int16': 4, 'uint16': 5}
            if any(x.get('from_dtype') not in sdt for x in srcs) or d.get('to_dtype') not in sdt:
                raise NotModeled('c1', 'desc.dtype', f'fma dtypes {[x.get("from_dtype") for x in srcs]} -> {d.get("to_dtype")}')
            ss = [(_static_side(m, core, x, 'from'), sdt[x['from_dtype']]) for x in srcs]; t = _static_side(m, core, d, 'to')
            n_el = int(np.prod(t[4])) // npdt(sdt[d['to_dtype']], 'c1', 'to_dtype').itemsize
            if any(int(np.prod(x[4])) // npdt(a, 'c1', 'from_dtype').itemsize != n_el for x, a in ss):
                raise NotModeled('c1', 'desc.sizes', 'fma: element counts differ between sources and destination')
            plan.append(('F', ss, t, sdt[d['to_dtype']], d['op'])); continue
        if d.get('op') not in ('copy', 'cast'):
            raise NotModeled('c1', 'desc.op', f'static descriptor op {d.get("op")!r}: not in the documented set (copy / cast / fma / add / min / max / transpose)')
        s = _static_side(m, core, d, 'from'); t = _static_side(m, core, d, 'to')
        sdt = {'float32': 10, 'bfloat16': 6, 'int32': 8, 'uint32': 9, 'float16': 7, 'int8': 2, 'uint8': 3, 'int16': 4, 'uint16': 5}
        a, b = sdt.get(d.get('from_dtype')), sdt.get(d.get('to_dtype'))
        if d.get('from_dtype') and d.get('from_dtype') == d.get('to_dtype'):
            a = b = d['from_dtype']        # same dtype both sides (fp8 included): the descriptor moves bytes, no conversion
        if a is None or b is None: raise NotModeled('c1', 'desc.dtype', f'{d.get("from_dtype")} -> {d.get("to_dtype")}')
        if a != b:
            # 2zw: casting static descriptor. DMA conversion = source -> fp32 -> destination (api-nki-isa-memory.md:61-62,
            # dma_convert). Pairing by element is fixed when each side is a contiguous inner run (step 1) plus at most one
            # outer dim, with equal elements per run and equal outer counts (descriptor rule R, LEDGER 2e); else not sourced.
            ea, eb = npdt(a, 'c1', 'from_dtype').itemsize, npdt(b, 'c1', 'to_dtype').itemsize
            ok = all(len(x[4]) <= 2 and x[3][0] == 1 for x in (s, t)) and s[4][0] % ea == 0 and t[4][0] % eb == 0                 and s[4][0] // ea == t[4][0] // eb and tuple(s[4][1:]) == tuple(t[4][1:])
            if not ok: raise NotModeled('c1', 'desc.sizes', f'cast {s[4]} ({ea} B) -> {t[4]} ({eb} B): element pairing not fixed by the descriptor rule')
            plan.append(('X', s, t, a, b)); continue
        # dim 0 with step 1 is a contiguous byte run (an element: descriptor rule R, LEDGER 2e) and so the inner dim; with
        # at most one more dim per side the byte pairing is fixed. Otherwise the order of the outer dims is not sourced.
        byte_runs = all(len(x[4]) <= 2 and x[3][0] == 1 for x in (s, t))
        if int(np.prod(s[4])) != int(np.prod(t[4])):
            raise NotModeled('c1', 'desc.sizes', f'byte counts differ {s[4]} vs {t[4]} (no sourced meaning)')
        if not (s[4] == t[4] or byte_runs):
            raise NotModeled('c1', 'desc.sizes', f'from {s[4]} / to {t[4]} differ in shape: traversal order not sourced')
        plan.append(('C', s, t))
    sem = blk.get('semaphore')
    if not isinstance(sem, int): raise NotModeled('c1', 'semaphore', 'descriptor list without a completion semaphore')

    def fn():
        for p_ in plan:
            if p_[0] == 'F':
                t, out = desc_reduce(m, core, p_, _side_read)
                _side_write(m, core, (t[0], t[1], t[2], t[3], t[4], 1), out, f'c1 {p_[4]} to')
                continue
            s, t = p_[1], p_[2]
            data = _side_read(m, s[1] if s[0] == 'chip' and s[1] is not None else core, (s[0], s[1], s[2], s[3], s[4], 1), 'c1 from')
            if p_[0] == 'T':
                Y, Z, E = p_[3], p_[4], p_[5]
                data = data.reshape(-1, Y, Z, E).transpose(0, 2, 1, 3).ravel()
            if p_[0] == 'X':
                data = dma_convert(np.ascontiguousarray(data).view(np.uint8), p_[3], p_[4], 'c1')
            _side_write(m, t[1] if t[0] == 'chip' and t[1] is not None else core, (t[0], t[1], t[2], t[3], t[4], 1), data, 'c1 to')
    # one FIFO per named static queue: nki-dma-overview.md:23 ('DMA transfers within a queue on the same DMA engine are
    # executed in order') covers EXECUTION order per engine; COMPLETION order (data visible + semaphore) across the
    # queue's engines rests on the compiler (t2, LEDGER 2e: the program waits only on the last of 8 triggers on qSPIO0,
    # i.e. the compiler treats the last completion as covering the earlier ones). Bracket, listed open (OPEN-F2).
    enqueue(m, ctx, (core.name, q), sem, 16, fn)
    if m._rec is not None: m._rec['dma'][-1]['hbm_bytes'] = static_hbm_bytes(plan)


DMA_PART = 1 << 18          # DMA on-chip address: partition p adds p << 18 (_chip_index)


def d4_extended(m, ctx, dma_side, side_read, side_write):
    """d4 with dge_op != 0 and its da extension row (decode_table da x_*: NIR DmaExtension fields, tests/gen_decode_source).
    Semantics from the nki.isa docs (dma_copy 'gather or scatter operation, using a list of dynamic indices from SBUF';
    dma_transpose 2-D permutation [1, 0]) and the descriptor fields; verified bit-exact against BIRSim
    (cells/unrefuse/sweep.py + diff.py). dge_op 1 DmaIndirect1d: channel p (< x_idx_channels) reads a u32 index at the SBUF
    index tile (x_src_idx_addr gather / x_dst_idx_addr scatter, partition p) and moves one pattern row at
    side_addr + index x side partition-stride; index rows past x_*_bound_bytes: OOB fault (oob_mode error, the default).
    dge_op 2 DmaTranspose: src tile x_tile_rows x x_tile_cols elements (rows x_tile_row_step apart) -> dst[c, r].
    dge_op 3 DmaGatherTranspose: indexed rows gathered then transposed (below)."""
    r = ctx['row']; core = ctx['core']; opc = 'd4'; dop = _f(r, 'dge_op')
    nxt = m.streams[ctx['key']][m.pc[ctx['key']] + 1] if m.pc[ctx['key']] + 1 < len(m.streams[ctx['key']]) else None
    if nxt is None or nxt.opcode != 0xda: raise NotModeled(opc, 'dge_op', f'dge_op {dop} without its da extension row')
    x = lambda n: _f(nxt, n)     # noqa: E731
    if (_f(r, 'src_shape_reg') or _f(r, 'dst_shape_reg')) and dop not in (1, 3):
        # dge_op 1: dma_copy doc 'In both of these dynamic modes, out-of-bound address checking is turned on automatically';
        # the bound itself is the da row's x_*_bound_bytes (checked below), so the registers are the check's enable
        raise NotModeled(opc, 'src_shape_reg/dst_shape_reg', f'bound-check registers on dge_op {dop}: not established')
    sdt, ddt = _f(r, 'src_dtype'), _f(r, 'dst_dtype')
    # a cast on gather / scatter (dge_op 1) converts each element source -> fp32 -> destination like every casting DMA
    # (api-nki-isa-memory.md:61-62, dma_convert; wave-3 sweep zic: gather, gather with skip, scatter, BIRSim);
    # transposes and compute RMW with a cast are not sourced
    if sdt != ddt and dop != 1: raise NotModeled(opc, 'src_dtype/dst_dtype', f'dge_op {dop} with a dtype cast: not sourced')
    src = dma_side(m, core, ctx['eng'], r, 16, opc, ctx); dst = dma_side(m, core, ctx['eng'], r, 40, opc, ctx)
    sem, inc = _f(r, 'sem'), _f(r, 'sem_inc')
    if dop == 1:
        ch = x('x_idx_channels'); si, di = x('x_src_idx_addr'), x('x_dst_idx_addr')
        if (si == 0) == (di == 0): raise NotModeled(opc, 'da.x_src_idx_addr/x_dst_idx_addr', 'indirect DMA with both or neither index tile: not sourced')
        gather = si != 0; ind, oth = (src, dst) if gather else (dst, src)
        bound = x('x_src_bound_bytes') if gather else x('x_dst_bound_bytes')
        n0, n1 = ind[4]; el = ind[5]
        # rows = ch x nb: nb indices per channel (batched vector_offset (P, nb), Stage 1 ind_gn__*), row k reads the index at
        # channel k % ch, column k // ch (the index tile column by column: BIRSim cells/valuepath/gathern.py, nb 2 / 4)
        nb = n0 // ch if ch and n0 % ch == 0 else 0
        es_i, es_o = (npdt(sdt, opc, 'src_dtype').itemsize, npdt(ddt, opc, 'dst_dtype').itemsize)[::1 if gather else -1]
        el_o = el * es_o // es_i if el * es_o % es_i == 0 else 0     # one row's bytes on the other side (the cast's width)
        if n1 != 1 or nb < 1 or not el_o or oth[4][0] * oth[4][1] * oth[5] != n0 * el_o:
            raise NotModeled(opc, 'src_num/dst_num', f'indirect pattern {ind[4]} x {el} B with {ch} index channels: rows not a multiple of the channels')
        nrow = n0
        idx_desc = ('chip', None, si or di, (DMA_PART, 4), (ch, nb), 4)     # ap_offsets: first dim innermost

        # oob_mode: da byte 1 bit 2 set = error (fault), clear = skip (cells/unrefuse/sweep_oob.py: the error / skip rows
        # differ only in da byte 1, 4 vs 0; BIRSim: skipped rows are not written)
        oob_error = bool(x('x_oob_mode') & 4)
        cop = x('x_compute_op')
        if cop not in (0, 1): raise NotModeled(opc, 'da.x_compute_op', f'DMA compute op {cop}: only 1 (add, nki.isa.dma_compute reduce_op nl.add) is sourced')
        if cop and sdt != ddt: raise NotModeled(opc, 'src_dtype/dst_dtype', 'indirect DMA compute with a dtype cast: not sourced')
        cvt = (lambda b: dma_convert(np.ascontiguousarray(b).view(np.uint8), sdt, ddt, opc)) if sdt != ddt else (lambda b: b)
        edt = npdt(sdt, opc, 'src_dtype')

        def _add(old_b, new_b):
            # dma_compute RMW: fp32 inside, cast to the destination dtype (doc 'The DMA engines perform all computations in float32')
            a = to_f32(np.frombuffer(np.ascontiguousarray(old_b).tobytes(), edt)); b = to_f32(np.frombuffer(np.ascontiguousarray(new_b).tobytes(), edt))
            return np.ascontiguousarray(from_f32((a + b).astype(np.float32), edt)).view(np.uint8)

        def fn():
            t0 = m.taint; m.taint = False
            ix = side_read(m, core, idx_desc, 'd4 index tile').view(np.uint32)
            if m.taint: raise ValueDependency(opc, 'value.index', 'indirect DMA index tile holds UNKNOWN values')
            m.taint = t0
            rows = []
            for p in range(nrow):
                o = int(ix[p]) * ind[3][0]
                if o + el > bound:
                    if oob_error: raise Fault('OOB', f'd4 indirect: index {int(ix[p])} row bytes {o}..{o + el} past bound {bound} (oob_mode error)')
                    rows.append(None); continue                              # oob_mode skip: the row moves nothing
                rows.append((ind[0], ind[1], ind[2] + o, (ind[3][0], ind[3][1]), (1, 1), el))
            if gather:
                if all(d is not None for d in rows):
                    data = cvt(np.concatenate([side_read(m, core, d, 'd4 gather src') for d in rows]))
                    if cop:   # gather RMW 'dst(SB) = dst(SB) + src(HBM)[indices]' (doc, t1; BIRSim returns the plain gather: t2 gap, LEDGER 2zw-FIN)
                        data = _add(side_read(m, core, dst, 'd4 gather-add dst'), data)
                    side_write(m, core, dst, data, 'd4 gather dst')
                else:
                    # skip with out-of-range rows: the in-range rows land in their own destination rows, the others keep
                    # their bytes (BIRSim cells/unrefuse/sweep_oob.py: destination preset 7.0 kept on every skipped row)
                    if sdt != ddt:
                        # wave-3 zdc gather_skip float32 -> bfloat16: BIRSim differs from a per-row cast of the kept rows
                        raise NotModeled(opc, 'src_dtype/dst_dtype', 'oob_mode skip with skipped rows and a dtype cast: not sourced')
                    if tuple(oth[4]) != (nrow, 1) or oth[5] != el_o:
                        raise NotModeled(opc, 'dst_num', f'oob_mode skip with skipped rows into a destination of {oth[4]} x {oth[5]} B: row layout not one row per channel')
                    for p, d in enumerate(rows):
                        if d is None: continue
                        dd = (oth[0], oth[1], oth[2] + p * oth[3][0], oth[3], (1, 1), el_o)
                        v = cvt(side_read(m, core, d, 'd4 gather src'))
                        if cop: v = _add(side_read(m, core, dd, 'd4 gather-add dst'), v)
                        side_write(m, core, dd, v, 'd4 gather dst')
            else:
                data = cvt(side_read(m, core, src, 'd4 scatter src'))
                seen = {}
                for p in range(nrow):
                    if rows[p] is None: continue
                    q0 = seen.setdefault(int(ix[p]), p)
                    if q0 != p and (cop or not np.array_equal(data[q0 * el:(q0 + 1) * el], data[p * el:(p + 1) * el])):
                        # rows of one scatter spread over the queue's DMA engines with no ordering between them: colliding
                        # indices with different data (or any collision under dma_compute: 'non-unique not yet supported')
                        m.ev('RACE', core.name, ctx['eng'], ctx['idx'], opc, f'scatter index {int(ix[p])} written by channels {q0} and {p} in one instruction: order across DMA engines not specified')
                        break
                for p, d in enumerate(rows):
                    if d is None: continue
                    v = data[p * el:(p + 1) * el]
                    if cop: v = _add(side_read(m, core, d, 'd4 scatter-add dst'), v)   # scatter RMW dst[idx] = dst[idx] + src
                    side_write(m, core, d, v, 'd4 scatter dst')
        enqueue(m, ctx, dge_queue(core, ctx), sem, inc, fn); record_dma_sides(m, src, dst); return
    if dop == 2:
        R, Cn, rs = x('x_tile_rows'), x('x_tile_cols'), x('x_tile_row_step')
        es = npdt(sdt, opc, 'src_dtype').itemsize
        if dst[0] != 'chip': raise NotModeled(opc, 'dge_op', 'DmaTranspose to an HBM destination: not sourced (dst must be SBUF, nki.isa.dma_transpose)')
        if src[0] != 'chip':
            # HBM source (the KV-cache form): src_num[1] blocks of x_tile_rows rows (row step x_tile_row_step, block step
            # src_stride1), block b -> dst free offset b * dst_stride1, dst partition c = source column c. BIRSim bit-exact
            # on 128x128, 128x64, 64x128, 32x96 at row offsets (cells/unrefuse/sweep_hbmT.py) = the doc's 2-D [1, 0].
            # 2-D block grid (attention_cte hwdge form, src_num (G, nb)): dim 0 = G groups at src_pstride / dst_pstride bytes
            # (attention_cte: the next 128-column slice of the row, landing G x nb x R elements along dst's free dim), dim 1 =
            # the verified 1-D blocks; each block is the BIRSim-verified 1-D transpose. G = 1 is the swept form.
            G, nb = _f(r, 'src_num'); bs, bd = _f(r, 'src_stride1'), _f(r, 'dst_stride1')
            gs, gd = _f(r, 'src_pstride'), _f(r, 'dst_pstride')
            # the block step only places a second block (nb > 1) and the group steps a second group (G > 1): with one block
            # / group they are never used, so they constrain nothing (Kimi's 1 x 1 blocks of 16 x 128 carried dst step 2)
            if src[5] != Cn * es or (nb > 1 and bd != R * es) or _f(r, 'dst_bytes') != nb * R * es or tuple(_f(r, 'dst_num')) != (G, nb) \
                    or (G > 1 and (gd < nb * R * es or gs < Cn * es)):
                raise NotModeled(opc, 'src_num/dst_bytes', f'HBM-source transpose form {G} x {nb} blocks of {R} x {Cn}, bytes {src[5]} / {_f(r, "dst_bytes")}, group steps {gs} / {gd}: not the swept form')

            def fn():
                for g in range(G):
                    for b in range(nb):
                        a = side_read(m, core, (src[0], src[1], src[2] + g * gs + b * bs, (rs, 1), (R, 1), Cn * es), 'd4 transpose src').reshape(R, Cn, es)
                        side_write(m, core, ('chip', None, dst[2] + g * gd + b * bd, (DMA_PART, 1), (Cn, 1), R * es),
                                   np.ascontiguousarray(a.transpose(1, 0, 2)).reshape(-1), 'd4 transpose dst')
            enqueue(m, ctx, dge_queue(core, ctx), sem, inc, fn); record_dma_sides(m, src, dst); return
        if src[5] != Cn * es or dst[5] != R * es: raise NotModeled(opc, 'src_bytes/dst_bytes', f'transpose tile {R} x {Cn} vs bytes {src[5]} / {dst[5]}')
        ds1 = x('c_dst_step1') or DMA_PART
        # SBUF source: the same block grid as the HBM source (src_num (G, nb): G groups at src_pstride / dst_pstride, nb
        # blocks at src_stride1 / dst_stride1), each block the verified 2-D transpose of R rows (row step x_tile_row_step)
        # by Cn elements. G = nb = 1 is the 2-D tile; the multi-dimensional SBUF tiles carry the grid (wave-3 sweep).
        G, nb = _f(r, 'src_num'); bs, bd = _f(r, 'src_stride1'), _f(r, 'dst_stride1')
        gs, gd = _f(r, 'src_pstride'), _f(r, 'dst_pstride')

        def fn():
            for g in range(G):
                for b in range(nb):
                    a = side_read(m, core, ('chip', None, src[2] + g * gs + b * bs, (rs, 1), (R, 1), Cn * es), 'd4 transpose src').reshape(R, Cn, es)
                    side_write(m, core, ('chip', None, dst[2] + g * gd + b * bd, (ds1, 1), (Cn, 1), R * es),
                               np.ascontiguousarray(a.transpose(1, 0, 2)).reshape(-1), 'd4 transpose dst')
        enqueue(m, ctx, dge_queue(core, ctx), sem, inc, fn); record_dma_sides(m, src, dst); return
    if dop == 3:
        # DmaGatherTranspose (nisa.dma_transpose with vector_offset, doc 'Indirect transpose effectively performs:
        # flat_indices = indices.T.flatten()[:n]; gathered = src[flat_indices, :]; dst = gathered.T'): n = src_num[1]
        # gathered rows of src_bytes each (row stride src_stride1, HBM), index j at index-tile partition j % channels,
        # column j // channels (u32); dst = P x n, P = src_bytes / element size, one dst partition per source element.
        # Bound: x_src_bound_bytes (OOB fault, as dge_op 1). BIRSim bit-exact (cells/unrefuse/sweep_gt.py).
        es = npdt(sdt, opc, 'src_dtype').itemsize
        ch = x('x_idx_channels'); si = x('x_src_idx_addr'); bound = x('x_src_bound_bytes')
        # 2-D form (attention_tkg block-KV, 4-d src, axes (3, 1, 2, 0); cells/unrefuse/sweep_gtT.py): src_num (G, nr) = G rows
        # per gathered block at src_pstride, dst_num (nr, G): row group g lands at dst free offset g * dst_stride1, block j at
        # j * dst_pstride (= one element). G = 1 is the doc form.
        G, nr = _f(r, 'src_num'); rb = _f(r, 'src_bytes'); rstep = _f(r, 'src_stride1'); P_ = rb // es
        gs, gd = _f(r, 'src_pstride'), _f(r, 'dst_stride1')
        if si == 0 or x('x_dst_idx_addr') or src[0] == 'chip' or dst[0] != 'chip' or rb % es or _f(r, 'dst_bytes') != nr * es                 or (G > 1 and (tuple(_f(r, 'dst_num')) != (nr, G) or _f(r, 'dst_pstride') != es or gd < nr * es)):
            raise NotModeled(opc, 'dge_op', f'DmaGatherTranspose form src_num {_f(r, "src_num")} src_bytes {rb} dst_bytes {_f(r, "dst_bytes")} dst_num {_f(r, "dst_num")}: not a swept form')
        ncol = -(-nr // ch)
        idx_desc = ('chip', None, si, (DMA_PART, 4 * ncol), (ch, 1), 4 * ncol)

        def fn():
            t0 = m.taint; m.taint = False
            ix = side_read(m, core, idx_desc, 'd4 gather-transpose index tile').view(np.uint32).reshape(ch, ncol).T.reshape(-1)[:nr]
            if m.taint: raise ValueDependency(opc, 'value.index', 'gather-transpose index tile holds UNKNOWN values')
            m.taint = t0
            for g in range(G):
                rows = []
                for j in range(nr):
                    o = int(ix[j]) * rstep + g * gs
                    if o + rb > bound: raise Fault('OOB', f'd4 gather-transpose: index {int(ix[j])} row bytes {o}..{o + rb} past bound {bound} (oob_mode error)')
                    rows.append(side_read(m, core, (src[0], src[1], src[2] + o, (rstep, 1), (1, 1), rb), 'd4 gather-transpose src'))
                a = np.concatenate(rows).reshape(nr, P_, es)
                side_write(m, core, ('chip', None, dst[2] + g * gd, (DMA_PART, 1), (P_, 1), nr * es),
                           np.ascontiguousarray(a.transpose(1, 0, 2)).reshape(-1), 'd4 gather-transpose dst')
        enqueue(m, ctx, dge_queue(core, ctx), sem, inc, fn); record_dma_sides(m, src, dst); return
    raise NotModeled(opc, 'dge_op', f'dge_op {dop}: not one of the DMA extension ops (1 indirect, 2 transpose, 3 gather-transpose)')


def _prow(a, i):
    """address of partition i past the tile start a (SBUF partition << 18, PSUM << PSUM_SHIFT: Machine.space)"""
    return a + (i << (PSUM_SHIFT if a >= PSUM_MARK else 18))


def h_69(m, ctx):
    """69 LoadMaskSelect: loads the 32-entry stream-shuffle mask (u8 x 32 at byte 32) into the Vector engine's mask register,
    read by the next 6a StreamShuffle (nki.isa.nc_stream_shuffle 'shuffle_mask is a 32-element list')."""
    m.__dict__.setdefault('shuffle_mask', {})[ctx['core'].name] = tuple(int(x) for x in _f(ctx['row'], 'mask'))


def h_6a(m, ctx):
    """6a StreamShuffle (nki.isa.nc_stream_shuffle): per 32-partition quadrant q, output partition 32q + i copies input
    partition 32q + mask[i] (relative to each tile's start partition); mask[i] = 255 leaves output partition i unmodified;
    the same mask for every quadrant. Mask = the last LoadMaskSelect (69) on this core."""
    r = ctx['row']; opc = '6a'; P = _f(r, 'parts_s')
    mask = (getattr(m, 'shuffle_mask', {}) or {}).get(ctx['core'].name)
    if mask is None: raise NotModeled(opc, 'mask', 'StreamShuffle with no LoadMaskSelect before it on this core')
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    if di != do: raise NotModeled(opc, 'dtype', 'nc_stream_shuffle: dst must have the same dtype as src')
    a_s, st_s, n_s = _slot(r, 'src'); a_d, st_d, n_d = _slot(r, 'dst')
    # each active lane reads only the source partition its mask entry names (an unreferenced partition is never read:
    # no UNINIT_READ for it); all reads happen before any write (in-place shuffle allowed by the doc)
    lanes = []
    for i in range(P):
        q, l = divmod(i, 32)
        if mask[l] >= 32: continue          # the API's 255 'unmodified' lane is encoded 0x21 (sweep pr_shuffle_*_mix255 raw bytes)
        j = 32 * q + mask[l]
        if j >= P: raise Fault('OOB', f'6a: lane {i} reads src partition {j} outside the {P} partitions the source accesses')
        lanes.append((i, m.tread(ctx, _prow(a_s, j), st_s, n_s, 1, di, 'src')))
    for i, v in lanes:
        m.twrite(ctx, _prow(a_d, i), st_d, n_d, 1, do, v, 'dst')


def h_6b(m, ctx):
    """6b StreamTranspose (nki.isa.nc_transpose engine=vector, at most [32, 32]): byte 34 = output partitions Q; the source
    tile has prod(dst_nums) partitions, each streaming prod(src_nums) elements through its pattern (steps may be 0: the
    compiler repeats a short row, sweep pr_vT_*_f8: (8, 1, 1, 4) with step 0); dst[q, p] = stream_p[q] for q < Q, bit copy
    (dst dtype = src dtype). Validated against BIRSim on pr_vT_{float32,bfloat16}_{p32_f32,p16_f32,p32_f8} (stored region)."""
    r = ctx['row']; opc = '6b'
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    if di != do: raise NotModeled(opc, 'dtype', 'nc_transpose: dst dtype must equal data dtype')
    Q = _f(r, 'b34'); P = int(np.prod(_f(r, 'dst_nums'))); L = int(np.prod(_f(r, 'src_nums')))
    if not (1 <= Q <= 32 and 1 <= P <= 32 and L >= Q): raise NotModeled(opc, 'b34/nums', f'transpose shape Q {Q} P {P} stream {L}: outside the [32, 32] form')
    # the compiler lowers a transpose of fewer than 32 partitions to the full block, streaming never-written bytes into
    # destination partitions the kernel never reads (sweep sw_vT__7_16: BIRSim output = x.T): such bytes carry 'never
    # written' to the destination, so UNINIT fires only where a later read uses them (a dead read is not UB)
    sp, rows, sidx = _pattern_bytes(m, ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_nums'), P, di, 'src')
    un = ~sp.w[rows, sidx.reshape(1, -1)].reshape(P, -1, di.itemsize).all(2)              # [P, L] element never written
    if un.any():
        keep = sp.w[rows, sidx.reshape(1, -1)].copy(); sp.w[rows, sidx.reshape(1, -1)] = True
        try: x = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_nums'), P, di, 'src')
        finally: sp.w[rows, sidx.reshape(1, -1)] = keep
    else:
        x = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_nums'), P, di, 'src')        # [P, L]
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_nums'), Q, do, np.ascontiguousarray(x[:, :Q].T), 'dst')
    if un[:, :Q].any():
        dsp, drows, didx = _pattern_bytes(m, ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_nums'), Q, do, 'dst')
        dun = un[:, :Q].T                                                                     # [Q, P]
        q, p = np.nonzero(dun); b = didx.reshape(-1, do.itemsize)[p]                         # element p of partition q
        dsp.w[drows[q, 0][:, None], b] = False


def _pattern_bytes(m, ctx, a, steps, nums, parts, dt, fld):
    """(space, partition rows [parts, 1], byte index per element [n, itemsize]) of an access pattern, as tread computes them."""
    a = m.resolve_addr(ctx, a, fld); sp, p0, off = m.space(ctx['core'], a, ctx['op'], fld)
    eo = off + dt.itemsize * ap_offsets(steps, nums)
    return sp, np.arange(p0, p0 + parts)[:, None], (eo[:, None] + np.arange(dt.itemsize)[None, :])


def h_72(m, ctx):
    """72 CopyPredicated (nki.isa.tensor_copy_predicated): where predicate != 0 dst = src, else dst unmodified. Predicate
    = slot src0 at pred_addr (u8 / u16 / u32), data = slot src1 at data_addr (same dtype as dst)."""
    r = ctx['row']; opc = '72'; P = _f(r, 'parts_s')
    dp, dd, do = (npdt(_f(r, k), opc, k) for k in ('pred_dtype', 'data_dtype', 'out_dtype'))
    if dd != do: raise NotModeled(opc, 'dtype', 'tensor_copy_predicated: src and dst must share the dtype')
    pr = m.tread(ctx, _f(r, 'pred_addr'), _f(r, 'src0_step'), _f(r, 'src0_num'), P, dp, 'predicate')
    x = m.tread(ctx, _f(r, 'data_addr'), _f(r, 'src1_step'), _f(r, 'src1_num'), P, dd, 'src')
    y = m.tread(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, 'dst (kept where predicate is false)').copy()
    sel = pr.reshape(y.shape) != 0
    y[sel] = x.reshape(y.shape)[sel]
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, y, 'dst')


def h_ea(m, ctx):
    """ea SelectReduce (nki.isa.select_reduce, select form): dst = where(pred, on_true, on_false), pred = slot src0 (integer),
    on_true = slot src1, on_false = the fp32 immediate at byte 60, reverse_pred (byte 38) inverts the predicate."""
    r = ctx['row']; opc = 'ea'; P = _f(r, 'parts_s')
    dp, dt, do = (npdt(_f(r, k), opc, k) for k in ('in0_dtype_s', 'in1_dtype_s', 'out_dtype_s'))
    pr = m.tread(ctx, *_slot(r, 'src0'), P, dp, 'predicate'); x = m.tread(ctx, *_slot(r, 'src1'), P, dt, 'on_true')
    sel = pr.reshape(x.shape) != 0
    if _f(r, 'reverse_pred'): sel = ~sel
    src = _f(r, 'on_false_src')
    if src == 1:
        # on_false tensor (128, 1): byte 39 = 1 and bytes 60-63 = its address (sweep pr_selred_*_tensor raw-byte diff), fp32
        of = m.tread(ctx, _f(r, 'on_false_addr'), (1,), (1,), P, np.dtype(np.float32), 'on_false').reshape(P, 1)
    elif src == 0:
        of = np.float32(_f(r, 'on_false'))
    else: raise NotModeled(opc, 'byte 39', f'on_false source {src}')
    y = np.where(sel, to_f32(x), of).astype(np.float32)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(y, do), 'dst')
    # reduce_res: byte 44 = AccumCmd (3 reset_reduce, sweep red1 raw-byte diff); reduce_op 'only supports max' (doc)
    cmd = _f(r, 'accum_cmd')
    if cmd: accumulate(m, ctx, ctx['core'].dve_acc, ctx['core'].dve_acc_w, _part(m, ctx, _f(r, 'dst_addr'), 'dst'), P, cmd, y, 8)


def h_e8(m, ctx):
    """e8 CopyPredicated, scalar source (nki.isa.tensor_copy_predicated src = scalar): where predicate != 0 (inverted by
    reverse_pred, byte 33) dst = the immediate at 44; else dst unmodified. The immediate is stored in the data dtype (in_dtype,
    byte 41) as its own bits, little-endian, its first itemsize bytes at 44: fp32 at 44-47, bf16 / fp16 at 44-45, fp8 e4m3 /
    e5m2 at 44, integers as integers (int8 300 -> 0x2c: the doc's "integer narrowing retains the low bits"). BIRSim sweeps
    pr_cpred_scalar_{float32,bfloat16}_* and tests/sweep wave 3 sw_zcp__* (fp16, fp8 e4m3 / e5m2, int8 / 16 / 32,
    uint8 / 16 / 32, reverse_pred): bit-exact. An immediate whose dtype differs from dst's: conversion not sourced."""
    r = ctx['row']; opc = 'e8'; P = _f(r, 'parts_s')
    dp = npdt(_f(r, 'pred_dtype_s'), opc, 'pred_dtype_s'); do = npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    di = npdt(_f(r, 'in_dtype'), opc, 'in_dtype')
    if np.dtype(di) != np.dtype(do): raise NotModeled(opc, 'in_dtype', f'immediate dtype {di} != dst dtype {do}: conversion not sourced')
    if np.dtype(di).itemsize > 4: raise NotModeled(opc, 'in_dtype', f'scalar immediate in dtype {di}: wider than the 4-byte slot at 44')
    imm = np.frombuffer(_fbytes(r, 'value')[:np.dtype(di).itemsize], di)[0]
    pr = m.tread(ctx, _f(r, 'pred_addr'), _f(r, 'pred_step'), _f(r, 'pred_num'), P, dp, 'predicate')
    a, st, nm = _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num')
    y = m.tread(ctx, a, st, nm, P, do, 'dst (kept where predicate is false)').copy()
    sel = pr.reshape(y.shape) != 0
    if _f(r, 'reverse_pred'): sel = ~sel
    y[sel] = imm
    m.twrite(ctx, a, st, nm, P, do, y, 'dst')


def h_f2(m, ctx):
    """f2 NonzeroWithCount (nki.isa.nonzero_with_count, t1): only input-tile partitions 0, 16, ..., 112 (one per GpSimd
    core); output row of T + 1 elements = the 0-indexed positions of the nonzero elements + index_offset, then
    padding_val, then the count N; other destination partitions are not modified."""
    r = ctx['row']; opc = 'f2'; P = _f(r, 'parts_s')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    a_s, st_s, n_s = _slot(r, 'src'); a_d, st_d, n_d = _slot(r, 'dst')
    x = m.tread(ctx, a_s, st_s, n_s, P, di, 'src')
    T_ = x.shape[1]
    if ap_count(n_d) != T_ + 1: raise NotModeled(opc, 'dst_num', f'dst {ap_count(n_d)} elements per partition vs T + 1 = {T_ + 1}')
    off, pad = int(_f(r, 'index_offset')), int(_f(r, 'padding_val'))
    for p in range(0, P, 16):
        nz = np.flatnonzero(to_f32(x[p]) != 0) if di.kind == 'f' else np.flatnonzero(x[p] != 0)
        row = np.full(T_ + 1, pad, np.int64); row[:nz.size] = nz + off; row[T_] = nz.size
        m.twrite(ctx, _prow(a_d, p), st_d, n_d, 1, do, row.astype(do)[None, :] if do.kind in 'iu' else row.astype(np.float32).astype(do)[None, :], 'dst')


def h_b2(m, ctx):
    """b2 DGE shape move (Stage 1 ind_check 8 / 8): u32 slot @16, chunk bytes @32, partition stride @36, chunk stride @40,
    @44 = 1, counts nb @48, partitions @52, @56 = @60 = 1 -> the shape a following d4 side in mode 0x60 reads."""
    r = ctx['row']; f = lambda n: _f(r, n)      # noqa: E731
    if f('move_type') != 0:
        raise NotModeled('b2', 'move_type', f"byte 12 {f('move_type'):#x}: only immediate shape moves (0) are sourced")
    if (f('slot_dim44'), f('slot_dim56'), f('slot_dim60')) != (1, 1, 1):
        raise NotModeled('b2', 'dims', f"shape slot with extra dims (@44 {f('slot_dim44')}, @56 {f('slot_dim56')}, @60 {f('slot_dim60')}): not sourced")
    m.__dict__.setdefault('dge_slots', {})[(ctx['core'].name, f('slot_key'))] = dict(chunk=f('slot_chunk'), pstride=f('slot_pstride'),
                                                                                    cstride=f('slot_cstride'), nb=f('slot_nb'), parts=f('slot_parts'))


def h_59(m, ctx):
    """59 TopK (GpSimd): nki.isa.topk doc. Each group of 16 partitions solves its own problem; the source is read in snake
    layout (element e = partition e % 16, free position e // 16), the first n elements active. The k largest values (bf16)
    and their 0-based snake indices (uint32) are written in the same snake layout: result j at partition j % 16, position
    j // 16, positions 0 .. ceil(k / 16) - 1. The last position's slots past k carry 'unspecified data, which may include
    NaN': written NaN / 0xFFFFFFFF (BIRSim's values there). sorted (flags bit 2): descending; ties by lower index (BIRSim);
    unsorted: 'unspecified order' -> the sorted order (one admissible order). NaN input: undefined behaviour -> UB event."""
    r = ctx['row']; opc = '59'; core = ctx['core']
    P = _f(r, 'channels'); k = _f(r, 'k'); n = _f(r, 'n'); F_ = _f(r, 'src_num0')
    if _f(r, 'src_dtype') != 6: raise NotModeled(opc, 'src_dtype', 'topk source must be BF16 (nki.isa.topk)')
    if P % 16 or not (1 <= k <= n) or n > 16 * F_ or _f(r, 'src_step0') != 1:
        raise NotModeled(opc, 'k/n/channels', f'topk channels {P} k {k} n {n} free {F_}: outside the decoded form')
    x = to_f32(m.tread(ctx, _f(r, 'src_addr'), (1,), (F_,), P, npdt(6, opc, 'src_dtype'), 'src'))
    if np.isnan(x).any(): m.ev('UB', core.name, ctx['eng'], ctx['idx'], opc, 'NaN input to topk: undefined behaviour (nki.isa.topk)')
    npos = -(-k // 16)
    val = np.full((P, npos), np.nan, np.float32); idx = np.full((P, npos), 0xFFFFFFFF, np.uint32)
    for g in range(P // 16):
        snake = x[16 * g:16 * g + 16].T.reshape(-1)[:n]
        order = np.lexsort((np.arange(n), -snake))[:k]          # descending value, ties by lower index
        for j, e in enumerate(order):
            val[16 * g + j % 16, j // 16] = snake[e]; idx[16 * g + j % 16, j // 16] = e
    m.twrite(ctx, _f(r, 'val_addr'), (1,), (npos,), P, npdt(6, opc, 'val'), from_f32(val, npdt(6, opc, 'val')), 'val')
    m.twrite(ctx, _f(r, 'idx_addr'), (1,), (npos,), P, np.dtype(np.uint32), idx, 'idx')


def fma32(a, b, c):
    """correctly rounded fp32 fused multiply-add a * b + c (one rounding, RNE). The fp32 product is exact in fp64; the
    fp64 sum s is corrected with its exact TwoSum residual e where s lands on an fp32 midpoint (the only double-rounding
    case). Verified against exact rational arithmetic on 22 000 cases (agent probe fm.py)."""
    f64 = np.float64
    a = np.asarray(a, np.float32).astype(f64); b = np.asarray(b, np.float32).astype(f64); c = np.asarray(c, np.float32).astype(f64)
    with np.errstate(all='ignore'):
        p = a * b; s = p + c; bb = s - p; e = (p - (s - bb)) + (c - bb)
        r = s.astype(np.float32)
        up = np.nextafter(r, np.float32(np.inf)); dn = np.nextafter(r, np.float32(-np.inf))
        tie_up = s == (r.astype(f64) + up.astype(f64)) / 2; tie_dn = s == (r.astype(f64) + dn.astype(f64)) / 2
        r = np.where(tie_up & (e > 0), up, r); r = np.where(tie_dn & (e < 0), dn, r)
        r = np.where(np.isfinite(s), r, s.astype(np.float32))
    return np.asarray(r, np.float32)


def _r32(x):
    return np.asarray(x).astype(np.float32)


def bn_stats_half(a):
    """one lane of bn_stats over a [P, n] fp32 block (the even or the odd elements): BIRSim's running update, per element
    k = 1..n with r = RN(1/k), q = RN(1 - r): mean_k = RN(RN(mean * q) + RN(x * r)); m2 += RN(RN(x - mean_{k-1}) *
    RN(x - mean_k)) (every op a separately rounded fp32 op). Returns (mean, m2 = variance * count).
    BIRSim bit-exact on 12 probes (agent probe a_bn8.py): F 1, 3, 4, 6, 8, 16, 64, 512; uniform / offset 5000 / log-wide
    2^+-20 data; bf16 data. nki.simulate stats.py bn_stats computes the same quantities with np.mean / np.var (pairwise,
    fp32): 116-123 of 128 partitions differ from BIRSim in the last bits at F = 512."""
    P, n = a.shape; mu = np.zeros(P, np.float32); m2 = np.zeros(P, np.float32)
    with np.errstate(all='ignore'):
        for j in range(n):
            x = a[:, j]; r = np.float32(1) / np.float32(j + 1); q = _r32(np.float32(1) - r)
            new = _r32(_r32(mu * q) + _r32(x * r))
            m2 = _r32(m2 + _r32(_r32(x - mu) * _r32(x - new))); mu = new
    return mu, m2


def bn_aggr_groups(d):
    """bn_aggr over [P, G, 3] (count, mean, variance * count) groups: BIRSim's sequential merge from (n 0, mean 0, var 0),
    per group (c, m, v): N = RN(n + c), r = RN(1/N), dl = RN(m - mean); mean_new = RN(fma(mean, n, RN(m * c)) * r);
    var_new = fma(RN(RN(dl * RN(n * c)) * dl), RN(r * r), RN(fma(var, n, v) * r)); output (mean, var). A first group with
    count 0 gives r = inf and NaN (BIRSim: NaN, probe agk2b). BIRSim bit-exact on 20 designed probes (agent probe a_ag6.py:
    G 1-8, unequal / equal / fractional / zero counts, zero within-group variance, zero mean deltas). nki.simulate stats.py
    bn_aggr is the two-pass sum(c * m) / N, (sum v + sum c * (m - mean)^2) / N formula: differs in the last bits."""
    P, G, _ = d.shape; n = np.zeros(P, np.float32); mu = np.zeros(P, np.float32); var = np.zeros(P, np.float32)
    with np.errstate(all='ignore'):
        for g in range(G):
            c, mg, v = d[:, g, 0], d[:, g, 1], d[:, g, 2]
            N = _r32(n + c); r = _r32(np.float32(1) / N); dl = _r32(mg - mu)
            new = _r32(fma32(mu, n, _r32(mg * c)) * r)
            var = fma32(_r32(_r32(dl * _r32(n * c)) * dl), _r32(r * r), _r32(fma32(var, n, v) * r))
            mu = new; n = N
    return mu, var


def h_61(m, ctx):
    """61 BatchNormStats (nki.isa.bn_stats): per partition, the src pattern's element stream (free size <= 512,
    nl.tile_size.bn_stats_fmax) split into even / odd positions; dst (6 elements) = [even count, even mean, even
    variance * count, odd count, odd mean, odd variance * count] (nki/isa/_stats.py doc; nki.simulate stats.py layout).
    Numerics: bn_stats_half (BIRSim's running update). Immediates half_n_a / half_n_b (bytes 40 / 44, f32) = the even /
    odd counts the compiler computed (sweep rows: 256 / 256 at F 512, 2 / 1 at F 3); refused if they disagree."""
    r = ctx['row']; opc = '61'; P = _f(r, 'parts')
    for lo, hi in ((35, 40), (60, 64)):
        if any(_undecoded(r, lo, hi)): raise NotModeled(opc, f'bytes {lo}-{hi - 1}', 'nonzero undecoded bytes: form not sourced')
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    x = to_f32(m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, di, 'src'))
    ev, od = x[:, 0::2], x[:, 1::2]
    if (ev.shape[1], od.shape[1]) != (_f(r, 'half_n_a'), _f(r, 'half_n_b')):
        raise NotModeled(opc, 'half_n_a/b', f'immediates {(_f(r, "half_n_a"), _f(r, "half_n_b"))} vs even / odd counts {(ev.shape[1], od.shape[1])}')
    if ap_count(_f(r, 'dst_num')) != 6: raise NotModeled(opc, 'dst_num', f'dst {_f(r, "dst_num")}: bn_stats writes 6 elements')
    out = []
    for h in (ev, od):
        mu, m2 = bn_stats_half(h)
        out += [np.full(P, h.shape[1], np.float32), mu, m2]
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, from_f32(np.stack(out, 1), do), 'dst')


def h_62(m, ctx):
    """62 BatchNormAggregate (nki.isa.bn_aggr): per partition the src stream = (count, mean, variance * count) triples;
    dst (2 elements) = [mean, variance] (nki/isa/_stats.py doc; nki.simulate stats.py layout). Numerics: bn_aggr_groups
    (BIRSim's sequential merge)."""
    r = ctx['row']; opc = '62'; P = _f(r, 'parts')
    for lo, hi in ((35, 48), (60, 64)):
        if any(_undecoded(r, lo, hi)): raise NotModeled(opc, f'bytes {lo}-{hi - 1}', 'nonzero undecoded bytes: form not sourced')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    x = to_f32(m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, di, 'src'))
    if x.shape[1] % 3: raise NotModeled(opc, 'src_num', f'{x.shape[1]} elements per partition: bn_aggr needs (count, mean, var*count) triples')
    if ap_count(_f(r, 'dst_num')) != 2: raise NotModeled(opc, 'dst_num', f'dst {_f(r, "dst_num")}: bn_aggr writes 2 elements')
    mu, var = bn_aggr_groups(x.reshape(P, -1, 3))
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, from_f32(np.stack([mu, var], 1), do), 'dst')


def h_6f(m, ctx):
    """6f MatchReplace8 (nki.isa.nc_match_replace8, dst_idx absent): dst = data with, for each of the 8 match slots loaded
    by the last 6d MatchValueLoad on this engine (lanes relative to the partition range, as h_6e), the first element still
    equal (fp32 compare) to the slot value replaced by the f32 immediate imm (byte 40), cast to dst. Slots processed in API
    order i = 7 .. 0 (slot s = API index 7 - s, h_6d) against the progressively replaced data (nki.simulate advanced.py
    nc_match_replace8:677-685 'Match shipped HW: vals processed in reverse (i=7..0)'). Data is read once, whole (the
    in-place form dst = data is the compiled case: same address / pattern)."""
    r = ctx['row']; opc = '6f'; P = _f(r, 'parts_s'); core = ctx['core']
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    x = to_f32(m.tread(ctx, *_slot(r, 'src'), P, di, 'src')).copy()
    if x.shape[1] < 8: raise NotModeled(opc, 'src_num', 'fewer than 8 elements (nc_match_replace8 needs >= 8)')
    if not core.match8_w[0:P].all():
        m.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], opc, 'match slots never loaded (no 6d)')
    vals = core.match8[0:P]; imm = np.float32(_f(r, 'imm'))
    for p in range(P):
        for s in range(8):                       # slot 0 = API index 7: the simulator's i = 7 .. 0 order
            j = np.flatnonzero(x[p] == vals[p, s])
            if j.size: x[p, j[0]] = imm
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(x, do), 'dst')
def _xlane_reduce(m, ctx, opc, P):
    """7c CrossLaneReduceArith / 7d CrossLaneReduceBitvec = nki.isa.tensor_partition_reduce (GpSimd): reduce the P source
    partitions column-wise into one destination partition. BIRSim (cells/unrefuse/sweep_tpr.py, lead 9 Dec): add = fp32
    running sum over partitions 0..P-1 from +0 (0 / 96 mismatches; reverse / tree / fp64 orders 21-56 / 32-64), then cast
    to dst dtype; max = column max; or / and / xor on the integer bit patterns. Other ops / dtypes: not sourced."""
    r = ctx['row']; op = _f(r, 'op')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    x = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, di, 'src')
    if opc == '7c':
        if np.dtype(di).kind not in 'f' and np.dtype(di) != np.dtype(ml_dtypes.bfloat16) or op not in (0, 2):
            raise NotModeled(opc, 'op', f'arith partition reduce op {op} on {di}: only add / max on float inputs are sourced')
        v = to_f32(x)
        if op == 0:
            acc = np.zeros(v.shape[1:], np.float32)
            for p in range(P): acc = (acc + v[p]).astype(np.float32)
        else:
            acc = v.max(0).astype(np.float32)
        out = from_f32(acc[None], do)
    else:
        if np.dtype(di).kind not in 'iu' or np.dtype(di) != np.dtype(do) or op not in (3, 4, 5):
            raise NotModeled(opc, 'op', f'bitvec partition reduce op {op} on {di} -> {do}: only or / and / xor on one integer dtype are sourced')
        acc = {3: np.bitwise_or, 4: np.bitwise_and, 5: np.bitwise_xor}[op].reduce(x, 0)
        out = acc[None].astype(do)
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), 1, do, out, 'dst')


def h_7c(m, ctx):
    _xlane_reduce(m, ctx, '7c', _f(ctx['row'], 'parts'))


def h_7d(m, ctx):
    _xlane_reduce(m, ctx, '7d', _f(ctx['row'], 'parts_s'))
def h_52(m, ctx):
    """52 TensorReduceBitvecOp = nki.isa.tensor_reduce with a bitwise op: the integer bit patterns of the innermost
    (axis - 1) dims reduced with and (10) / or (11) / xor (12) (ALU map), layout as 42 (axis at 37, negate at 35). BIRSim
    (cells/unrefuse/sweep_tr52.py): xor exact on 1- and 2-axis reduces (768 / 64 distinct outputs); or / and exact on
    near-constant data only (weak). Float inputs / negate: not sourced."""
    r = ctx['row']; opc = '52'; P = _f(r, 'parts_s'); op = _f(r, 'op'); ax = _f(r, 'axis')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    red = {10: np.bitwise_and, 11: np.bitwise_or, 12: np.bitwise_xor}.get(op)
    if red is None: raise NotModeled(opc, 'op', f'bitvec reduce op {op}')
    if ax not in (2, 3, 4, 5): raise NotModeled(opc, 'axis', f'TensorSubdim {ax}')
    if _f(r, 'negate'): raise NotModeled(opc, 'negate', 'negate on a bitwise reduce: not sourced')
    if np.dtype(di).kind not in 'iu' or np.dtype(di) != np.dtype(do):
        raise NotModeled(opc, 'in_dtype_s', f'{di} -> {do}: only one integer dtype in and out is sourced')
    a, st, nm = _slot(r, 'src')
    x = m.tread(ctx, a, st, nm, P, di, 'src')
    inner = int(np.prod(list(nm)[:ax - 1]))
    y = red.reduce(x.reshape(P, -1, inner), axis=2).astype(do)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, y, 'dst')
def h_67(m, ctx):
    """67 PoolBufferLoad (nki.isa.nc_n_gather, first of a pair per 512-element window): loads src (parts x up to 512
    elements) into this core's Pool gather buffer, tagged with the window's first flat index start_index (40) and its
    mask (44; 511 = a 512-element window). BIRSim: cells/unrefuse/sweep_gath.py (N 300 / 1200 = 1 / 3 windows)."""
    r = ctx['row']; opc = '67'; P = _f(r, 'parts_s'); core = ctx['core']
    dt = npdt(_f(r, 'dtype'), opc, 'dtype')
    v = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, dt, 'src').copy()
    core.__dict__['poolbuf'] = dict(v=v.reshape(P, -1), start=int(_f(r, 'start_index')), mask=int(_f(r, 'mask')), dt=dt, P=P)


def h_68(m, ctx):
    """68 Gather (second of the pair): per partition, flat indices (u32 tile at src) hitting the loaded window
    ((idx & ~mask) == start_index) take buf[idx - start]; misses take imm (index_miss 0, the first window) or keep dst
    (index_miss 1, later windows). free_pool_buffer (37) releases the buffer. BIRSim exact (sweep_gath, sw_ngather) =
    the doc's per-partition take over the flattened free dims."""
    r = ctx['row']; opc = '68'; P = _f(r, 'parts_s'); core = ctx['core']
    b = core.__dict__.get('poolbuf')
    if b is None:
        raise NotModeled(opc, 'pool_buffer', 'Gather with no PoolBufferLoad on this core: buffer contents not defined')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    if np.dtype(di) != np.dtype(np.uint32) or np.dtype(do) != np.dtype(b['dt']) or P != b['P']:
        raise NotModeled(opc, 'dtype', f'indices {di} / out {do} vs buffer {b["dt"]} / partitions {P} vs {b["P"]}: not the doc form')
    if _f(r, 'imm'): raise NotModeled(opc, 'imm', f'miss fill {_f(r, "imm")}: encoding not sourced (compiled rows carry 0)')
    ix = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, di, 'indices').reshape(P, -1).astype(np.int64)
    a, st, nm = _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num')
    if _f(r, 'index_miss'): y = m.tread(ctx, a, st, nm, P, do, 'dst (kept on a miss)').copy().reshape(P, -1)
    else: y = np.zeros(ix.shape, do)
    if y.shape != ix.shape: raise NotModeled(opc, 'dst_num', f'dst {y.shape} vs indices {ix.shape}')
    off = ix - b['start']; hit = (ix & ~b['mask']) == b['start']
    if (hit & (off >= b['v'].shape[1])).any():
        raise ValueDependency(opc, 'value.index', 'index inside the window but past the loaded elements (doc: undefined)')
    pr, col = np.nonzero(hit); y[pr, col] = b['v'][pr, off[pr, col]]
    m.twrite(ctx, a, st, nm, P, do, y, 'dst')
    if _f(r, 'free_pool_buffer'): core.__dict__.pop('poolbuf', None)


def h_e7(m, ctx):
    """e7 IndirectCopy = nki.isa.local_gather: per GpSimd core (16 partitions) the u16 index tile is read partition-first
    (entry t = index[t % 16, t // 16]); the first out_elems / per_idx entries are ELEMENT offsets: dst[p, k*per:(k+1)*per]
    = src[p, i_k : i_k + per] for every partition p of the core. BIRSim (cells/unrefuse/sweep_gath.py per 4: element
    offset exact, the doc example's index * per reading fails; per 1 / sw_lgather exact). idx_addr carries 0x20000000."""
    r = ctx['row']; opc = 'e7'; P = _f(r, 'parts_s')
    ds, dd = npdt(_f(r, 'src_dtype'), opc, 'src_dtype'), npdt(_f(r, 'dst_dtype'), opc, 'dst_dtype')
    per, ne, sf = _f(r, 'per_idx'), _f(r, 'out_elems'), _f(r, 'src_free'); ia = _f(r, 'idx_addr')
    if np.dtype(ds) != np.dtype(dd) or per < 1 or ne % per or P % 16 or not ia & 0x20000000 or _f(r, 'dst_num0') != ne:
        raise NotModeled(opc, 'form', f'local_gather src {ds} dst {dd} per {per} out {ne} parts {P} idx_addr {ia:#x}: not a swept form')
    nv = ne // per; ncol = -(-nv // 16)
    ix = m.tread(ctx, ia & ~0x20000000, (1, 1, 1, 1), (ncol, 1, 1, 1), P, np.dtype(np.uint16), 'index').reshape(P, ncol).astype(np.int64)
    x = m.tread(ctx, _f(r, 'src_addr'), (1, 1, 1, 1), (sf, 1, 1, 1), P, ds, 'src').reshape(P, sf)
    y = np.empty((P, nv, per), ds)
    for c in range(P // 16):
        sl = slice(16 * c, 16 * c + 16); ind = ix[sl].flatten(order='F')[:nv]
        if (ind + per > sf).any(): raise Fault('OOB', f'local_gather index past src_free {sf} (doc: undefined)')
        y[sl] = x[sl][:, ind[:, None] + np.arange(per)[None, :]]
    m.twrite(ctx, _f(r, 'dst_addr'), (_f(r, 'dst_step'), 1, 1, 1), (ne, 1, 1, 1), P, dd, y.reshape(P, ne), 'dst')
def _rng_unknown(m, ctx, what):
    """the destination of a hardware-PRNG instruction: written UNKNOWN and tagged kind 'rng'. trn2 VectorE uses an LFSR
    PRNG (trainium3_arch.rst:206 'the LFSR-based algorithm used in VectorE prior to NeuronCore-v4'; polynomial not
    published) whose state at kernel start is left by earlier executions (isa rand_set_state: 'cannot survive TPB resets
    or Runtime reload'): the values are not a function of the kernel and its inputs. An output reached only by these is
    nondeterministic on silicon (chip_reward: undefined behaviour), unlike an unsourced-numerics UNKNOWN (an alarm)."""
    why = NotModeled(f"{ctx['row'].opcode:02x}", 'rng', what)
    if not getattr(m, 'TRACKS_UNKNOWN', True): raise why       # chip.fast: no UNKNOWN tracking -> the reference engine runs
    access_only(m, ctx, why)
    m.unknowns[-1]['kind'] = 'rng'


def h_4d(m, ctx):
    """4d Rng (nki.isa.rng: 32 random bits per element, low bits kept): hardware PRNG values (_rng_unknown)."""
    _rng_unknown(m, ctx, 'rng: hardware PRNG output')


def h_77(m, ctx):
    """77 RandGetState (nki.isa.rand_get_state): the engine's PRNG state words (_rng_unknown)."""
    _rng_unknown(m, ctx, 'rand_get_state: hardware PRNG state')


def h_78(m, ctx):
    """78 RandSetState (nki.isa.rand_set_state): reads the seed tile (accesses for race / init checks). Its effect is the
    engine's PRNG state, which the chip does not hold: later Rng / Dropout values stay UNKNOWN (_rng_unknown)."""
    r = ctx['row']; opc = '78'
    m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), _f(r, 'parts'), npdt(_f(r, 'dtype_s'), opc, 'dtype_s'), 'seeds')


def h_7f(m, ctx):
    """7f Dropout (nki.isa.dropout, immediate prob at 44): 'If the probability is 1.0, all elements are replaced with
    zeros. If the probability is 0.0, all elements are kept with their original values' (doc; BIRSim
    cells/unrefuse/sweep_drop.py): those two are deterministic; any other prob draws the hardware PRNG (_rng_unknown)."""
    r = ctx['row']; opc = '7f'; P = _f(r, 'parts'); p = float(np.float32(_f(r, 'prob')))
    if p not in (0.0, 1.0):
        return _rng_unknown(m, ctx, f'dropout prob {p}: hardware PRNG draws')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    x = to_f32(m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, di, 'src'))
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, from_f32(x if p == 0.0 else np.zeros_like(x), do), 'dst')


def h_da(m, ctx):
    """da PseudoExtension: consumed at load by the row before it (chip.semantics.PSEUDO['da']); pinned faults report a
    non-adjacent da. No execution effect."""
    return None


# ------------------------------------------------------------------ PE
def _f(r, name):
    return D.raw_value(D.fields(r.opcode)[name], r.raw)


# 2zw decode-path rule (participant round after the c1 block-id bug): every instruction byte the engine reads comes from
# tests/decode_table.json through these helpers; tests/test_decode_path.py fails on any other read of row bytes.
def _h(r, name):
    """event header field shared by every row (decode_table 'header': LEDGER 2e)."""
    return D.raw_value(D.table()['header'][name], r.raw)


def _fbytes(r, name):
    e = D.fields(r.opcode)[name]
    return bytes(r.raw[e['offset']:e['offset'] + e['width']])


def _f_f32(r, name):
    """the field's 4 bytes as an fp32 immediate (ImmSrc 0: the same bytes hold an immediate or a pointer)."""
    b = _fbytes(r, name)
    if len(b) != 4: raise NotModeled(f'{r.opcode:02x}', name, f'{len(b)}-byte field read as fp32')
    return np.float32(struct.unpack('<f', b)[0])


def _f_u32(r, name):
    """the field's 4 bytes as a u32 SBUF pointer (ImmSrc 1)."""
    b = _fbytes(r, name)
    if len(b) != 4: raise NotModeled(f'{r.opcode:02x}', name, f'{len(b)}-byte field read as a pointer')
    return int.from_bytes(b, 'little')


def _check_values(r, name):
    """the field's value, refused (NotModeled naming it) when outside the table's established codes ('values')."""
    e = D.fields(r.opcode)[name]; v = D.raw_value(e, r.raw); vals = e.get('values')
    if vals is not None:
        vv = _fbytes(r, name).hex() if isinstance(vals[0], str) else v
        if vv not in vals:
            raise NotModeled(f'{r.opcode:02x}', name, f'{vv}: outside the established codes {vals} ({e.get("verified", e.get("source"))})')
    return v


def _undecoded(r, lo, hi=None, part='byte'):
    """bytes [lo, hi) that NO table field decodes, read only to refuse non-default values. If the table decodes them,
    this is an engine bug (read the field): AssertionError. part 'hi' / 'lo' = one nibble of byte lo."""
    hi = lo + 1 if hi is None else hi
    for n, e in D.fields(r.opcode).items():
        o, w = e['offset'], e['width']
        if o < hi and lo < o + w and not (part == 'hi' and e['encoding'] == 'nib_lo') and not (part == 'lo' and e['encoding'] == 'nib_hi'):
            raise AssertionError(f'{r.opcode:02x} bytes {lo}-{hi - 1} are decoded as {n!r}: read the field (2zw decode-path rule)')
    b = bytes(r.raw[lo:hi])
    return b if part == 'byte' else (b[0] >> 4 if part == 'hi' else b[0] & 15)


def h_01(m, ctx):
    """01 Ldweights: stationary [K partitions, M] from SBUF. The traversal is LAST column first: nki_sim matmul.py:203-205
    ('the step=-1 that normally compensates the LdWeight free-dim reversal in HW'); every compiled 01 row has a negative
    innermost step (tests/coverage corpus, 33k rows). Stationary column m = traversal element M-1-m."""
    r = ctx['row']; core = ctx['core']; opc = '01'
    dt = _f(r, 'dtype'); K = _f(r, 'K'); M = _f(r, 'M')
    fp32 = _f(r, 'fp32_mode'); tr = _f(r, 'transpose')
    d = npdt(dt, opc, 'dtype')
    dr = _double_row(r, opc, d)
    vals = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), K, d, 'src')
    if vals.shape[1] != M * (2 if dr else 1): raise NotModeled(opc, 'src_num', f'{vals.shape[1]} elements per partition != M {M}{" x 2 (double_row)" if dr else ""}')
    if dr:
        # stationary [K, 2, M] (contraction split partition x outer free dim 2; the M traversal reversed per half as in
        # the plain load) -> [2K, M] with contraction row 2p + j (DR_ORDER below)
        vals = vals.reshape(K, 2, M)[:, :, ::-1].reshape(2 * K, M)
    else:
        vals = vals[:, ::-1]
    core.weights[(_f(r, 'row_grp'), _f(r, 'col_grp'))] = dict(vals=vals.copy(), K=K, M=M, dt=dt, fp32=fp32, tr=tr, idx=ctx['idx'], dr=dr)


def _double_row(r, opc, d):
    """perf_opt 1 = double_row (nki.isa nc_matmul: K 256 split between the partition dim and the first free dim of 2;
    fp8 inputs only). NUMERICS, tier 2 (cells/fp8/double_row.py, LEDGER 2zw-RL): AWS BIRSim reproduces bit for bit, on
    504 / 512 columns (its last 8 = the host-loop tail artefact of ARCHITECTURE's PE order row), ONE sequential fp32 sum
    over the 256 products in order (p, j) = (0,0), (0,1), (1,0), ... (contraction row 2p + j), i.e. chip/pe.py's working
    order on the packed rows; row-major, pair-first and reversed orders were each excluded by the same run."""
    v = _f(r, 'perf_opt')
    if not v: return False
    if v != 1: raise NotModeled(opc, 'perf_opt', f'perf_opt {v}: only 1 (double_row) is sourced')
    # nki.isa nc_matmul: double_row inputs 'must be one of float8_e4m3 or float8_e5m2 (plus float8_e4m3fn on
    # NeuronCore-v4)'; trainium2_arch.rst: FP8_E3 runs at the BF16 rate (no double mode); and double_row 'cannot be
    # combined with Tensor Engine column tiling mode'. Anything else is a configuration the hardware rejects.
    if _f(r, 'dtype') not in (14, 15): raise NotModeled(opc, 'perf_opt', f'double_row on dtype code {_f(r, "dtype")} ({d}): only fp8 e4m3 (14) / e5m2 (15) on trn2')
    if _f(r, 'col_grp') != 15: raise NotModeled(opc, 'perf_opt', f'double_row with column tiling (col_grp {_f(r, "col_grp")}): rejected by the ISA')
    return True


def _tr16(x):
    return (x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


def fp32_pass(S, mv, split):
    """one pass of the fp32 composite: (stationary part, moving) -> operands of the fixed-order fp32 pass. The composite
    (Low then High) yields the FULL-precision fp32 product (BIRSim, 9 Dec lead, cells/unrefuse/pe_blk16.py: 1x1x1 exact
    product; M = 1 K = 128 under BIRSim's own K blocking full 0 / 512 vs hi-lo split 394): the High pass carries S, the
    Low pass adds zero. (The earlier hi = S truncated to bf16 / lo = S - hi split gave an extra rounding.)"""
    return (S if split == 'hi' else np.zeros_like(S)), mv


FP32_ASSIGN = {1: 'lo', 2: 'hi'}


def psum_begin(sp, p0, M, eo, es):
    """A matmul with BeginMatmulGroup opens an accumulation group on its PSUM bank for the partitions it writes: "the first
    nki.isa.nc_matmul instruction overwrites the destination PSUM bank" and a group is the matmuls accumulating into that
    bank (trainium_inferentia2_arch.rst:833-837). Every byte of the bank rows becomes group-pending (a later accumulate there
    starts from zero) until something writes it. Evidence that hardware zeroes per bank, not per element: neuronx-cc 2.29
    emits ONE begin per bank for AWS's moe_tkg down projection (accumulate=None) and accumulates at fresh offsets after it
    (f5 expert PE rows 203-211: begin @0x2800, accumulate @0x2820..0x2880, same 2 KiB bank)."""
    if not eo.size: return
    for b in np.unique(eo // PSUM_BANK):
        lo, hi = int(b) * PSUM_BANK, min(sp.n, (int(b) + 1) * PSUM_BANK)
        sp.mm[p0:p0 + M, lo:hi] = False; sp.z[p0:p0 + M, lo:hi] = True


def psum_accumulate_old(m, ctx, core, sp, p0, a, st, nm, M, odt, idx, opc):
    """The PSUM values a non-begin matmul adds onto, [M, N] fp32: zero where the bank's group is pending (no write since its
    begin), the stored value where a matmul of the group wrote it; an element a non-matmul instruction wrote (or that no
    group covers) is undefined (api-nki-isa-tensor.md:179-195) and raises PSUM_ACCUMULATE_UNINIT."""
    es = odt.itemsize
    zb = sp.z[p0:p0 + M][:, idx]
    if zb.all():
        return np.zeros((M, idx.size // es), np.float32)
    if not (sp.mm[p0:p0 + M][:, idx] | zb).all():
        m.ev('PSUM_ACCUMULATE_UNINIT', core.name, ctx['eng'], ctx['idx'], opc,
             'accumulate onto PSUM not initialized by a matmul (api-nki-isa-tensor.md:179-186: undefined)')
    if zb.any():          # pending bytes hold no value the hardware reads: not an uninitialized read
        rows = np.arange(p0, p0 + M)[:, None]; keep = sp.w[rows, idx[None, :]].copy(); sp.w[rows, idx[None, :]] |= zb
        try: old = m.tread(ctx, a, st, nm, M, odt, 'dst(accumulate)')
        finally: sp.w[rows, idx[None, :]] = keep
    else:
        old = m.tread(ctx, a, st, nm, M, odt, 'dst(accumulate)')
    old = old.astype(np.float32)
    old[zb.reshape(M, -1, es).all(2)] = 0.0
    return old     # 2zw fp32 matmul composite: Ldweights fp32_mode -> stationary part (tests/test_fp32_split.py)


def transpose_select(vals, mv, opc):
    """Matmul transpose mode: out[m, n] = stationary[k*(n), m], k*(n) the last partition k whose moving element mv[k, n]
    has a nonzero bit pattern (-0.0 selects); a column with none writes zero bits. The stationary's bits move unchanged
    (no multiply). The identity moving tile gives the documented bit-accurate transpose (api-nki-isa-tensor.md:197-200);
    BIRSim on tests/sweep wave 3 sw_zmm__128_T_* is bit-exact: random (every column takes row K - 1), permutation, scaled
    permutation, two nonzeros per column (the later row), -0.0 entries, an all-zero column. NaN in the moving tile: not
    swept, refused."""
    if np.isnan(mv).any(): raise NotModeled(opc, 'transpose', 'transpose mode with NaN in the moving tile: selection not sourced')
    nz = (mv != 0) | np.signbit(mv)
    kstar = mv.shape[0] - 1 - np.argmax(nz[::-1], axis=0)
    out = np.ascontiguousarray(vals[kstar, :].T)        # [M, N]: bit pattern kept (no arithmetic)
    out[:, ~nz.any(axis=0)] = 0
    return out


def h_02(m, ctx):
    """02 Matmul: dst[M, N] (PSUM, partition = output column) = stationary.T @ moving (api-nki-isa-tensor.md:113-125), fp32
    accumulation (:222; trainium_inferentia2_arch.md:129); acc_flags bit 0 BeginMatmulGroup = overwrite, else accumulate
    (BE MatmulPsumAccumulateFlags; api-nki-isa-tensor.md:173-186 accumulate=False overwrites, True accumulates, accumulate on
    a location no matmul initialized is UB). Transpose flag: bit-exact stationary.T in the moving dtype, never accumulates
    (api-nki-isa-tensor.md:192-197; nki_sim matmul.py:208-215, :138-139). Numerics: chip/pe.py fixed-order fp32 (2zw class 3)."""
    r = ctx['row']; core = ctx['core']; opc = '02'
    key = (_f(r, 'row_grp'), _f(r, 'col_grp'))
    if key != (15, 15) and key not in core.weights:
        raise NotModeled(opc, 'row_grp/col_grp', f'tile {key}: no Ldweights with the same tile (tiling concurrency semantics not built)')
    w = core.weights.get(key)
    if w is None:
        m.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], opc, 'Matmul without a preceding Ldweights'); return
    tr = _f(r, 'transpose'); fp = _f(r, 'fp32_mode'); dt = _f(r, 'dtype'); K = _f(r, 'K'); M = _f(r, 'M')
    dr = _double_row(r, opc, npdt(dt, opc, 'dtype'))
    if dr != bool(w.get('dr')): raise NotModeled(opc, 'perf_opt', f'Matmul double_row {dr} vs its Ldweights {w.get("dr")}: mixed-mode pair not sourced')
    if dr and (tr or fp or w['fp32']): raise NotModeled(opc, 'perf_opt', 'double_row with transpose / fp32 mode: not sourced')
    split = None
    if (fp or w['fp32']) and not tr:
        # 2zw coordinator reading (LEDGER 2zw-F32): compiled fp32 matmuls are 2 accumulating passes into one PSUM group,
        # Ldweights fp32_mode Low (1) then High (2), each followed by Matmul fp32_mode LowHigh (3) (3,824 + 244 rows in the
        # corpus + suite; NIR enum PeFp32Mode, tests/decode_table PEFP32). SOURCED: the composite = an fp32 matmul
        # (api nc_matmul fp32; nki_sim matmul.py:195-215; AWS 'two FP32_LO_HI instructions that each record half the
        # logical FLOPs'). NOT sourced: the split. WORKING split: High carries hi = S truncated to bf16 (low 16 mantissa
        # bits zeroed), Low carries S - hi (exact in fp32), so Low + High = S exactly; moving in full fp32 (LowHigh).
        # BRACKET (other assignment) only matters for single-pass groups (is_stationary_onezero); judged by the harness.
        if fp != 3 or w['fp32'] not in (1, 2) or w['dt'] != 10:
            raise NotModeled(opc, 'fp32_mode', f'fp32 pass form Ldweights mode {w["fp32"]} / Matmul mode {fp} / dtype {w["dt"]}: only (Low|High, LowHigh, fp32) is read')
        split = FP32_ASSIGN[w['fp32']]          # working: Low -> lo, High -> hi (FP32_ASSIGN; the swap is the bracket)
    if K != w['K'] or M != w['M']:
        raise NotModeled(opc, 'K/M', f'Matmul K {K} M {M} vs Ldweights K {w["K"]} M {w["M"]}')
    d = npdt(dt, opc, 'dtype')
    mov = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), K, d, 'src')
    if dr:
        if mov.shape[1] % 2: raise NotModeled(opc, 'src_num', f'double_row moving {mov.shape[1]} elements per partition: not 2 x N')
        mov = mov.reshape(K, 2, mov.shape[1] // 2).reshape(2 * K, mov.shape[1] // 2)     # [K, 2, N] -> [2K, N], row 2p + j
    acc = _f(r, 'acc_flags')
    if bool(w.get('tr')) != bool(tr):          # 2zw: Ldweights loaded the stationary under the other transpose flag
        raise NotModeled(opc, 'transpose', f"Matmul transpose {tr} vs its Ldweights transpose {w.get('tr')}: mixed-mode pair not sourced")
    if tr:
        if w['dt'] != dt: raise NotModeled(opc, 'dtype', 'transpose with stationary / moving dtypes differing')
        res = transpose_select(w['vals'], to_f32(mov), opc)
        odt = d
    else:
        S = to_f32(w['vals']); mv = to_f32(mov)
        if split is not None: S, mv = fp32_pass(S, mv, split)
        res = PE.matmul_pass(S, mv)       # 2zw class 3: fixed-order fp32 accumulation over K (chip/pe.py), never np.matmul
        odt = np.dtype(np.float32)
    a = _f(r, 'dst_addr'); st = _f(r, 'dst_step'); nm = _f(r, 'dst_num')
    if int(np.prod(nm)) != res.shape[1]:
        raise NotModeled(opc, 'dst_num', f'dst {nm} elements vs result {res.shape[1]} columns')
    if a < PSUM_MARK: raise NotModeled(opc, 'dst_addr', 'Matmul destination outside PSUM')
    off = (a - PSUM_MARK) & 0x3ffff; es = odt.itemsize
    eo = off + es * ap_offsets(st, nm)
    if eo.size and (eo.min() // PSUM_BANK != (eo.max() + es - 1) // PSUM_BANK):
        m.ev('OOB', core.name, ctx['eng'], ctx['idx'], opc, 'matmul output crosses a 2 KiB PSUM bank (meaning M-PSUM; behaviour unsourced)')
    if not tr:
        sp, p0, _ = m.space(core, a, opc, 'dst')
        if acc & 1: psum_begin(sp, p0, M, eo, es)
        else:
            idx = (eo[:, None] + np.arange(es)).ravel()
            res = (psum_accumulate_old(m, ctx, core, sp, p0, a, st, nm, M, odt, idx, opc) + res).astype(np.float32)
    m.twrite(ctx, a, st, nm, M, odt, res, 'dst', mm=not tr)


# ------------------------------------------------------------------ ACT / DVE / Pool data ops
def _slot(r, pre):
    return _f(r, pre + '_addr'), _f(r, pre + '_step'), _f(r, pre + '_num')


def h_46(m, ctx):
    """46 Copy: same dtypes = bit-accurate copy on Vector / GpSimd; differing dtypes = fp32 intermediate
    (api-nki-isa-memory.md:672-677). Activation engine, same dtype: v3 not stated (v2: via fp32): both readings computed,
    NotModeled if they differ."""
    r = ctx['row']; opc = '46'
    i, o = _f(r, 'in_dtype'), _f(r, 'out_dtype'); P = _f(r, 'parts')
    di, do = npdt(i, opc, 'in_dtype'), npdt(o, opc, 'out_dtype')
    x = m.tread(ctx, *_slot(r, 'src'), P, di, 'src')
    if i == o:
        y = x
        if ctx['eng'] == 'Activation':
            alt = from_f32(to_f32(x), do)
            if not np.array_equal(alt.view(np.uint8), np.ascontiguousarray(x).view(np.uint8)):
                raise NotModeled(opc, 'engine', 'Activation copy: bit copy and fp32 round trip differ on this data (v3 behaviour unsourced)')
    else:
        y = from_f32(to_f32(x), do)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, y, 'dst')


def h_47(m, ctx):
    """47 Cast: src -> fp32 -> dst (api-nki-isa-memory.md:672-677; nki.api.shared.md Type Casting; nki_sim dtype_cast.py)."""
    r = ctx['row']; opc = '47'
    di = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'); do = npdt(_f(r, 'out_dtype'), opc, 'out_dtype'); P = _f(r, 'parts_s')
    x = m.tread(ctx, *_slot(r, 'src'), P, di, 'src')
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(to_f32(x), do), 'dst')


def _is_int(dt): return np.issubdtype(dt, np.integer)


def h_41(m, ctx):
    """41 TensorTensorArithOp: dst = op(src0, src1) elementwise; float math in fp32 (api-nki-isa-tensor.md:1360-1361); all
    int32 / uint32 on GpSimd = native integer arithmetic (:1362-1364; nki_sim tensor_ops.py:56-58); int ops 196-212 =
    integer math (NIR names)."""
    r = ctx['row']; opc = '41'; P = _f(r, 'parts'); op = _f(r, 'op')
    d0, d1, do = (npdt(_f(r, k), opc, k) for k in ('in0_dtype', 'in1_dtype', 'out_dtype'))
    a = m.tread(ctx, *_slot(r, 'src0'), P, d0, 'src0'); b = m.tread(ctx, *_slot(r, 'src1'), P, d1, 'src1')
    if a.size != b.size: raise NotModeled(opc, 'src_num', 'operands of different sizes')
    b = b.reshape(a.shape)
    ints = op >= 196 or (ctx['eng'] == 'Pool' and all(_is_int(x) and x.itemsize == 4 for x in (d0, d1, do)))
    if ints:
        y = alu_apply(op, a, b, opc, 'op', ints=True) if op >= 196 else _gp_int(op, a, b, opc)
        y = y.astype(np.int64).astype(do) if _is_int(do) else y.astype(np.float32).astype(do)
    else:
        y = from_f32(alu_apply(op, to_f32(a), to_f32(b), opc, 'op'), do)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, y, 'dst')


def _gp_int(op, a, b, opc):
    f = {4: np.add, 5: np.subtract, 6: np.multiply, 8: np.maximum, 9: np.minimum}
    if op not in f: raise NotModeled(opc, 'op', f'GpSimd integer op {op}: semantics not sourced')
    with np.errstate(over='ignore'):
        return f[op](a.astype(np.int64), b.astype(np.int64)) & 0xffffffff if a.dtype == np.uint32 else f[op](a.astype(np.int64), b.astype(np.int64)).astype(np.int64)


def h_51(m, ctx):
    """51 TensorTensorBitvecOp: bit patterns, no cast (api-nki-isa-tensor.md:1352-1355)."""
    r = ctx['row']; opc = '51'; P = _f(r, 'parts'); op = _f(r, 'op')
    d0, d1, do = (npdt(_f(r, k), opc, k) for k in ('in0_dtype_s', 'in1_dtype_s', 'out_dtype_s'))
    if not all(_is_int(x) for x in (d0, d1, do)): raise NotModeled(opc, 'dtype', 'bitvec op on a float dtype')
    a = m.tread(ctx, *_slot(r, 'src0'), P, d0, 'src0'); b = m.tread(ctx, *_slot(r, 'src1'), P, d1, 'src1').reshape(a.shape)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, alu_bitvec(op, a, b, opc, 'op').astype(do), 'dst')


def _scalar_operand(m, ctx, is_ptr, imm_name, P, fld, dt=np.dtype(np.float32)):
    """tensor_scalar operand: InstructionImmediate (BE ImmSrc 0) = the immediate field; PointerImmediate (1) = a per-partition
    value in SBUF at the address in the same field (FIELDS_2z 2zs: '40-43 / 44-47 = immediate or SBUF pointer by that byte')."""
    r = ctx['row']
    if is_ptr == 0:
        return np.asarray(_f(r, imm_name), dtype=dt if dt.kind == 'f' else np.int64)
    if is_ptr == 1:
        a = _f_u32(r, imm_name)
        return m.tread(ctx, a, (1,), (1,), P, dt, fld).reshape(P, 1)
    raise NotModeled(ctx['op'], fld, f'ImmSrc {is_ptr} (RegPtrImmediate): not built')


def h_43(m, ctx):
    """43 TensorScalarArithOp: y = (x op0 imm0) op1 imm1 in fp32, reverse flags (BE TensScalarRevOps byte 38: bit 0 = op0
    operands swapped, bit 1 = op1) (api-nki-isa-tensor.md:973-1032; nki_sim tensor_ops.py:134-160)."""
    r = ctx['row']; opc = '43'; P = _f(r, 'parts')
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    rev = _f(r, 'reverse0')
    x = to_f32(m.tread(ctx, *_slot(r, 'src'), P, di, 'src'))
    for k, (opn, ptrn, immn) in enumerate((('op0', 'op0_is_ptr', 'imm0'), ('op1', 'op1_is_ptr', 'imm1'))):
        op = _f(r, opn)
        if op == 0: continue
        v = to_f32(np.asarray(_scalar_operand(m, ctx, _f(r, ptrn), immn, P, immn))) if op not in ALU_UNARY else None
        x = ts_op(op, x, v, (rev >> k) & 1, opc, opn)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(np.asarray(x, np.float32), do), 'dst')


def h_53(m, ctx):
    """53 TensorScalarBitvecOp: bit-pattern ops with int32 immediates (FIELDS_2z 2zs II s3d3_ts; api-nki-isa-tensor.md:973)."""
    r = ctx['row']; opc = '53'; P = _f(r, 'parts_s')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    if not (_is_int(di) and _is_int(do)): raise NotModeled(opc, 'dtype', 'bitvec on float dtype')
    x = m.tread(ctx, *_slot(r, 'src'), P, di, 'src')
    if _undecoded(r, 38)[0]: raise NotModeled(opc, 'byte 38', 'reverse operands on bitvec tensor_scalar: not decoded for 53')
    for opn, ptrn, immn in (('op0', 'op0_is_ptr', 'imm0'), ('op1', None, 'imm1')):
        op = _f(r, opn)
        if op == 0: continue
        if ptrn and _f(r, ptrn): raise NotModeled(opc, ptrn, 'pointer operand on 53')
        if opn == 'op1' and _undecoded(r, 39)[0]: raise NotModeled(opc, 'byte 39', 'pointer operand on 53')
        v = np.asarray(_f(r, immn)).astype(np.int64).astype(np.uint32).view(np.int32).astype(di)
        x = alu_bitvec(op, x, v, opc, opn)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, np.asarray(x).astype(do), 'dst')


_RED = {4: np.add, 8: np.fmax, 9: np.fmin, 6: np.multiply}


def h_42(m, ctx):
    """42 TensorReduceArithOp: reduce the innermost (code - 1) dims (BE TensorSubdim X 2 .. XYZW 5; nki_sim tensor_ops.py
    _tensor_reduce_impl: 'Reduce the last num_r_dim dimensions'), fp32 math (api-nki-isa-tensor.md:850-854), negate after."""
    r = ctx['row']; opc = '42'; P = _f(r, 'parts_s'); op = _f(r, 'op'); ax = _f(r, 'axis')
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    if op in _IRED and ctx['eng'] == 'Pool' and np.dtype(di) == np.dtype(np.int32) == np.dtype(do):
        # GpSimd int32 reduce: sequential, native 32-bit wraparound; abs_max keeps the signed element of largest magnitude,
        # first occurrence on ties (BIRSim cells/unrefuse/sweep_ired.py full-range: add / mul wrap 0 misses vs fp32 128;
        # abs_max strict-first 0 vs last 59)
        if ax not in (2, 3, 4, 5) or _f(r, 'negate'): raise NotModeled(opc, 'axis/negate', f'int reduce axis {ax} negate {_f(r, "negate")}')
        a, st, nm = _slot(r, 'src')
        x = m.tread(ctx, a, st, nm, P, di, 'src').astype(np.int64)
        x = x.reshape(P, -1, int(np.prod(list(nm)[:ax - 1])))
        acc = x[:, :, 0]
        for j in range(1, x.shape[2]):
            v = x[:, :, j]
            acc = np.where(np.abs(v) > np.abs(acc), v, acc) if op == 203 else _w32(_IRED[op](acc, v)).astype(np.int64)
        m.twrite(ctx, *_slot(r, 'dst'), P, do, _w32(acc), 'dst'); return
    if op not in _RED: raise NotModeled(opc, 'op', f'reduce op {op}')
    if ax not in (2, 3, 4, 5): raise NotModeled(opc, 'axis', f'TensorSubdim {ax}')
    a, st, nm = _slot(r, 'src')
    x = to_f32(m.tread(ctx, a, st, nm, P, di, 'src'))
    nd = ax - 1
    inner = int(np.prod(list(nm)[:nd]))
    if ctx['eng'] == 'Pool' and _is_int(di):
        raise NotModeled(opc, 'engine', 'GpSimd integer reduce: not built')
    y = (seq_reduce(_RED[op], x.reshape(P, -1, inner), 2) if op in (4, 6) else _RED[op].reduce(x.reshape(P, -1, inner), axis=2)).astype(np.float32)
    if _f(r, 'negate'): y = -y
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(y, do), 'dst')


def _w32(v):
    return (np.asarray(v, np.int64) & 0xffffffff).astype(np.uint32).view(np.int32)


_IRED = {196: np.add, 197: np.multiply, 207: np.maximum, 208: np.minimum, 203: None}


def h_74(m, ctx):
    """74 TensorScalarAddr (nki.isa.tensor_scalar on GpSimd, int32): dst = op1(op0(x, imm0), imm1), immediates i32 at 24 /
    32, ops at 44 / 45 (0 bypass, 4 add, 5 subtract, 6 multiply), native 32-bit wraparound (BIRSim sweep_ired.py itsL_*:
    wrap 0 misses vs fp32 8185-8192; sw_ts__int32_gpsimd_imm_{add,multiply})."""
    r = ctx['row']; opc = '74'; P = _f(r, 'parts')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    if not (np.dtype(di) == np.dtype(np.int32) == np.dtype(do)):
        raise NotModeled(opc, 'dtype', f'TensorScalarAddr {di} -> {do}: only int32 is sourced')
    ops = {0: None, 4: np.add, 5: np.subtract, 6: np.multiply}
    o0, o1 = _f(r, 'op0_s'), _f(r, 'op1_s')
    if o0 not in ops or o1 not in ops: raise NotModeled(opc, 'op0/op1', f'ops {o0} / {o1}: only bypass / add / subtract / multiply sourced')
    x = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, di, 'src').astype(np.int64)
    for o, imm in ((o0, _f(r, 'operand0')), (o1, _f(r, 'operand1'))):
        if ops[o] is not None: x = _w32(ops[o](x, np.int64(imm))).astype(np.int64)
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, _w32(x), 'dst')


def h_49(m, ctx):
    """49 Memset: the immediate at 40 in the destination dtype: f32 at 40 (value_f32) / bf16 at 40 (value_bf16), decode
    table LEDGER.md:366-367 (api-nki-isa-memory.md:563). Other dtypes: value encoding not sourced."""
    r = ctx['row']; opc = '49'; P = _f(r, 'parts_s'); dt = _f(r, 'dtype')
    d = npdt(dt, opc, 'dtype')
    if dt == 10: v = np.float32(_f(r, 'value_f32'))
    elif dt == 6: v = np.float32(_f(r, 'value_bf16'))
    elif d.itemsize <= 4:
        # Stage 1 (tests/sweep/decode, d_ms__dst_* variants): the value at 40 is ENCODED IN THE DESTINATION DTYPE (f32 bits,
        # bf16 / f16 bits, fp8 byte, integers as integers), little-endian, first itemsize bytes
        v = np.frombuffer(_fbytes(r, {1: 'value_u8', 2: 'value_bf16', 4: 'value_f32'}[d.itemsize]), d)[0]
    elif np.float32(_f(r, 'value_f32')).view(np.uint32) == 0:      # bytes 40-43 through the decode helper (value_f32 field)
        # 2zw-T: value bytes 40-43 all zero (44-47 = dst_addr on 2,108 / 2,108 int memsets in 48 NEFFs; 32-39 = dtype and
        # flags): an all-zero bit pattern is 0 in every integer and IEEE encoding, so the value is 0 for ANY dtype
        # (derivation, t5). A non-zero value in these dtypes stays unsourced.
        v = 0
    else: raise NotModeled(opc, 'value', f'memset value encoding for dtype {dt} not sourced (non-zero value bytes)')
    a, st, nm = _slot(r, 'dst'); n = int(np.prod(nm))
    # the decoded value in the destination dtype itself: a float32 round trip would lose every integer past 2**24
    # (uint32 -3 = 4294967293 -> 2**32, wrapped to 0; BIRSim sw_zms__uint32_{vector,gpsimd}_neg writes 4294967293)
    m.twrite(ctx, a, st, nm, P, d, np.full((P, n), v, d), 'dst')


def h_7e(m, ctx):
    """7e Iota: value = offset + channel_multiplier * p + sum(i_d * step_d) (nki_sim iota.py:41-83; api-nki-isa-utility.md:101),
    int64 math then astype(dst)."""
    r = ctx['row']; opc = '7e'; P = _f(r, 'parts'); d = npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    g = ap_offsets(_f(r, 'gen_step'), _f(r, 'gen_num'))
    v = _f(r, 'offset') + np.arange(P, dtype=np.int64)[:, None] * _f(r, 'channel_mult32') + g[None, :]
    a, st, nm = _slot(r, 'dst')
    if int(np.prod(nm)) != g.size: raise NotModeled(opc, 'gen_num', 'generator and destination sizes differ')
    m.twrite(ctx, a, st, nm, P, d, v.astype(d), 'dst')


def h_21(m, ctx):
    """21 Activate: y = f(x * scale + bias) in fp32 (nki_sim activation.py:134-163; api-nki-isa-scalar.md:218). scale: f32
    immediate at 36 (ImmSrc 0) or pointer (1); bias: ImmSrcN byte 15 (InstructionImmediate 1 = f32 at 40, Pointer 0 = SBUF
    address at 40). f numerics = nki.simulate (_NUMPY_FUNC_MAP), NOT hardware pwp. accum_cmd != 0 (accumulator registers):
    not built."""
    r = ctx['row']; opc = '21'; P = _f(r, 'parts_s')
    fn = _f(r, 'function')
    gp = ctx['eng'] == 'Pool'
    if gp:
        # GpSimd ACTIVATE (2zw-FAM): its own function codes (compiled per function, cells/unrefuse/sweep_gpact.py); numerics =
        # AWS libpwp_sim, BIRSim bit-exact with scale and bias for all 7 BIRSim simulates; log1p: BIRSim has no simulation
        # ('Unsupported activation function Simulator::simulation: Ln1p') -> nki.simulate (numpy log1p, fp32), tier 2
        if fn not in GP_ACT: raise NotModeled(opc, 'function', f'GpSimd function code {fn}: not one of {sorted(GP_ACT)}')
    elif fn not in ACT: raise NotModeled(opc, 'function', f'function code {fn}: no numerics (pwp neuron_id names {fn})')
    acmd = _f(r, 'accum_cmd')
    if acmd == 4: raise NotModeled(opc, 'accum_cmd', 'LoadAccumulate on Activate: no source defines it (api-nki-isa-scalar.md:258-263 lists reset / idle / reduce / reset_reduce)')
    if _f(r, 'imm_s'): raise NotModeled(opc, 'imm_s', 'non-zero imm (function parameter) not built')
    di = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'); do = npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    x = to_f32(m.tread(ctx, *_slot(r, 'src'), P, di, 'src'))
    pdt = _undecoded(r, 32, part='hi')
    # 2zw: byte 32 = (pointer dtype << 4) | data dtype, both BE Dtype codes (low nibble == in_dtype_s on 9,950 / 9,950
    # Activate rows in 34 NEFFs); a float pointer tile is read in its dtype and widened to fp32 (exact), the fp32 datapath
    # (nki_sim activation.py:134-163). Integer pointer dtypes: conversion not sourced.
    def ptr_dt(what):
        if pdt not in (10, 6, 7): raise NotModeled(opc, 'byte 32 hi', f'{what} pointer dtype nibble {pdt}: only fp32 / bf16 / fp16 sourced')
        return npdt(pdt, opc, 'byte 32 hi')
    if _f(r, 'scale_src') == 0:
        sc = np.float32(_f(r, 'scale'))
    elif _f(r, 'scale_src') == 1:
        sc = to_f32(m.tread(ctx, _f_u32(r, 'scale'), (1,), (1,), P, ptr_dt('scale'), 'scale'))
    else: raise NotModeled(opc, 'scale_src', 'RegPtrImmediate')
    if _f(r, 'no_bias') == 1:
        bi = _f_f32(r, 'bias_addr')
    elif _f(r, 'no_bias') == 0:
        bi = to_f32(m.tread(ctx, _f(r, 'bias_addr'), (1,), (1,), P, ptr_dt('bias'), 'bias'))
    else: raise NotModeled(opc, 'no_bias', 'RegPtrImmediate')
    if not (np.isscalar(sc) and sc == 1.0): x = (x * sc).astype(np.float32)
    x = (x + bi).astype(np.float32)
    # 2zw (prereg/2zw_numerics_rule.md class 2): the function value is AWS's ACT model, libpwp_sim (neuronx-cc 2.29 pwp
    # tables, table ON), called through chip.pwp; input = fp32(fp32(x * scale) + bias) (nki_sim activation.py order; a fused
    # multiply-add on silicon is not sourced: ARCHITECTURE ACT row). Never numpy: no server -> NotModeled.
    if gp:
        nm = GP_ACT[fn]
        try:
            # log1p: no AWS bit-level source (BIRSim: 'Unsupported ... Ln1p'; nki.simulate = numpy's fp32 log1p, whose SIMD
            # path differs by host: 11,436 / 65,536 1-ulp differences host vs container) -> float64 log1p rounded once to
            # fp32: platform-independent, within 1 ulp of nki.simulate (cells/unrefuse/sim_log1p.py)
            y = np.log1p(x.astype(np.float64)).astype(np.float32) if nm == 'log1p' else PWP.server().call(nm, x, 0, True, 0.0, 0.0, 0.0).reshape(x.shape)
        except Exception as e:
            raise NotModeled(opc, 'function', f'libpwp_sim unavailable ({type(e).__name__}: {str(e)[:120]})')
        m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(y, do), 'dst')
        if acmd: raise NotModeled(opc, 'accum_cmd', 'accumulator on GpSimd ACTIVATE: the accumulator is Scalar-only (nki.isa.activation doc)')
        return
    name = ACT[fn][0]
    if name not in PWP.NAMES:
        raise NotModeled(opc, 'function', f'{name}: no libpwp_sim name mapped (chip.pwp.NAMES)')
    try:
        y = PWP.evaluate(name, x)
    except Exception as e:
        raise NotModeled(opc, 'function', f'libpwp_sim unavailable ({type(e).__name__}: {str(e)[:120]})')
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(y, do), 'dst')
    if acmd:
        # Scalar reduce_regs: reduce_op must be add on trn2 (api-nki-isa-scalar.md:249-251); reset = zero (:260); the fp32
        # activation result is reduced (nki_sim activation.py:59-117, base partition = data's)
        # register lanes are relative to the instruction's own start partition (2zw-W: neuronx-cc emits the Activate
        # accumulate at partition 0 and its 24 read-out at partition 32 in AWS library templates; nki_sim indexes the
        # NKI-level tile base, which the compiler re-places): lane i <-> start partition + i
        core = ctx['core']
        accumulate(m, ctx, core.act_acc, core.act_acc_w, 0, P, acmd, y, 4)


def h_48(m, ctx):
    """48 Reciprocal (DVE): dst = 1.0 / x in fp32, cast to dst (nki_sim misc.py:201-213; api-nki-isa-misc.md:1005)."""
    r = ctx['row']; opc = '48'; P = _f(r, 'parts')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    x = to_f32(m.tread(ctx, *_slot(r, 'src'), P, di, 'src'))
    with np.errstate(divide='ignore'):
        y = (np.float32(1.0) / x).astype(np.float32)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(y, do), 'dst')


def h_e5(m, ctx):
    """e5 TensorTensorScanArith: per partition, prev = initial; y[i] = op1(op0(d0[i], prev), d1[i]) in fp32, reverse bits
    swap operands (BE TensScalarRevOps byte 38) (nki_sim scan.py:93-103; api-nki-isa-tensor.md:1425-1476). initial: f32 at
    60 (ImmSrc 0) or a per-partition pointer of imm_dtype (ImmSrc 1)."""
    r = ctx['row']; opc = 'e5'; P = _f(r, 'parts_s')
    d0t, d1t, dot = (npdt(_f(r, k), opc, k) for k in ('in0_dtype_s', 'in1_dtype_s', 'out_dtype_s'))
    a = to_f32(m.tread(ctx, *_slot(r, 'src0'), P, d0t, 'src0')); b = to_f32(m.tread(ctx, *_slot(r, 'src1'), P, d1t, 'src1'))
    if a.shape != b.shape: raise NotModeled(opc, 'src_num', 'operands of different sizes')
    isrc = _f(r, 'imm_src')
    if isrc == 0:
        prev = np.full(P, _f(r, 'initial'), np.float32)
    elif isrc == 1:
        prev = to_f32(m.tread(ctx, _f_u32(r, 'initial'), (1,), (1,), P, npdt(_f(r, 'imm_dtype'), opc, 'imm_dtype'), 'initial'))[:, 0]
    else: raise NotModeled(opc, 'imm_src', 'RegPtrImmediate')
    rev = _f(r, 'reverse0'); o0, o1 = _f(r, 'op0'), _f(r, 'op1')
    y = np.zeros_like(a)
    for i in range(a.shape[1]):
        t = alu_apply(o0, prev, a[:, i], opc, 'op0') if rev & 1 else alu_apply(o0, a[:, i], prev, opc, 'op0')
        cur = alu_apply(o1, b[:, i], t, opc, 'op1') if rev & 2 else alu_apply(o1, t, b[:, i], opc, 'op1')
        y[:, i] = cur; prev = cur
    m.twrite(ctx, *_slot(r, 'dst'), P, dot, from_f32(y, dot), 'dst')


CUM_IDENTITY = {4: 0.0, 5: 0.0, 6: 1.0, 8: -np.inf, 9: np.inf}     # ALU code of op1 -> reset_reduce seed


def h_e6(m, ctx):
    """e6 TensorScalarCacheCumulative (nki.isa.tensor_scalar_cumulative): per partition acc = seed; for each element
    acc = op1(acc, op0(x, imm0)); out = acc; the Vector accumulator register keeps acc (nki_sim advanced.py:560-617).
    accum_cmd (byte 12, BE AccumCmd): ZeroAccumulate 3 = reset (seed = op1 identity, CUM_IDENTITY), LoadAccumulate 4 = seed imm1 (f32 at 44, or a per-partition pointer),
    Accumulate 2 = continue from the register. imm0: f32 at 40 or pointer (ImmSrc byte 35)."""
    r = ctx['row']; opc = 'e6'; P = _f(r, 'parts_s'); core = ctx['core']
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    a, st, nm = _slot(r, 'src'); x = to_f32(m.tread(ctx, a, st, nm, P, di, 'src'))
    p0 = (m.resolve_addr(ctx, a, 'src') >> 18) & 0x7f
    o0, o1 = _f(r, 'op0'), _f(r, 'op1'); cmd = _f(r, 'accum_cmd')
    i0 = _f(r, 'imm_src0')
    if i0 == 0: v0 = np.full((P, 1), _f(r, 'imm0'), np.float32)
    elif i0 == 1: v0 = to_f32(m.tread(ctx, _f_u32(r, 'imm0'), (1,), (1,), P, np.dtype(np.float32), 'imm0'))
    else: raise NotModeled(opc, 'imm_src0', 'RegPtrImmediate')
    if cmd == 3:
        # reset_reduce seeds op1's identity: 0 for add / subtract, 1 for mult, -inf for max, +inf for min (the doc's
        # pseudocode, api nki.isa.tensor_scalar_cumulative; op1 is limited to those five)
        if o1 not in CUM_IDENTITY: raise NotModeled(opc, 'op1', f'op1 {o1}: the doc limits op1 to add / subtract / mult / max / min')
        acc = np.full(P, CUM_IDENTITY[o1], np.float32)
    elif cmd == 4:
        i1 = _f(r, 'imm_src1')
        if i1 == 0: acc = np.full(P, _f_f32(r, 'imm1_s'), np.float32)
        elif i1 == 1: acc = to_f32(m.tread(ctx, _f(r, 'imm1_s'), (1,), (1,), P, np.dtype(np.float32), 'imm1'))[:, 0]
        else: raise NotModeled(opc, 'imm_src1', 'RegPtrImmediate')
    elif cmd == 2:
        if not core.dve_acc_w[p0:p0 + P].all():
            m.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], opc, 'Vector accumulator register never written')
        acc = core.dve_acc[p0:p0 + P].copy()
    else: raise NotModeled(opc, 'accum_cmd', f'AccumCmd {cmd}')
    t = alu_apply(o0, x, v0, opc, 'op0')
    y = np.zeros_like(x)
    for i in range(x.shape[1]):
        acc = alu_apply(o1, acc, t[:, i], opc, 'op1'); y[:, i] = acc
    core.dve_acc[p0:p0 + P] = acc; core.dve_acc_w[p0:p0 + P] = True
    m.twrite(ctx, *_slot(r, 'dst'), P, do, from_f32(y, do), 'dst')


def _part(m, ctx, a, fld):
    return (m.resolve_addr(ctx, a, fld) >> 18) & 0x7f


def _imm_or_ptr(m, ctx, src, name, P, fld, dt=np.dtype(np.float32)):
    """ImmSrc 0 = f32 immediate in the field's 4 bytes, 1 = per-partition SBUF pointer there (BE ImmSrc; FIELDS_2z 2zs)."""
    r = ctx['row']
    if src == 0: return np.full((P, 1), _f_f32(r, name), np.float32)
    if src == 1: return to_f32(m.tread(ctx, _f_u32(r, name), (1,), (1,), P, dt, fld))
    raise NotModeled(ctx['op'], fld, f'ImmSrc {src} (RegPtrImmediate)')


def h_9a(m, ctx):
    """9a TensorScalarCacheReduce (nki.isa.tensor_scalar_reduce, api-nki-isa-tensor.md:1221): dst = cast(op0(x, imm0))
    in fp32 (op1 none), then the Vector accumulator reduces the CAST dst values with reduce_op (byte 37) under accum_cmd
    (byte 12), base partition = data's (nki_sim misc.py:427-474). LoadAccumulate init = imm1 (byte 39 ImmSrc, 44-47)."""
    r = ctx['row']; opc = '9a'; P = _f(r, 'parts_s'); core = ctx['core']
    if _undecoded(r, 38)[0]: raise NotModeled(opc, 'byte 38', f'{_undecoded(r, 38)[0]:#x}: reverse operand byte not decoded for 9a')
    di, do = npdt(_f(r, 'in_dtype_s'), opc, 'in_dtype_s'), npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    a, st, nm = _slot(r, 'src'); x = to_f32(m.tread(ctx, a, st, nm, P, di, 'src'))
    op0 = _f(r, 'op0')
    v = _imm_or_ptr(m, ctx, _f(r, 'imm_src0'), 'imm0', P, 'imm0') if op0 not in ALU_UNARY else None
    y = from_f32(np.asarray(ts_op(op0, x, v, 0, opc, 'op0'), np.float32), do)
    m.twrite(ctx, *_slot(r, 'dst'), P, do, y, 'dst')
    cmd = _f(r, 'accum_cmd')
    init = _imm_or_ptr(m, ctx, _f(r, 'imm_src1'), 'imm1_s', P, 'imm1') if cmd == 4 else None
    accumulate(m, ctx, core.dve_acc, core.dve_acc_w, _part(m, ctx, a, 'src'), P, cmd, to_f32(y), _f(r, 'reduce_op'), init)


def _read_acc(m, ctx, regs, regw, parts_name, neg, relative=False):
    r = ctx['row']; P = _f(r, parts_name); d = npdt(_f(r, 'dtype_s'), ctx['op'], 'dtype_s')
    a = _f(r, 'dst_addr'); p0 = 0 if relative else _part(m, ctx, a, 'dst')
    if not regw[p0:p0 + P].all():
        m.ev('UNINIT_READ', ctx['core'].name, ctx['eng'], ctx['idx'], ctx['op'], 'accumulator register never written')
    v = regs[p0:p0 + P].copy().reshape(P, 1)
    if neg: v = -v
    m.twrite(ctx, a, _f(r, 'dst_step'), _f(r, 'dst_num'), P, d, from_f32(v.astype(np.float32), d), 'dst')


def h_9b(m, ctx):
    """9b DveReadAccumulator: dst[p] = Vector accumulator[p] (dst partition), negated read-out if byte 33 (nki_sim
    misc.py:167-182, :488-494 'HW negates the accumulator read-out'); cast via cast_fp32_to_dtype."""
    if ctx['eng'] in ctx['core'].acc_u: m.taint = True
    _read_acc(m, ctx, ctx['core'].dve_acc, ctx['core'].dve_acc_w, 'parts_s', _f(ctx['row'], 'negated'))


def h_24(m, ctx):
    """24 ActivationReadAccumulator: dst[p] = Scalar reduce_regs[p] (nki_sim misc.py:184-199; api-nki-isa-scalar.md:265-266)."""
    if ctx['eng'] in ctx['core'].acc_u: m.taint = True
    _read_acc(m, ctx, ctx['core'].act_acc, ctx['core'].act_acc_w, 'parts', False, relative=True)   # lanes relative (see h_21)


def h_9d(m, ctx):
    """9d ScalarTensorTensorArith (nki.isa.scalar_tensor_tensor, api-nki-isa-tensor.md:588): dst = op1(op0(data, imm),
    data1) in fp32, reverse bits byte 38 (bit 0 op0, bit 1 op1), data = src0, data1 = src1 (decode names data_num0 /
    op1t_num0); imm f32 at 60 or pointer of imm_dtype (byte 39). Accumulator: add of the fp32 result under accum_cmd; with
    Idle the registers are overwritten by the per-partition sum ('clobber'), base partition = dst's (nki_sim misc.py:291-386)."""
    r = ctx['row']; opc = '9d'; P = _f(r, 'parts_s'); core = ctx['core']
    d0, d1, do = (npdt(_f(r, k), opc, k) for k in ('in0_dtype', 'in1_dtype', 'out_dtype'))
    x = to_f32(m.tread(ctx, *_slot(r, 'src0'), P, d0, 'src0')); t1 = to_f32(m.tread(ctx, *_slot(r, 'src1'), P, d1, 'src1'))
    if x.size != t1.size: raise NotModeled(opc, 'src_num', 'operands of different sizes')
    t1 = t1.reshape(x.shape); rev = _f(r, 'reverse0')
    v = _imm_or_ptr(m, ctx, _f(r, 'imm_src'), 'imm', P, 'imm', npdt(_f(r, 'imm_dtype'), opc, 'imm_dtype'))
    t = alu_apply(_f(r, 'op0'), v, x, opc, 'op0') if rev & 1 else alu_apply(_f(r, 'op0'), x, v, opc, 'op0')
    y = alu_apply(_f(r, 'op1'), t1, t, opc, 'op1') if rev & 2 else alu_apply(_f(r, 'op1'), t, t1, opc, 'op1')
    a = _f(r, 'dst_addr')
    m.twrite(ctx, a, _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, from_f32(y, do), 'dst')
    p0 = _part(m, ctx, a, 'dst'); cmd = _f(r, 'accum_cmd')
    if cmd == 0:
        core.dve_acc[p0:p0 + P] = seq_reduce(np.add, y.reshape(P, -1), 1).astype(np.float32); core.dve_acc_w[p0:p0 + P] = True
    else:
        accumulate(m, ctx, core.dve_acc, core.dve_acc_w, p0, P, cmd, y, 4)


def _nibble_dtype(m, ctx, r, fld):
    lo, hi = _f(r, 'dtype_lo'), _f(r, 'dtype_hi')     # decode_table 92 / bc dtype_lo / dtype_hi (2zw)
    # coordinator one-change compiles (cells/2zw/p6p8_diff.txt): HIGH nibble = dst dtype (dst bf16: 0xaa -> 0x6a on 92 and
    # bc); the low nibble's role is not isolated, and every compiled 92 / bc row has equal nibbles: only that case runs
    if lo != hi: raise NotModeled(ctx['op'], fld, f'dtype nibbles {lo} / {hi} differ: low nibble (on_true) not established (cells/2zw/p6p8_diff.txt)')
    return npdt(lo, ctx['op'], fld)


CMP92 = {0: np.greater, 1: np.greater_equal, 2: np.equal, 3: np.not_equal}   # decode CMP92 (greater 0, greater_equal 1)
                                                                             # + FIELDS_2z.md:591 NIR (IsEqualInt 2, IsNeInt 3)


def h_92(m, ctx):
    """92 TensorScalarAffineSelect (nki.isa.affine_select, api-nki-isa-utility.md:12): value = offset + p * channel_multiplier
    + i * step over the pattern (offset 16, step 20, num 28, channel_multiplier 60); dst = on_true where cmp(value, 0) else
    the fill (nki_sim iota.py:87-156). Fill = the register at byte 15 read as fp32 bits (P6 ACCEPTED by the coordinator:
    on_false -7.0 -> the preceding a7 writes 0xc0e00000 to r61 = byte 15, cells/2zw/p6p8_diff.txt); byte 13 = dtype nibbles,
    high = dst (P7 accepted for the high nibble), run only when equal; bytes 22-27 / 30-35 must hold their only compiled
    value (one pattern dim)."""
    r = ctx['row']; opc = '92'; P = _f(r, 'parts_s')
    if _undecoded(r, 22, 28) != b'\x01\x00\x01\x00\x01\x00' or _f(r, 'num')[1] != 1 or _undecoded(r, 32, 36) != b'\x01\x00\x01\x00':
        raise NotModeled(opc, 'bytes 22-27 / 30-35', 'second+ affine pattern dims: not decoded')
    cmp = _f(r, 'cmp')
    if cmp not in CMP92: raise NotModeled(opc, 'cmp', f'code {cmp}')
    d = _nibble_dtype(m, ctx, r, 'byte 13')
    g = np.arange(_f(r, 'num')[0], dtype=np.int64) * _f(r, 'step')       # num u16x2 (Stage 1); one pattern dim (checked above)
    val = _f(r, 'offset') + np.arange(P, dtype=np.int64)[:, None] * _f(r, 'channel_multiplier') + g[None, :]
    ot = to_f32(m.tread(ctx, _f(r, 'on_true_addr'), _f(r, 'on_true_step'), _f(r, 'on_true_num'), P, d, 'on_true'))
    if ot.shape[1] != g.size: raise NotModeled(opc, 'num', 'pattern and on_true sizes differ')
    fill = np.uint32(m.reg_read(ctx, _f(r, 'fill_reg'))).view(np.float32)
    y = np.where(CMP92[cmp](val, 0), ot, fill).astype(np.float32)
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, d, from_f32(y, d), 'dst')


def h_bc(m, ctx):
    """bc RangeSelect (nki.isa.range_select, api-nki-isa-misc.md:875): idx = arange(free) + range_start (fp32); mask =
    comp_op0(idx, bound0) & comp_op1(idx, bound1); dst = on_true where mask else on_false; the fp32 result is reduced into
    the Vector accumulator, base = on_true partition (nki_sim advanced.py:347-424). Fields per the coordinator's one-change
    compiles (cells/2zw/p6p8_diff.txt): byte 13 dtype nibbles (high = dst; equal nibbles only), byte 14 = reduce_cmd
    (AccumCmd; reduce 2 vs reset_reduce 3 changes only this byte); bytes 15 (= 8, max), 20-23 (= 0xff7fffff, finfo.min as
    on_false) and 38 / 39 (= 1 / 1, bound pointers) take ONE reachable value under nki 0.8.0 / neuronx-cc 2.29: any
    other value is NotModeled naming the byte."""
    r = ctx['row']; opc = 'bc'; P = _f(r, 'parts_s'); core = ctx['core']
    rcmd, rop = _check_values(r, 'reduce_cmd'), _check_values(r, 'reduce_op')
    _check_values(r, 'on_false'); bs0, bs1 = _check_values(r, 'bound_src0'), _check_values(r, 'bound_src1')
    d = _nibble_dtype(m, ctx, r, 'byte 13')
    a = _f(r, 'on_true_addr')
    ot = to_f32(m.tread(ctx, a, _f(r, 'on_true_step'), _f(r, 'on_true_num'), P, d, 'on_true'))
    idx = (np.arange(ot.shape[1], dtype=np.float32) + np.float32(_f(r, 'range_start')))[None, :]
    b0 = _imm_or_ptr(m, ctx, bs0, 'bound0', P, 'bound0'); b1 = _imm_or_ptr(m, ctx, bs1, 'bound1', P, 'bound1')
    with np.errstate(all='ignore'):
        mask = np.asarray(alu_apply(_f(r, 'comp_op0'), idx, b0, opc, 'comp_op0')).astype(bool) & \
               np.asarray(alu_apply(_f(r, 'comp_op1'), idx, b1, opc, 'comp_op1')).astype(bool)
    fill = np.float32(_f(r, 'on_false'))
    y = np.where(mask, ot, fill).astype(np.float32)
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, d, from_f32(y, d), 'dst')
    accumulate(m, ctx, core.dve_acc, core.dve_acc_w, _part(m, ctx, a, 'on_true'), P, rcmd, y, rop)


# Max8 / MatchValueLoad / FindIndex8 slot convention (derived; tests/func_2zx/DECODE_ISSUES.md D1): the engine's 8 value
# slots are in descending order (slot 0 = largest); 6c writes slot s and 6d reads slot s at TRAVERSAL position 7 - s; 6e
# writes the index of slot s at traversal position s. Derived from: the API (max8 dst descending, api-nki-isa-misc.md:453;
# find_index8 dst[i] = index of vals[i]); every compiled 6c dst and the find_index8 6d src have step -1 (FIELDS_2z.md:379-386);
# match_replace8's 6d reads step +1 and nki_sim advanced.py:671-674 says the hardware processes vals 7..0.
def h_6c(m, ctx):
    """6c Max8: the 8 largest values per partition in descending order, fp32 compare, cast to dst (nki_sim misc.py:216-232)."""
    # D1 ACCEPTED 2zw (prereg/2zw_moe_topk.md + add1 + add2: router_topk and deepseek_v3_router EXACT / TOL on random, tie-heavy,
    # forced-tie and cut-straddling-tie inputs); default.
    r = ctx['row']; opc = '6c'; P = _f(r, 'parts')
    di, do = npdt(_f(r, 'in_dtype'), opc, 'in_dtype'), npdt(_f(r, 'out_dtype'), opc, 'out_dtype')
    x = to_f32(m.tread(ctx, *_slot(r, 'src'), P, di, 'src'))
    if x.shape[1] < 8: raise NotModeled(opc, 'src_num', 'fewer than 8 elements')
    top = -np.sort(-x, axis=1)[:, :8]
    nm = _f(r, 'dst_num')
    if int(np.prod(nm)) != 8: raise NotModeled(opc, 'dst_num', f'{nm}: not 8 elements')
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), nm, P, do, from_f32(top[:, ::-1].copy(), do), 'dst')


def h_6d(m, ctx):
    """6d MatchValueLoad: loads 8 values per partition into the engine's match slots (FIELDS_2z.md:383-386); slot s =
    traversal element 7 - s (convention D1)."""
    # D1 ACCEPTED 2zw (prereg/2zw_moe_topk.md + add1 + add2: router_topk and deepseek_v3_router EXACT / TOL on random, tie-heavy,
    # forced-tie and cut-straddling-tie inputs); default.
    r = ctx['row']; opc = '6d'; P = _f(r, 'parts'); core = ctx['core']
    a = _f(r, 'src_addr'); v = to_f32(m.tread(ctx, a, _f(r, 'src_step'), _f(r, 'src_num'), P, npdt(_f(r, 'dtype'), opc, 'dtype'), 'src'))
    if v.shape[1] != 8: raise NotModeled(opc, 'src_num', f'{v.shape[1]} values, not 8')
    # 2zw coordinator fix: the match slots are engine LANES indexed relative to the instruction's partition range, not by
    # absolute SBUF partition: nki_sim advanced.py:636-648 pairs vals[p] with data[p] of each view's own range, and the
    # compiled router (suite moe:router_topk@DeepSeek-V3) loads its values from partition 32 and matches data at partition 0.
    core.match8[0:P] = v[:, ::-1]; core.match8_w[0:P] = True


def h_6e(m, ctx):
    """6e FindIndex8: dst slot s = index of the first not-yet-used element equal (fp32) to match slot s, unmatched = dtype
    max (nki_sim advanced.py:624-655 'matching HW'); data partitions select the slots."""
    # D1 ACCEPTED 2zw (prereg/2zw_moe_topk.md + add1 + add2: router_topk and deepseek_v3_router EXACT / TOL on random, tie-heavy,
    # forced-tie and cut-straddling-tie inputs); default.
    r = ctx['row']; opc = '6e'; P = _f(r, 'parts'); core = ctx['core']
    a, st, nm = _slot(r, 'src')
    x = to_f32(m.tread(ctx, a, st, nm, P, npdt(_f(r, 'dtype'), opc, 'dtype'), 'src'))
    do = npdt(_f(r, 'out_dtype_s'), opc, 'out_dtype_s')
    if not _is_int(do): raise NotModeled(opc, 'out_dtype_s', 'non-integer index dtype')
    if not core.match8_w[0:P].all():                 # lanes relative to the partition range (see h_6d, 2zw fix)
        m.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], opc, 'match slots never loaded (no 6d)')
    vals = core.match8[0:P]
    out = np.full((P, 8), np.iinfo(do).max, np.int64)
    for p in range(P):
        used = set()
        for s in range(8):
            for j in np.flatnonzero(x[p] == vals[p, s]):
                if j not in used: out[p, s] = j; used.add(j); break
    if int(np.prod(_f(r, 'dst_num'))) != 8: raise NotModeled(opc, 'dst_num', 'not 8 elements')
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, do, out.astype(do), 'dst')


def h_23(m, ctx):
    """23 ActivationTableLoad: selects the function table set (table_sel byte 35). Functional engine computes each function
    from its code, so the load has no data effect here (its numerics role belongs to the pwp evaluator, open)."""
    return None


# ------------------------------------------------------------------ control / sync
def h_nop(m, ctx):
    """a4 Nop / a0 EventSemaphore / a2 Drain / dd PseudoBranchPrefetchHint ('no architectural effect', semantics.PSEUDO['dd'])
    / cc PseudoBranchLabel / d5 PseudoSyncBarrier (issue gated in can_issue). Only the header (waits / update) acts."""
    return None


def h_b1(m, ctx):
    """b1 SetOrderingMode: execution effect OPEN (ARCHITECTURE section 4); no data effect modeled (listed in notes)."""
    return None


def h_b0(m, ctx):
    """b0 EventSemaphoreRangeClear: bytes 32-63 = 8 x u32 bitmask, bit i = semaphore i, set to 0 (ARCHITECTURE section 1, NIR
    mode(SemaphoreZeroBitmask); LEDGER 2zu-B)."""
    r = ctx['row']; core = ctx['core']
    words = _f(r, 'bitmask')
    for w, v in enumerate(words):
        for b in range(32):
            if (v >> b) & 1: core.sem[32 * w + b] = 0; m.hb.reset(core.name, 32 * w + b)


def h_d8(m, ctx):
    """d8 PseudoCoreBarrier (translate._row_touches, rt 2.28 Pool 126 / 126 traced): WRITE 1 to the PEER core's semaphore
    u8@16 (header wait), then wait own S[u8@16] >= 1 and decrement it (header update). WRITE = set or add: identical when
    the peer value is 0; otherwise NotModeled."""
    r = ctx['row']; core = ctx['core']; k = ctx['key']; i = m.pc[k]
    s = _f(r, 'engine_id')      # decode d8.engine_id = 'PseudoCoreBarrier semaphore(9); the WRITE / wait semaphore' (2zt-D NJ)
    if m.d8_phase.get((k, i)) != 1:
        peers = [c for c in m.cores if c != core.name]
        if len(peers) != 1: raise NotModeled('d8', 'peer', f'{len(peers)} peer cores')
        p = m.cores[peers[0]]
        old = p.sem.get(s, 0)
        if old != 0:
            # WRITE = add (WORKING, 2zw-W): the only reading under which the barrier never loses a signal when one core
            # reaches its next barrier before the peer consumed the last; the traced kernels completed. Bracket: set.
            m.d8_add = getattr(m, 'd8_add', 0) + 1
        p.sem[s] = old + 1
        m.hb.release(m.cur, p.name, s, 1)
        m.d8_phase[(k, i)] = 1
        return 'stay'
    core.sem[s] = core.sem.get(s, 0) - 1
    m.hb.reset(core.name, s)                 # the decrement consumes the WRITE: a new epoch of this semaphore (HB)
    del m.d8_phase[(k, i)]


BF_SEM = 1 << 20            # bf rendezvous count per core (internal; hardware semaphores are numbered < 256)


def h_bf(m, ctx):
    """bf Sb2sbCollective = nki.isa.sendrecv(dma_engine=gpsimd_dma) (isa/__init__.py:4074-4172): 'Sendrecv messages are
    paired across NeuronCore ranks positionally by program order'; each core's src tile (SBUF) lands in the peer's dst
    (SBUF), same dtype / shape (doc). BIRSim = the swap (cells/unrefuse/sweep_sr.py). Executed as d8: first half snapshots
    src and signals the peer (stays); second half, once the peer's matching bf arrived, writes the peer's snapshot."""
    r = ctx['row']; core = ctx['core']; k = ctx['key']; i = m.pc[k]; opc = 'bf'
    peers = [c for c in m.cores if c != core.name]
    if len(peers) != 1: raise NotModeled(opc, 'peer', f'{len(peers)} peer cores')
    p = m.cores[peers[0]]; P = _f(r, 'num_active_channels')
    sd, dd = npdt(_f(r, 'src_dtype'), opc, 'src_dtype'), npdt(_f(r, 'dst_dtype'), opc, 'dst_dtype')
    if sd != dd or ap_count(_f(r, 'src_num')) != ap_count(_f(r, 'dst_num')):
        raise NotModeled(opc, 'dtype/num', 'sendrecv: src and dst must share dtype and elements per partition (doc)')
    snap = m.__dict__.setdefault('bf_snap', {}); pos = m.__dict__.setdefault('bf_pos', {}); cnt = m.__dict__.setdefault('bf_count', {})
    if m.d8_phase.get((k, i)) != 1:
        n = cnt.get(core.name, 0); cnt[core.name] = n + 1; pos[(k, i)] = n
        snap[(core.name, n)] = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), P, sd, 'src').copy()
        p.sem[BF_SEM] = p.sem.get(BF_SEM, 0) + 1
        m.hb.release(m.cur, p.name, BF_SEM, 1)
        m.d8_phase[(k, i)] = 1
        return 'stay'
    n = pos.pop((k, i))
    core.sem[BF_SEM] = core.sem.get(BF_SEM, 0) - 1
    m.hb.reset(core.name, BF_SEM)
    m.twrite(ctx, _f(r, 'dst_addr'), _f(r, 'dst_step'), _f(r, 'dst_num'), P, dd, snap.pop((p.name, n)), 'dst')
    del m.d8_phase[(k, i)]


def h_ce(m, ctx):
    """ce PseudoTensorLoad: register <- one SBUF element (semantics.PSEUDO['ce']; FIELDS_2z ce: dtype 12, addr 20, free_size
    28, dst_reg 32). free_size != 1: meaning not sourced."""
    # nki.isa.register_load / scalar_load (t1): 'reads a single scalar value ... The source must be a NKI tensor with exactly
    # one element': one element at addr, whatever byte 28 ('free_size', 1 / 128 / 513 / 1025 in compiled kernels) encodes
    r = ctx['row']; dt = _f(r, 'dtype')
    if dt not in (8, 9): raise NotModeled('ce', 'dtype', f'dtype {dt}')
    v = m.tread(ctx, _f(r, 'addr'), (1,), (1,), 1, NP_DT[dt], 'addr')
    m.reg_write(ctx, _f(r, 'dst_reg'), int(v.ravel()[0]) & 0xffffffff)


def h_cd(m, ctx):
    """cd PseudoTensorStore: SBUF <- register, 4 bytes (semantics.PSEUDO['cd']; FIELDS_2z cd: addr 20, src_reg 32)."""
    r = ctx['row']; v = m.reg_read(ctx, _f(r, 'src_reg'))
    m.twrite(ctx, _f(r, 'addr'), (1,), (1,), 1, np.dtype(np.uint32), np.array([[v]], np.uint32), 'addr')


# PROPOSED readings (tests/func_2zx/DECODE_ISSUES.md P1-P5); used only with proposed=True
def h_a7(m, ctx):
    """a7 Move (PROPOSED P2): move_source 1 = Immediate (dst_regs[i] <- imms[i]), 0 = registers (src_regs[i] -> dst_regs[i])."""
    r = ctx['row']
    n = _f(r, 'num_mov'); src = _f(r, 'move_source'); dst = _f(r, 'dst_regs')
    # P2 ACCEPTED 2zw for move_source 1 = Immediate (prereg/2zw_loopop_join_add1.md: 20 register-verified NIR pairs, 0 exceptions)
    # and for move_source 0 = registers (wave-3 sweep zcf: if_else on 7 compares and fori_loop with a run-time lower bound,
    # BIRSim bit-exact on both engines).
    if not 1 <= n <= 8: raise NotModeled('a7', 'num_mov', f'{n}')
    if src == 1:
        for j in range(n): m.reg_write(ctx, dst[j], _f(r, 'imms')[j])
    elif src == 0:
        vals = [m.reg_read(ctx, s) for s in _f(r, 'src_regs')[:n]]
        for j in range(n): m.reg_write(ctx, dst[j], vals[j])
    else: raise NotModeled('a7', 'move_source', f'{src}')


def h_a8(m, ctx):
    """a8 AluOp (PROPOSED P3): form 1 = dst <- op(src0, imm), form 0 = dst <- op(src0, src1); int32 two's complement
    (nki.isa.register_alu / scalar_alu, api-nki-isa-misc.md:1325)."""
    r = ctx['row']
    op = _f(r, 'op'); form = _f(r, 'form')
    # P3 ACCEPTED 2zw for form 1 = immediate src1 (prereg/2zw_loopop_join_add1.md: 29 register-verified NIR pairs, 0 exceptions)
    # and for form 0 = register src1 (wave-3 sweep zcf, the same 8 kernels, BIRSim bit-exact on both engines).
    a = np.int64(np.uint32(m.reg_read(ctx, _f(r, 'src0_reg'))).view(np.int32))
    if form == 1: b = np.int64(_f(r, 'imm'))
    elif form == 0: b = np.int64(np.uint32(m.reg_read(ctx, _f(r, 'src1_reg'))).view(np.int32))
    else: raise NotModeled('a8', 'form', f'{form}')
    # nki.isa.scalar_alu (t1): add / subtract / multiply (wrap at the width), divide 'integer division rounded toward zero',
    # fmod 'remainder with the sign of data1', maximum / minimum; comparisons give int32 1 / 0 (ALU codes: chip ALU_ARITH)
    f = {4: lambda: a + b, 5: lambda: a - b, 6: lambda: a * b, 24: lambda: int(a != b), 18: lambda: int(a == b),
         8: lambda: max(a, b), 9: lambda: min(a, b), 19: lambda: int(a > b), 20: lambda: int(a >= b),
         21: lambda: int(a <= b), 22: lambda: int(a < b)}
    if op == 7:
        if b == 0: raise Fault('OOB', 'a8 register divide by zero (scalar_alu: division requires a nonzero divisor)')
        v = int(abs(int(a)) // abs(int(b))) * (1 if (a >= 0) == (b >= 0) else -1)
    elif op == 27:
        if b == 0: raise NotModeled('a8', 'op', 'Mod by 0')
        v = int(np.fmod(a, b))
    elif op in f: v = int(f[op]())
    else: raise NotModeled('a8', 'op', f'ALU {op} on registers')
    m.reg_write(ctx, _f(r, 'dst_reg'), v & 0xffffffff)


def h_a9(m, ctx):
    """a9 CompareBranch (PROPOSED P1): byte 12 low 3 bits = condition (1 IsLT, 5 IsGE; NIR cmp_op order), bit 3 = register
    operand (decode reg_operand); signed int32 (NIR cmp_dtype INT32); taken -> continue after the cc row whose byte 12 =
    target_label (LEDGER 2zs: 'a9 target = label id')."""
    r = ctx['row']
    # P1 ACCEPTED 2zw for codes 1 / 5 only (prereg/2zw_loopop_join.md: 20 register-verified NIR pairs, 0 exceptions); others NotModeled
    cond = _f(r, 'cond')            # decode_table a9.cond (lo3, 2zw P1)
    m.taint = False
    a = int(np.uint32(m.reg_read(ctx, _f(r, 'reg_a'))).view(np.int32))
    b = int(np.uint32(m.reg_read(ctx, _f(r, 'reg_b'))).view(np.int32)) if _f(r, 'reg_operand') else int(np.uint32(_f(r, 'imm')).view(np.int32))
    if m.taint: raise ValueDependency('a9', 'value.branch', 'branch condition register holds an UNKNOWN value')
    # 3 = IsEQ, 4 = IsNE (wave-3 sweep zcf while_loop: the header exits on cond 3 against 0 and the back edge repeats on
    # cond 4 against 0, the only reading of 'loop while v != 0'; BIRSim bit-exact on both engines)
    if cond == 1: take = a < b
    elif cond == 3: take = a == b
    elif cond == 4: take = a != b
    elif cond == 5: take = a >= b
    else: raise NotModeled('a9', 'byte 12', f'condition {cond}')
    if take:
        lab = _f(r, 'target_label')
        tgt = m.labels[ctx['key']].get(lab)
        if tgt is None: raise Fault('OOB', f'a9 target label {lab} not on this stream (load error M-LABEL)')
        return tgt + 1
    return None


HANDLERS = {0x01: h_01, 0x02: h_02, 0x21: h_21, 0x23: h_23, 0x41: h_41, 0x42: h_42, 0x43: h_43, 0x46: h_46, 0x47: h_47,
            0x49: h_49, 0x51: h_51, 0x53: h_53, 0x7e: h_7e, 0xa0: h_nop, 0xa2: h_nop, 0xa4: h_nop, 0xa7: h_a7, 0xa8: h_a8,
            0xa9: h_a9, 0xb0: h_b0, 0xb1: h_b1, 0xc1: h_c1, 0xcc: h_nop, 0xcd: h_cd, 0xce: h_ce, 0xd4: h_d4, 0xd5: h_nop,
            0xd8: h_d8, 0x59: h_59, 0xb2: h_b2, 0xf2: h_f2, 0xe8: h_e8, 0x69: h_69, 0x6a: h_6a, 0x6b: h_6b, 0x72: h_72, 0xea: h_ea, 0xda: h_da, 0xdd: h_nop, 0xe5: h_e5, 0x48: h_48, 0xe6: h_e6,
            0xbf: h_bf, 0x74: h_74, 0x9a: h_9a, 0x9b: h_9b, 0x24: h_24, 0x9d: h_9d, 0x92: h_92, 0xbc: h_bc, 0x6c: h_6c, 0x6d: h_6d, 0x6e: h_6e,
            0x61: h_61, 0x62: h_62,
            0x6f: h_6f,
            0x7c: h_7c, 0x7d: h_7d,
            0x52: h_52,
            0x67: h_67, 0x68: h_68, 0xe7: h_e7,
            0x4d: h_4d, 0x77: h_77, 0x78: h_78, 0x7f: h_7f}


# engines / opcodes that may run access-only: compute instructions with tensor operands. DMA, control and register
# opcodes never do (their effects steer execution; an unsourced form there stays a refusal).
ACCESS_ONLY_ENGINES = ('DVE', 'Activation', 'Pool', 'PE')
NO_ACCESS_ONLY = {0xc1, 0xd4, 0xd5, 0xd8, 0xda, 0xdd, 0xa0, 0xa2, 0xa4, 0xa7, 0xa8, 0xa9, 0xb0, 0xb1, 0xbc, 0xcc, 0xcd, 0xce, 0x23}


def _first(names, *cands):
    return next((c for c in cands if c in names), None)


LEGAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'legal_forms.json')
_LEGAL = []


def form_key(r, eng):
    """(opcode, engine, discrete decoded fields) of a row: the identity of an instruction FORM (decode table kinds
    dtype / enum / flag / flags; addresses, steps, counts and immediates excluded)."""
    pat = []
    for name, ent in sorted(D.fields(r.opcode).items()):
        if ent.get('kind') in ('dtype', 'enum', 'flag', 'flags'):
            try: v = D.raw_value(ent, r.raw)
            except Exception as e: v = f'ERR{type(e).__name__}'
            pat.append(f'{name}={v}')
    return f'{r.opcode:02x}|{eng}|' + ','.join(pat)


def legal_forms():
    """every form the pinned compiler emitted in the corpus (tools/gen_legal_forms.py): the legality evidence for the
    access-only path (a form no compile produced is treated as one the hardware rejects)."""
    if not _LEGAL: _LEGAL.append(set(json.load(open(LEGAL_PATH))['forms']) if os.path.exists(LEGAL_PATH) else set())
    return _LEGAL[0]


def access_only(m, ctx, why):
    """compute instruction whose numerics are unsourced (or that has no handler): perform its decoded operand ACCESSES
    (reads logged for race detection, the destination written) with the destination bytes marked UNKNOWN. Timing and
    undefined-behaviour checks need accesses, never values; an UNKNOWN value that later reaches a branch, a dynamic
    address or a DMA index raises ValueDependency. Requires the decode table's operand fields (else the refusal stands)."""
    r = ctx['row']; op = r.opcode
    if ctx['eng'] not in ACCESS_ONLY_ENGINES or op in NO_ACCESS_ONLY: raise why
    if form_key(r, ctx['eng']) not in legal_forms():
        raise why                     # not a form the compiler emits: the refusal (illegal instruction) stands
    names = D.fields(op)
    parts_f = _first(names, 'parts', 'parts_s', 'dst_parts')
    out_f = _first(names, 'out_dtype', 'out_dtype_s', 'dst_dtype', 'dtype', 'dtype_s', 'out_dtype_s')
    if not ({'dst_addr', 'dst_step', 'dst_num'} <= set(names) and parts_f and out_f):
        raise NotModeled(f'{op:02x}', 'decode.missing', f'access-only fallback needs dst_addr/step/num, partitions and out dtype in the decode table (have {sorted(names)}); reason it fell back: {why.reason}')
    P = _f(r, parts_f); do = npdt(_f(r, out_f), f'{op:02x}', out_f)
    for pre in sorted({n[:-5] for n in names if n.endswith('_addr') and not n.startswith('dst')}):
        if {f'{pre}_step', f'{pre}_num'} <= set(names):
            dk = _first(names, f'{pre}_dtype', f'{pre}_dtype_s', 'in_dtype', 'in_dtype_s', 'in0_dtype', 'in0_dtype_s', out_f)
            try: m.tread(ctx, *_slot(r, pre), P, npdt(_f(r, dk), f'{op:02x}', dk), pre)
            except NotModeled: pass
    a, st, nm = _slot(r, 'dst')
    m.taint = True
    m.twrite(ctx, a, st, nm, P, do, np.zeros((P, max(ap_count(nm), 1) if ap_count(nm) else 0), do), 'dst (UNKNOWN values)')
    if ctx['eng'] in ('DVE', 'Activation', 'Pool'): ctx['core'].acc_u.add(ctx['eng'])
    m.unknowns.append(dict(core=ctx['core'].name, engine=ctx['eng'], index=ctx['idx'], opcode=f'{op:02x}', reason=f'{why.field}: {why.reason}'[:200]))
    return None


def prescan(neff, proposed=False):
    """static NotModeled list: opcodes without a handler, header modes, proposed-only opcodes."""
    out = []
    for (c, e), rows in sorted(neff.streams.items()):
        for r in rows:
            op = f'{r.opcode:02x}'
            if r.opcode not in HANDLERS:
                if e not in ACCESS_ONLY_ENGINES or r.opcode in NO_ACCESS_ONLY:
                    out.append(dict(core=c, engine=e, index=r.index, opcode=op, field='opcode', reason='no functional handler'))
            if r.opcode != 0xda and (_h(r, 'wait_mode') not in (0, WAIT_GE) or _h(r, 'update_mode') not in (0, UPD_INC)):
                out.append(dict(core=c, engine=e, index=r.index, opcode=op, field='header', reason=f"wait mode {_h(r, 'wait_mode'):#x} / update mode {_h(r, 'update_mode'):#x}"))
    return out


def _one(neff, inputs, policy, proposed):
    m = Machine(neff, inputs, proposed=proposed, policy=policy, seed=int(policy[1:]) if policy.startswith('r') else 0)
    status = None; nm = None
    try:
        status = m.run()
    except NotModeled as x:
        nm = dict(getattr(m, 'last', {}), opcode=x.opcode, field=x.field, reason=x.reason)
        status = 'not_modeled'
    m.hb.analyze()                       # happens-before race detection over the logged pass (exact semaphore edges)
    return m, status, nm


def _patch_last():
    orig = Machine.issue

    def issue(self, k):
        r = self.streams[k][self.pc[k]]
        self.last = dict(core=k[0], engine=k[1], index=r.index)
        return orig(self, k)
    Machine.issue = issue
    orig_c = Machine.complete_dma

    def complete(self, q):
        t = self.queues[q][0]
        self.last = dict(core=t['core'], engine=t['eng'], index=t['idx'])
        return orig_c(self, q)
    Machine.complete_dma = complete
    orig_w = Machine.waits

    def waits(self, core, r):
        self.last = dict(core=core.name, engine=r.engine, index=r.index)
        return orig_w(self, core, r)
    Machine.waits = waits


_patch_last()


def run(neff_path, inputs, runtime='pin', orders=('eager',), proposed=False):
    """Execute the NEFF; see the module docstring for the result contract."""
    neff = F.load(neff_path) if isinstance(neff_path, str) else neff_path
    res = dict(outputs={}, events=[], not_modeled=[], notes=[], brackets={}, orders={})
    if runtime != 'pin':
        raise ValueError("runtime must be 'pin' (chip/pinned.py: rt 2.36)")
    from chip import pinned as P
    tr = P.translate_pinned(neff)
    res['brackets'] = tr.brackets
    for c, e, i, op, why in tr.faults:
        res['events'].append(dict(kind='LOAD_ERROR', core=c, engine=e, index=i, opcode=f'{op:02x}', reason=why))
    for c, e, i, op, why in tr.unmodeled:
        res['not_modeled'].append(dict(core=c, engine=e, index=i, opcode=f'{op:02x}' if op >= 0 else '-', field='translation', reason=why))
    res['notes'].append('runtime wrapper (pre / postamble ops of chip/pinned) not executed: no kernel-data semantics')
    if any(r.opcode == 0xb1 for rows in neff.streams.values() for r in rows):
        res['notes'].append('b1 SetOrderingMode executed with no effect: its execution effect is OPEN (ARCHITECTURE section 4)')
    res['notes'].append('Activate numerics = nki.simulate numpy functions (language_operators.py), not hardware pwp tables')
    pre = prescan(neff, proposed)
    res['not_modeled'] += pre
    if res['events'] or pre:
        res['status'] = 'refused'
        return res
    outs = {}
    for pol in orders:
        m, status, nm = _one(neff, inputs, pol, proposed)
        res['orders'][pol] = dict(status=status, steps=m.steps)
        o_pol = m.outputs(check=nm is None)                      # emits output UNINIT / end-of-kernel RACE events: before collecting
        if pol == orders[0]:          # access-only (UNKNOWN-valued) instructions and the outputs their bytes reached
            res['unknowns'] = list(m.unknowns)[:50]
            res['outputs_unknown'] = sorted(n for n, v in m.hbm.items() if v.type == 'output' and v.u.any())
        for e in m.events:
            d = e.__dict__ if isinstance(e, Event) else e
            d = dict(d, order=pol)
            if not any(all(x.get(k) == d[k] for k in ('kind', 'core', 'engine', 'index', 'reason')) for x in res['events']):
                res['events'].append(d)
        if nm:
            res['not_modeled'].append(nm); res['status'] = 'not_modeled'
            res['outputs'] = o_pol; return res
        outs[pol] = o_pol
        if not res['outputs']: res['outputs'] = outs[pol]
    base = orders[0]
    for pol in orders[1:]:
        for name, a in outs[pol].items():
            b = outs[base].get(name)
            if b is None or a.tobytes() != b.tobytes():
                res['events'].append(dict(kind='RACE', core='-', engine='-', index=-1, opcode='-',
                                          reason=f'output {name} differs between orders {base} and {pol}'))
    st = {v['status'] for v in res['orders'].values()}
    res['status'] = 'hang' if 'hang' in st else ('step_limit' if 'step_limit' in st else 'done')
    return res
