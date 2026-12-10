"""fp8 conversions of the digital Trainium2 (2zw criterion 3, participant item 1). TIER 2, labelled 'BIRSim': every rule
below reproduces neuronx-cc 2.29's functional simulator (BIRSim, --enable-birsim) bit for bit on the battery
tests/diff/birsim/{cast,decode}_<dtype>_<path>.npz (fp32 probes: every finite value of each format, the midpoints and +-1
fp32 ulp around them, overflow region, denormal ties, +-inf, +-NaN, 64 k log-uniform fill; all 256 codes for decode), on
all four paths (Vector, Scalar, GpSimd, DMA via SWDGE: identical). Checked by tests/test_fp8.py.
Docs (tier 1): RNE is the default rounding (data-types.rst 'Rounding Modes'); formats e5m2 / e4m3 / e3m4
(data-types.rst cFP8); each module selects ONE fp8 E4M3 conversion mode used by every engine and DMA
(error-codes/EOCP001.rst). That mode is the NEFF's sgXX/def.json 'fp8_conversion_config'.

Rules (key: the module's fp8_conversion_config; two configs occur in compiled kernels):
  A  {fp8_range_extension: False, ocp_sat: False, fp8_sis: True}  (a module with legacy float8_e4m3 / 'float8e4' data)
  B  {fp8_range_extension: True,  ocp_sat: True,  fp8_sis: False} (every other module: float8_e4m3fn, float8_e5m2)
 decode (code -> value):
  e4m3, range_extension True  : OCP e4m3fn (bias 7, max 448, S.1111.111 = NaN, no inf)        [BIRSim, config B]
  e4m3, range_extension False : IEEE-like e4m3 (bias 7, max 240, E = 1111: M = 0 inf, else NaN)  [DERIVED: the encoder
                                under A emits 0x78 for values that round past 240, i.e. the inf code of this table; no
                                BIRSim decode under A was compiled]
  e5m2                        : IEEE e5m2 (bias 15, max 57344, inf, NaN)                        [BIRSim, config B]
  e3m4                        : IEEE-like e3m4 (bias 3, max 15.5)  [DERIVED by analogy: no NKI 0.8.0 dtype reaches it]
 encode (fp32 -> code), all formats: round to nearest, ties to the even code, denormals kept (not flushed);
  NaN (either sign) -> the positive canonical NaN code: e4m3 A 0x7c, e4m3fn 0x7f, e5m2 0x7e   [BIRSim]
  +-inf, and any input whose fp32 exponent exceeds the format's emax -> +-max finite          [BIRSim, A and B]
  a finite input inside the exponent range whose rounding carries past max finite:
     ocp_sat True  -> +-max finite                                                             [BIRSim, B]
     ocp_sat False -> the inf code (E all ones, M = 0): [248, 256) -> 0x78 for e4m3 A           [BIRSim, A]
"""
import numpy as np, ml_dtypes as mld

# (exponent bits, mantissa bits, bias)
FMT = {'e4m3': (4, 3, 7), 'e5m2': (5, 2, 15), 'e3m4': (3, 4, 3)}
CODE_FMT = {13: 'e3m4', 14: 'e4m3', 15: 'e5m2'}          # BE Dtype codes (LEDGER: 13/14/15 fp8 e3/e4/e5)
DEFAULT_CFG = dict(fp8_range_extension=True, ocp_sat=True, fp8_sis=False, fp8_sns=False, emax_fp8_e5m2=14, emax_fp8_e4m3=7)


def kind(fmt, cfg):
    """'fn' (no inf; only all-ones code is NaN) or 'ieee' (all-ones exponent = inf / NaN)."""
    return 'fn' if fmt == 'e4m3' and cfg.get('fp8_range_extension', True) else 'ieee'


def carrier(fmt, cfg):
    """the ml_dtypes type whose bit -> value table equals this module's decode (storage dtype in the engine)."""
    if fmt == 'e4m3': return np.dtype(mld.float8_e4m3fn if kind(fmt, cfg) == 'fn' else mld.float8_e4m3)
    if fmt == 'e5m2': return np.dtype(mld.float8_e5m2)
    return np.dtype(mld.float8_e3m4)


def decode_table(fmt, cfg):
    return np.arange(256, dtype=np.uint8).view(carrier(fmt, cfg)).astype(np.float32)


def _finite_pos(fmt, cfg):
    """sorted positive finite values and their codes (+0 included, code 0)."""
    v = decode_table(fmt, cfg).astype(np.float64); c = np.arange(128)
    ok = np.isfinite(v[:128]); return v[:128][ok], c[ok]


def nan_code(fmt, cfg):
    if fmt == 'e4m3': return 0x7f if kind(fmt, cfg) == 'fn' else 0x7c
    if fmt == 'e5m2': return 0x7e
    return 0x7c          # e3m4: canonical quiet NaN by analogy with e4m3 A / e5m2 (E all ones, M MSB set) - DERIVED


def encode(x, fmt, cfg=None):
    """fp32 array -> uint8 codes (see module rules)."""
    cfg = DEFAULT_CFG if cfg is None else cfg
    E, M, bias = FMT[fmt]
    x = np.asarray(x, np.float32); ax = np.abs(x.astype(np.float64)); sign = np.signbit(x).astype(np.uint8) << 7
    pv, pc = _finite_pos(fmt, cfg)
    top, gap = pv[-1], pv[-1] - pv[-2]
    i = np.clip(np.searchsorted(pv, ax), 1, len(pv) - 1)
    lo, hi = pv[i - 1], pv[i]; clo, chi = pc[i - 1], pc[i]
    up = (ax - lo > hi - ax) | ((ax - lo == hi - ax) & (chi % 2 == 0))
    code = np.where(up, chi, clo).astype(np.int64)
    # magnitude beyond max finite
    emax = (2 ** E - 2 - bias) if kind(fmt, cfg) == 'ieee' else (2 ** E - 1 - bias)      # largest normal exponent
    with np.errstate(divide='ignore', invalid='ignore'):
        ex = np.floor(np.log2(np.where(ax > 0, ax, 1.0)))
    in_range = (ex <= emax) & np.isfinite(ax)
    carry = in_range & (ax >= top + gap / 2) & (ax > top)                                 # rounding carries past max
    maxc = int(pc[-1])
    if cfg.get('ocp_sat', True) or kind(fmt, cfg) == 'fn':
        code = np.where(carry, maxc, code)
    else:
        code = np.where(carry, (2 ** E - 1) << M, code)                                    # the inf code (E ones, M 0)
    code = np.where(~in_range & ~np.isnan(x), maxc, code)                                 # exponent past emax / +-inf
    code = (code.astype(np.uint8) | sign).astype(np.uint8)
    return np.where(np.isnan(x), np.uint8(nan_code(fmt, cfg)), code).astype(np.uint8)


def decode(codes, fmt, cfg=None):
    cfg = DEFAULT_CFG if cfg is None else cfg
    return np.asarray(codes, np.uint8).view(carrier(fmt, cfg)).astype(np.float32)
