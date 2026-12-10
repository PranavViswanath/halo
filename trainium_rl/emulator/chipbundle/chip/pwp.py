"""ACT numerics from AWS's own model: neuronx-cc 2.29 libpwp_sim.so (PWPSim::Simulator), called through a batched server
(tests/diff/pwp/pwp_server.cpp, built in the pinned container) in ONE long-lived container per process (network none,
memory capped). The library is Linux-only; the engine talks to it over stdin / stdout (2zw, participant: 'call
libpwp_sim from the engine directly, through your shim, batched'; prereg/2zw_numerics_rule.md class 2, tier 2).
A numpy evaluator may replace this later only if it matches it bit for bit."""
import atexit, os, struct, subprocess, threading, uuid
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PWP_DIR = os.path.normpath(os.path.join(HERE, '..', 'tests', 'diff', 'pwp'))
IMAGE = 'halo-nki:cc229'
TABLES = os.environ.get('HALO_PWP_TABLES', '/usr/local/lib/python3.12/dist-packages/neuronxcc/pwp/pwp_jsons')   # the pinned 2.29 tables
MEM = '512m'

# engine ACT function code (chip.func.ACT names, from the pwp tables' neuron_id) -> libpwp_sim function name. Each entry is
# checked by tests/test_pwp.py: with the table OFF the library must compute the same function as the name says.
NAMES = {'identity': 'Identity', 'copy': 'Copy', 'relu': 'Relu', 'sigmoid': 'Sigmoid', 'tanh': 'Tanh', 'exp': 'Exp',
         'sqrt': 'Sqrt', 'softplus': 'Softplus', 'erf': 'Erf', 'gelu': 'Gelu', 'mish': 'Mish',
         'gelu_apprx_tanh': 'Gelu_apprx_tanh', 'gelu_apprx_sigmoid': 'Gelu_apprx_sigmoid', 'arctan': 'Arctan',
         'reciprocal_sqrt': 'Rsqrt', 'square': 'Square', 'sign': 'Sign', 'abs': 'Abs', 'is_finite': 'Is_finite',
         'silu': 'Silu', 'reciprocal': 'Reciprocal', 'ln': 'Ln', 'sin': 'Sin', 'erf_dx': 'Derivative_Erf',
         'gelu_dx': 'Derivative_Gelu', 'silu_dx': 'Derivative_silu', 'gelu_apprx_sigmoid_dx': 'Derivative_Gelu_apprx_sigmoid'}
# ln / sin / the four derivatives (9 Dec lead): byte-exact vs BIRSim with the table ON on sweep sw_act__float32_scalar_*
# (cells/unrefuse/act_names.py); ln's table variant is the one the loaded set gives, which is BIRSim's.


class PwpError(RuntimeError):
    pass


class _Server:
    def __init__(self):
        self.name = f'pwp_{os.getpid()}_{uuid.uuid4().hex[:6]}'
        local = os.environ.get('HALO_PWP_LOCAL')       # inside the pinned container: run the same server binary directly
        cmd = [local, TABLES] if local else ['docker', 'run', '-i', '--rm', '--name', self.name, '--network', 'none', '--memory', MEM,
                                             '-v', f'{PWP_DIR}:/pwp:ro', '--entrypoint', '/pwp/bin/pwp_server', IMAGE, TABLES]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lock = threading.Lock()

    def call(self, name, x, mode, use_table, a, b, c):
        x = np.ascontiguousarray(x, np.float32).ravel()
        nb = name.encode()
        req = struct.pack('<I', len(nb)) + nb + struct.pack('<BBfffI', mode, 1 if use_table else 0, a, b, c, x.size) + x.tobytes()
        with self.lock:
            self.p.stdin.write(req); self.p.stdin.flush()
            hdr = self.p.stdout.read(8)
            if len(hdr) < 8:
                raise PwpError(f'pwp server ended: {self.p.stderr.read().decode(errors="replace")[-400:]}')
            st, n = struct.unpack('<II', hdr)
            if st:
                raise PwpError(self.p.stdout.read(n).decode(errors='replace'))
            y = np.frombuffer(self.p.stdout.read(4 * n), np.float32).copy()
        return y

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=20)
        except Exception:
            subprocess.run(['docker', 'kill', self.name], capture_output=True)


_S = None


def server():
    global _S
    if _S is None:
        _S = _Server(); atexit.register(_S.close)
    return _S


def evaluate(fn, x, use_table=True, p=0.0):
    """y = libpwp_sim(fn)(x) elementwise on fp32 x (scalar entry point, mode 0): fn is the engine's ACT name."""
    if fn not in NAMES:
        raise KeyError(fn)
    x = np.asarray(x, np.float32)
    return server().call(NAMES[fn], x, 0, use_table, p, 0.0, 0.0).reshape(x.shape)


def evaluate_array(fn, x, a, b, c, use_table=True):
    """array entry point (mode 1): simulate(name, in, out, a, b, c, n, use_table); meaning of a / b / c under probe."""
    x = np.asarray(x, np.float32)
    return server().call(NAMES[fn], x, 1, use_table, a, b, c).reshape(x.shape)
