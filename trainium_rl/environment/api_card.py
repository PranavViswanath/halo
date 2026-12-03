"""The NKI 0.8 reference the model reads: a system-prompt card plus `docs` tool sections. Written from the nki 0.8.0
stubs (nki/isa/__init__.pyi, nki/language/__init__.pyi) and checked against the simulator and compiler."""

CONTRACT = """\
Write `kernel` for AWS Trainium2 in NKI (Neuron Kernel Interface, nki 0.8). Contract:
- One top-level `@nki.jit def kernel(<inputs in the order given>)` returning one tensor allocated with
  `nl.ndarray(shape, dtype, buffer=nl.shared_hbm)`. `nki`, `nki.isa as nisa`, `nki.language as nl` are imported for you.
- Read shapes from the arguments (`M, N = x.shape`): the kernel is graded on other shapes of the same family
  (every dimension a multiple of 128, matmul N a multiple of 512) and on other value ranges, not only the example.
- Compute only with nisa / nl operations on tiles. No numpy inside functions, no while loops, no other imports.
- Every compute instruction reads and writes SBUF or PSUM tiles whose first (partition) dimension is <= 128, never
  HBM tensors: dma_copy HBM -> SBUF in tiles of at most 128 rows, compute, dma_copy SBUF -> HBM. The skeleton
  (a copy kernel; replace the middle with the computation):
      @nki.jit
      def kernel(x):
          M, N = x.shape
          out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
          for i in nl.affine_range(M // 128):
              t = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
              nisa.dma_copy(dst=t, src=x[i * 128:(i + 1) * 128, 0:N])
              nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=t)
          return out
- Score: 0 unless correct on every hidden case and it compiles. Correct earns 0.6; the rest (up to 1.0) rewards the
  compiler's predicted latency on Trainium2, from the naive version's latency toward the hardware roofline."""

HARDWARE = """\
Trainium2 NeuronCore (one core):
- Memories: HBM (inputs/outputs, `nl.shared_hbm`) -> SBUF (scratchpad, 128 partitions x ~208 KiB) via DMA;
  PSUM (2 MiB, 128 partitions x 16 KiB = 8 banks of 2 KiB) holds matmul accumulators. A tile's first dim is the
  partition dim and must be <= 128. Overflowing SBUF/PSUM fails compilation.
- Engines run in parallel and are scheduled by data dependencies: Tensor engine (nc_matmul, nc_transpose),
  Vector engine (tensor_tensor, tensor_scalar, tensor_reduce, tensor_copy), Scalar engine (activation), GpSimd, and
  DMA queues. Overlap DMA with compute; avoid reloading the same data; keep engines busy.
- Peak (per core): matmul 79 TFLOPS bf16 / 20 TFLOPS fp32; HBM ~360 GB/s per core. bf16 matmul is 4x fp32.
- Loops: `nl.affine_range(n)` (iterations independent, can be pipelined), `nl.sequential_range(n)` (carried
  dependency), `nl.static_range(n)` (fully unrolled at trace time; Python lists of tiles work across it)."""

SECTIONS = {
    "memory": """\
nl.ndarray(shape, dtype, buffer=nl.sbuf | nl.psum | nl.shared_hbm)  -> uninitialized tensor
nl.zeros(shape, dtype, buffer=nl.sbuf)
dtypes: nl.float32, nl.bfloat16, nl.float16, nl.int32 ...; `x.dtype` of an input
Slicing: t[a:b, c:d] is a view (no copy). Views: t.reshape(shape), t.broadcast(dim, size) (size-1 dim -> size),
t.permute(dims), t.expand_dim(d), t.squeeze_dim(d), nl.ds(start, size) as an index.
Example: g of shape [N] broadcast to all 128 partitions: g.reshape((1, N)).broadcast(0, 128)""",
    "dma": """\
nisa.dma_copy(dst=, src=)          HBM<->SBUF (either direction), SBUF<->SBUF. Shapes must match.
nisa.dma_transpose(dst=, src=, axes=None)   transposing copy.
Bigger, contiguous DMAs are cheaper per byte than many small ones.""",
    "matmul": """\
nisa.nc_matmul(dst=psum_tile, stationary=a, moving=b)   dst[M, N] (+)= a.T @ b
  a (stationary): [K, M] in SBUF, K <= 128 partitions, M <= 128
  b (moving):     [K, N] in SBUF, K <= 128, N <= 512
  dst:            [M, N] fp32 in PSUM (one 2 KiB bank holds [128, 512] fp32). Repeated nc_matmul into the same PSUM
                  tile inside a k loop accumulates; allocate a fresh PSUM tile per output tile.
Copy PSUM -> SBUF with nisa.tensor_copy(dst=sbuf_tile, src=psum_tile) (casts dtype), then dma_copy to HBM.
nisa.nc_transpose(dst=, data=)   transpose a tile [P, F] -> [F, P] on the tensor engine (result in PSUM).
Example tiled matmul out[M,N] = lhsT.T @ rhs (lhsT: [K, M]):
    for m in nl.affine_range(M // 128):
        for n in nl.affine_range(N // 512):
            acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(K // 128):
                a = nl.ndarray((128, 128), dtype=lhsT.dtype, buffer=nl.sbuf)
                b = nl.ndarray((128, 512), dtype=rhs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=a, src=lhsT[k*128:(k+1)*128, m*128:(m+1)*128])
                nisa.dma_copy(dst=b, src=rhs[k*128:(k+1)*128, n*512:(n+1)*512])
                nisa.nc_matmul(dst=acc, stationary=a, moving=b)
            res = nl.ndarray((128, 512), dtype=lhsT.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res, src=acc)
            nisa.dma_copy(dst=out[m*128:(m+1)*128, n*512:(n+1)*512], src=res)""",
    "vector": """\
nisa.tensor_tensor(dst=, data1=, data2=, op=nl.add | nl.subtract | nl.multiply | nl.maximum | nl.minimum | ...)
nisa.tensor_scalar(dst=, data=, op0=, operand0=<float or [P,1] tile>, op1=None, operand1=None)
    applies (data op0 operand0) op1 operand1; a [P,1] operand broadcasts along the free dim (per-row scalar).
nisa.tensor_reduce(dst=[P,1], op=nl.add | nl.maximum, data=[P,F], axis=1, keepdims=True, negate=False)
    reduces free axes only (never the partition axis); negate=True stores -result.
nisa.tensor_copy(dst=, src=)        copy / dtype cast.
nisa.memset(dst=, value=)
nisa.reciprocal(dst=, data=)""",
    "activation": """\
nisa.activation(dst=, op=, data=, bias=None, scale=1.0)
    dst = op(data * scale + bias); bias may be a [P,1] tile (per-row). op: nl.exp, nl.tanh, nl.sigmoid, nl.relu,
    nl.silu, nl.gelu, nl.rsqrt, nl.sqrt, nl.log, nl.square, nl.copy ...
nisa.activation_reduce(dst=, op=, data=, reduce_op=nl.add, reduce_res=[P,1] tile, bias=None, scale=1.0)
    same as activation, and also reduces the result along the free dim into reduce_res in the same pass
    (e.g. exp(x - max) and its row sum in one instruction).""",
    "tips": """\
- Fuse: one pass over a tile instead of several (activation_reduce; activation bias/scale; tensor_scalar op0+op1).
- Hoist loads out of inner loops: load a tile once and reuse it (matmul: keep the stationary/moving tiles in SBUF).
- Larger free dims per instruction amortize fixed instruction overhead; spread independent work across engines.
- Accumulate in fp32 (PSUM is fp32); cast once on the way out.
- Softmax: subtract the row max before exp (inputs can be large).""",
}


def docs(topic: str) -> str:
    key = topic.strip().lower()
    if key in SECTIONS:
        return SECTIONS[key]
    return f"unknown topic {topic!r}; topics: {', '.join(SECTIONS)}"
