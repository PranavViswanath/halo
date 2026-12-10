"""What the model reads about NKI and Trainium2: the contract (only what the compiler, the chip and the grader actually
require), the hardware (from AWS's Trainium2 architecture guide), an index of every NKI instruction and language API
generated from AWS's official reference (environment/nki_docs, Apache-2.0), and the `docs` tool, which returns any
entry or guide section in full. Nothing here steers away from an operation the hardware can run."""

import functools
import re
from pathlib import Path

DOCS = Path(__file__).with_name("nki_docs")
PAGE_CHARS = 9000

CONTRACT = """\
Write `kernel` for AWS Trainium2 in NKI. Contract:
- One top-level `@nki.jit def kernel(<inputs in the order given>)` returning one tensor allocated with
  `nl.ndarray(shape, dtype, buffer=nl.shared_hbm)`. `nki`, `nki.isa as nisa`, `nki.language as nl` are imported for you.
- Read shapes from the arguments (`M, N = x.shape`): the kernel is graded at the production shape and at reduced
  shapes of the same block, and at other value ranges, not only the example.
- The chip computes the result: use nisa / nl operations; numpy is allowed only at module level for constants, and the
  only imports are nki, numpy and math.
- Where data can live (hardware): compute engines read and write SBUF and PSUM; nc_matmul reads SBUF and writes PSUM;
  DMA moves data between HBM and SBUF and SBUF to SBUF (dma_copy, dma_transpose, dma_compute which also reduces while
  moving). A tile's first dimension is the partition dimension, <= 128. Skeleton (a copy kernel):
      @nki.jit
      def kernel(x):
          M, N = x.shape
          out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
          for i in nl.affine_range(M // 128):
              t = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
              nisa.dma_copy(dst=t, src=x[i * 128:(i + 1) * 128, 0:N])
              nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=t)
          return out
- A kernel that does not compile or is wrong on any case scores below every correct kernel. The task states the
  correctness bounds and the speed score.
- Every instruction and data type the compiler accepts for Trainium2 is open to you; its cost is the hardware's."""

HARDWARE = """\
Your kernel runs on one Trainium2 logical core = two physical NeuronCores (LNC=2, how trn2 serves a rank). It is
launched as two programs, one per physical core: nl.program_id(0) is 0 or 1, nl.num_programs(0) is 2; work you do not
split by program_id runs on both. Each physical core has its own engines, SBUF and PSUM (below); the two share one HBM
stack (~725 GB/s for the pair: 2.9 TB/s per chip over 4 stacks). Between the two cores: nki.lnc.sendrecv (with or without a reduce) exchanges SBUF tiles
directly (DMA, or GpSimd's DMA for small tiles), nki.lnc.core_barrier synchronizes, shared HBM is visible to both.
Each physical NeuronCore (AWS Trainium2 architecture guide):
- Memories: HBM (one stack shared by the two cores, above) -> SBUF (28 MiB: 128 partitions x 224 KiB; the compiler
  reserves 16 KiB per partition, leaving just under 208 KiB per partition: one tile larger than that fails to
  compile; several live tiles that together exceed it compile, but the compiler spills some to HBM, adding DMAs)
  -> PSUM (2 MiB: 128
  partitions x 16 KiB, 8 banks of 2 KiB per partition, matmul accumulators, fp32 accumulate). Two instructions on the
  same PSUM bank run in order; Vector and Scalar access PSUM in parallel on different banks. Vector and GpSimd access
  SBUF in parallel, except that a Vector instruction reading two SBUF inputs (tensor_tensor, scalar_tensor_tensor,
  tensor_tensor_scan, select_reduce) or running in performance mode with input and output in SBUF holds the SBUF ports
  it shares with GpSimd: a GpSimd instruction that touches SBUF then waits for it, and vice versa (a PSUM input uses
  separate ports). An SBUF/PSUM operand whose inner-most free-dimension stride exceeds 16 bytes streams at half rate.
- Engines run in parallel, ordered only by data dependencies (semaphores). Clocks: Tensor 2.4 GHz, Vector 0.96 GHz,
  Scalar and GpSimd 1.2 GHz. Each Vector / Scalar instruction carries a fixed issue cost (about 100 engine cycles for
  small free sizes) on top of its per-element time, so fewer, larger instructions amortize it.
  Tensor engine: 128x128 systolic array, 79 TFLOPS bf16/fp16/tf32, 158 fp8, 20 fp32 (dense, per core). nc_matmul: stationary/moving may be
    different dtypes (fp8 e4m3/e5m2, bf16, fp16, tf32; fp32 only with fp32). fp8 `perf_mode=double_row` doubles the
    rate. Row/column tiling (`tile_position`, `tile_size` of 32/64/128) runs up to 4 independent matmuls at once.
    `is_transpose=True` transposes bit-exactly (2x faster for fp32 than a plain fp32 matmul); nc_transpose likewise.
    Power throttle (dI/dt): the array runs at about half rate until it is kept busy; 'If utilization drops below 50%
    over any such window (~3 microseconds on Trn2) ... the limit re-engages' (Neuron Explorer glossary), so sustained,
    dense matmul streams run faster per matmul than sparse ones.
  Vector engine: elementwise, reductions along the free axes, scans, top-8/match, shuffles, 32x32 transposes;
    performance mode: tensor_copy / tensor_scalar with input and output in SBUF, BF16/FP16, contiguous inner-most
    dimension 'could see a 4x throughput lift', other SBUF forms and tensor_tensor on BF16/FP16 2x.
  Scalar engine: activation functions (exp, gelu, silu, rsqrt, ...) with fused scale/bias and reduce
    (activation_reduce); copies without fp32 casts. Switching to a function from another table loads that table
    (about 1.3 us).
  GpSimd engine: 8 programmable processors: iota, gathers/scatters, cross-partition reductions
    (tensor_partition_reduce), masks, nonzero/sequence ops, software DMA descriptor generation; each processor has an
    integrated DMA engine (307 GB/s total).
  DMA: 16 DMA engines per core. dma_copy picks how descriptors are made (`dge_mode`: none = precomputed, hwdge =
    hardware DGE on the Sync or Scalar sequencer, swdge = GpSimd) and which engine issues (`engine=`); queues are served round-robin
  by the 16 engines; each DMA engine serves 8 SBUF partitions, so a transfer over all 128 partitions engages all 16.
    Throughput rises with bytes per partition and nears peak around 4 KiB per partition; small transfers are dominated
    by fixed per-transfer costs. Software DGE costs GpSimd about 0.7 us of issue time per transfer; hardware DGE and
    precomputed descriptors do not use GpSimd. dma_transpose transposes while moving (HBM->SBUF or SBUF->SBUF; SBUF->SBUF
    up to 50% of DMA throughput).
- Loops and control flow: nl.affine_range / sequential_range / static_range are resolved when the kernel is traced;
  nl.fori_loop and nl.while_loop run on the chip with bounds and exit conditions computed at run time
  (nisa.scalar_load, scalar arithmetic and comparisons); access patterns can take runtime offsets, strides and counts.
- docs("<name>") returns the full AWS reference for any entry below (e.g. docs("nc_matmul"), docs("fori_loop"));
  docs("guide") lists the architecture and programming guides and their sections."""

SECTIONS = {
    "example_matmul": """\
Tiled matmul out[M,N] = lhsT.T @ rhs (lhsT: [K, M], rhs: [K, N]); a starting point, not a recipe:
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
            nisa.dma_copy(dst=out[m*128:(m+1)*128, n*512:(n+1)*512], src=res)
nc_matmul: stationary [K<=128, M<=128], moving [K<=128, N<=512], dst [M, N] fp32 in PSUM (one 2 KiB bank holds
[128, 512] fp32); repeated nc_matmul into one PSUM tile accumulates.""",
    "compiler_traps": """\
Constructs the simulator accepts but neuronx-cc 2.29 rejects or crashes on (facts of this compiler, not the chip):
- tensor_tensor with a [P,1] operand against a wider tile: use tensor_scalar with the [P,1] operand.
- a tensor_scalar [P,1] tile operand must be float32.
- an affine_select whose predicate is true on the whole tile, or whose offset depends on an nl.affine_range index
  (use nl.static_range there); dma_transpose with an inner size that is not a multiple of 16.
- PSUM is not reachable by DMA: tensor_copy (or activation) PSUM -> SBUF first.""",
}

_PREFIXES = ("nki.isa.", "nki.language.", "nki.")


@functools.cache
def _api() -> dict[str, str]:
    """Every '### nki.<...>' entry of the AWS API reference, by full and short name."""
    out = {}
    for f in sorted((DOCS / "api").glob("*.md")):
        parts = re.split(r"(?m)^### (nki\.[A-Za-z0-9_.]+)[^\n]*\n", f.read_text(encoding="utf-8"))
        for i in range(1, len(parts), 2):
            full, body = parts[i], parts[i + 1]
            text = f"{full}\n{body.strip()}"
            out[full] = text
            for p in _PREFIXES:
                if full.startswith(p):
                    out.setdefault(full[len(p):], text)
    return out


@functools.cache
def _guides() -> dict[str, list[tuple[str, str]]]:
    """Each guide split at its '## ' headings: name -> [(heading, text)]."""
    out = {}
    for f in sorted((DOCS / "guides").glob("*.md")):
        parts = re.split(r"(?m)^## ([^\n]+)\n", f.read_text(encoding="utf-8"))
        secs = [("introduction", parts[0].strip())] + [(parts[i].strip(), parts[i + 1].strip())
                                                         for i in range(1, len(parts), 2)]
        out[f.stem] = secs
    return out


def _first_sentence(body: str) -> str:
    body = re.sub(r"```.*?```", "", body, flags=re.S)
    for line in body.splitlines()[1:]:
        s = line.strip()
        if s and not s.startswith(("`", "*", "#", ">", "|", "-", "{", "!")):
            return re.split(r"(?<=\.)\s", s)[0][:120]
    return ""


@functools.cache
def index() -> str:
    """One line per nisa / nl entry: the full set of operations the hardware offers through NKI."""
    lines = []
    for full, text in _api().items():
        if not full.startswith(("nki.isa.", "nki.language.")):
            continue
        eng = re.search(r"\*\*Engine:\*\*\s*([^\n]+)", text)
        short = full.replace("nki.isa.", "nisa.").replace("nki.language.", "nl.")
        lines.append(f"{short}" + (f" [{eng.group(1).strip()}]" if eng else "") + f": {_first_sentence(text)}")
    return "NKI reference index (docs(<name>) for the full entry):\n" + "\n".join(lines)


def _page(text: str, page: int, key: str) -> str:
    chunks = [text[i:i + PAGE_CHARS] for i in range(0, len(text), PAGE_CHARS)] or [""]
    page = max(1, min(page, len(chunks)))
    more = f"\n[page {page}/{len(chunks)}; docs(\"{key}@{page + 1}\") continues]" if page < len(chunks) else ""
    return chunks[page - 1] + more


def docs(topic: str) -> str:
    """topic: an instruction or API name (nc_matmul, nisa.dma_copy, nl.fori_loop), 'guide', '<guide>' (its sections),
    '<guide>#<n>' (section n), or a card section (example_matmul, compiler_traps); '@<page>' pages long entries."""
    key = topic.strip()
    page = 1
    if "@" in key:
        key, _, p = key.rpartition("@")
        page = int(p) if p.isdigit() else 1
    k = key.lower()
    if k in SECTIONS:
        return SECTIONS[k]
    api = _api()
    for cand in (key, key.replace("nisa.", "nki.isa.").replace("nl.", "nki.language."), key.split(".")[-1]):
        if cand in api:
            return _page(api[cand], page, key)
    guides = _guides()
    if k in ("guide", "guides"):
        return "Guides (docs('<name>') lists sections): " + ", ".join(guides)
    name, _, sec = k.partition("#")
    if name in guides:
        secs = guides[name]
        if not sec:
            return f"{name} sections:\n" + "\n".join(f"  {name}#{i}: {h}" for i, (h, _) in enumerate(secs))
        if sec.isdigit() and int(sec) < len(secs):
            h, t = secs[int(sec)]
            return _page(f"## {h}\n{t}", page, f"{name}#{sec}")
    near = sorted(n for n in api if k.split(".")[-1] in n.lower())[:12]
    return (f"no entry {topic!r}" + (f"; close: {', '.join(near)}" if near else "") +
            "; docs('guide') lists the guides; the index in the system prompt lists every entry")
