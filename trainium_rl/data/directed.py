"""Strategy-directed rows: a train task's row with a diagnosis brief appended to its prompt (the roofline's floor terms,
the term that binds, and one hardware lever matched to that bottleneck or to the operation's frontier technique), so
the chip can find correct, faster kernels for techniques the policy rarely tries. The brief is delimited: the cold-start
builder (sft_rows) strips it, keeping the model's own diagnosis in the trace and none of the hint.

python -m trainium_rl.data.directed --pool trainium_rl/runs/modal/pilot_pool.txt --out trainium_rl/data/directed"""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent
BRIEF_OPEN, BRIEF_CLOSE = "[DIAGNOSIS BRIEF]", "[/DIAGNOSIS BRIEF]"
FP8_FAMILIES = {"a1", "d1", "d2", "d3", "d4", "e1"}
ATTENTION = {"a1", "b1", "b2", "f1", "f2", "s1", "s2"}
KV_DECODE = {"b1", "b2", "f2"}
MOE = {"c1", "c2", "c3", "f5"}
FUSED_BLOCKS = {"a1", "e1", "e2", "f6", "f8", "s2"}
# lever -> (what to try, the families it applies to; None: every family). The roofline's floor terms decide the order.
LEVERS = {
    "fuse_hbm": ("fuse the whole computation into one pass over HBM: load each input once, keep intermediates in SBUF, "
                 "store the output once", None),
    "big_dma": ("move data in fewer, larger, contiguous DMAs (and dge_mode descriptors) so the 16 DMA engines stream "
                "at full bandwidth", None),
    "double_buffer": ("double-buffer: issue the next tile's DMA while the engines compute the current one, so HBM and "
                      "compute overlap", None),
    "retile_pe": ("re-tile the matmul so every nc_matmul fills the 128x128 PE array and the K loop accumulates in PSUM "
                  "without spilling", None),
    "fp8_double_row": ("use fp8 (float8_e4m3) operands with matmul_perf_mode double_row: twice the PE throughput, within "
                       "this task's fp8 tolerance", FP8_FAMILIES),
    "rebalance_engines": ("rebalance the elementwise work across ACT, DVE and GpSimd so no one engine is the bottleneck "
                          "while the others idle", None),
    "cross_core": ("split the work across both NeuronCores of the logical core and combine partial results with "
                   "sendrecv (a cross-core reduction), not by recomputing", None),
    "online_softmax": ("restructure the softmax as an online (streaming) softmax over key tiles and move the exp work "
                       "off ACT where it is the wall (exp offload, rescaling running max and sum)", ATTENTION),
    "kv_layout": ("lay out the KV cache tiles so the keys arrive pre-transposed for QK^T: no PE or DMA transpose on the "
                  "critical path", KV_DECODE),
    "moe_grouping": ("group and sort tokens by expert before the grouped GEMM so each expert's matmul runs on one "
                     "contiguous, full tile", MOE),
    "fuse_block": ("fuse the whole block (norm -> quantize -> projection -> RoPE, or the layer's stages) into one kernel "
                   "with the intermediates resident in SBUF", FUSED_BLOCKS),
}
# the floor term that binds -> the levers that attack it, best first
BY_BOTTLENECK = {
    "bytes": ("fuse_hbm", "big_dma", "kv_layout", "double_buffer"),
    "pe": ("fp8_double_row", "retile_pe", "cross_core"),
    "act": ("online_softmax", "rebalance_engines", "cross_core"),
    "elementwise": ("rebalance_engines", "fuse_hbm", "cross_core"),
    "latency": ("double_buffer", "big_dma", "cross_core"),
}
FRONTIER_FIRST = ("online_softmax", "kv_layout", "moe_grouping", "fuse_block", "fp8_double_row")


def applies(lever: str, family: str) -> bool:
    families = LEVERS[lever][1]
    return families is None or family in families


def levers_for(task: dict, n: int) -> list[str]:
    """``n`` levers for the task: the operation's frontier techniques, then the levers matched to its binding floor
    term, then the rest, each once and only where it applies"""
    terms = task["floor_terms_ns"]
    binding = max(terms, key=terms.get)
    order = [lv for lv in FRONTIER_FIRST if applies(lv, task["family"])]
    order += [lv for lv in BY_BOTTLENECK[binding] if applies(lv, task["family"])]
    order += [lv for lv in LEVERS if applies(lv, task["family"])]
    return list(dict.fromkeys(order))[:n]


def brief(task: dict, lever: str) -> str:
    terms = task["floor_terms_ns"]
    binding = max(terms, key=terms.get)
    floors = ", ".join(f"{k} {v / 1e3:.2f} us" for k, v in terms.items())
    return (f"\n\n{BRIEF_OPEN}\nRoofline (the physical floor terms): {floors}. The binding term is {binding}: no kernel "
            f"for this task runs faster than {terms[binding] / 1e3:.2f} us.\nStrategy to try: {LEVERS[lever][0]}.\n"
            "Work like a kernel engineer: draft, read the chip's per-engine profile in the run feedback, name the "
            "bottleneck against the roofline, apply the strategy where it attacks that bottleneck, and submit the "
            "fastest correct kernel you have seen. Reason from the roofline and the profile in your own words; do not "
            f"refer to this brief.\n{BRIEF_CLOSE}")


def directed_rows(pool: list[str], levers_per_task: int, frontier_repeat: bool) -> list[dict]:
    """per pool task, a row per lever (the answer carries the lever as ``variant``); a frontier task (not Level 1)
    repeats its first lever, a second sample where the technique is the frontier's"""
    want = set(pool)
    with open(DATA / "train" / "train.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    out = []
    for row in rows:
        task = json.loads(row["answer"])
        if task["id"] not in want:
            continue
        levers = levers_for(task, levers_per_task)
        if frontier_repeat and not task["family"].startswith("l"):
            levers = levers + [levers[0]]
        for k, lever in enumerate(levers):
            variant = f"{lever}{'_2' if lever in levers[:k] else ''}"
            out.append({**row, "prompt": row["prompt"] + brief(task, lever),
                        "answer": json.dumps({**task, "variant": variant})})
    missing = want - {json.loads(r["answer"])["id"] for r in out}
    if missing:
        raise ValueError(f"pool tasks not in the train split: {sorted(missing)[:5]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="whitespace-separated train task ids")
    ap.add_argument("--out", required=True, help="directory: writes <out>/<name>.jsonl, <name> its basename")
    ap.add_argument("--levers", type=int, default=4)
    ap.add_argument("--no-frontier-repeat", action="store_true")
    a = ap.parse_args()
    rows = directed_rows(Path(a.pool).read_text().split(), a.levers, not a.no_frontier_repeat)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{out.name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} directed rows -> {out / f'{out.name}.jsonl'}")


if __name__ == "__main__":
    main()
