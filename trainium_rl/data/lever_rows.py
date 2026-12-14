"""SFT rows balanced over levers: the real improvement steps (data/sft_rows.improvement_rows, without any target that
is a kernel already in the conversation) plus transplants: a verified lever kernel graded on a sibling train task of its
family (modal/cpu.py::transplant) becomes a first-draft row on that sibling's template start and, where it beats it, on
the sibling's core-split start. A transplant row's analysis states only the sibling's own facts (start time, physical
limit, floor terms, the lever), never the source task's profile. Caps: core-split-only rows, each lever's share, and the
transplant rows per source kernel.

python -m trainium_rl.data.lever_rows --steps <improvement rows.jsonl> --transplants <results.jsonl> --out <dir>
"""

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from trainium_rl.eval.novelty import techniques

logger = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parent
WIN = 1.01
CORE_SPLIT = "spmd_grid"
LEVER_WORDS = {
    "spmd_grid": "split the work over the logical core's two NeuronCores (program_id grid)",
    "cross_core": "share partial results across the two NeuronCores (sendrecv / core barrier) instead of recomputing",
    "dma_transpose": "do the transpose inside the DMA (dma_transpose) instead of on an engine",
    "pe_transpose": "transpose on the PE array (nc_transpose)",
    "dge_mode": "issue the DMAs through descriptor generation (dge_mode)",
    "fp8": "feed the PE array fp8 operands",
    "fp8_double_row": "fp8 matmuls in the double-row PE mode",
    "engine_placement": "move work onto an engine that is idle",
    "gpsimd": "move work onto GpSimd",
    "fused_reduce": "fuse the reduction into the activation pass",
    "sequential_loop": "turn the loop into a sequential (pipelined) range",
}


def _kernel(m: dict) -> str:
    return (json.loads(m["tool_calls"][0]["function"].get("arguments") or "{}").get("kernel") or "").strip()


def real_steps(path: Path) -> list[dict]:
    """improvement steps whose target kernel is new to the conversation (re-emits taught copying)"""
    out = []
    for r in map(json.loads, open(path, encoding="utf8")):
        conv = r["prompt"]
        prior = {_kernel(m) for m in conv[:-1] if m["role"] == "assistant" and m.get("tool_calls")
                 and m["tool_calls"][0]["function"]["name"] in ("run_kernel", "submit_kernel")}
        if r["kind"] == "step" and _kernel(conv[-1]) not in prior:
            out.append({**r, "origin": "real", "kernel_key": _kernel(conv[-1])})
    return out


def diagnosis(task: dict, start_ns: float, adds: list[str]) -> str:
    """the start's standing against the chip's floor terms and the lever chosen, from the task's own numbers"""
    limit = max(task["physical_floor_ns"], task.get("compute_floor_ns") or 0.0)
    terms = sorted(task["floor_terms_ns"].items(), key=lambda kv: -kv[1])
    lever = "; ".join(LEVER_WORDS[a] for a in adds if a in LEVER_WORDS) or "retune the tiling and loop order"
    return (f"The starting kernel takes {start_ns / 1e3:.1f} us; the physical limit is {limit / 1e3:.1f} us, so it runs at "
            f"{100 * limit / start_ns:.1f}% of it. Floor terms: "
            + ", ".join(f"{k} {v / 1e3:.1f} us" for k, v in terms)
            + f"; {terms[0][0]} binds. The gap to the limit is the schedule, not the floor. Lever: {lever}.")


def transplant_rows(results: Path, system: dict, tools: list) -> list[dict]:
    rows = {r["task_id"]: r for r in map(json.loads, open(DATA / "train" / "train.jsonl", encoding="utf8"))}
    split_rows = {r["task_id"]: r for r in map(json.loads, open(DATA / "train_split" / "train_split.jsonl", encoding="utf8"))}
    out = []
    for res in map(json.loads, open(results, encoding="utf8")):
        if not res.get("correct") or res.get("unscored") or not res.get("pred_ns"):
            continue
        for kind, row in (("template", rows[res["sibling"]]), ("split", split_rows.get(res["sibling"]))):
            if row is None:
                continue
            task = json.loads(row["answer"])
            if task["split"] != "train" or task["family"] == "b3":
                raise ValueError(f"{task['id']}: a transplant must land on a train task outside the held-out families")
            if float(task["template_ns"]) / float(res["pred_ns"]) < WIN:
                continue
            adds = sorted(techniques(res["kernel"]) - techniques(task["template"]))
            call = {"id": f"call-transplant-{len(out)}", "type": "function", "index": 0,
                    "function": {"name": "run_kernel", "arguments": json.dumps({"kernel": res["kernel"]})}}
            out.append({"prompt": [system, {"role": "user", "content": row["prompt"]},
                                   {"role": "assistant", "content": diagnosis(task, float(task["template_ns"]), adds),
                                    "tool_calls": [call]}],
                        "tools": tools, "task_id": task["id"], "kind": f"transplant_{kind}", "adds": adds,
                        "speedup": float(task["template_ns"]) / float(res["pred_ns"]), "source": res["source"],
                        "origin": "transplant", "kernel_key": res["kernel"].strip()})
    return out


def _levers(r: dict) -> set[str]:
    return set(r["adds"]) - {CORE_SPLIT}


def cap(rows: list[dict], core_only: float, per_lever: float, per_kernel: int) -> list[dict]:
    """at most ``per_kernel`` transplant rows per kernel (core-split starts first: the missing skill), then transplants
    dropped (slowest first) while a lever is in more than ``per_lever`` of the rows, then core-split-only rows (real
    ones, slowest first) above ``core_only``"""
    seen: Counter = Counter()
    kept = []
    for r in sorted(rows, key=lambda r: (r["origin"] != "transplant" or r["kind"] != "transplant_split", -r["speedup"])):
        if r["origin"] == "transplant":
            if seen[r["kernel_key"]] >= per_kernel:
                continue
            seen[r["kernel_key"]] += 1
        kept.append(r)
    while True:
        share = Counter(lever for r in kept for lever in _levers(r))
        over = [lever for lever, n in share.most_common() if n > per_lever * len(kept)]
        drop = next((r for lever in over for r in sorted(kept, key=lambda r: r["speedup"])
                     if r["origin"] == "transplant" and lever in _levers(r)), None)
        if drop is None:
            break
        kept.remove(drop)
    for r in sorted((r for r in kept if not _levers(r)), key=lambda r: r["speedup"]):
        if sum(not _levers(x) for x in kept) <= core_only * len(kept):
            break
        kept.remove(r)
    return kept


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", required=True, help="improvement rows (sft_rows --improvement-only, uncapped)")
    ap.add_argument("--transplants", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--core-only", type=float, default=0.15)
    ap.add_argument("--per-lever", type=float, default=0.25)
    ap.add_argument("--per-kernel", type=int, default=3)
    a = ap.parse_args()
    real = real_steps(Path(a.steps))
    system = next(m for m in real[0]["prompt"] if m["role"] == "system")
    rows = cap(real + transplant_rows(Path(a.transplants), system, real[0]["tools"]), a.core_only, a.per_lever, a.per_kernel)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "kernel_key"}) + "\n")
    by = defaultdict(int)
    for r in rows:
        by[r["kind"]] += 1
    share = Counter(lever for r in rows for lever in _levers(r))
    logger.info("%d rows over %d tasks: %s; core-split-only %d; levers: %s", len(rows), len({r["task_id"] for r in rows}),
                dict(by), sum(not _levers(r) for r in rows), dict(share.most_common()))


if __name__ == "__main__":
    main()
