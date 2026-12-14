"""STaR rationalization (Zelikman et al. 2022) for transplanted lever kernels: the served base model sees the task and a
hint block holding a chip-verified kernel for it, and writes its own reasoning toward that kernel; the training row is
the task prompt WITHOUT the hint -> that reasoning + run_kernel(kernel), so the analysis is in the model's own voice
(SFT_4's synthesized analyses, in a foreign voice, broke code generation). Rationales that mention the hint are dropped.

python -m trainium_rl.data.rationalize --transplants <results.jsonl> --steps <improvement rows.jsonl> --base_url <url>
    --out <rows.jsonl>
"""

import argparse
import json
import logging
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from trainium_rl.eval.novelty import techniques

logger = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parent
WIN = 1.01
HINT = ("\n\n[REFERENCE] A kernel for this task follows, verified on the chip: correct on every hidden case, {ns:.1f} us "
        "against the starting kernel's {start:.1f} us. Work out, from the task, the hardware and the starting kernel, why "
        "a kernel like it is faster: diagnose what limits the starting kernel and decide the change. Reason as you would "
        "if you had found it yourself; never mention this reference.\n```python\n{kernel}\n```\n[/REFERENCE]")
# the hint's own phrasings only: "reference" alone is the task's PyTorch reference, "given the shapes" is plain reasoning
LEAK = re.compile(r"\[/?REFERENCE\]|reference kernel|the reference (?:above|below|shows|uses|does)|"
                  r"(?:given|provided|verified|supplied) (?:kernel|solution|implementation)|verified on the chip|"
                  r"kernel (?:above|below)|\bhint\b", re.IGNORECASE)
MIN_CHARS = 200


def _post(url: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def raw_rationale(base_url: str, model: str, system: dict, tools: list, prompt: str, kernel: str, ns: float,
                  start: float, effort: str, max_tokens: int) -> str:
    """the served model's reasoning with the hint in its prompt (harmony's channel name stripped); "" when the reply hit
    ``max_tokens`` (a reasoning cut mid-thought never trains)"""
    msgs = [system, {"role": "user", "content": prompt + HINT.format(ns=ns / 1e3, start=start / 1e3, kernel=kernel)}]
    out = _post(f"{base_url}/chat/completions", {"model": model, "messages": msgs, "tools": tools,
                                                  "max_tokens": max_tokens, "temperature": 0.7, "reasoning_effort": effort},
                timeout=1800.0)
    if out["choices"][0].get("finish_reason") == "length":
        return ""
    msg = out["choices"][0]["message"]
    text = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    return text.removeprefix("analysis").strip()  # the parser keeps harmony's channel name; stored rows never have it


def rejected(text: str, kernel: str, ns: float, start: float, max_chars: int) -> str | None:
    """why a rationale cannot train (it leaks the hint: its phrasing, its two times, five or more of the kernel's lines;
    or its length is out of range), or None"""
    times = (f"{ns / 1e3:.1f} us", f"{start / 1e3:.1f} us", f"{ns / 1e3:.1f}us", f"{start / 1e3:.1f}us")
    lines = {ln.strip() for ln in kernel.splitlines() if len(ln.strip()) > 20}
    copied = sum(ln.strip() in lines for ln in text.splitlines())
    if not MIN_CHARS <= len(text) <= max_chars:
        return "length"
    if LEAK.search(text):
        return "hint phrasing"
    if any(t in text for t in times):
        return "hint times"
    return "copied kernel lines" if copied >= 5 else None


def _call_kernel(row: dict) -> str:
    return json.loads(row["prompt"][-1]["tool_calls"][0]["function"]["arguments"])["kernel"].strip()


def jobs(results: Path) -> list[dict]:
    """each verified transplant on each start it beats: the sibling's template row and, where faster, its core-split row"""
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
            if float(task["template_ns"]) / float(res["pred_ns"]) >= WIN:
                out.append({"row": row, "task": task, "kind": kind, "kernel": res["kernel"], "ns": float(res["pred_ns"]),
                            "source": res["source"]})
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--transplants", nargs="+", required=True)
    ap.add_argument("--steps", required=True, help="improvement rows: their system prompt and tool schema are reused")
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", default="policy")  # the served alias (trainium_rl/modal/app.py)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--effort", default="medium", help="gpt-oss reasoning effort (the rollout's)")
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--max-chars", type=int, default=0, help="length cap (0: the real analyses' 95th percentile)")
    ap.add_argument("--skip", default=None, help="rows already kept (a rationalized.jsonl): their jobs are not rerun")
    a = ap.parse_args()
    steps = [json.loads(line) for line in open(a.steps, encoding="utf8")]
    first = steps[0]
    system = next(m for m in first["prompt"] if m["role"] == "system")
    lengths = sorted(len(r["prompt"][-1]["content"] or "") for r in steps)
    max_chars = a.max_chars or lengths[int(0.95 * (len(lengths) - 1))]  # default: the real analyses' 95th percentile
    todo = [j for path in a.transplants for j in jobs(Path(path))]
    if a.skip:
        done = {(r["task_id"], r["kind"].removeprefix("rationalized_"), _call_kernel(r)) for r in map(json.loads, open(a.skip, encoding="utf8"))}
        todo = [j for j in todo if (j["task"]["id"], j["kind"], j["kernel"].strip()) not in done]

    raw_path = Path(a.out).with_suffix(".raw.jsonl")
    cache = {}
    if raw_path.exists():  # a rerun reuses every rationale already generated
        for r in map(json.loads, open(raw_path, encoding="utf8")):
            cache[(r["task_id"], r["kind"], r["kernel"])] = r["text"]

    def one(j):
        key = (j["task"]["id"], j["kind"], j["kernel"])
        if key in cache:
            return j, cache[key], False
        try:
            return j, raw_rationale(a.base_url, a.model, system, first["tools"], j["row"]["prompt"], j["kernel"], j["ns"],
                                    float(j["task"]["template_ns"]), a.effort, a.max_tokens), True
        except Exception as e:  # a failed request drops that row; the counts below report it
            logger.warning("%s %s: %s", j["task"]["id"], j["kind"], e)
            return j, None, False

    reasons: Counter = Counter()
    kept = 0
    with ThreadPoolExecutor(a.workers) as pool, open(a.out, "w", encoding="utf8") as f, open(raw_path, "a", encoding="utf8") as raw:
        for n, fut in enumerate(as_completed([pool.submit(one, j) for j in todo]), 1):
            j, text, fresh = fut.result()
            if text is None:
                reasons["request failed"] += 1
                continue
            if fresh:
                raw.write(json.dumps({"task_id": j["task"]["id"], "kind": j["kind"], "kernel": j["kernel"], "text": text}) + "\n")
                raw.flush()
            why = rejected(text, j["kernel"], j["ns"], float(j["task"]["template_ns"]), max_chars)
            if why:
                reasons[why] += 1
                continue
            call = {"id": f"call-rationalized-{kept}", "type": "function", "index": 0,
                    "function": {"name": "run_kernel", "arguments": json.dumps({"kernel": j["kernel"]})}}
            f.write(json.dumps({"prompt": [system, {"role": "user", "content": j["row"]["prompt"]},
                                           {"role": "assistant", "content": text, "tool_calls": [call]}],
                                "tools": first["tools"], "task_id": j["task"]["id"], "kind": f"rationalized_{j['kind']}",
                                "adds": sorted(techniques(j["kernel"]) - techniques(j["task"]["template"])),
                                "speedup": float(j["task"]["template_ns"]) / j["ns"], "source": j["source"]}) + "\n")
            f.flush()
            kept += 1
            if n % 20 == 0:
                logger.info("%d/%d done: kept %d, rejected %s", n, len(todo), kept, dict(reasons))
    logger.info("rationalized %d rows of %d; rejected %s", kept, len(todo), dict(reasons))


if __name__ == "__main__":
    main()
