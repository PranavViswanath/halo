"""Expert-iteration SFT rows from graded nki_kernel trajectories (Halo eval_env `--save_trajectories` files).

Per task, the correct episode with the highest objective (the fraction of the physical limit) is kept when it is at least
`--min-speedup` times as fast as the task's baseline (best-of-n by reward, so selection pushes speed as well as
correctness). Each of its tool-call turns becomes one row ending at that turn. Trained with
`assistant_message_template: <|start|>assistant` and `train_on_last_assistant_only`, a row puts loss on exactly that
turn's analysis and call, never on tool output or earlier turns (checked against Halo's collator on gpt-oss-harmony).

python -m trainium_rl.data.sft_rows --trajectories a.jsonl b.jsonl --out <dir> [--min-speedup 1.0]
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)


def _read(paths: list[str]) -> tuple[list[dict], list[dict]]:
    episodes, tools = [], None
    for path in paths:
        with open(path, encoding="utf8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("type") == "meta":
                    tools = tools or rec.get("tools")
                else:
                    rec["source"] = path
                    episodes.append(rec)
    return episodes, tools or []


def _objective(ep: dict) -> float:
    """0 for an incorrect episode, and for one with a multi-call turn: the harmony template renders one call per
    assistant message, so its tool results would render against the wrong call."""
    grade = (ep.get("info") or {}).get("grade") or {}
    if any(len(m.get("tool_calls") or []) > 1 for m in ep["messages"]):
        return 0.0
    return float(grade.get("objective") or 0.0) if grade.get("correct") else 0.0


def _speedup(ep: dict) -> float:
    return float(((ep.get("info") or {}).get("grade") or {}).get("speedup") or 0.0)


def _clean(m: dict) -> dict:
    m = {k: v for k, v in m.items() if k in ("role", "content", "name", "tool_calls", "tool_call_id")}
    if isinstance(m.get("tool_calls"), str):
        raise ValueError("tool_calls must be a list of calls, got a string: the trajectory file was re-serialized")
    return m


def turn_rows(ep: dict) -> list[list[dict]]:
    """One conversation per tool-call turn, ending at that turn. The harmony template renders a tool-call turn's
    analysis channel from its `content`, so the last turn carries its reasoning there; earlier turns keep the content
    the engine was sent, which is how the served model saw them."""
    messages = [_clean(m) for m in ep["messages"]]
    reasoning = (ep.get("info") or {}).get("reasoning_by_message") or {}
    rows = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        last = {**m, "content": reasoning.get(str(i)) or m.get("content") or ""}
        rows.append([*messages[:i], last])
    return rows


def select_best(episodes: list[dict], min_speedup: float) -> list[dict]:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        by_task[str(ep.get("id") or ep.get("index"))].append(ep)
    best = []
    for eps in by_task.values():
        top = max(eps, key=_objective)
        if _objective(top) > 0.0 and _speedup(top) >= min_speedup:
            best.append(top)
    return best


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-speedup", type=float, default=1.0, help="over the task's baseline kernel")
    a = ap.parse_args()
    episodes, tools = _read(a.trajectories)
    best = select_best(episodes, a.min_speedup)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(out / "train.jsonl", "w", encoding="utf8") as f:
        for ep in best:
            for conv in turn_rows(ep):
                f.write(
                    json.dumps(
                        {
                            "prompt": conv,
                            "tools": tools,
                            "task_id": str(ep.get("id")),
                            "objective": _objective(ep),
                            "source": Path(ep["source"]).name,
                        }
                    )
                    + "\n"
                )
                n_rows += 1
    logger.info(
        "%d episodes -> %d tasks kept (correct, speedup >= %.2f) -> %d turn rows in %s",
        len(episodes),
        len(best),
        a.min_speedup,
        n_rows,
        out / "train.jsonl",
    )


if __name__ == "__main__":
    main()
