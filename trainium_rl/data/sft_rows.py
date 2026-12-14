"""Expert-iteration SFT rows from graded nki_kernel trajectories (Halo eval_env `--save_trajectories` files).

Per task, the correct episodes faster than the task's starting kernel, up to `--per-task`, fastest first (they carry the
speed priors: what fast looks like on the chip); a task with only slower correct episodes keeps at most `--slow-per-task`
(correctness and the tool loop, without slow rewrites dominating the data). The starting kernel handed back (timed within
COPY_RTOL of it) is never kept: it teaches resubmitting the template. Ties go to fewer completion tokens. Each of their tool-call turns becomes one row ending at that turn. Trained with
`assistant_message_template: <|start|>assistant` and `train_on_last_assistant_only`, a row puts loss on exactly that
turn's analysis and call, never on tool output or earlier turns (checked against Halo's collator on gpt-oss-harmony).

python -m trainium_rl.data.sft_rows --trajectories a.jsonl b.jsonl --out <dir> [--per-task 4] [--slow-per-task 1]
"""

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path

from halo.log import configure_cli_logging
from trainium_rl.data.directed import BRIEF_CLOSE, BRIEF_OPEN
from trainium_rl.eval.novelty import NEW_STRUCTURE, structure_ratio, techniques

logger = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parent
# the turns a row puts loss on by default: the kernel decisions (a draft run, the submission); docs lookups stay in the
# context as history (a teacher's lookups outnumber its kernel turns about four to one)
KERNEL_TOOLS = ("run_kernel", "submit_kernel")
COPY_RTOL = 1e-3  # the chip is deterministic: the starting kernel back times within this of template_ns
REFUSED_CALL = "Not executed:"  # Halo's answer to a call past the tool's budget (NativeTool.budget_exhausted_message)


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
    """the episode's objective, 0 when it is incorrect"""
    grade = (ep.get("info") or {}).get("grade") or {}
    return float(grade.get("objective") or 0.0) if grade.get("correct") else 0.0


def speedup_over_start(ep: dict, template_ns: dict[str, float]) -> float:
    """the starting kernel's time over this episode's (the grade's own `speedup` is over the expert where a task has one)"""
    pred = ((ep.get("info") or {}).get("grade") or {}).get("pred_ns")
    start = template_ns.get(str(ep.get("id")))
    return float(start) / float(pred) if pred and start else 0.0


def _clean(m: dict) -> dict:
    m = {k: v for k, v in m.items() if k in ("role", "content", "name", "tool_calls", "tool_call_id")}
    if isinstance(m.get("tool_calls"), str):
        raise ValueError("tool_calls must be a list of calls, got a string: the trajectory file was re-serialized")
    return m


def sequential_calls(messages: list[dict], reasoning: dict[str, str]) -> tuple[list[dict], dict[str, str]]:
    """A turn with several tool calls (a teacher's parallel calls) as consecutive single-call turns, each followed by its
    own tool result (matched by tool_call_id): harmony renders one call per assistant message, as gpt-oss acts. The
    turn's content stays on the first; its reasoning goes to every one, so a row ending at any of its calls trains that
    call with the reasoning behind it. Returns the messages and the reasoning keyed by their new indices."""
    results = {m["tool_call_id"]: m for m in messages if m["role"] == "tool" and m.get("tool_call_id")}
    moved: set[str] = set()
    out: list[dict] = []
    new_reasoning: dict[str, str] = {}
    for i, m in enumerate(messages):
        if m["role"] == "tool" and m.get("tool_call_id") in moved:
            continue
        calls = m.get("tool_calls") or []
        if m["role"] != "assistant" or len(calls) < 2:
            if str(i) in reasoning:
                new_reasoning[str(len(out))] = reasoning[str(i)]
            out.append(m)
            continue
        missing = [c.get("id") for c in calls if c.get("id") not in results]
        if missing:
            raise ValueError(f"a parallel call has no tool result to pair it with: {missing[:3]}")
        for k, call in enumerate(calls):
            if str(i) in reasoning:
                new_reasoning[str(len(out))] = reasoning[str(i)]
            out.append({**m, "content": m.get("content") if k == 0 else "", "tool_calls": [call]})
            out.append(results[call["id"]])
            moved.add(call["id"])
    return out, new_reasoning


BRIEF = re.compile(r"\s*" + re.escape(BRIEF_OPEN) + r".*?" + re.escape(BRIEF_CLOSE), re.DOTALL)


def strip_brief(m: dict) -> dict:
    """a directed episode's user turn without its diagnosis brief: the trace keeps the model's own reasoning, not the hint"""
    if m.get("role") == "user" and isinstance(m.get("content"), str) and BRIEF_OPEN in m["content"]:
        return {**m, "content": BRIEF.sub("", m["content"])}
    return m


def turn_rows(ep: dict) -> list[list[dict]]:
    """One conversation per tool-call turn, ending at that turn (parallel calls made sequential first). The harmony
    template renders a tool-call turn's analysis channel from its `content`, so the last turn carries its reasoning
    there; earlier turns keep the content the engine was sent, which is how the served model saw them."""
    messages, reasoning = sequential_calls([strip_brief(_clean(m)) for m in ep["messages"]],
                                           (ep.get("info") or {}).get("reasoning_by_message") or {})
    rows = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        result = messages[i + 1] if i + 1 < len(messages) else {}
        if result.get("role") == "tool" and str(result.get("content") or "").startswith(REFUSED_CALL):
            continue  # a call past the task's budget never ran: not a decision to train
        last = {**m, "content": reasoning.get(str(i)) or m.get("content") or ""}
        rows.append([*messages[:i], last])
    return rows


IMPROVE = 1.01  # a step must beat the best kernel in context by this factor (below it is the chip's copy band)
LATENCY = re.compile(r"Trainium2 latency ([0-9.]+) us")
BROKEN = ("FAIL shape=", "UNDEFINED BEHAVIOUR", "WRONG on the compiled program", "REJECTED", "compile FAILED",
          "latency: not available")


def _kernel_of(m: dict) -> str:
    return (json.loads(m["tool_calls"][0]["function"].get("arguments") or "{}").get("kernel") or "").strip()


def improvement_rows(ep: dict, start_ns: float, template: str) -> list[tuple[list[dict], dict]]:
    """The episode's improvement steps: each kernel turn faster than the best kernel already in context (the starting
    kernel first) by IMPROVE, one row ending at it, plus the submission of that best kernel. A draft counts only when the
    same kernel was then graded correct on every hidden case (a draft is checked on the visible case alone); a submission
    by its own grade. Each row's info: kind (step / submit_best), the techniques it adds over the kernel it beats, ns."""
    grade = (ep.get("info") or {}).get("grade") or {}
    sub = submitted_kernel(ep).strip()
    sub_ok = bool(grade.get("correct")) and not grade.get("unscored") and bool(grade.get("pred_ns"))
    messages, reasoning = sequential_calls([strip_brief(_clean(m)) for m in ep["messages"]],
                                           (ep.get("info") or {}).get("reasoning_by_message") or {})
    best_ns, best_kernel, rows = start_ns, template.strip(), []
    for i, m in enumerate(messages):
        calls = m.get("tool_calls") or []
        if m["role"] != "assistant" or not calls or calls[0]["function"]["name"] not in KERNEL_TOOLS:
            continue
        result = messages[i + 1] if i + 1 < len(messages) else {}
        text = str(result.get("content") or "")
        if result.get("role") == "tool" and text.startswith(REFUSED_CALL):
            continue
        kernel, name = _kernel_of(m), calls[0]["function"]["name"]
        if name == "run_kernel":
            lat = LATENCY.search(text)
            ns = float(lat.group(1)) * 1e3 if lat and not any(b in text for b in BROKEN) and sub_ok and kernel == sub else None
        else:
            ns = float(grade["pred_ns"]) if sub_ok else None
        last = {**m, "content": reasoning.get(str(i)) or m.get("content") or ""}
        if ns and best_ns / ns >= IMPROVE:
            rows.append(([*messages[:i], last], {"kind": "step", "ns": ns, "speedup": best_ns / ns,
                                                 "adds": sorted(techniques(kernel) - techniques(best_kernel))}))
            best_ns, best_kernel = ns, kernel
        elif name == "submit_kernel" and ns and kernel == best_kernel and best_ns < start_ns / IMPROVE:
            rows.append(([*messages[:i], last], {"kind": "submit_best", "ns": ns, "speedup": 1.0, "adds": []}))
    return rows


def _completion_tokens(ep: dict) -> int:
    return int((ep.get("stats") or {}).get("completion_tokens") or 0)


def submitted_kernel(ep: dict) -> str:
    return next((json.loads(c["function"]["arguments"] or "{}").get("kernel") or ""
                 for m in reversed(ep.get("messages") or []) for c in (m.get("tool_calls") or [])
                 if c["function"]["name"] == "submit_kernel"), "")


def _technique_key(ep: dict, template: str) -> tuple[frozenset, bool]:
    """the techniques the kernel adds over its template, and whether its structure is new"""
    src = submitted_kernel(ep)
    return frozenset(techniques(src) - techniques(template)), structure_ratio(src, template) < NEW_STRUCTURE


def _diverse(fast: list[dict], template: str, per_task: int) -> list[dict]:
    """the fastest kernel of each distinct technique set (new structures first), then the fastest of the rest"""
    firsts: dict[frozenset, dict] = {}
    for ep in sorted(fast, key=lambda e: not _technique_key(e, template)[1]):  # stable: new structures, then speed
        firsts.setdefault(_technique_key(ep, template)[0], ep)
    picked = list(firsts.values())[:per_task]
    return picked + [e for e in fast if e not in picked][:per_task - len(picked)]


def _cap_core_only(kept: list[dict], templates: dict[str, str], cap: float) -> list[dict]:
    """drops the slowest kernels that add only the two-core split until they are at most ``cap`` of the set, never a
    task's last kernel"""
    def core_only(ep):
        return _technique_key(ep, templates[str(ep["id"])])[0] <= {"spmd_grid"}

    per_task = defaultdict(int)
    for ep in kept:
        per_task[str(ep["id"])] += 1
    out = list(kept)
    for ep in sorted((e for e in kept if core_only(e)), key=_objective):
        if sum(core_only(e) for e in out) <= cap * len(out):
            break
        if per_task[str(ep["id"])] > 1:
            out.remove(ep)
            per_task[str(ep["id"])] -= 1
    return out


def select_top(episodes: list[dict], template_ns: dict[str, float], per_task: int, slow_per_task: int,
               templates: dict[str, str] | None = None, core_only_cap: float | None = None) -> list[dict]:
    """per task: its correct episodes faster than the starting kernel, up to ``per_task``; with none, at most
    ``slow_per_task`` slower ones. Best objective (fastest) first, the shorter of equal ones first. With ``templates``,
    the faster ones are chosen for distinct techniques first (_diverse) and the kernels adding only the two-core split
    are capped at ``core_only_cap`` of the set."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        if _objective(ep) > 0.0:
            by_task[str(ep.get("id") or ep.get("index"))].append(ep)
    kept = []
    for eps in by_task.values():
        ranked = sorted(eps, key=lambda e: (-_objective(e), _completion_tokens(e)))
        ranked = [e for e in ranked if abs(speedup_over_start(e, template_ns) - 1.0) >= COPY_RTOL]
        fast = [e for e in ranked if speedup_over_start(e, template_ns) > 1.0]
        if fast and templates:
            kept += _diverse(fast, templates[str(fast[0]["id"])], per_task)
        else:
            kept += fast[:per_task] if fast else ranked[:slow_per_task]
    return _cap_core_only(kept, templates, core_only_cap) if templates and core_only_cap is not None else kept


def write_improvement_rows(episodes: list[dict], tools: list, tasks: dict[str, dict], out: Path, per_task: int,
                           core_only_cap: float | None) -> list[dict]:
    """improvement_rows over the train tasks' episodes into out/train.jsonl; returns the rows' info (logged by lever)"""
    by_task: dict[str, list[tuple[list[dict], dict, dict]]] = defaultdict(list)
    for ep in episodes:
        t = tasks.get(str(ep.get("id")))
        if t is None:
            continue
        steps = improvement_rows(ep, float(t["template_ns"]), t["template"])
        if steps:
            by_task[t["id"]].append((ep, steps))
    rows = []
    for tid, eps in by_task.items():
        eps.sort(key=lambda e: min(info["ns"] for _, info in e[1]))  # the episode reaching the fastest kernel first
        for ep, steps in eps[:per_task]:
            rows += [(tid, ep, conv, info) for conv, info in steps]
    def core_only(r):
        return r[3]["kind"] == "step" and set(r[3]["adds"]) == {"spmd_grid"}
    if core_only_cap is not None:
        for r in sorted((r for r in rows if core_only(r)), key=lambda r: r[3]["speedup"]):
            if sum(map(core_only, rows)) <= core_only_cap * sum(r[3]["kind"] == "step" for r in rows):
                break
            rows = [x for x in rows if x[1] is not r[1]]  # the whole episode goes: its later steps build on this one
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf8") as f:
        for tid, ep, conv, info in rows:
            f.write(json.dumps({"prompt": conv, "tools": tools, "task_id": tid, "kind": info["kind"],
                                "adds": info["adds"], "speedup": info["speedup"], "source": Path(ep["source"]).name}) + "\n")
    steps = [r[3] for r in rows if r[3]["kind"] == "step"]
    levers = defaultdict(int)
    for info in steps:
        levers[",".join(info["adds"]) or "(retune: no new technique)"] += 1
    logger.info("improvement rows: %d steps + %d submit-best over %d tasks; core-split-only steps %d (%.0f%%); by lever: %s",
                len(steps), len(rows) - len(steps), len({r[0] for r in rows}), sum(map(core_only, rows)),
                100 * sum(map(core_only, rows)) / max(1, len(steps)), dict(sorted(levers.items(), key=lambda kv: -kv[1])))
    return [r[3] for r in rows]


def train_tasks(hold_out: set[str]) -> dict[str, dict]:
    """the train split's tasks outside the held-out families, id -> task: dev, eval and held-out tasks are the probe and
    the judged eval, never cold-start data"""
    with open(DATA / "train" / "train.jsonl", encoding="utf8") as f:
        tasks = [json.loads(json.loads(line)["answer"]) for line in f]
    return {t["id"]: t for t in tasks if t["family"] not in hold_out}


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=4, help="correct episodes faster than the starting kernel kept per task")
    ap.add_argument("--slow-per-task", type=int, default=1, help="slower correct episodes kept for a task with no faster one")
    ap.add_argument("--hold_out", nargs="*", default=["b3"], help="families kept out of training (as build_rl_dataset)")
    ap.add_argument("--core-only-cap", type=float, default=None,
                    help="choose faster kernels for distinct techniques, the two-core-split-only ones at most this share")
    ap.add_argument("--loss-turns", choices=("kernel", "all"), default="kernel",
                    help="kernel: rows only for run_kernel / submit_kernel turns; all: every tool-call turn")
    ap.add_argument("--improvement-only", action="store_true",
                    help="rows only for improvement steps (improvement_rows) from every episode, at most --per-task "
                         "episodes per task (fastest first), steps adding only the two-core split capped by --core-only-cap")
    a = ap.parse_args()
    episodes, tools = _read(a.trajectories)
    if a.improvement_only:
        write_improvement_rows(episodes, tools, train_tasks(set(a.hold_out)), Path(a.out), a.per_task, a.core_only_cap)
        return
    tasks = train_tasks(set(a.hold_out))
    template_ns = {i: float(t["template_ns"]) for i, t in tasks.items()}
    episodes = [ep for ep in episodes if str(ep.get("id")) in template_ns]
    templates = {i: t["template"] for i, t in tasks.items()} if a.core_only_cap is not None else None
    best = select_top(episodes, template_ns, a.per_task, a.slow_per_task, templates, a.core_only_cap)
    n_fast = sum(speedup_over_start(ep, template_ns) > 1.0 + COPY_RTOL for ep in best)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(out / "train.jsonl", "w", encoding="utf8") as f:
        for ep in best:
            for conv in turn_rows(ep):
                if a.loss_turns == "kernel" and conv[-1]["tool_calls"][0]["function"]["name"] not in KERNEL_TOOLS:
                    continue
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
        "%d episodes -> %d kept over %d tasks (%d faster than the starting kernel, <= %d per task; slower <= %d) "
        "-> %d turn rows in %s",
        len(episodes),
        len(best),
        len({str(ep.get("id")) for ep in best}),
        n_fast,
        a.per_task,
        a.slow_per_task,
        n_rows,
        out / "train.jsonl",
    )


if __name__ == "__main__":
    main()
