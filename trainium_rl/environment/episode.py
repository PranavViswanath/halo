"""One kernel-writing episode against any OpenAI-compatible chat endpoint: the model reads docs, runs drafts on the
visible case (simulator + compiler feedback) and submits once; the submission is graded on every case.

Two task modes: "write" (only the PyTorch reference) and "optimize" (the naive NKI kernel is given as a correct
starting point to speed up).
"""

import json
import time

from trainium_rl.environment.api_card import CONTRACT, HARDWARE, SECTIONS, docs
from trainium_rl.grader.grade import grade
from trainium_rl.tasks.families import FAMILIES

MAX_TURNS = 8
MAX_FEEDBACK_CHARS = 1800

TOOLS = [
    {"type": "function", "function": {
        "name": "docs", "description": f"Read an NKI API section. Topics: {', '.join(SECTIONS)}.",
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "run", "description": "Simulate a kernel on the example inputs and compile it: returns correctness, "
                                      "error messages, and the compiler's predicted latency in ns. Does not end the task.",
        "parameters": {"type": "object", "properties": {"kernel": {"type": "string", "description": "full source"}},
                       "required": ["kernel"]}}},
    {"type": "function", "function": {
        "name": "submit", "description": "Submit the final kernel. Graded on hidden shapes and value ranges. Ends the task.",
        "parameters": {"type": "object", "properties": {"kernel": {"type": "string", "description": "full source"}},
                       "required": ["kernel"]}}},
]


def system_prompt() -> str:
    return f"{CONTRACT}\n\n{HARDWARE}\n\nTools: docs(topic), run(kernel), submit(kernel). Run drafts before submitting."


def user_prompt(task: dict, mode: str) -> str:
    fam = FAMILIES[task["family"]]
    shapes = fam.shapes(task["cases"][0]["dims"])
    sig = ", ".join(f"{n}: {list(shapes[n])} {task['dtype']}" for n in task["inputs"])
    text = (f"Implement this PyTorch function as an NKI kernel.\n\n```python\n{task['torch_src']}```\n\n"
            f"Example inputs: {sig}.\n")
    if mode == "optimize":
        text += (f"\nThis NKI kernel is correct but slow (predicted latency is the baseline). Make it faster while "
                 f"keeping it correct on all shapes:\n\n```python\n{task['template'].strip()}\n```\n")
    return text


def _feedback(r: dict) -> str:
    if r.get("stage") == "lint":
        return f"REJECTED: {r['error']}"
    parts = []
    for c in r.get("cases", []):
        parts.append(f"{'PASS' if c.get('ok') else 'FAIL'} shape={c['shape']}"
                     + (f" max_rel_err={c['relerr']:.2e}" if "relerr" in c else "")
                     + (f" error: {c['error']}" if c.get("error") else ""))
    if r.get("error"):
        parts.append(f"error: {r['error']}")
    if r.get("compiled"):
        parts.append(f"compiled: predicted latency {r['pred_ns']:.0f} ns"
                     + (f" (naive baseline {r['naive_ns']:.0f} ns)" if r.get("naive_ns") else "")
                     + f"; engine utilization {r.get('util')}")
    elif r.get("compile_error"):
        parts.append(f"compile FAILED: {r['compile_error']}")
    return "\n".join(parts)[:MAX_FEEDBACK_CHARS]


def run_episode(client, model: str, task: dict, mode: str = "write", extra_body: dict | None = None,
                max_turns: int = MAX_TURNS) -> dict:
    """Returns {"messages", "grade" (of the submission, or None), "turns", "runs", "seconds", "end"}."""
    messages = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": user_prompt(task, mode)}]
    t0, runs, final = time.time(), 0, None
    end = "max_turns"
    for turn in range(max_turns):
        try:
            resp = client.chat.completions.create(model=model, messages=messages, tools=TOOLS,
                                                  extra_body=extra_body or {}, max_tokens=16000)
        except Exception as e:  # noqa: BLE001 - provider errors end the episode, recorded
            end = f"api_error: {type(e).__name__}: {str(e)[:300]}"
            break
        msg = resp.choices[0].message
        entry = {"role": "assistant", "content": msg.content or ""}
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        if reasoning:
            entry["reasoning"] = reasoning
        calls = msg.tool_calls or []
        if calls:
            entry["tool_calls"] = [{"id": c.id, "type": "function",
                                    "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                   for c in calls]
        messages.append(entry)
        if not calls:
            messages.append({"role": "user", "content": "Use the tools: run a draft or submit your kernel."})
            continue
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            name = c.function.name
            if name == "docs":
                out = docs(str(args.get("topic", "")))
            elif name in ("run", "submit") and isinstance(args.get("kernel"), str):
                if name == "run":
                    runs += 1
                    out = _feedback(grade(task, args["kernel"], mode="run"))
                else:
                    final = grade(task, args["kernel"], mode="submit")
                    final["kernel"] = args["kernel"]
                    out = "submitted"
            else:
                out = f"unknown tool or missing argument: {name}({list(args)})"
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
            if final is not None:
                break
        if final is not None:
            end = "submitted"
            break
    return {"messages": messages, "grade": final, "turns": turn + 1, "runs": runs,
            "seconds": round(time.time() - t0, 1), "end": end}
