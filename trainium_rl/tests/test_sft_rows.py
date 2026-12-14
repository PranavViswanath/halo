"""Cold-start rows: per train task (outside the held-out families), the correct kernels faster than the starting kernel,
a few and fastest first; a task with only slower correct kernels keeps at most one."""

import json

import pytest

from trainium_rl.data import sft_rows
from trainium_rl.data.sft_rows import select_top, train_tasks

pytestmark = pytest.mark.cpu
START = {"t1": 1000.0, "t2": 1000.0}


def _ep(task, objective, tokens, pred_ns, correct=True):
    return {"id": task, "stats": {"completion_tokens": tokens}, "messages": [],
            "info": {"grade": {"correct": correct, "objective": objective, "pred_ns": pred_ns}}}


def test_fast_kernels_are_kept_fastest_first_and_slow_ones_only_without_them():
    eps = [_ep("t1", 0.10, 900, 900.0), _ep("t1", 0.30, 5000, 300.0), _ep("t1", 0.10, 400, 900.0),
           _ep("t1", 0.05, 100, 2000.0), _ep("t1", 0.0, 100, None, correct=False),
           _ep("t2", 0.05, 100, 2000.0), _ep("t2", 0.04, 50, 2500.0)]
    kept = select_top(eps, START, per_task=2, slow_per_task=1)
    t1 = [(e["info"]["grade"]["objective"], e["stats"]["completion_tokens"]) for e in kept if e["id"] == "t1"]
    assert t1 == [(0.30, 5000), (0.10, 400)]  # the slower-than-start kernel is not kept beside faster ones
    assert [e["info"]["grade"]["pred_ns"] for e in kept if e["id"] == "t2"] == [2000.0]


def test_the_starting_kernel_handed_back_is_never_kept_as_fast_or_slow():
    eps = [_ep("t1", 0.20, 10, 999.8), _ep("t2", 0.20, 10, 1000.0), _ep("t2", 0.10, 10, 2000.0)]
    kept = select_top(eps, START, per_task=4, slow_per_task=1)
    assert [(e["id"], e["info"]["grade"]["pred_ns"]) for e in kept] == [("t2", 2000.0)]


def test_speed_is_measured_over_the_starting_kernel_not_the_grades_expert_baseline():
    ep = _ep("t1", 0.2, 10, 500.0)
    ep["info"]["grade"]["speedup"] = 0.4  # over the expert: slower than AWS, still twice the starting kernel's speed
    assert sft_rows.speedup_over_start(ep, START) == 2.0


def test_only_train_tasks_outside_held_out_families_are_allowed(tmp_path, monkeypatch):
    (tmp_path / "train").mkdir()
    rows = [{"answer": json.dumps({"id": i, "family": f, "template_ns": 10.0})} for i, f in (("a1-x", "a1"), ("b3-y", "b3"))]
    (tmp_path / "train" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(sft_rows, "DATA", tmp_path)
    assert list(train_tasks({"b3"})) == ["a1-x"] and train_tasks({"b3"})["a1-x"]["template_ns"] == 10.0


def test_parallel_calls_become_consecutive_single_call_turns_each_followed_by_its_own_result():
    """harmony renders one call per assistant message: a teacher's two calls in one turn would otherwise render their
    results against the wrong call"""
    call = lambda i, n: {"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}}  # noqa: E731
    ep = {"messages": [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "plan", "tool_calls": [call("a", "docs"), call("b", "run_kernel")]},
        {"role": "tool", "tool_call_id": "a", "content": "doc text"},
        {"role": "tool", "tool_call_id": "b", "content": "ran"},
        {"role": "assistant", "content": "", "tool_calls": [call("c", "submit_kernel")]},
        {"role": "tool", "tool_call_id": "c", "content": "submitted"}],
        "info": {"reasoning_by_message": {"1": "think 1", "4": "think 2"}}}
    rows = sft_rows.turn_rows(ep)
    assert len(rows) == 3 and all(len(r[-1]["tool_calls"]) == 1 for r in rows)
    flat = rows[-1]
    assert [(m["role"], (m.get("tool_calls") or [{}])[0].get("id") or m.get("tool_call_id")) for m in flat[1:]] == [
        ("assistant", "a"), ("tool", "a"), ("assistant", "b"), ("tool", "b"), ("assistant", "c")]
    assert [r[-1]["content"] for r in rows] == ["think 1", "think 1", "think 2"]
    assert flat[3]["content"] == ""  # as history, a later call of the turn shows no repeated reasoning


def test_a_parallel_call_without_its_result_is_refused():
    call = {"id": "x", "type": "function", "function": {"name": "docs", "arguments": "{}"}}
    ep = {"messages": [{"role": "assistant", "content": "", "tool_calls": [call, {**call, "id": "y"}]},
                       {"role": "tool", "tool_call_id": "x", "content": "r"}], "info": {}}
    with pytest.raises(ValueError, match="no tool result"):
        sft_rows.turn_rows(ep)


def test_a_call_refused_past_its_budget_is_not_a_training_row():
    call = lambda i, n: {"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}}  # noqa: E731
    ep = {"messages": [
        {"role": "assistant", "content": "", "tool_calls": [call("a", "run_kernel"), call("b", "run_kernel")]},
        {"role": "tool", "tool_call_id": "a", "content": "ran"},
        {"role": "tool", "tool_call_id": "b", "content": "Not executed: this task's budget for run_kernel is spent."}],
        "info": {}}
    rows = sft_rows.turn_rows(ep)
    assert [r[-1]["tool_calls"][0]["id"] for r in rows] == ["a"]


def _kernel_ep(task, pred_ns, src):
    call = {"id": "s", "type": "function", "function": {"name": "submit_kernel", "arguments": json.dumps({"kernel": src})}}
    return {**_ep(task, 100.0 / pred_ns, 10, pred_ns),  # objective = limit / time, a 100 ns limit
            "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}]}


def test_the_brief_is_stripped_and_the_models_own_reasoning_kept():
    user = {"role": "user", "content": "Block: x\n\n[DIAGNOSIS BRIEF]\nStrategy to try: fuse.\n[/DIAGNOSIS BRIEF]"}
    assert sft_rows.strip_brief(user)["content"] == "Block: x"
    assert sft_rows.strip_brief({"role": "assistant", "content": "the profile is HBM-bound"})["content"] == \
        "the profile is HBM-bound"


def test_diverse_selection_keeps_a_rare_technique_over_a_faster_repeat_and_caps_the_core_split():
    template = "def k(a):\n    nl.ndarray(a)\n    nisa.dma_copy(a)\n"
    core = template + "    nl.program_id(0)\n"
    transpose = template + "    nisa.dma_transpose(a)\n"
    start = {"t1": 1000.0, "t2": 1000.0}
    eps = [_kernel_ep("t1", 400.0, core), _kernel_ep("t1", 450.0, core), _kernel_ep("t1", 700.0, transpose),
           _kernel_ep("t2", 500.0, core)]
    kept = select_top(eps, start, per_task=2, slow_per_task=1, templates={"t1": template, "t2": template},
                      core_only_cap=0.67)  # 2 of 3 core-only: under the cap, nothing dropped
    assert sorted((e["id"], e["info"]["grade"]["pred_ns"]) for e in kept) == [("t1", 400.0), ("t1", 700.0), ("t2", 500.0)]
    capped = select_top(eps, start, per_task=3, slow_per_task=1, templates={"t1": template, "t2": template},
                        core_only_cap=0.34)
    assert ("t1", 450.0) not in [(e["id"], e["info"]["grade"]["pred_ns"]) for e in capped]  # the slow core repeat goes
    assert ("t2", 500.0) in [(e["id"], e["info"]["grade"]["pred_ns"]) for e in capped]  # never a task's last kernel


def _improve_ep(turns, sub_ns, sub_correct=True):
    """an episode from (tool, kernel, tool-result text) turns, its submission graded at sub_ns"""
    msgs = [{"role": "user", "content": "task"}]
    for i, (tool, kernel, result) in enumerate(turns):
        msgs.append({"role": "assistant", "content": f"why {i}", "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": tool, "arguments": json.dumps({"kernel": kernel})}}]})
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": result})
    return {"id": "t1", "messages": msgs, "info": {"grade": {"correct": sub_correct, "pred_ns": sub_ns}}}


def test_only_steps_that_beat_the_best_kernel_in_context_become_rows_with_the_best_then_submitted():
    lat = lambda us: f"correct; Trainium2 latency {us} us"  # noqa: E731
    ep = _improve_ep([("run_kernel", "TEMPLATE", lat(1.0)),  # the baseline profile: no improvement
                      ("run_kernel", "fast", lat(0.5)),  # beats the start and is the submission: a step
                      ("run_kernel", "worse", lat(0.8)),  # passes, but slower than the best in context
                      ("submit_kernel", "fast", "submitted")], sub_ns=500.0)
    rows = sft_rows.improvement_rows(ep, 1000.0, "TEMPLATE")
    assert [(info["kind"], round(info["speedup"], 2)) for _, info in rows] == [("step", 2.0), ("submit_best", 1.0)]
    assert rows[0][0][-1]["content"] == "why 1" and len(rows[0][0]) == 4  # the row ends at the improving turn


def test_a_fast_draft_counts_only_when_that_kernel_passed_every_hidden_case():
    lat = lambda us: f"correct; Trainium2 latency {us} us"  # noqa: E731
    overfit = _improve_ep([("run_kernel", "fast", lat(0.4)), ("submit_kernel", "other", "submitted")], sub_ns=900.0)
    # the unchecked 400 ns draft never counts; the submission (another kernel, 900 ns, every case correct) does
    assert [info["ns"] for _, info in sft_rows.improvement_rows(overfit, 1000.0, "T")] == [900.0]
    failed = _improve_ep([("run_kernel", "fast", lat(0.4)), ("submit_kernel", "fast", "submitted")], sub_ns=None,
                         sub_correct=False)
    assert sft_rows.improvement_rows(failed, 1000.0, "T") == []
