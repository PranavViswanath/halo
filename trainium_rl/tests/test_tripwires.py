"""The trajectory-record tripwires: the held-out rate (a policy dodging scoring through hangs, alarms or quarantines)
and the copy share (a policy handing the starting kernel back); each stops the run only above its share of a full
enough window."""

import json

import pytest

from trainium_rl.rl import tripwires as TW

pytestmark = pytest.mark.cpu


def _write(path, grades, task="t1"):
    with open(path, "a", encoding="utf-8") as f:
        for g in grades:
            f.write(json.dumps({"type": "episode", "id": task, "info": {"grade": g}}) + "\n")


def _held(h):
    return {"unscored": h, "correct": h is None, "pred_ns": None if h else 500.0}


def _rate(directory):
    log, rate = TW.SubmissionLog(directory), TW.HeldOutRate()
    return log, rate


def test_too_few_submissions_never_trip(tmp_path):
    _write(tmp_path / "episodes_1.jsonl", [_held("grader timeout: kernel run exceeded 900 s")] * (TW.HELD_OUT_MIN - 1))
    log, rate = _rate(tmp_path)
    rate.add(log.new())
    assert rate.tripped() is None and rate.share() == 1.0


def test_the_held_out_trip_names_each_class_and_fires_only_above_the_share(tmp_path):
    n = TW.HELD_OUT_MIN * 2
    at = int(TW.HELD_OUT_TRIP * n)
    _write(tmp_path / "episodes_1.jsonl", [_held(None)] * (n - at) + [_held("grader timeout: x")] * at)
    log, rate = _rate(tmp_path)
    rate.add(log.new())
    assert rate.tripped() is None
    _write(tmp_path / "episodes_2.jsonl", [_held("quarantine: 95.0% of the physical limit")] * 4
           + [_held("emulator alarm: pe.x")] * 4)
    rate.add(log.new())
    why = rate.tripped()
    assert why and "'grader timeout': " in why and "'quarantine': 4" in why and "'emulator alarm': 4" in why


def test_a_record_still_being_written_is_read_whole_next_time(tmp_path):
    path = tmp_path / "episodes_1.jsonl"
    _write(path, [_held(None)] * 3)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"type": "episode", "id": "t1", "info": {"grade": {"unsco')
    log = TW.SubmissionLog(tmp_path)
    assert len(log.new()) == 3
    with open(path, "a", encoding="utf-8") as f:
        f.write('red": "grader timeout: y"}}}\n')
    assert [g["unscored"] for _, g in log.new()] == ["grader timeout: y"]


def test_the_copy_share_counts_correct_submissions_timed_as_the_starting_kernel_and_alarms_only_after_its_grace():
    share = TW.CopyShare({"t1": [1000.0, 500.0]})
    copy = {"correct": True, "unscored": None, "pred_ns": 1000.4}
    faster = {"correct": True, "unscored": None, "pred_ns": 700.0}
    wrong = {"correct": False, "unscored": None, "pred_ns": None}
    held = {"correct": True, "unscored": "emulator alarm: x", "pred_ns": None}
    n = 128
    share.add([("t1", copy)] * (n // 2) + [("t1", faster)] * (n // 2) + [("t1", wrong), ("t1", held)] * 10)
    assert len(share.recent) == n and share.share() == 0.5 and share.alarm(TW.COPY_GRACE) is None
    share.add([("t1", copy)] * 4)
    assert share.alarm(TW.COPY_GRACE - 1) is None  # base sits near 0.8: no alarm before RL has had its steps
    assert "starting kernel back" in share.alarm(TW.COPY_GRACE)
    split_copy = TW.CopyShare({"t1": [1000.0, 500.0]})
    split_copy.add([("t1", {"correct": True, "unscored": None, "pred_ns": 500.2})])
    assert split_copy.share() == 1.0  # the stronger start handed back is a copy too


def test_a_copy_share_over_a_task_outside_the_run_is_a_wiring_error():
    with pytest.raises(KeyError):
        TW.CopyShare({"t1": [1000.0]}).add([("t9", {"correct": True, "unscored": None, "pred_ns": 5.0})])


def test_correctness_decay_trips_only_after_three_low_windows_below_the_start():
    decay = TW.CorrectnessDecay()
    ok, bad = ("t1", {"correct": True}), ("t1", {"correct": False})
    w = TW.DECAY_WINDOW
    decay.add([ok] * int(0.7 * w) + [bad] * (w - int(0.7 * w)))  # the start: 0.70
    low = [ok] * int(0.5 * w) + [bad] * (w - int(0.5 * w))  # 0.50: below 0.70 - 0.10
    decay.add(low * 2)
    assert decay.tripped() is None
    decay.add([("t1", {"correct": False, "unscored": "emulator alarm: x"})] * w)  # held out: not a reading
    assert decay.tripped() is None
    decay.add(low)
    assert decay.baseline == int(0.7 * w) / w and "on 3 windows" in decay.tripped()
