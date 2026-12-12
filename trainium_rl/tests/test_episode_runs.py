"""An input whose grades the grader itself failed on is not finished: its results are kept apart and the run reports it,
while a coverage alarm of the digital chip stays an ordinary unscored episode."""

import json

import pytest

from trainium_rl.eval.episode_runs import find_grader_failures

pytestmark = pytest.mark.cpu


def _results(tmp_path, reasons):
    samples = [{"trajectory": {"info": {"grade": {"unscored": r} if r else {"objective": 0.3}}}} for r in reasons]
    path = tmp_path / "part.json.tmp"
    path.write_text(json.dumps([{"id": "c2-task", "samples": samples}]))
    return path


def test_a_judge_exception_marks_the_input_unfinished(tmp_path):
    path = _results(tmp_path, [None, "grader harness: OSError: [Errno 27] File too large"])
    assert find_grader_failures(path) == (["c2-task: grader harness: OSError: [Errno 27] File too large"], [])


def test_a_grader_failure_on_a_run_kernel_call_or_as_an_episode_error_counts(tmp_path):
    path = tmp_path / "part.json.tmp"
    path.write_text(json.dumps([{"id": "c3-task", "samples": [
        {"trajectory": {"info": {"grade": {"objective": 0.2}, "grader_failures": ["grader error: SandboxInfraError: x"]}}},
        {"error": "SandboxInfraError: grader sandbox failed: backend gone"}]}]))
    failures, _ = find_grader_failures(path)
    assert len(failures) == 2 and all(f.startswith("c3-task: grader error") for f in failures)


def test_an_emulator_alarm_a_timeout_or_a_scored_episode_is_not_a_grader_failure_and_a_crash_is_only_reported(tmp_path):
    path = _results(tmp_path, [None, "emulator alarm: no law: func.not_modeled: c1 desc.op",
                               "grader timeout: kernel run exceeded 240 s", "grader crash: no result"])
    assert find_grader_failures(path) == ([], ["c2-task: grader crash: no result"])


def test_an_unscored_episodes_error_field_is_classified_by_its_reason_not_by_a_word_in_it(tmp_path):
    path = tmp_path / "part.json.tmp"
    path.write_text(json.dumps([{"id": "c2-task", "samples": [
        {"error": "grader crash: no result", "trajectory": {"info": {"grade": {"unscored": "grader crash: no result"}}}},
        {"error": "grader timeout: kernel run exceeded 900 s"},
        {"error": "emulator alarm: no law: ... /grader/x.py"}]}]))
    assert find_grader_failures(path) == ([], ["c2-task: grader crash: no result", "c2-task: grader crash: no result"])
