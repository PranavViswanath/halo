"""A worker that dies without a status is run once more: a one-off death is not graded as the kernel's, a death that
repeats stays the kernel's failure, and any other result is never retried."""

import time

import pytest

from trainium_rl.grader import run_kernel as RK

pytestmark = pytest.mark.cpu


def _scripted(monkeypatch, results):
    calls = []

    def fake(plan, wdir, uid, timeout, feed=None, outputs=None, out_cap=0):
        calls.append(plan["mode"])
        if outputs is not None:
            outputs["stale"] = 1
        return results[len(calls) - 1]

    monkeypatch.setattr(RK, "_run_worker", fake)
    return calls


def test_a_one_off_death_is_retried_and_recorded(monkeypatch, tmp_path):
    calls = _scripted(monkeypatch, [{"error": f"{RK.NO_STATUS} (exit -9): "}, {"cases": [{"ok": True}]}])
    outputs = {}
    status = RK._run_worker_retried({"mode": "simulate"}, str(tmp_path), None, time.time() + 60, feed=[], outputs=outputs)
    assert calls == ["simulate", "simulate"]
    assert status["cases"] == [{"ok": True}] and status["worker_retry"].startswith(RK.NO_STATUS)


def test_a_death_that_repeats_stays_the_kernels_failure(monkeypatch, tmp_path):
    dead = {"error": f"{RK.NO_STATUS} (exit -11): "}
    calls = _scripted(monkeypatch, [dead, dead])
    status = RK._run_worker_retried({"mode": "simulate"}, str(tmp_path), None, time.time() + 60)
    assert len(calls) == 2 and status["error"].startswith(RK.NO_STATUS)


def test_a_kernel_error_or_a_timeout_is_never_retried(monkeypatch, tmp_path):
    for result in ({"error": "the kernel's pass exceeded 900 s"}, {"cases": [{"ok": False, "error": "x"}]}):
        calls = _scripted(monkeypatch, [result])
        assert RK._run_worker_retried({"mode": "simulate"}, str(tmp_path), None, time.time() + 60) == result
        assert len(calls) == 1
