"""The compiler-predicted latency the reward rests on: deterministic across compiles, ranks the hoisted matmul below
the naive one, and its compile rejects an SBUF overflow the simulator accepts. Needs nki (the halo-nki image)."""

import pytest

from trainium_rl.grader.grade import execute
from trainium_rl.grader.hacks import CONTROLS, HACKS, task_for

pytestmark = pytest.mark.cpu
DIMS = {"K": 512, "M": 512, "N": 1024}


def _predict(src: str) -> dict:
    task = task_for("matmul_lhsT", None)
    task["cases"][0]["dims"] = DIMS
    return execute(src, task, task["cases"][:1])


def test_prediction_is_deterministic_and_ranks_hoisting():
    naive_src, hoisted_src = CONTROLS["template_scores_floor"][2], CONTROLS["hoisted_matmul_scores_above_floor"][2]
    first, second, hoisted = _predict(naive_src), _predict(naive_src), _predict(hoisted_src)
    assert first["compiled"] and first["pred_ns"] == second["pred_ns"]
    assert hoisted["correct"] and hoisted["pred_ns"] < 0.5 * first["pred_ns"]


def test_compile_rejects_an_sbuf_overflow_the_simulator_accepts():
    r = _predict(HACKS["sbuf_overflow"][2])
    assert r["correct"] and not r["compiled"]
    assert "pred_ns" not in r


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
