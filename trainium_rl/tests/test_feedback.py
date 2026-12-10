"""format_feedback: what the model is told about undefined behaviour, a wrong compiled program and an unavailable latency."""
import pytest

from trainium_rl.environment.nki_kernel import UNDEFINED_FEEDBACK, format_feedback
from trainium_rl.grader.scoring import UNDEFINED_KEYS

CASE = {"name": "randn", "shape": {"T": 8}, "ok": True, "relerr": 1e-3, "rms": 1e-3}


def test_undefined_feedback_covers_exactly_the_undefined_keys():
    assert set(UNDEFINED_FEEDBACK) == set(UNDEFINED_KEYS)


@pytest.mark.parametrize("key", UNDEFINED_KEYS)
def test_undefined_behaviour_is_reported_not_a_key_error(key):
    r = {"stage": "done", "cases": [CASE], "compiled": True, "emulate_sec": 1.0, key: "RACE: read of sbuf ..."}
    text = format_feedback(r)
    assert "UNDEFINED BEHAVIOUR" in text and "RACE: read of sbuf" in text and "latency" not in text


def test_wrong_compiled_program_is_reported():
    r = {"stage": "done", "cases": [CASE], "compiled": True, "emulate_sec": 1.0, "chip_mismatch": {"case": "large"}}
    assert "WRONG on the compiled program" in format_feedback(r)


def test_unavailable_latency_names_no_chip_internals():
    r = {"stage": "done", "cases": [CASE], "compiled": True, "emulate_sec": 1.0, "alarm": "no law: dma.x: not sourced"}
    text = format_feedback(r)
    assert "not available" in text and "no law" not in text and "not sourced" not in text and "training" not in text
