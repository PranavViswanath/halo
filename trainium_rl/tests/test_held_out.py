"""A compiled program outside the scope rule (an instruction form the compiler never emits) is rejected: R_FAIL with its
reason, below every correct kernel, even when the simulator says the outputs are right."""
from trainium_rl.grader import scoring


def test_held_out_scores_r_fail_with_reason():
    task = {"physical_floor_ns": 1.0, "template_ns": 100.0}
    g = scoring.score_v2(task, {"correct": True, "compiled": True, "held_out": "instruction 3 on sg00/DVE: field value never observed",
                                "pred_ns": 50.0})
    assert g["objective"] == scoring.R_FAIL and g["failure"] == "held_out" and "never observed" in g["held_out"]
