"""A correct kernel whose GpSimd share exceeds the lock baselines' maximum is flagged for audit (its reward still counts)."""
import json

from trainium_rl.grader import scoring


def test_gpsimd_share_above_threshold_is_flagged(tmp_path, monkeypatch):
    p = tmp_path / "gpsimd_audit.json"; p.write_text(json.dumps({"threshold": 0.2}))
    monkeypatch.setattr(scoring, "GPSIMD_AUDIT", str(p))
    task = {"physical_floor_ns": 1.0, "template_ns": 100.0}
    hi = scoring.score_v2(task, {"correct": True, "compiled": True, "pred_ns": 50.0, "chip": {"profile": {"PE": 10.0, "Pool": 30.0}}})
    lo = scoring.score_v2(task, {"correct": True, "compiled": True, "pred_ns": 50.0, "chip": {"profile": {"PE": 30.0, "Pool": 3.0}}})
    assert hi.get("gpsimd_audit") and hi["gpsimd_share"] == 0.75 and hi["objective"] == lo["objective"]
    assert not lo.get("gpsimd_audit")
