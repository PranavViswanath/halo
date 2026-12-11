"""The teacher's spend cap holds over every container's proxy: one proxy refuses once the run's summed spend reaches
the cap, though its own spend is below it."""

import pytest

from trainium_rl.data.spend_proxy import SharedLedger

pytestmark = pytest.mark.cpu


def test_a_proxy_refuses_once_every_proxys_spend_together_reaches_the_cap(tmp_path):
    shared: dict[str, float] = {}
    a = SharedLedger(10.0, str(tmp_path / "a.jsonl"), shared, "a")
    b = SharedLedger(10.0, str(tmp_path / "b.jsonl"), shared, "b")
    a.record("m", {"cost": 6.0})
    assert a.admit() and b.admit()
    b.record("m", {"cost": 4.5})
    assert not a.admit() and not b.admit()  # a spent 6 of its 10, yet the run's 10.5 is past the cap


def test_a_restarted_proxy_keeps_its_spend_in_the_shared_sum(tmp_path):
    shared: dict[str, float] = {}
    SharedLedger(10.0, str(tmp_path / "a.jsonl"), shared, "a").record("m", {"cost": 7.0})
    restarted = SharedLedger(10.0, str(tmp_path / "a.jsonl"), shared, "a")
    assert shared["a"] == 7.0 and restarted.admit()
    restarted.record("m", {"cost": 3.0})
    assert not restarted.admit()


def test_a_proxy_restarted_in_a_fresh_container_keeps_its_earlier_spend(tmp_path):
    shared: dict[str, float] = {}
    SharedLedger(10.0, str(tmp_path / "first.jsonl"), shared, "a").record("m", {"cost": 8.0})
    fresh = SharedLedger(10.0, str(tmp_path / "elsewhere.jsonl"), shared, "a")  # no ledger file of its own
    assert shared["a"] == 8.0 and fresh.spent == 8.0
