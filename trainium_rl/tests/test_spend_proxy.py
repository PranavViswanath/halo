"""The teacher's spend cap holds over every container's proxy: one proxy refuses once the run's summed spend reaches
the cap, though its own spend is below it."""

import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from trainium_rl.data import spend_proxy as SP
from trainium_rl.data.spend_proxy import SharedLedger

pytestmark = pytest.mark.cpu
CLIENT_URLOPEN = urllib.request.urlopen  # the test's own calls to the proxy, never the patched upstream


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


class _Reply(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _serve(ledger, monkeypatch, upstream):
    """the proxy on a free port, its upstream calls answered by ``upstream(call_number)``"""
    calls = []

    def urlopen(req, timeout):
        calls.append(req)
        return upstream(len(calls))

    monkeypatch.setattr(SP.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(SP, "CREDIT_RETRY_S", 0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), SP.build_handler(ledger, "k"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


def _post(server) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                                 data=json.dumps({"model": "m"}).encode(), headers={"Content-Type": "application/json"})
    try:
        with CLIENT_URLOPEN(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _refusal(message: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", 402, "x", {}, io.BytesIO(json.dumps({"error": {"message": message}}).encode()))


def test_a_request_refused_for_credit_held_in_flight_waits_and_goes_through(tmp_path, monkeypatch):
    ledger = SP.Ledger(10.0, str(tmp_path / "l.jsonl"))

    def upstream(n):
        if n < 3:
            raise _refusal("This request would exceed your available credits given your current in-flight requests.")
        return _Reply(json.dumps({"usage": {"cost": 0.5}}).encode())

    server, calls = _serve(ledger, monkeypatch, upstream)
    try:
        assert _post(server)[0] == 200 and len(calls) == 3 and ledger.spent == 0.5
    finally:
        server.shutdown()


def test_any_other_refusal_reaches_the_client_at_once(tmp_path, monkeypatch):
    ledger = SP.Ledger(10.0, str(tmp_path / "l.jsonl"))

    def upstream(n):
        raise _refusal("Insufficient credits. Add more using https://openrouter.ai/credits")

    server, calls = _serve(ledger, monkeypatch, upstream)
    try:
        assert _post(server)[0] == 402 and len(calls) == 1
    finally:
        server.shutdown()


def test_proxies_on_different_hosts_share_one_cap_through_a_shared_directory(tmp_path):
    shares = tmp_path / "shares"
    a = SharedLedger(10.0, str(tmp_path / "a.jsonl"), SP.DirectoryShares(str(shares)), "pod-a")
    b = SharedLedger(10.0, str(tmp_path / "b.jsonl"), SP.DirectoryShares(str(shares)), "pod-b")
    SP.DirectoryShares(str(shares))["modal"] = 6.0  # what the run spent before it moved hosts
    a.record("m", {"cost": 2.0})
    assert a.admit() and b.admit()
    b.record("m", {"cost": 2.5})
    assert not a.admit() and not b.admit()
    assert sorted(SP.DirectoryShares(str(shares)).values()) == [2.0, 2.5, 6.0]
