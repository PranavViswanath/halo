"""OpenAI-compatible proxy to OpenRouter that enforces a dollar cap inside the run: every response's cost (OpenRouter
usage accounting) is added to a ledger, and once the ledger reaches the cap every further request is refused with
HTTP 402, so the episode ends instead of spending. Worst overrun: the requests already in flight when the cap is hit.

python -m trainium_rl.data.spend_proxy --cap_usd 10 --port 8765 --ledger <path.jsonl> [--shared_dict <name> --shared_key <k>]
then point the eval at --base_url http://127.0.0.1:8765/v1. Reads OPENROUTER_API_KEY from the environment. With
--shared_dict, every proxy of a run writes its spend under its own key of one modal.Dict and admits a request only while
the sum stays under the cap, so the cap holds over every container's proxy.
"""

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://openrouter.ai/api/v1"
UPSTREAM_TIMEOUT_S = 1800
CREDIT_RETRY_S = 15  # between retries of a request OpenRouter refused for credit held by requests in flight
CREDIT_WAIT_S = 600  # the most one request waits for that credit


class Ledger:
    def __init__(self, cap_usd: float, path: str):
        self.cap, self.path, self.spent, self.lock = cap_usd, path, 0.0, threading.Lock()
        if os.path.exists(path):  # a restarted proxy keeps counting what this ledger already spent
            with open(path) as f:
                self.spent = sum(json.loads(line).get("cost", 0.0) for line in f)

    def admit(self) -> bool:
        with self.lock:
            return self.spent < self.cap

    def record(self, model: str, usage: dict) -> None:
        cost = usage.get("cost")
        if cost is None:
            raise ValueError("upstream response carries no usage.cost: the cap cannot be enforced")
        with self.lock:
            self.spent += float(cost)
            with open(self.path, "a") as f:
                f.write(json.dumps({"t": time.time(), "model": model, "cost": float(cost),
                                    "prompt_tokens": usage.get("prompt_tokens"),
                                    "completion_tokens": usage.get("completion_tokens"), "spent": self.spent}) + "\n")


class SharedLedger(Ledger):
    """A Ledger whose cap counts every proxy of the run: ``shared`` maps each proxy's key to its spend (a modal.Dict
    across containers; any mapping with item assignment and values()). Worst overrun: the requests every proxy has in
    flight when the sum reaches the cap."""

    def __init__(self, cap_usd: float, path: str, shared, key: str):
        super().__init__(cap_usd, path)
        self.shared, self.key = shared, key
        # a proxy restarted elsewhere (a preempted container) has no ledger file: its earlier spend lives in shared
        self.spent = max(self.spent, float(shared.get(key, 0.0)))
        self.shared[key] = self.spent

    def admit(self) -> bool:
        return sum(self.shared.values()) < self.cap

    def record(self, model: str, usage: dict) -> None:
        super().record(model, usage)
        self.shared[self.key] = self.spent


class DirectoryShares:
    """SharedLedger's shared mapping on a filesystem every proxy of the run mounts (a network volume): one file per
    proxy, written whole (temp file, then rename), so a reader sees each proxy's last total and never a torn one"""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def __setitem__(self, key: str, value: float) -> None:
        tmp = os.path.join(self.root, f".{key}.tmp")
        with open(tmp, "w") as f:
            f.write(repr(float(value)))
        os.replace(tmp, os.path.join(self.root, key))

    def get(self, key: str, default: float = 0.0) -> float:
        try:
            with open(os.path.join(self.root, key)) as f:
                return float(f.read())
        except FileNotFoundError:
            return default

    def values(self) -> list[float]:
        return [self.get(k) for k in os.listdir(self.root) if not k.startswith(".")]


def build_handler(ledger: Ledger, key: str):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802 - http.server's handler name
            req = urllib.request.Request(UPSTREAM + self.path.removeprefix("/v1"), headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                self._send(r.status, json.loads(r.read()))

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("stream"):
                self._send(400, {"error": {"message": "the spend proxy forwards non-streaming requests only"}})
                return
            body["usage"] = {"include": True}
            deadline = time.time() + CREDIT_WAIT_S
            while True:
                if not ledger.admit():
                    self._send(402, {"error": {"message": f"spend cap ${ledger.cap:.2f} reached (${ledger.spent:.2f})"}})
                    return
                req = urllib.request.Request(UPSTREAM + self.path.removeprefix("/v1"), data=json.dumps(body).encode(),
                                             headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as r:
                        out = json.loads(r.read())
                        code = r.status
                    break
                except urllib.error.HTTPError as e:
                    err = json.loads(e.read() or b"{}")
                    # OpenRouter reserves credit for every request in flight and refuses one past the balance: it
                    # clears as the others finish, so the request waits here instead of ending its episode
                    if e.code == 402 and "in-flight" in json.dumps(err) and time.time() < deadline:
                        time.sleep(CREDIT_RETRY_S)
                        continue
                    self._send(e.code, err)
                    return
            ledger.record(body.get("model", "?"), out.get("usage") or {})
            self._send(code, out)

        def log_message(self, *a):  # requests are in the ledger
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap_usd", type=float, required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--shared_dict", default=None, help="modal.Dict every proxy of the run adds its spend to")
    ap.add_argument("--shared_key", default=None, help="this proxy's key in --shared_dict")
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    if a.shared_dict:
        if not a.shared_key:
            raise SystemExit("--shared_dict needs --shared_key, this proxy's own entry in it")
        import modal  # noqa: PLC0415 - Modal only where proxies in many containers share one cap

        ledger = SharedLedger(a.cap_usd, a.ledger, modal.Dict.from_name(a.shared_dict, create_if_missing=True),
                              a.shared_key)
    else:
        ledger = Ledger(a.cap_usd, a.ledger)
    print(f"spend proxy on 127.0.0.1:{a.port}: cap ${a.cap_usd:.2f}, already spent ${ledger.spent:.2f}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), build_handler(ledger, key)).serve_forever()


if __name__ == "__main__":
    main()
