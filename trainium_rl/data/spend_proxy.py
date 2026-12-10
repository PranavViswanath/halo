"""OpenAI-compatible proxy to OpenRouter that enforces a dollar cap inside the run: every response's cost (OpenRouter
usage accounting) is added to a ledger, and once the ledger reaches the cap every further request is refused with
HTTP 402, so the episode ends instead of spending. Worst overrun: the requests already in flight when the cap is hit.

python -m trainium_rl.data.spend_proxy --cap_usd 10 --port 8765 --ledger <path.jsonl>
then point the eval at --base_url http://127.0.0.1:8765/v1. Reads OPENROUTER_API_KEY from the environment.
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
            if not ledger.admit():
                self._send(402, {"error": {"message": f"spend cap ${ledger.cap:.2f} reached (${ledger.spent:.2f})"}})
                return
            body["usage"] = {"include": True}
            req = urllib.request.Request(UPSTREAM + self.path.removeprefix("/v1"), data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    out = json.loads(r.read())
                    code = r.status
            except urllib.error.HTTPError as e:
                self._send(e.code, json.loads(e.read() or b"{}"))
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
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    ledger = Ledger(a.cap_usd, a.ledger)
    print(f"spend proxy on 127.0.0.1:{a.port}: cap ${a.cap_usd:.2f}, already spent ${ledger.spent:.2f}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), build_handler(ledger, key)).serve_forever()


if __name__ == "__main__":
    main()
