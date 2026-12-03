"""Run episodes for a hosted model on generated tasks and write one JSON line per episode.
Example: python -m trainium_rl.eval.api_baseline --model openai/gpt-oss-20b --split dev --n 12 --mode write \
             --out /tmp/base.jsonl
Reads OPENROUTER_API_KEY (default endpoint) or OPENAI_API_KEY with --base-url https://api.openai.com/v1."""

import argparse
import json
import os
import statistics
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from trainium_rl.environment.episode import run_episode
from trainium_rl.tasks.generate import SEED_RANGES, generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="dev", choices=list(SEED_RANGES))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--mode", default="write", choices=["write", "optimize"])
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY" if "openrouter" in a.base_url else "OPENAI_API_KEY"]
    client = OpenAI(base_url=a.base_url, api_key=key, timeout=600)
    extra = {"reasoning": {"effort": a.effort}} if "openrouter" in a.base_url else {"reasoning_effort": a.effort}
    tasks = generate(SEED_RANGES[a.split][0], a.n)

    def one(task):
        ep = run_episode(client, a.model, task, mode=a.mode, extra_body=extra)
        g = ep["grade"] or {}
        row = {"task_id": task["id"], "family": task["family"], "variant": task["variant"], "dtype": task["dtype"],
               "mode": a.mode, "model": a.model, "end": ep["end"], "turns": ep["turns"], "runs": ep["runs"],
               "seconds": ep["seconds"], "correct": bool(g.get("correct")), "objective": g.get("objective", 0.0),
               "s": g.get("s", 0.0), "pct_roofline": g.get("pct_roofline", 0.0), "pred_ns": g.get("pred_ns"),
               "naive_ns": g.get("naive_ns"), "fail": g.get("error") or g.get("compile_error") or next(
                   (c.get("error") or f"relerr {c.get('relerr')}" for c in g.get("cases", []) if not c.get("ok")), None),
               "messages": ep["messages"]}
        print(f"{task['id']:10s} {task['family']:12s} {str(task['variant']):9s} {task['dtype']:8s} end={ep['end'][:40]:12s} "
              f"turns={ep['turns']} runs={ep['runs']} correct={row['correct']} obj={row['objective']:.3f} "
              f"{str(row['fail'])[:90] if not row['correct'] else ''}", flush=True)
        return row

    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        rows = []
        for row in ex.map(one, tasks):
            rows.append(row)
            f.write(json.dumps(row, default=str) + "\n")
    print(f"\n{a.model} {a.mode} n={len(rows)}: correct={statistics.mean(r['correct'] for r in rows):.3f} "
          f"objective={statistics.mean(r['objective'] for r in rows):.3f} "
          f"submitted={statistics.mean(r['end'] == 'submitted' for r in rows):.3f}")


if __name__ == "__main__":
    main()
