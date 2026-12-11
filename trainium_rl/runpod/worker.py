"""One grading pod's share of a run: every ``shards``-th input from ``shard`` (cut to --parts-file, the inputs a moved run
has left), ``concurrency`` at a time, each graded on this pod (episode_runs.run_part), results under <root>/runs/<name>/
on this pod's own disk; inputs already there are skipped, so restarting the worker resumes it. A grading pod mounts no
network volume: model code runs here as a uid of its own, and RunPod's network volumes do not enforce file permissions.
A teacher pod serves one spend proxy capped at --cap-usd, this pod's share of the run's remaining cap.

python -m trainium_rl.runpod.worker census --name census3 --base-url http://<ip>:<port>/v1 --shard 0 --shards 4
python -m trainium_rl.runpod.worker teacher --name kimi2 --model moonshotai/kimi-k3.1-pro --cap-usd 4.7 --shard 0 --shards 3
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from trainium_rl.data.spend_proxy import DirectoryShares
from trainium_rl.grader.grade_memory import grade_mem_gb
from trainium_rl.eval.episode_runs import (
    HEAVY_CHUNK,
    PLAN_MEM_GB,
    RECIPE,
    TEACHER_MAX_TOKENS,
    plan_parts,
    run_dir,
    run_part,
    select_rows,
    spend_proxy,
    teacher_args,
    teacher_env,
)

logger = logging.getLogger(__name__)



def _args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("census", "teacher"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--concurrency", type=int, default=2, help="inputs at once on this pod")
    ap.add_argument("--root", default="/data", help="this pod's results disk")
    ap.add_argument("--workspace", default="/workspace", help="the checkout holding halo/ and trainium_rl/")
    ap.add_argument("--grade-slots", type=int, default=4)
    ap.add_argument("--grade-mem-gb", type=float, default=230.0, help="grading memory on this pod")
    ap.add_argument("--splits", default=None)
    ap.add_argument("--num-samples", type=int, default=None)
    ap.add_argument("--families", default="")
    ap.add_argument("--per-family", type=int, default=0)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--base-url", default=None, help="census: the served policy")
    ap.add_argument("--model", default=None, help="teacher: the OpenRouter model")
    ap.add_argument("--cap-usd", type=float, default=None, help="teacher: this pod's dollar cap")
    ap.add_argument("--parts-file", default="", help="part names to run, one per line (default: every input)")
    ap.add_argument("--provider", default="")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=TEACHER_MAX_TOKENS)
    ap.add_argument("--proxy-port", type=int, default=8765, help="teacher: its spend proxy's port (one per worker)")
    ap.add_argument("--min-part-gb", type=float, default=0.0,
                    help="take only inputs whose grade reserves more than this (grade_mem_gb): a big pod's share")
    ap.add_argument("--max-part-gb", type=float, default=float("inf"),
                    help="take only inputs whose grade reserves at most this: what a small pod can hold")
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a = _args()
    census = a.kind == "census"
    splits = a.splits or ("train,dev" if census else "train")
    num_samples = a.num_samples or (8 if census else 1)
    effort = a.effort if a.effort is not None else ("" if census else "high")
    rows = select_rows(Path(a.workspace) / "trainium_rl" / "data", splits, a.families, a.per_family)
    parts = plan_parts(rows, num_samples, HEAVY_CHUNK if census else 1, PLAN_MEM_GB)
    wanted = set(Path(a.parts_file).read_text().split()) if a.parts_file else None
    fits = [p for p in parts if a.min_part_gb < grade_mem_gb(json.loads(json.loads(p[0])["answer"])) <= a.max_part_gb
            and (wanted is None or p[1] in wanted)]
    mine = fits[a.shard::a.shards]
    out = run_dir(Path(a.root), a.name)
    env_kwargs = json.dumps({"reasoning_effort": effort} if effort else {})
    logger.info(f"{a.kind} {a.name} shard {a.shard}/{a.shards}: {len(mine)} of {len(fits)} inputs in "
                f"({a.min_part_gb}, {a.max_part_gb}] GB of {len(parts)}, "
                f"{a.concurrency} at once")

    def one(base_url: str, model: str, extra_args: list[str], extra_env: dict):
        def go(p):
            row, part, k = p
            try:
                res = run_part(row, out, part, k, env_kwargs, base_url, model, extra_args, extra_env, a.workspace,
                               a.grade_slots, a.grade_mem_gb, echo=False)
            except Exception as e:  # noqa: BLE001 - one input's failure must not stop the pod's other inputs
                res = {"part": part, "error": f"{type(e).__name__}: {e}"}
            logger.info(json.dumps({k: v for k, v in res.items() if k != "tail"}))
            return res
        with ThreadPoolExecutor(a.concurrency) as pool:
            return list(pool.map(go, mine))

    t0 = time.time()
    if census:
        results = one(a.base_url, "policy", ["--training_config", RECIPE], {})
    else:
        shares = DirectoryShares(str(out / "spend_shares"))
        with spend_proxy(a.cap_usd, str(out / f"spend_shard{a.shard}.jsonl"), shares, f"shard{a.shard}", a.proxy_port,
                         os.environ["OPENROUTER_API_KEY"]) as url:
            results = one(url, a.model, teacher_args(a.max_tokens, a.max_turns), teacher_env(a.provider))
    summary = {"shard": a.shard, "inputs": len(mine), "sec": round(time.time() - t0),
               "skipped": sum(1 for r in results if r.get("skipped")),
               "failed": [r["part"] for r in results if r.get("error") or r.get("returncode")]}
    (out / f"_done_shard{a.shard}.json").write_text(json.dumps(summary))
    logger.info(f"done: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
