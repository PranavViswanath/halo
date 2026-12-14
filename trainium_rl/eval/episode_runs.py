"""Judged-episode runs on any grading host (Modal workers, RunPod pods): which inputs a run has (one task, or one chunk of
a heavy task's episodes, frontier families first), and one input's episodes through Halo's eval command with every grade
on this host, its results written under the run's directory only once it finishes, so a rerun resumes."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

from trainium_rl.data.spend_proxy import SharedLedger, build_handler
from trainium_rl.grader.grade_memory import grade_mem_gb

RECIPE = "trainium_rl/recipes/grpo-gptoss20b-nki-lora.yaml"
# the teacher's budget goes to the frontier kinds first (attention, decode, MoE, fp8 and MLP blocks), Level-1 ops last
FAMILY_PRIORITY = ("f", "s", "c", "d", "e", "a", "b", "l")
HEAVY_CHUNK = 2  # episodes per input for a task whose grade reserves over a quarter of a host's grading memory
# the grading memory every run's inputs are planned against: one value on every host keeps the heavy tasks chunked the
# same way, so part names match and a run moved between hosts resumes (a host with less grades them one at a time)
PLAN_MEM_GB = 240
# per-turn output cap by default: OpenRouter holds credit for each request's cap while it runs (Kimi's turns: p99 10k,
# 1 in 354 above 16k; gpt-oss-120b's reach 32k and cost little to hold, so it runs at 32000)
TEACHER_MAX_TOKENS = 16000
# a long teacher turn runs for minutes: the client outwaits the proxy (spend_proxy's credit and upstream waits), so it
# never abandons and re-sends a generation that is still being billed
TEACHER_REQUEST_TIMEOUT_S = 2700


def select_rows(data_dir: Path, splits: str, families: str = "", per_family: int = 0) -> list[str]:
    """the dataset rows of ``splits``, cut to ``families`` and the first ``per_family`` of each"""
    rows = [line for s in splits.split(",") for line in open(data_dir / s / f"{s}.jsonl")]
    if families:
        rows = [r for r in rows if json.loads(r)["family"] in families.split(",")]
    if per_family:
        seen: dict[str, int] = {}
        keep = []
        for r in rows:
            f = json.loads(r)["family"]
            if seen.get(f, 0) < per_family:
                seen[f] = seen.get(f, 0) + 1
                keep.append(r)
        rows = keep
    return rows


def plan_parts(rows: list[str], num_samples: int, heavy_chunk: int, host_mem_gb: float) -> list[tuple[str, str, int]]:
    """(row, part name, episodes) per input, frontier families first: a task in one input, or a heavy task (its grade
    reserves over a quarter of a host's grading memory) in chunks of ``heavy_chunk`` episodes, so its grades spread over
    hosts instead of queueing behind one another on one"""
    def rank(r: str) -> tuple:
        t = json.loads(json.loads(r)["answer"])
        return FAMILY_PRIORITY.index(t["family"][0]), -t["template_score_sec"]

    out = []
    for r in sorted(rows, key=rank):
        t = json.loads(json.loads(r)["answer"])
        k = heavy_chunk if grade_mem_gb(t) > host_mem_gb / 4 else num_samples
        tag = t.get("variant") or t.get("start_kind")  # a directed row's lever, a stronger start's kind: one part each
        name = f"{t['id']}__{tag}" if tag else t["id"]
        for c, start in enumerate(range(0, num_samples, k)):
            out.append((r if r.endswith("\n") else r + "\n", f"{name}__c{c}", min(k, num_samples - start)))
    return out


def child_env(workspace: str, extra: dict) -> dict:
    """this process's environment for a child, the workspace on its path ahead of what the runtime set there"""
    path = os.pathsep.join(p for p in (workspace, os.environ.get("PYTHONPATH", "")) if p)
    return {**os.environ, "PYTHONPATH": path, **extra}


def sandbox_backend(workspace: str) -> str:
    """bubblewrap where Halo's own bubblewrap sandbox can be built here (its construction checks every namespace the
    jail uses; gVisor refuses the cgroup one), else a local subprocess (model code then runs as a uid of its own)"""
    probe = "from halo.environments.sandbox.factory import build_sandbox; build_sandbox('bubblewrap')"
    ok = subprocess.run([sys.executable, "-c", probe], capture_output=True, cwd=workspace,
                        env=child_env(workspace, {})).returncode == 0
    return "bubblewrap" if ok else "local"


def ensure_engine_cache(workspace: str, env: dict) -> float:
    """the chip engine cache built once per host (a reused host keeps it): seconds spent building"""
    ok = subprocess.run([sys.executable, "-c", "from trainium_rl.grader.grade import verify_engine_cache as v; v()"],
                        cwd=workspace, env=env, capture_output=True).returncode == 0
    if ok:
        return 0.0
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "trainium_rl.grader.warm"], check=True, cwd=workspace, env=env)
    return time.time() - t0


def run_dir(root: Path, name: str) -> Path:
    """the run's results directory, writable by this user alone: model code runs as a uid of its own (run_kernel) and
    must not write the results"""
    out = root / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    for d in (out.parent, out):
        os.chmod(d, 0o755)
        if os.stat(d).st_mode & 0o022:
            raise RuntimeError(f"{d} stays writable by other users on this filesystem: model code could write the results")
    return out


# the grader's own failures: an exception in the judge, or a sandbox backend that failed. A judge that died without a
# verdict ("grader crash") is reported but not counted: where model code shares the judge's uid it can cause one itself.
GRADER_FAILURE_PREFIXES = ("grader harness", "grader error")


def find_grader_failures(results_path: Path) -> tuple[list[str], list[str]]:
    """(failures, crashes) in a part's results. Failures are the grader's own on a submission, on a run_kernel call
    (info.grader_failures) or as an episode's error: an input with any was never fully judged and must not count as
    finished. Crashes are listed for the report."""
    failures, crashes = [], []
    for group in json.loads(results_path.read_text()):
        for sample in group.get("samples", []):
            info = (sample.get("trajectory") or {}).get("info") or {}
            reasons = [(info.get("grade") or {}).get("unscored") or "", *info.get("grader_failures", [])]
            error = str(sample.get("error") or "")
            # an unscored episode's error is its unscored reason, classified by the same prefixes; an episode the grader's
            # exception ended (no reason of the grader's own form) carries the exception's name
            if error.startswith("grader "):
                reasons.append(error)
            elif error.startswith("SandboxInfraError") or "SandboxInfraError:" in error[:200]:
                reasons.append(f"grader error: {error[:300]}")
            for reason in reasons:
                if reason.startswith(GRADER_FAILURE_PREFIXES):
                    failures.append(f"{group.get('id')}: {reason[:300]}")
                elif reason.startswith("grader crash"):
                    crashes.append(f"{group.get('id')}: {reason[:300]}")
    return failures, crashes


def run_part(row: str, out: Path, part: str, num_samples: int, env_kwargs: str, base_url: str, model: str,
             extra_args: list[str], extra_env: dict, workspace: str, grade_slots: int, grade_mem: float,
             echo: bool = True) -> dict:
    """One input's judged episodes: Halo's eval command (eval_nki) on one task, ``num_samples`` episodes at once, each
    graded on this host by the reward's own grader under ``grade_slots`` and ``grade_mem`` GB. Results, trajectories,
    log and records land in ``out`` as <part>.*; <part>.json appears only once the input finished, and an input whose
    <part>.json is there is skipped."""
    if (out / f"{part}.json").exists():
        return {"part": part, "skipped": True}
    # the teacher's key stays with its proxy: model-written code under the local sandbox can read this environment
    env = {k: v for k, v in child_env(workspace, extra_env).items() if k != "OPENROUTER_API_KEY"}
    # Halo's own sandbox gate sizes itself from the CPUs it sees: pinned to the grade slots so it never queues grades
    # the admission let through
    env.update({"HALO_SANDBOX_BACKEND": sandbox_backend(workspace), "TRL_GRADE_SLOTS": str(grade_slots),
                "HALO_SANDBOX_MAX_CONCURRENCY": str(grade_slots), "TRL_GRADE_MEM_GB": str(grade_mem),
                "TRAINIUM_RECORDS_DIR": str(out / f"records_{part}"), "HALO_ALARM_LEDGER": str(out / f"alarms_{part}.jsonl")})
    warm_s = ensure_engine_cache(workspace, env)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as rows:  # one per input: inputs run at once
        rows.write(row)
    cmd = [sys.executable, "-m", "trainium_rl.eval.eval_nki", "--env_type", "nki_kernel", "--dataset", rows.name,
           "--split", "train", "--id_field", "task_id", "--group_by", "family", "--base_url", base_url, "--model", model,
           "--num_examples", "0", "--num_samples", str(num_samples), "--max_workers", str(num_samples),
           "--env_kwargs", env_kwargs, "--output_path", str(out / f"{part}.json.tmp"),
           "--save_trajectories", str(out / f"{part}.jsonl"), *extra_args]
    t0 = time.time()
    tail: list[str] = []
    try:
        with open(out / f"{part}.log", "w") as log:
            p = subprocess.Popen(cmd, cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                if echo:
                    print(f"[{part}] {line}", end="", flush=True)
                log.write(line)
                tail = (tail + [line])[-40:]
            returncode = p.wait()
    finally:
        os.unlink(rows.name)
    failures, crashes = find_grader_failures(out / f"{part}.json.tmp") if returncode == 0 else ([], [])
    if returncode == 0 and not failures:
        os.replace(out / f"{part}.json.tmp", out / f"{part}.json")
    elif failures:
        # the grader failed on some of this input's grades: kept apart under this attempt's own name, so the run reports
        # it, a rerun redoes it and no attempt's episodes are lost
        os.replace(out / f"{part}.json.tmp", out / f"{part}.json.grader_failure.{int(time.time())}")
        tail.append(f"GRADER FAILURE on {len(failures)} grades; first: {failures[0]}\n")
    return {"part": part, "returncode": returncode if not failures else -2, "grader_failures": len(failures),
            "grader_crashes": len(crashes),
            "warm_s": round(warm_s), "eval_s": round(time.time() - t0), "sandbox": env["HALO_SANDBOX_BACKEND"],
            "tail": "".join(tail)[-3000:]}


def teacher_args(max_tokens: int, max_turns: int) -> list[str]:
    return ["--max_tokens", str(max_tokens), "--max_turns", str(max_turns),
            "--request_timeout", str(TEACHER_REQUEST_TIMEOUT_S)]


def teacher_env(provider: str) -> dict:
    """OpenRouter's routing object for every teacher request (Kimi: third-party bf16/fp8 hosts only)"""
    return {"HALO_EVAL_EXTRA_BODY": json.dumps({"provider": json.loads(provider)} if provider else {})}


@contextmanager
def spend_proxy(cap_usd: float, ledger_path: str, shared, key: str, port: int, api_key: str) -> Iterator[str]:
    """an OpenRouter spend proxy served from this process on ``port`` for the block, its spend added to ``shared``
    under ``key`` (spend_proxy.SharedLedger: the run's cap holds over every proxy); yields its base URL"""
    ledger = SharedLedger(cap_usd, ledger_path, shared, key)
    server = ThreadingHTTPServer(("127.0.0.1", port), build_handler(ledger, api_key))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
