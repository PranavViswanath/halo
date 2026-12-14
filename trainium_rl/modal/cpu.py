"""Modal CPU jobs for the reward's offline work, each task in its own container on the public Halo image with the
reward's pinned toolchain: fp8 tolerances, baselines (trainium_rl.tasks.v2_precompute) and the drop-in proof (each
family's starting kernel through grade(), the reward's own path, against its stored baseline). Run from the repo root:

  modal run trainium_rl/modal/cpu.py::fp8_tolerances            # -> trainium_rl/tasks/v2_fp8_tol.json
  modal run trainium_rl/modal/cpu.py::baselines --out <rows.jsonl> [--ids a,b]
  modal run trainium_rl/modal/cpu.py::dropin --out <report.json>
"""

import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal
import yaml

WORKSPACE = "/workspace"
# the checkout on the client; in a container this module sits alone under /root and the repo is the image's /workspace
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(WORKSPACE)
sys.path.insert(0, str(REPO))
from trainium_rl.emulator.chip_reward import SIMD_PIN_ENV  # noqa: E402 - the repo is on the path only from here
from trainium_rl.eval.episode_runs import (  # noqa: E402 - the repo is on the path only from here
    HEAVY_CHUNK,
    PLAN_MEM_GB,
    RECIPE,
    TEACHER_MAX_TOKENS,
    plan_parts,
    run_dir,
    run_part,
    sandbox_backend,
    select_rows,
    spend_proxy,
    teacher_args,
    teacher_env,
)

HALO_TAG = "1.3.0"
NEURON_INDEX = "https://pip.repos.neuron.amazonaws.com"
# the chip's pools pinned to the container's cores (grader.grade.CORES_PER_GRADE): parallelism only, never results
CORES = 8
AS_MB = 12288  # the per-process address-space cap the baselines are timed under (rows record it as as_limit_mb)
TASK_TIMEOUT_S = 4 * 3600
RL_GRADE_TIMEOUT_S = TASK_TIMEOUT_S  # outer bound only: the judge's own per-task deadlines decide, as in place
RL_GRADERS = 64  # grading containers at once during training (one grade each, CORES cores)

app = modal.App("trainium-rl-cpu")
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}")
    .entrypoint([])
    .apt_install("libarchive13", "bubblewrap")
    .pip_install("neuronx-cc==2.29.16866.0+afdc7c06", "nki==0.8.0", "numba==0.64.0", extra_index_url=NEURON_INDEX)
    .env({"NEURON_LOGICAL_NC_CONFIG": "2", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
          "HALO_CHIP_BUNDLE": f"{WORKSPACE}/trainium_rl/emulator/chipbundle",
          "HALO_SIM_WORKERS": str(CORES - 1), "HALO_CORNER_WORKERS": str(CORES), "OPENBLAS_NUM_THREADS": "1",
          "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2", "TMPDIR": "/tmp",
          **SIMD_PIN_ENV})
    .add_local_dir(REPO / "trainium_rl", f"{WORKSPACE}/trainium_rl", copy=True,
                   ignore=["**/__pycache__/**", "emulator/numba_cache/**", "data/records/**", "runs/**",
                           "modal/**", "**/*.log"])
)


def _prepare() -> None:
    """A checkout can drop the numerics server's exec bit (run_eval.sh does the same)."""
    os.chmod(f"{WORKSPACE}/trainium_rl/emulator/chipbundle/tests/diff/pwp/bin/pwp_server", 0o755)
    os.chdir(WORKSPACE)
    sys.path.insert(0, WORKSPACE)


def _in_child(code: str, arg: str, timeout: int, as_mb: int | None = None) -> dict | list:
    """``code`` run in a child Python reading ``arg`` from argv and printing one JSON line tagged @@OUT@@; ``as_mb`` caps
    the child's address space (TRL_AS_MB, set by the child itself), never the Modal runtime's."""
    env = {**os.environ, "PYTHONPATH": WORKSPACE, "TRL_AS_MB": str(as_mb or 0)}
    r = subprocess.run([sys.executable, "-c", code, arg], capture_output=True, text=True, timeout=timeout, cwd=WORKSPACE,
                       env=env)
    i = r.stdout.rfind("@@OUT@@")
    if i < 0:
        return {"error": (r.stderr or r.stdout)[-2000:], "returncode": r.returncode}
    return json.loads(r.stdout[i + len("@@OUT@@"):].split("\n", 1)[0])


IDS_CODE = """
import json, sys
from trainium_rl.tasks import v2
fp8 = sys.argv[1] == "fp8"
print("@@OUT@@" + json.dumps([f"{f}-{l}" for f, rs in v2.PRODUCTION.items() for l, _ in rs
                               if not fp8 or v2.FAMS[f].recipe is not None]))
"""

FP8_CODE = """
import json, sys
from trainium_rl.tasks import v2
tid = sys.argv[1]
rows = {f"{f}-{l}": (f, l, d) for f, rs in v2.PRODUCTION.items() for l, d in rs}
before = set(v2._FP8_TOL_CACHE)
v2.build_task(*rows[tid])
print("@@OUT@@" + json.dumps({k: v for k, v in v2._FP8_TOL_CACHE.items() if k not in before}))
"""

BASELINE_CODE = """
import json, os, resource, sys, time, traceback
cap = int(os.environ["TRL_AS_MB"]) << 20
if cap:
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
from trainium_rl.tasks import v2
from trainium_rl.tasks.v2_precompute import precompute
tid = sys.argv[1]
rows = {f"{f}-{l}": (f, l, d) for f, rs in v2.PRODUCTION.items() for l, d in rs}
t0 = time.time()
try:
    row = precompute(v2.build_task(*rows[tid]))
except BaseException:
    row = {"id": tid, "error": traceback.format_exc()[-1500:]}
row["sec"] = round(time.time() - t0, 1)
row["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
cap = resource.getrlimit(resource.RLIMIT_AS)[0]
row["as_limit_mb"] = None if cap == resource.RLIM_INFINITY else cap // 2**20
print("@@OUT@@" + json.dumps(row))
"""

DROPIN_CODE = """
import json, os, resource, subprocess, sys, threading, time
task = json.loads(open(sys.argv[1]).read())
from trainium_rl.grader.grade import grade, warm_numba_cache
peak = [0]
stop = threading.Event()


def total_rss_kb():
    tot = 0
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                for line in open(f"/proc/{p}/status"):
                    if line.startswith("VmRSS:"):
                        tot += int(line.split()[1])
            except OSError:
                pass
    return tot


def sample():
    while not stop.is_set():
        peak[0] = max(peak[0], total_rss_kb())
        stop.wait(0.5)


t0 = time.time()
warm_numba_cache([task])
warm = time.time() - t0
base_kb = total_rss_kb()
th = threading.Thread(target=sample, daemon=True)
th.start()
r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
t0 = time.time()
g = grade(task, task["template"], "submit")
stop.set()
th.join()
r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
print("@@OUT@@" + json.dumps({"id": task["id"], "family": task["family"], "warm_s": round(warm, 1),
      "grade_peak_rss_gb": round((peak[0] - base_kb) / 2**20, 1),
      "grade_wall_s": round(time.time() - t0, 1), "grade_cpu_core_s": round(cpu, 1), "correct": g.get("correct"),
      "pred_ns": g.get("pred_ns"), "template_ns": task["template_ns"], "exact": g.get("pred_ns") == task["template_ns"],
      "objective": g.get("objective"), "unscored": g.get("unscored"), "failure": g.get("failure"),
      "engine": (g.get("chip") or {}).get("engine"), "stage": g.get("stage"), "error": str(g.get("error"))[:500]}))
"""


REGRADE_CODE = """
import json, sys
job = json.loads(open(sys.argv[1]).read())
from trainium_rl.grader.grade import grade, warm_numba_cache
from trainium_rl.emulator.chip_reward import bundle_chip_hash
warm_numba_cache([job["task"]])
g = grade(job["task"], job["code"], "submit")
keep = ("correct", "objective", "pct_physical_limit", "speedup", "pred_ns", "baseline_ns", "record_ns", "new_record",
        "throttle_edge_audit", "dma_transpose_audit", "gpsimd_audit", "roofline_ns", "physical_floor_ns", "stage", "alarm",
        "unscored", "undefined", "failure", "compiler_crash", "perf_sim_ns", "quarantine")
out = {k: g.get(k) for k in keep}
out["engine"] = (g.get("chip") or {}).get("engine")
out["chip_hash"] = bundle_chip_hash()
out["audit"] = g.get("audit")
print("@@OUT@@" + json.dumps(out))
"""


@app.function(image=image, cpu=2.0, memory=(8192, 65536), timeout=TASK_TIMEOUT_S, max_containers=64)
def fp8_tol(task_id: str) -> dict:
    _prepare()
    return _in_child(FP8_CODE, task_id, TASK_TIMEOUT_S)


@app.function(image=image, cpu=float(CORES // 2), memory=(16384, 196608), timeout=TASK_TIMEOUT_S, max_containers=64)
def baseline(task_id: str, as_mb: int = AS_MB) -> dict:
    _prepare()
    row = _in_child(BASELINE_CODE, task_id, TASK_TIMEOUT_S, as_mb)
    row.setdefault("id", task_id)
    row["host_cpu"] = _cpu_model()
    return row


@app.function(image=image, cpu=float(CORES // 2), memory=(16384, 196608), timeout=TASK_TIMEOUT_S, max_containers=64)
def dropin_one(task_json: str) -> dict:
    _prepare()
    backend = sandbox_backend(WORKSPACE)
    os.environ["HALO_SANDBOX_BACKEND"] = backend
    Path("/tmp/task.json").write_text(task_json)
    out = _in_child(DROPIN_CODE, "/tmp/task.json", TASK_TIMEOUT_S)
    out.update(sandbox=backend, host_cpu=_cpu_model())
    return out


# An episode worker: one task's episodes (or one chunk of a heavy task's), graded here. CPU and memory are billed on use
# above the request; the limits are what its grades may reach together.
WORKER_CPU = (2.0, 16.0)
WORKER_MEMORY = (16384, 262144)
WORKER_GRADE_MEM_GB = 240  # grade.py admits grades by their reserved memory under this, below the 256 GB limit
WORKER_GRADE_SLOTS = 4  # grades at once by CPU: 4 x 8 threads on 16 cores keeps a contended grade within 2x its own time
volume = modal.Volume.from_name("trainium-rl", create_if_missing=True, version=2)
VOLUME_ROOT = "/mnt/trl"
PROXY_PORT = 8765


def _episodes(row: str, name: str, part: str, num_samples: int, env_kwargs: str, base_url: str, model: str,
              extra_args: list[str], extra_env: dict) -> dict:
    """one input (episode_runs.run_part) on this worker, the Volume reloaded before and committed after"""
    _prepare()
    volume.reload()
    out = run_dir(Path(VOLUME_ROOT), name)
    try:
        return run_part(row, out, part, num_samples, env_kwargs, base_url, model, extra_args, extra_env, WORKSPACE,
                        WORKER_GRADE_SLOTS, WORKER_GRADE_MEM_GB)
    finally:
        volume.commit()


@app.function(image=image, cpu=WORKER_CPU, memory=WORKER_MEMORY, timeout=12 * 3600, volumes={VOLUME_ROOT: volume},
              max_containers=80)  # every part of the 66-task eval (76 inputs) at once
def census_part(row: str, base_url: str, name: str, part: str, num_samples: int, env_kwargs: str) -> dict:
    """the policy served at ``base_url`` under the RL recipe's rollout contract (--training_config)"""
    return _episodes(row, name, part, num_samples, env_kwargs, base_url, "policy", ["--training_config", RECIPE], {})


@app.function(image=image, cpu=WORKER_CPU, memory=WORKER_MEMORY, timeout=12 * 3600, volumes={VOLUME_ROOT: volume},
              max_containers=16, secrets=[modal.Secret.from_name("openrouter")])
def teacher_part(row: str, model: str, name: str, part: str, num_samples: int, env_kwargs: str, cap_usd: float,
                 max_turns: int, provider: str, max_tokens: int) -> dict:
    """a teacher on OpenRouter through a spend proxy served from this process (where Modal is importable); every proxy
    of the run adds its spend to one modal.Dict and refuses requests once the run's sum reaches ``cap_usd``. Its ledger is
    written to /tmp while the input runs (a Volume refuses reload() with a file open on it) and copied to runs/<name>/."""
    _prepare()
    ledger_path = f"/tmp/spend_{part}.jsonl"
    shared = modal.Dict.from_name(f"trl-spend-{name}", create_if_missing=True)
    try:
        with spend_proxy(cap_usd, ledger_path, shared, part, PROXY_PORT, os.environ["OPENROUTER_API_KEY"]) as url:
            return _episodes(row, name, part, num_samples, env_kwargs, url, model, teacher_args(max_tokens, max_turns),
                             teacher_env(provider))
    finally:
        if Path(ledger_path).exists():
            shutil.copy(ledger_path, f"{VOLUME_ROOT}/runs/{name}/spend_{part}.jsonl")
            volume.commit()


def _report(results) -> None:
    """one JSON line per finished input (its log's tail apart), as each finishes"""
    for res in results:
        res = res if isinstance(res, dict) else {"error": f"{type(res).__name__}: {res}"}
        print(json.dumps({k: v for k, v in res.items() if k != "tail"}), flush=True)
        if res.get("returncode"):
            print(res.get("tail", "")[-1500:], flush=True)


@app.local_entrypoint()
def census(name: str, base_url: str, splits: str = "train,dev", num_samples: int = 8, effort: str = "",
           families: str = "", per_family: int = 0, max_runs: int = 0) -> None:
    """The base model on the RL tasks (data/<split>/<split>.jsonl) under the RL recipe's contract, ``num_samples``
    episodes each, one input per task (heavy tasks in chunks); ``effort`` overrides the recipe's reasoning effort (none
    by default: the census measures what RL starts from); ``families`` / ``per_family`` cut a pilot. Launch with
    ``modal run --detach`` so the run outlives this client; rerunning the same name resumes it."""
    rows = select_rows(REPO / "trainium_rl" / "data", splits, families, per_family)
    parts = plan_parts(rows, num_samples, HEAVY_CHUNK, PLAN_MEM_GB)
    # the judges' measure (correct x physical limit / time), not the recipe's training log scale
    env_kwargs = json.dumps({"train_reward": "physical", **({"reasoning_effort": effort} if effort else {}),
                             **({"max_runs": max_runs} if max_runs else {})})  # max_runs: graded drafts (the recipe's 1)
    print(f"census {name}: {len(parts)} inputs, {sum(k for _, _, k in parts)} episodes, effort {effort or 'recipe'}, "
          f"drafts {max_runs or 'recipe'}",
          flush=True)
    _report(census_part.starmap([(r, base_url, name, part, k, env_kwargs) for r, part, k in parts],
                                return_exceptions=True, order_outputs=False))


@app.local_entrypoint()
def teacher(name: str, model: str, cap_usd: float, splits: str = "train", num_samples: int = 1, effort: str = "high",
            max_turns: int = 8, families: str = "", per_family: int = 0, provider: str = "",
            max_tokens: int = TEACHER_MAX_TOKENS, ids: str = "", max_runs: int = 0) -> None:
    """A teacher's episodes on the train tasks, frontier families first, under one dollar cap over every container;
    ``provider`` is OpenRouter's routing object as JSON (Kimi: third-party bf16/fp8 hosts only). Launch with
    ``modal run --detach``; rerunning the same name resumes it and its spend."""
    rows = select_rows(REPO / "trainium_rl" / "data", splits, families, per_family)
    if ids:
        want = set(ids.split(","))
        rows = [r for r in rows if json.loads(r)["task_id"] in want]
        missing = want - {json.loads(r)["task_id"] for r in rows}
        if missing:
            raise SystemExit(f"teacher: task ids not in split(s) {splits}: {sorted(missing)[:5]}")
    parts = plan_parts(rows, num_samples, 1, PLAN_MEM_GB)
    if ids:  # the order given is the priority (a dollar cap cuts the tail): kept over plan_parts' family order
        rank = {t: n for n, t in enumerate(ids.split(","))}
        parts.sort(key=lambda p: (rank[p[1].split("__", 1)[0]], p[1]))  # a part: <id>[__<variant>]__c<n>
    # the RL recipe's environment contract (graded drafts, submission), so the trajectories are cold-start data in RL's format
    with open(REPO / RECIPE) as f:
        env_kwargs = json.dumps({**yaml.safe_load(f)["environment_kwargs"], "reasoning_effort": effort,
                                 **({"max_runs": max_runs} if max_runs else {})})  # max_runs: graded drafts
    print(f"teacher {name} ({model}): {len(parts)} inputs, cap ${cap_usd}, env {env_kwargs}", flush=True)
    _report(teacher_part.starmap([(r, model, name, part, k, env_kwargs, cap_usd, max_turns, provider, max_tokens)
                                  for r, part, k in parts], return_exceptions=True, order_outputs=False))


@app.function(image=image, cpu=WORKER_CPU, memory=WORKER_MEMORY, timeout=4 * 3600)
def checks(pytest_args: str = "trainium_rl/tests -q -x -p no:cacheprovider") -> dict:
    """The package's tests and the Halo selftest (run_eval.sh --selftest, the judges' first command) on a clean
    container of the public image, the engine cache built first as a launch builds it."""
    _prepare()
    env = {**os.environ, "PYTHONPATH": WORKSPACE, "HALO_SANDBOX_BACKEND": sandbox_backend(WORKSPACE)}
    out = {"sandbox": env["HALO_SANDBOX_BACKEND"]}
    for key, cmd in (("selftest", ["bash", "trainium_rl/eval/run_eval.sh", "--selftest"]),
                     ("warm", [sys.executable, "-m", "trainium_rl.grader.warm"]),
                     ("pytest", [sys.executable, "-m", "pytest", *pytest_args.split()])):
        t0 = time.time()
        r = subprocess.run(cmd, cwd=WORKSPACE, env=env, capture_output=True, text=True)
        out[key] = {"returncode": r.returncode, "sec": round(time.time() - t0), "tail": (r.stdout + r.stderr)[-6000:]}
    return out


@app.local_entrypoint()
def run_checks(pytest_args: str = "trainium_rl/tests -q -x -p no:cacheprovider") -> None:
    res = checks.remote(pytest_args)
    for key in ("selftest", "warm", "pytest"):
        print(f"===== {key}: returncode {res[key]['returncode']} in {res[key]['sec']} s (sandbox {res['sandbox']})")
        print(res[key]["tail"])


def _cpu_model() -> str:
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "?"


@app.function(image=image, cpu=1.0, timeout=600)
def task_ids(kind: str) -> list[str]:
    """every production task id, or the fp8-designated ones (kind "fp8"), as the image's code builds them"""
    _prepare()
    ids = _in_child(IDS_CODE, kind, 600)
    if isinstance(ids, dict):
        raise RuntimeError(f"listing the tasks failed: {ids['error']}")
    return ids


@app.local_entrypoint()
def fp8_tolerances() -> None:
    path = REPO / "trainium_rl" / "tasks" / "v2_fp8_tol.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    ids = task_ids.remote("fp8")
    t0 = time.time()
    for tid, got in zip(ids, fp8_tol.map(ids, return_exceptions=True)):
        if isinstance(got, BaseException) or "error" in got:
            raise RuntimeError(f"fp8 tolerances failed on {tid}: {got}")
        merged.update({k: v for k, v in got.items()})
    path.write_text(json.dumps(merged, indent=0, sort_keys=True))
    print(f"{len(merged)} case tolerances over {len(ids)} fp8 tasks in {time.time() - t0:.0f} s -> {path}")


@app.local_entrypoint()
def baselines(out: str, ids: str = "", caps_from: str = "trainium_rl/data/v2/precompute.jsonl") -> None:
    """every task's baseline row (or ``ids``), each under the address-space cap its earlier row was timed under (a few
    tasks need more than AS_MB); rows already in ``out`` without an error are kept"""
    caps = {}
    if Path(caps_from).exists():
        caps = {r["id"]: r["as_limit_mb"] for r in map(json.loads, open(caps_from)) if r.get("as_limit_mb")}
    want = ids.split(",") if ids else task_ids.remote("all")
    done = set()
    if Path(out).exists():
        done = {r["id"] for r in map(json.loads, open(out)) if "error" not in r}
    todo = [t for t in want if t not in done]
    print(f"{len(todo)} baselines to run ({len(done)} already in {out})")
    if not todo:
        return
    smoke = baseline.remote(todo[0], caps.get(todo[0], AS_MB))
    if baseline_infra_fault(smoke):
        raise SystemExit(f"baselines: smoke task {todo[0]} failed on infrastructure, nothing written: {baseline_infra_fault(smoke)}")
    with open(out, "a") as f:
        rows = [smoke]
        rest = baseline.starmap([(t, caps.get(t, AS_MB)) for t in todo[1:]], return_exceptions=True)
        for tid, row in zip(todo, itertools.chain(rows, rest), strict=True):
            if isinstance(row, BaseException):
                row = {"id": tid, "error": f"{type(row).__name__}: {row}"}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps({k: row.get(k) for k in ("id", "template_ok", "template_ns", "expert_ns", "sec", "error")})[:400])
            if baseline_infra_fault(row):
                raise SystemExit(f"baselines: {tid} failed on infrastructure, stopping: {baseline_infra_fault(row)}")


def baseline_infra_fault(row: dict) -> str | None:
    """why a baseline row shows the chip or the bundle itself failing (not the kernel), or None: a template that passes
    correctness must come back timed, stamped with the bundle's hash"""
    for side in ("template", "expert"):
        alarm = str(row.get(f"{side}_alarm") or "")
        if alarm.startswith(("chip error", "chip bundle")):
            return f"{side}: {alarm[:300]}"
    if row.get("template_ok") and (row.get("template_ns") is None or not row.get("chip_hash")):
        return f"template correct but untimed or unstamped (template_ns={row.get('template_ns')}, chip_hash={row.get('chip_hash')})"
    return None


@app.local_entrypoint()
def dropin(out: str, data: str = "trainium_rl/data", ids: str = "") -> None:
    """one task per family (its cheapest), across every split, or the tasks ``ids``: the reward's own grade of the
    starting kernel must give back its stored baseline time exactly; reports each grade's wall, CPU and peak memory
    over every process"""
    tasks = [json.loads(json.loads(line)["answer"]) for s in ("train", "dev", "eval")
             for line in open(Path(data) / s / f"{s}.jsonl")]
    pick = {}
    if ids:
        want = ids.split(",")
        pick = {t["id"]: t for t in tasks if t["id"] in want}
        if len(pick) != len(set(want)):
            raise SystemExit(f"dropin: unknown task ids {sorted(set(want) - set(pick))[:5]}")
    else:
        for t in sorted(tasks, key=lambda t: t["template_score_sec"]):
            pick.setdefault(t["family"], t)
    res = list(dropin_one.map([json.dumps(t) for t in pick.values()], return_exceptions=True))
    res = [r if not isinstance(r, BaseException) else {"error": str(r)} for r in res]
    Path(out).write_text(json.dumps(res, indent=1))
    ok = [r for r in res if r.get("correct") and r.get("exact")]
    print(f"drop-in: {len(ok)}/{len(res)} families correct and exact")
    for r in res:
        print(json.dumps({k: r.get(k) for k in ("id", "correct", "exact", "pred_ns", "template_ns", "grade_wall_s",
                                                "grade_cpu_core_s", "grade_peak_rss_gb", "warm_s", "sandbox", "unscored",
                                                "error")})[:400])


@app.function(image=image, cpu=float(CORES // 2), memory=(16384, 196608), timeout=TASK_TIMEOUT_S, max_containers=64)
def regrade_one(task_json: str, code: str) -> dict:
    """one recorded submission graded again by the reward's own grade() (submit mode) on this image's bundle"""
    _prepare()
    os.environ["HALO_SANDBOX_BACKEND"] = sandbox_backend(WORKSPACE)
    Path("/tmp/job.json").write_text(json.dumps({"task": json.loads(task_json), "code": code}))
    return _in_child(REGRADE_CODE, "/tmp/job.json", TASK_TIMEOUT_S)


@app.function(image=image, cpu=1.0, timeout=1800, volumes={VOLUME_ROOT: volume})
def run_files(name: str) -> dict:
    """every trajectory file (*.jsonl, alarm ledgers aside) of the Volume run ``name``: {file name: text}"""
    volume.reload()
    root = Path(VOLUME_ROOT) / "runs" / name
    return {p.name: p.read_text() for p in sorted(root.glob("*.jsonl")) if not p.name.startswith(("alarms_", "spend_"))}


def submitted_code(episode: dict) -> str | None:
    """the kernel of the episode's last submit_kernel call (the one its grade is for), or None without one"""
    code = None
    for m in episode.get("messages") or []:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") == "submit_kernel":
                args = fn.get("arguments")
                args = json.loads(args) if isinstance(args, str) else args
                code = args.get("kernel")
    return code


@app.local_entrypoint()
def regrade(out: str, runs: str = "", local: str = "", data: str = "trainium_rl/data", split: str = "") -> None:
    """Every submission of the trajectory files of the Volume runs ``runs`` and the local directories ``local`` graded
    again on this bundle; writes each file to ``out`` with info.grade replaced (the earlier one kept as
    info.grade_then) so trainium_rl.data.sft_rows selects on this chip's grades, plus out/regrade.jsonl (one row per
    submission). A regrade that fails on infrastructure stops the run: nothing is written for a half-graded set. ``split``
    keeps only the submissions on that split's tasks (the train split first: the cold-start data)."""
    tasks = {}
    for s in (split,) if split else ("train", "dev", "eval"):
        for line in open(Path(data) / s / f"{s}.jsonl"):
            t = json.loads(json.loads(line)["answer"])
            tasks[t["id"]] = t
    files = {}
    for name in filter(None, runs.split(",")):
        files.update({f"{name}__{k}": v for k, v in run_files.remote(name).items()})
    for d in filter(None, local.split(",")):
        files.update({f"{Path(d).name}__{p.name}": p.read_text() for p in sorted(Path(d).glob("*.jsonl"))
                      if not p.name.startswith(("alarms_", "spend_"))})
    parsed = {k: [json.loads(line) for line in v.splitlines() if line.strip()] for k, v in files.items()}
    jobs = [(k, i, ep) for k, eps in parsed.items() for i, ep in enumerate(eps)
            if ep.get("type") != "meta" and submitted_code(ep) and str(ep.get("id")) in tasks]
    left = sorted({str(ep.get("id")) for eps in parsed.values() for ep in eps
                   if ep.get("type") != "meta" and submitted_code(ep) and str(ep.get("id")) not in tasks})
    print(f"regrade: {len(files)} files, {len(jobs)} submissions; left out (not in split {split or 'any'}): "
          f"{len(left)} tasks {left[:8]}", flush=True)
    results = regrade_one.starmap([(json.dumps(tasks[str(ep["id"])]), submitted_code(ep)) for _, _, ep in jobs],
                                  return_exceptions=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    rows = []
    for (k, i, ep), g in zip(jobs, results, strict=True):
        if isinstance(g, BaseException) or "error" in g:
            raise SystemExit(f"regrade: {k} episode {i} failed on infrastructure: {g if isinstance(g, BaseException) else g['error'][-800:]}")
        then = (ep.get("info") or {}).get("grade") or {}
        ep.setdefault("info", {})["grade_then"] = then
        ep["info"]["grade"] = g
        rows.append({"file": k, "episode": i, "task_id": str(ep["id"]), "chip_hash": g.get("chip_hash"),
                     "correct_then": then.get("correct"), "correct_now": g.get("correct"),
                     "pred_ns_then": then.get("pred_ns"), "pred_ns_now": g.get("pred_ns"),
                     "objective_then": then.get("objective"), "objective_now": g.get("objective"),
                     "unscored_then": then.get("unscored"), "unscored_now": g.get("unscored"),
                     "undefined_now": g.get("undefined"), "quarantine_now": g.get("quarantine")})
    for k, eps in parsed.items():
        with open(Path(out) / k, "w", encoding="utf8") as f:
            for ep in eps:
                f.write(json.dumps(ep) + "\n")
    with open(Path(out) / "regrade.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    flips = [r for r in rows if bool(r["correct_then"]) != bool(r["correct_now"])]
    print(json.dumps({"submissions": len(rows), "correct_now": sum(bool(r["correct_now"]) for r in rows),
                      "correct_then": sum(bool(r["correct_then"]) for r in rows), "flips": len(flips),
                      "unscored_now": sum(bool(r["unscored_now"]) for r in rows),
                      "hashes": sorted({str(r["chip_hash"]) for r in rows})}))
    for r in flips:
        print("flip", json.dumps(r))


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800)
def build_rows(precompute: str) -> bytes:
    """the train / dev / eval task rows and the RL DatasetDict from ``precompute`` (the baselines jsonl) on this image's
    bundle, as a tar of trainium_rl/data/{train,dev,eval,rl}"""
    _prepare()
    Path("trainium_rl/data/v2/precompute.jsonl").write_text(precompute)
    env = {**os.environ, "PYTHONPATH": WORKSPACE}
    for split in ("train", "dev", "eval"):
        subprocess.run([sys.executable, "-m", "trainium_rl.tasks.dataset", "--split", split, "--out",
                        f"trainium_rl/data/{split}"], cwd=WORKSPACE, env=env, check=True)
    shutil.rmtree("trainium_rl/data/rl", ignore_errors=True)
    subprocess.run([sys.executable, "-m", "trainium_rl.data.build_rl_dataset", "--out", "trainium_rl/data/rl"],
                   cwd=WORKSPACE, env=env, check=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in ("train", "dev", "eval", "rl"):
            tar.add(f"trainium_rl/data/{d}", arcname=d)
    return buf.getvalue()


@app.local_entrypoint()
def rows(precompute: str = "trainium_rl/data/v2/precompute.jsonl", out: str = "trainium_rl/data") -> None:
    """rebuild the task rows from ``precompute`` and unpack them over ``out``"""
    blob = build_rows.remote(Path(precompute).read_text())
    for d in ("train", "dev", "eval", "rl"):
        shutil.rmtree(Path(out) / d, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(out, filter="data")
    print(f"rows rebuilt from {precompute} into {out}")


DIAG_CODE = """
import io, json, os, sys, tarfile, tempfile
import numpy as np
job = json.loads(open(sys.argv[1]).read())
from trainium_rl.grader import run_kernel as RK
from trainium_rl.grader import kernel_worker as KW
from trainium_rl.tasks import v2
task = job["task"]
art = tempfile.mkdtemp(prefix="diag_")
os.chdir(art)
status = {}
KW._compile({"header": RK.HEADER, "kernel_src": job["code"], "lnc": RK.LNC, "program_opts": list(RK.PROGRAM_OPTS),
             "inputs": [[list(a.shape), str(a.dtype)] for a in v2.placeholder_inputs(task)]}, status)
with open(os.path.join(art, "status.json"), "w") as f:
    json.dump(status, f)
pargs, _ = v2.build_case(task, task["production"]) if task.get("production") else (v2.placeholder_inputs(task), None)
np.savez(os.path.join(art, "prod_inputs.npz"), *[np.asarray(a) for a in pargs])
with open(os.path.join(art, "kernel.py"), "w") as f:
    f.write(job["code"])
with tarfile.open("/tmp/diag.tgz", "w:gz", dereference=True) as tar:
    tar.add(art, arcname=task["id"])
print("@@OUT@@" + json.dumps({"tgz": "/tmp/diag.tgz"}))
"""


@app.function(image=image, cpu=4.0, memory=(16384, 65536), timeout=3600)
def diag_compile(task_json: str, code: str) -> bytes:
    """one recorded kernel compiled at its task's shapes as the judge compiles it: the program directory and the
    production inputs (prod_inputs.npz), as a tar, for stepping the chip through it off the reward path"""
    _prepare()
    Path("/tmp/job.json").write_text(json.dumps({"task": json.loads(task_json), "code": code}))
    out = _in_child(DIAG_CODE, "/tmp/job.json", 3000)
    if "tgz" not in out:
        raise RuntimeError(f"diag compile failed: {str(out)[-1500:]}")
    return Path(out["tgz"]).read_bytes()


@app.local_entrypoint()
def diag(trajectories: str, ids: str, out: str, data: str = "trainium_rl/data") -> None:
    """the submitted kernels of the tasks ``ids`` from the trajectory files under ``trajectories`` (or their starting
    kernels: ``trajectories=templates``) compiled for diagnosis into ``out``/<task id>/ (the first submission of each task)"""
    want = set(ids.split(","))
    tasks = {}
    for s in ("train", "dev", "eval"):
        for line in open(Path(data) / s / f"{s}.jsonl"):
            t = json.loads(json.loads(line)["answer"])
            tasks[t["id"]] = t
    jobs = {t: tasks[t]["template"] for t in want} if trajectories == "templates" else {}
    for p in [] if trajectories == "templates" else sorted(Path(trajectories).glob("*.jsonl")):
        if p.name.startswith(("alarms_", "spend_")):
            continue
        for line in p.read_text(encoding="utf8").splitlines():
            ep = json.loads(line)
            if ep.get("type") != "meta" and str(ep.get("id")) in want and str(ep["id"]) not in jobs and submitted_code(ep):
                jobs[str(ep["id"])] = submitted_code(ep)
    Path(out).mkdir(parents=True, exist_ok=True)
    for tid, blob in zip(jobs, diag_compile.starmap([(json.dumps(tasks[t]), c) for t, c in jobs.items()]), strict=True):
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            tar.extractall(out, filter="data")
        print(f"diag {tid} -> {Path(out) / tid}")


GRADE_FULL_CODE = """
import json, sys
import numpy as np
job = json.loads(open(sys.argv[1]).read())
from trainium_rl.grader.grade import grade, warm_numba_cache, engine_stamp
warm_numba_cache([job["task"]])
g = grade(job["task"], job["code"], "submit")
feats = np._core._multiarray_umath.__cpu_features__ if hasattr(np, "_core") else np.core._multiarray_umath.__cpu_features__
g["host_numpy_simd"] = sorted(k for k, v in feats.items() if v and k.startswith("AVX"))
g["host_engine_stamp"] = {k: v for k, v in engine_stamp().items() if k in ("cpu", "cpu_features")}
print("@@OUT@@" + json.dumps(g, default=str)[:60000])
"""


RL_GRADE_CODE = """
import json, sys
job = json.loads(open(sys.argv[1]).read())
from trainium_rl.grader.grade import grade
from trainium_rl.grader.remote import FINGERPRINT_KEY, grader_fingerprint
g = grade(job["task"], job["code"], job["mode"])
g[FINGERPRINT_KEY] = grader_fingerprint()
print("@@OUT@@" + json.dumps(g))
"""
rl_grade_warmed = False  # this container built the chip engine cache (grader.warm: every engine path family)


@app.function(image=image, cpu=float(CORES), memory=(16384, 196608), timeout=RL_GRADE_TIMEOUT_S, max_containers=RL_GRADERS,
              scaledown_window=900)
def rl_grade(task_json: str, code: str, mode: str) -> dict:
    """one training episode's grade() (grader.remote): the judge's result, or the grading child's error and exit code"""
    global rl_grade_warmed
    _prepare()
    os.environ["HALO_SANDBOX_BACKEND"] = sandbox_backend(WORKSPACE)
    if not rl_grade_warmed:
        warm = subprocess.run([sys.executable, "-m", "trainium_rl.grader.warm"], cwd=WORKSPACE, capture_output=True,
                              text=True, env={**os.environ, "PYTHONPATH": WORKSPACE})
        if warm.returncode != 0:
            return {"error": "chip engine cache build failed: " + (warm.stdout + warm.stderr)[-1500:], "returncode": warm.returncode}
        rl_grade_warmed = True
    job = Path(f"/tmp/rl_job_{os.getpid()}_{time.time_ns()}.json")
    job.write_text(json.dumps({"task": json.loads(task_json), "code": code, "mode": mode}))
    try:
        return _in_child(RL_GRADE_CODE, str(job), RL_GRADE_TIMEOUT_S)
    finally:
        job.unlink(missing_ok=True)


@app.function(image=image, cpu=float(CORES // 2), memory=(16384, 196608), timeout=TASK_TIMEOUT_S, max_containers=16)
def grade_full(task_json: str, code: str, hashseed: str = "") -> dict:
    """the reward's whole grade() result for one kernel (every field the judge returns), for diagnosing a grade;
    ``hashseed`` pins the grading child's PYTHONHASHSEED (a reproducibility probe)"""
    _prepare()
    if hashseed:
        os.environ["PYTHONHASHSEED"] = hashseed
    os.environ["HALO_SANDBOX_BACKEND"] = sandbox_backend(WORKSPACE)
    Path("/tmp/job.json").write_text(json.dumps({"task": json.loads(task_json), "code": code}))
    out = _in_child(GRADE_FULL_CODE, "/tmp/job.json", TASK_TIMEOUT_S)
    out["host_cpu_model"] = _cpu_model()
    return out


@app.function(image=image, cpu=float(CORES // 2), memory=(16384, 196608), timeout=TASK_TIMEOUT_S, max_containers=RL_GRADERS)
def transplant_one(task_json: str, code: str) -> dict:
    """grade_full's grade of one kernel on one task, under the training run's container cap (many short grades)"""
    return grade_full.local(task_json, code)


@app.local_entrypoint()
def transplant(pairs: str, out: str, data: str = "trainium_rl/data") -> None:
    """each (sibling task, kernel) of ``pairs`` (JSON list of {sibling, kernel, ...}) graded on every hidden case of the
    sibling; ``out`` gets one JSON line per pair: the pair plus correct, pred_ns, unscored, error"""
    tasks = {t["id"]: t for t in (json.loads(json.loads(line)["answer"])
                                 for line in open(Path(data) / "train" / "train.jsonl", encoding="utf8"))}
    todo = json.loads(Path(pairs).read_text())
    n_ok = 0
    with open(out, "w", encoding="utf8") as f:
        for p, g in zip(todo, transplant_one.starmap([(json.dumps(tasks[p["sibling"]]), p["kernel"]) for p in todo],
                                                     return_exceptions=True), strict=True):
            g = g if isinstance(g, dict) else {"error": f"{type(g).__name__}: {g}"}
            row = {**p, **{k: g.get(k) for k in ("correct", "pred_ns", "unscored", "objective", "error")}}
            n_ok += bool(row["correct"]) and not row["unscored"]
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(f"transplant: {n_ok}/{len(todo)} correct on every hidden case of the sibling")


@app.local_entrypoint()
def grade_templates(ids: str, out: str, data: str = "trainium_rl/data", seeds: str = "") -> None:
    """the whole grade() result of the starting kernel of each task in ``ids``, written to ``out`` (JSON); ``seeds``
    (comma list, '' = unpinned) grades each once per PYTHONHASHSEED value"""
    want = ids.split(",")
    tasks = {t["id"]: t for s in ("train", "dev", "eval")
             for t in (json.loads(json.loads(line)["answer"]) for line in open(Path(data) / s / f"{s}.jsonl"))}
    if set(want) - set(tasks):
        raise SystemExit(f"grade_templates: unknown task ids {sorted(set(want) - set(tasks))}")
    runs = [(t, h) for t in want for h in (seeds.split(",") if seeds else [""])]
    res = list(grade_full.starmap([(json.dumps(tasks[t]), tasks[t]["template"], h) for t, h in runs]))
    Path(out).write_text(json.dumps({f"{t}|seed={h}|run={i}": r for i, ((t, h), r) in enumerate(zip(runs, res, strict=True))}, indent=1))
    print(f"wrote {out}")

MEMORY_DIAG_CODE = r"""
import json, os, resource, sys, threading, time
from trainium_rl.grader import run_kernel as RK
from trainium_rl.tasks import v2
task = json.loads(open(sys.argv[1]).read()); cap = int(sys.argv[2])
if cap:
    resource.setrlimit(resource.RLIMIT_AS, (cap << 20, cap << 20))
peak = {"rss_kb": 0, "vm_kb": 0, "worker_vm_kb": 0, "worker_rss_kb": 0, "worker_threads": 0}
stop = threading.Event()
me = os.getpid()
def scan():
    while not stop.is_set():
        tot = 0
        for p in os.listdir("/proc"):
            if not p.isdigit():
                continue
            try:
                st = dict(l.split(":", 1) for l in open(f"/proc/{p}/status") if ":" in l)
                cmd = open(f"/proc/{p}/cmdline", "rb").read()
            except OSError:
                continue
            rss = int(st.get("VmRSS", "0 kB").split()[0]); vm = int(st.get("VmSize", "0 kB").split()[0]); tot += rss
            if b"plan.json" in cmd:
                peak["worker_vm_kb"] = max(peak["worker_vm_kb"], vm); peak["worker_rss_kb"] = max(peak["worker_rss_kb"], rss)
                peak["worker_threads"] = max(peak["worker_threads"], int(st.get("Threads", "0").strip()))
        peak["rss_kb"] = max(peak["rss_kb"], tot)
        stop.wait(0.05)
def events():
    out = {}
    for f in ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory/memory.oom_control"):
        try: out[f] = open(f).read().strip()
        except OSError as e: out[f] = repr(e)
    return out
before = events()
th = threading.Thread(target=scan, daemon=True); th.start()
t0 = time.time()
cases = [*task["cases"], task["production"]]  # what a submit simulates (scoring.grade_v2)
ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
res = RK.run({"kernel_src": task["template"], "task": task, "cases": cases, "compile": False, "stop_on_fail": True})
ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
peak["children_cpu_s"] = round((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime), 1); peak["nproc"] = os.cpu_count()
stop.set(); th.join()
print("@@OUT@@" + json.dumps({"cap_mb": cap, "wall_s": round(time.time() - t0, 1), "cases": res.get("cases"),
      "worker_retry": res.get("worker_retry"), "peak": peak, "events_before": before, "events_after": events(),
      "case_dims": [c["dims"] for c in cases], "memory_limit_mb": task["memory_limit_mb"]}))
"""


@app.function(image=image, cpu=float(CORES // 2), memory=(16384, 196608), timeout=3600)
def memory_diag_one(task_json: str, cap_mb: int) -> dict:
    """the judge on a task's first case run directly (no sandbox), under ``cap_mb`` of address space (0: none), with every
    process's peak RSS / VmSize and the container's OOM counters: why a worker dies with no status"""
    _prepare()
    Path("/tmp/task.json").write_text(task_json)
    return _in_child_cap(cap_mb)


def _in_child_cap(cap_mb: int) -> dict:
    r = subprocess.run([sys.executable, "-c", MEMORY_DIAG_CODE, "/tmp/task.json", str(cap_mb)], capture_output=True, text=True,
                       timeout=3000, cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": WORKSPACE})
    i = r.stdout.rfind("@@OUT@@")
    if i < 0:
        return {"cap_mb": cap_mb, "returncode": r.returncode, "error": (r.stderr or r.stdout)[-3000:]}
    return json.loads(r.stdout[i + len("@@OUT@@"):].split("\n", 1)[0])


@app.local_entrypoint()
def memory_diag(task_id: str, data: str = "trainium_rl/data") -> None:
    task = next(t for s in ("train", "dev", "eval")
                for t in (json.loads(json.loads(line)["answer"]) for line in open(Path(data) / s / f"{s}.jsonl"))
                if t["id"] == task_id)
    for r in memory_diag_one.starmap([(json.dumps(task), task["memory_limit_mb"]), (json.dumps(task), 0)]):
        print(json.dumps(r, indent=1)[:5000])


@app.function(image=image, cpu=4.0, memory=16384, timeout=1800, volumes={VOLUME_ROOT: volume})
def build_sft_one(files: dict[str, str], name: str, args: list[str]) -> str:
    """trainium_rl.data.sft_rows over these trajectory files (regraded: info.grade is this chip's), its rows written to the
    Volume at data/<name>/ (the SFT recipe's dataset path); returns its log"""
    _prepare()
    src = Path("/tmp/sft_in")
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir()
    for k, v in files.items():
        (src / k).write_text(v)
    out = Path(VOLUME_ROOT) / "data" / name
    shutil.rmtree(out, ignore_errors=True)
    r = subprocess.run([sys.executable, "-m", "trainium_rl.data.sft_rows", "--trajectories", *sorted(map(str, src.glob("*.jsonl"))),
                        "--out", str(out), *args], cwd=WORKSPACE, env={**os.environ, "PYTHONPATH": WORKSPACE},
                       capture_output=True, text=True)
    volume.commit()
    if r.returncode != 0:
        raise RuntimeError(f"sft_rows failed:\n{(r.stdout + r.stderr)[-3000:]}")
    return (r.stdout + r.stderr)[-3000:]


@app.local_entrypoint()
def build_sft(local: str, name: str = "sft_r0", args: str = "") -> None:
    """the cold-start rows from the regraded trajectory directories ``local`` (comma list; regrade.jsonl skipped)"""
    files = {f"{Path(d).name}__{p.name}": p.read_text(encoding="utf8") for d in local.split(",")
             for p in sorted(Path(d).glob("*.jsonl")) if p.name != "regrade.jsonl"}
    if not files:
        raise SystemExit(f"build_sft: no trajectory files under {local}")
    print(build_sft_one.remote(files, name, args.split()))
