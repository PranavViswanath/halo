"""Modal CPU jobs for the reward's offline work, each task in its own container on the public Halo image with the
reward's pinned toolchain: fp8 tolerances, baselines (trainium_rl.tasks.v2_precompute) and the drop-in proof (each
family's starting kernel through grade(), the reward's own path, against its stored baseline). Run from the repo root:

  modal run trainium_rl/modal/cpu.py::fp8_tolerances            # -> trainium_rl/tasks/v2_fp8_tol.json
  modal run trainium_rl/modal/cpu.py::baselines --out <rows.jsonl> [--ids a,b]
  modal run trainium_rl/modal/cpu.py::dropin --out <report.json>
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

WORKSPACE = "/workspace"
# the checkout on the client; in a container this module sits alone under /root and the repo is the image's /workspace
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(WORKSPACE)
sys.path.insert(0, str(REPO))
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

app = modal.App("trainium-rl-cpu")
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}")
    .entrypoint([])
    .apt_install("libarchive13", "bubblewrap")
    .pip_install("neuronx-cc==2.29.16866.0+afdc7c06", "nki==0.8.0", "numba==0.64.0", extra_index_url=NEURON_INDEX)
    .env({"NEURON_LOGICAL_NC_CONFIG": "2", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
          "HALO_CHIP_BUNDLE": f"{WORKSPACE}/trainium_rl/emulator/chipbundle",
          "HALO_SIM_WORKERS": str(CORES - 1), "HALO_CORNER_WORKERS": str(CORES), "OPENBLAS_NUM_THREADS": "1",
          "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2", "TMPDIR": "/tmp"})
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
              max_containers=48)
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
           families: str = "", per_family: int = 0) -> None:
    """The base model on the RL tasks (data/<split>/<split>.jsonl) under the RL recipe's contract, ``num_samples``
    episodes each, one input per task (heavy tasks in chunks); ``effort`` overrides the recipe's reasoning effort (none
    by default: the census measures what RL starts from); ``families`` / ``per_family`` cut a pilot. Launch with
    ``modal run --detach`` so the run outlives this client; rerunning the same name resumes it."""
    rows = select_rows(REPO / "trainium_rl" / "data", splits, families, per_family)
    parts = plan_parts(rows, num_samples, HEAVY_CHUNK, PLAN_MEM_GB)
    env_kwargs = json.dumps({"reasoning_effort": effort} if effort else {})
    print(f"census {name}: {len(parts)} inputs, {sum(k for _, _, k in parts)} episodes, effort {effort or 'recipe'}",
          flush=True)
    _report(census_part.starmap([(r, base_url, name, part, k, env_kwargs) for r, part, k in parts],
                                return_exceptions=True, order_outputs=False))


@app.local_entrypoint()
def teacher(name: str, model: str, cap_usd: float, splits: str = "train", num_samples: int = 1, effort: str = "high",
            max_turns: int = 8, families: str = "", per_family: int = 0, provider: str = "",
            max_tokens: int = TEACHER_MAX_TOKENS) -> None:
    """A teacher's episodes on the train tasks, frontier families first, under one dollar cap over every container;
    ``provider`` is OpenRouter's routing object as JSON (Kimi: third-party bf16/fp8 hosts only). Launch with
    ``modal run --detach``; rerunning the same name resumes it and its spend."""
    rows = select_rows(REPO / "trainium_rl" / "data", splits, families, per_family)
    parts = plan_parts(rows, num_samples, 1, PLAN_MEM_GB)
    env_kwargs = json.dumps({"reasoning_effort": effort})
    print(f"teacher {name} ({model}): {len(parts)} inputs, cap ${cap_usd}", flush=True)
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
    with open(out, "a") as f:
        for tid, row in zip(todo, baseline.starmap([(t, caps.get(t, AS_MB)) for t in todo], return_exceptions=True)):
            if isinstance(row, BaseException):
                row = {"id": tid, "error": f"{type(row).__name__}: {row}"}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps({k: row.get(k) for k in ("id", "template_ok", "template_ns", "expert_ns", "sec", "error")})[:400])


@app.local_entrypoint()
def dropin(out: str, data: str = "trainium_rl/data", ids: str = "") -> None:
    """one task per family (its cheapest), across every split, or the tasks ``ids``: the reward's own grade of the
    starting kernel must give back its stored baseline time exactly; reports each grade's wall, CPU and peak memory
    over every process"""
    tasks = [json.loads(json.loads(line)["answer"]) for s in ("train", "dev", "eval")
             for line in open(Path(data) / s / f"{s}.jsonl")]
    pick = {}
    if ids:
        pick = {t["id"]: t for t in tasks if t["id"] in ids.split(",")}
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
