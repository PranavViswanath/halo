"""Environmental GRPO for the NKI kernel model on one Modal B200:8 container: two vLLM servers (TP=2, GPUs 0-3) from
Halo's official vLLM image beside the trainer (GPUs 4-7) from Halo's official training image, in the recipe's layout.
One container because Halo's weight-sync rendezvous is IPv4-only and Modal's container network is IPv6-only.

The vLLM image's whole Python environment (its dist-packages, CUDA, server patches and parser plugins) is copied into a
venv of its own (/opt/vllm-venv): the server runs on that interpreter with its own PYTHONPATH and LD_LIBRARY_PATH, so it
sees none of the trainer's packages and the trainer none of its.

  modal run trainium_rl/modal/rl.py::inspect                  # CPU: both stacks import, identity patch, toolchain
  modal run trainium_rl/modal/rl.py::serve_check              # B200:8: servers, /server_info, chat probe, sync probe
  modal run trainium_rl/modal/rl.py::train --run <name> --extra "--max_steps=2 ..."
"""

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

# the checkout on the client; in a container this module sits alone and the repo is the image's /workspace
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
sys.path.insert(0, str(REPO))
from trainium_rl.emulator.chip_reward import SIMD_PIN_ENV  # noqa: E402 - the repo is on the path only from here
from trainium_rl.rl.tripwires import CopyShare, CorrectnessDecay, HeldOutRate, SubmissionLog  # noqa: E402

HALO_TAG = "1.3.0"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_TAG}"
NEURON_INDEX = "https://pip.repos.neuron.amazonaws.com"
WORKSPACE = "/workspace"
VOLUME_ROOT = "/mnt/trl"
VLLM_VENV = "/opt/vllm-venv"
VLLM_SITE = f"{VLLM_VENV}/lib/python3.12/site-packages"
VLLM_CUDA = "/opt/vllm-cuda"
VLLM_SRC_SITE = "/usr/local/lib/python3.12/dist-packages"
MODEL = "unsloth/gpt-oss-20b-BF16"
RECIPE = "trainium_rl/recipes/grpo-gptoss20b-nki-lora.yaml"
CHAT_TEMPLATE = f"{WORKSPACE}/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
# (port, GPUs) per server and the trainer's GPUs: the recipe's rollout_server_configs (8000/8001, group ports 51216/7)
SERVERS = ((8000, "0,1"), (8001, "2,3"))
TRAINER_GPUS = "4,5,6,7"
SERVER_STARTUP_S = 1500
CPUS = 64.0  # Modal's per-container ceiling
MEMORY_MB = 524_288
CHECK_TIMEOUT_S = 45 * 60
TRAIN_TIMEOUT_S = 24 * 3600

# the no-fabric NCCL recipe docker-compose.vllm.yml sets on both services: a skew between the two ends hangs the group
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL", "NCCL_DEBUG": "WARN"}
# what Dockerfile.vllm sets for the server process, with the venv's paths in place of the image's
VLLM_ENV = {
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "LD_LIBRARY_PATH": f"/usr/local/nvidia/lib64:/usr/local/nvidia/lib:{VLLM_CUDA}/lib64",
    "CUDA_HOME": VLLM_CUDA,
    "PATH": f"{VLLM_VENV}/bin:{VLLM_CUDA}/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_ENABLE_CUDA_COMPATIBILITY": "0",
}
CACHE_ENV = {"HF_HOME": f"{VOLUME_ROOT}/hf", "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets", "HALO_DATA_ROOT": VOLUME_ROOT}
# the vLLM image's interpreter setup, rebuilt as a venv: pyvenv.cfg without system site-packages, every .pth and
# console script repointed from the image's dist-packages to the venv's, and the `vllm` entry point on the venv python
VENV_SETUP = (
    f"mkdir -p {VLLM_VENV}/bin && ln -sf /usr/bin/python3.12 {VLLM_VENV}/bin/python3 "
    f"&& ln -sf python3 {VLLM_VENV}/bin/python "
    f"&& printf 'home = /usr/bin\\ninclude-system-site-packages = false\\nversion = 3.12.3\\n' > {VLLM_VENV}/pyvenv.cfg "
    f"&& find {VLLM_SITE} -maxdepth 1 -name '*.pth' -exec sed -i 's#{VLLM_SRC_SITE}#{VLLM_SITE}#g' {{}} + "
    f"&& sed -i '1s|.*|#!{VLLM_VENV}/bin/python3|' {VLLM_VENV}/bin/vllm"
)
# fails the build unless the venv interpreter sees only the vLLM stack (its torch, no trainer path) and every Halo source
# patch is in place (patch_vllm_source.py --verify, the check Dockerfile.vllm keeps for this)
VENV_VERIFY = (
    f"env -i PATH=/usr/bin:/bin PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat {VLLM_VENV}/bin/python3 -c \""
    "import sys, torch, vllm; "
    f"assert vllm.__file__.startswith('{VLLM_SITE}'), vllm.__file__; assert torch.__file__.startswith('{VLLM_SITE}'), torch.__file__; "
    f"assert not any(p.startswith('{VLLM_SRC_SITE}') or p.startswith('{WORKSPACE}') for p in sys.path), sys.path; "
    "assert vllm.__version__ == '0.32.0', vllm.__version__; print('vllm venv ok', vllm.__version__, torch.__version__)\" "
    f"&& cd /opt/halo-vllm && env -i PATH=/usr/bin:/bin {VLLM_VENV}/bin/python3 patch_vllm_source.py --verify "
    f"&& head -1 {VLLM_VENV}/bin/vllm | grep -qx '#!{VLLM_VENV}/bin/python3' && grep -q 'from vllm.entrypoints.cli.main import main' {VLLM_VENV}/bin/vllm"
)

app = modal.App("trainium-rl-gpu")
volume = modal.Volume.from_name("trainium-rl", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path(WORKSPACE)

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_TAG}")
    .entrypoint([])
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} {VLLM_SRC_SITE} {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /usr/local/cuda {VLLM_CUDA}",
            f"COPY --from={VLLM_IMAGE} /usr/local/bin/vllm {VLLM_VENV}/bin/vllm",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
            f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_text_tool_parser.py",
            f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_reasoning_parser.py /opt/gpt_oss_reasoning_parser.py",
            f"COPY --from={VLLM_IMAGE} /opt/halo /opt/halo-vllm",
        ]
    )
    .run_commands(VENV_SETUP, VENV_VERIFY)
    .apt_install("libarchive13", "bubblewrap")
    .pip_install("neuronx-cc==2.29.16866.0+afdc7c06", "nki==0.8.0", "numba==0.64.0", extra_index_url=NEURON_INDEX)
    .env({**CACHE_ENV, **NCCL_ENV, "TMPDIR": "/tmp", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "NEURON_LOGICAL_NC_CONFIG": "2", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2", "OPENBLAS_NUM_THREADS": "1",
          "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2",
          **SIMD_PIN_ENV})
    .add_local_dir(REPO / "trainium_rl", f"{WORKSPACE}/trainium_rl",
                   ignore=["**/__pycache__/**", "emulator/numba_cache/**", "data/records/**", "runs/**", "**/*.log"])
)


def _run_dir(run: str) -> Path:
    d = Path(VOLUME_ROOT) / "rl" / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def _vllm_command(port: int, model: str) -> list[str]:
    """the gpt-oss RL serving flags (agent-docs/models/gpt-oss.md, docker-compose.vllm.yml) with R3 capture for
    routing_replay: rollout"""
    return [
        f"{VLLM_VENV}/bin/vllm", "serve", model,
        "--port", str(port),
        "--tensor-parallel-size", "2",
        "--gpu-memory-utilization", "0.85",
        "--dtype", "auto",
        "--max-model-len", "131072",
        "--weight-transfer-config", '{"backend": "nccl"}',
        "--moe-backend", "triton",
        "--enable-return-routed-experts",
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser", "gpt_oss_text",
        "--chat-template", CHAT_TEMPLATE,
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
    ]


def _start_servers(run_dir: Path, model: str = MODEL) -> list[subprocess.Popen]:
    procs = []
    base = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_LIBRARY", "CUDA_HOME"))}
    for port, gpus in SERVERS:
        log = open(run_dir / f"vllm_{port}.log", "w")
        env = {**base, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": gpus}
        procs.append(subprocess.Popen(_vllm_command(port, model), env=env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp",
                                      start_new_session=True))
        print(f"vllm :{port} on GPUs {gpus}: pid {procs[-1].pid}", flush=True)
    return procs


def _get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _post(url: str, body: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_healthy(procs: list[subprocess.Popen], run_dir: Path) -> float:
    """seconds until every server answers /health; raises with the log tail when one exits or the deadline passes"""
    t0 = time.time()
    pending = {port for port, _ in SERVERS}
    while pending:
        for (port, _), p in zip(SERVERS, procs):
            if p.poll() is not None:
                tail = (run_dir / f"vllm_{port}.log").read_text()[-6000:]
                raise RuntimeError(f"vllm :{port} exited with {p.returncode} before it was healthy:\n{tail}")
            if port in pending:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                    pending.discard(port)
                    print(f"vllm :{port} healthy after {time.time() - t0:.0f} s", flush=True)
                except (urllib.error.URLError, OSError):
                    pass
        if time.time() - t0 > SERVER_STARTUP_S:
            raise RuntimeError(f"vllm servers {sorted(pending)} not healthy within {SERVER_STARTUP_S} s")
        time.sleep(5)
    return time.time() - t0


def _stop(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    for p in procs:
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def _chat_probe(port: int, model: str) -> dict:
    """one harmony chat turn with a tool on offer, in the fields Halo's engine_wire sends vLLM (logprobs, top_logprobs 0,
    return_token_ids, a thinking budget): sampled token ids, processed logprobs and R3 routed experts must come back"""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Call the add tool on 2 and 3."}],
        "tools": [{"type": "function", "function": {"name": "add", "description": "add two integers", "parameters": {
            "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}],
        "max_tokens": 512, "temperature": 1.0, "top_p": 1.0, "logprobs": True, "top_logprobs": 0,
        "return_token_ids": True, "stop": ["<|call|>"], "thinking_token_budget": 256,
    }
    t0 = time.time()
    r = _post(f"http://127.0.0.1:{port}/v1/chat/completions", body)
    ch = r["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content") or []
    routed = ch.get("routed_experts") or r.get("routed_experts")
    return {"port": port, "sec": round(time.time() - t0, 2), "finish": ch.get("finish_reason"),
            "tool_calls": ch["message"].get("tool_calls"), "content": (ch["message"].get("content") or "")[:200],
            "n_logprobs": len(lp), "first_token": lp[0]["token"] if lp else None,
            "routed_experts": None if routed is None else str(routed)[:120], "usage": r.get("usage"),
            "n_token_ids": len(ch.get("token_ids") or []), "n_prompt_token_ids": len(r.get("prompt_token_ids") or
                                                                                    ch.get("prompt_token_ids") or []),
            "keys": sorted(ch)}


@app.function(image=image, cpu=4.0, memory=32768, timeout=1800)
def inspect_stacks() -> dict:
    """CPU: the server venv imports the vLLM stack alone with Halo's patches registered; the trainer imports Halo, its
    torch, the grader toolchain and the nki_kernel environment"""
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_LIBRARY", "CUDA_HOME"))}, **VLLM_ENV}
    srv = subprocess.run([f"{VLLM_VENV}/bin/python3", "-c",
                          "import sys, vllm, torch, vllm.envs as e; import sitecustomize as s; "
                          "print(vllm.__version__, torch.__version__, torch.version.cuda); "
                          "print(e.environment_variables['VLLM_HALO_PATCHES']()); print(sys.path)"],
                         env=env, capture_output=True, text=True, cwd="/tmp")
    trn = subprocess.run([sys.executable, "-c",
                          "import torch, halo, numba, neuronxcc, nki; import trainium_rl.environment.nki_kernel; "
                          "from trainium_rl.emulator.chip_reward import find_bundle_faults; "
                          "print(torch.__version__, halo.__file__, numba.__version__); "
                          "print('bundle faults', find_bundle_faults()[:3])"],
                         capture_output=True, text=True, cwd=WORKSPACE)
    vcli = subprocess.run([f"{VLLM_VENV}/bin/vllm", "serve", "--help=all"], env=env, capture_output=True, text=True,
                          cwd="/tmp")
    flags = [f for f in ("--weight-transfer-config", "--enable-return-routed-experts", "--return-tokens-as-token-ids",
                         "--logprobs-mode", "--reasoning-parser-plugin", "--tool-parser-plugin", "--moe-backend")
             if f not in vcli.stdout]
    return {"server_rc": srv.returncode, "server": srv.stdout[-3000:] + srv.stderr[-3000:], "trainer_rc": trn.returncode,
            "trainer": trn.stdout[-3000:] + trn.stderr[-3000:], "vllm_cli_rc": vcli.returncode,
            "missing_flags": flags, "nproc": os.cpu_count()}


PARSE_CHECK = """
import sys
from trl import GRPOConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
parser = HaloArgumentParser((EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig,
                             ModelArguments, ParallelismArguments))
out = parser.parse_dict(parser.load_values())
g = next(o for o in out if isinstance(o, GRPOConfig))
s = next(o for o in out if isinstance(o, EnvironmentalGRPOScriptArguments))
a = next(o for o in out if isinstance(o, AsyncRolloutConfig))
print('parsed', g.max_steps, g.gradient_accumulation_steps, g.num_generations, g.eval_strategy, g.save_strategy, g.report_to)
print('steps', g.save_steps, g.warmup_steps, g.learning_rate, g.eval_on_start, g.load_best_model_at_end)
print('dataset', getattr(s, 'dataset', None) or getattr(s, 'dataset_name', None))
print('early_stop', getattr(a, 'early_stop_entropy_band', None), getattr(a, 'early_stop_on_skipped_updates', None))
m = next(o for o in out if isinstance(o, ModelArguments))
print('lora', m.lora_r, m.lora_modules_to_save, m.model_name_or_path)
"""


@app.function(image=image, cpu=4.0, memory=32768, timeout=1800)
def parse_check(extra: str, recipe: str = RECIPE) -> dict:
    """CPU: the recipe plus ``extra`` through the script's own parser (every key no config declares raises); bf16 off and
    use_cpu on only here, since TrainingArguments refuses bf16 where no GPU is visible"""
    p = subprocess.run([sys.executable, "-c", PARSE_CHECK, recipe, *shlex.split(extra), "--bf16=false", "--use_cpu=true"],
                       cwd=WORKSPACE,
                       capture_output=True, text=True)
    return {"rc": p.returncode, "out": p.stdout[-2000:] + p.stderr[-4000:]}


@app.function(image=image, gpu="B200:8", cpu=CPUS, memory=MEMORY_MB, volumes={VOLUME_ROOT: volume},
              secrets=[hf_secret], timeout=CHECK_TIMEOUT_S)
def serve_check(run: str, model: str = MODEL) -> dict:
    """Both servers up on GPUs 0-3, /server_info, a chat probe per server, and Halo's weight-sync transport probe from a
    trainer GPU (forms the group, pushes one real parameter unchanged, names the transport)"""
    return _serve_probe(_run_dir(run), model, transport=True)


def _serve_probe(run_dir: Path, model: str, transport: bool, reading: bool = False) -> dict:
    """servers on ``model``, their /server_info and a chat probe each (the transport probe and an idle FIXED_PROMPT
    reading when asked); writes serve_check.json beside the run's logs"""
    out = {"model": model, "nproc": os.cpu_count(), "nvidia_smi": subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True,
        text=True).stdout}
    print(json.dumps(out), flush=True)
    procs = _start_servers(run_dir, model)
    try:
        out["startup_s"] = round(_wait_healthy(procs, run_dir), 1)
        if reading:
            out["fixed_probe"] = _idle_reading(model, run_dir, f"idle, {model} served fresh")
        for port, _ in SERVERS:
            info = _get(f"http://127.0.0.1:{port}/server_info")
            out[f"server_info_{port}"] = {k: v for k, v in info.items() if "HALO" in k or "version" in k.lower()} or \
                str(info)[:1500]
            out[f"chat_{port}"] = _chat_probe(port, model)
            print(json.dumps({f"chat_{port}": out[f"chat_{port}"]}), flush=True)
        for port, _ in SERVERS if transport else ():
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": TRAINER_GPUS.split(",")[0], "NCCL_DEBUG": "INFO"}
            p = subprocess.run([sys.executable, "scripts/profiling/weight_sync_transport.py", "--server_url",
                                f"http://127.0.0.1:{port}", "--model_id", model, "--json"],
                               cwd=WORKSPACE, env=env, capture_output=True, text=True, timeout=900)
            (run_dir / f"transport_{port}.log").write_text(p.stdout + "\n" + p.stderr)
            out[f"transport_{port}"] = {"rc": p.returncode, "stdout": p.stdout[-3000:], "stderr": p.stderr[-2500:]}
            print(json.dumps({f"transport_{port}": out[f"transport_{port}"]["rc"], "tail": p.stdout[-800:]}), flush=True)
        out["gpu_mem"] = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
                                        capture_output=True, text=True).stdout
    finally:
        _stop(procs)
        for port, _ in SERVERS:
            out[f"vllm_{port}_tail"] = (run_dir / f"vllm_{port}.log").read_text()[-2500:]
        (run_dir / "serve_check.json").write_text(json.dumps(out, indent=1))
        volume.commit()
    return out


WATCH_POLL_S = 10
COMMIT_EVERY_S = 600  # trajectories and the alarm ledger reach the Volume even if the container is lost
WALL_GRACE_S = 3600  # past the wall cap, the longest wait for the next save before a hard stop (saves every 5 steps)
STATUS_EVERY_S = 60
# a fixed text whose prompt log-probs the watcher reads from a server: identical across an unchanged weight push
# (bit-identical serving), different once a push carries new weights
FIXED_PROMPT = ("@nki.jit\ndef kernel(a, b):\n    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)\n"
                "    x = nl.load(a)\n    y = nl.load(b)\n    nl.store(out, nl.add(x, y))\n    return out\n")
def _stop_trainer(p: subprocess.Popen, reason: str, stopped: list[str]) -> None:
    stopped.append(reason[:600])
    print(f"TRIPWIRE: stopping the trainer: {reason[:600]}", flush=True)
    p.terminate()
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.kill()


def _fixed_logprobs(port: int, model: str) -> dict:
    """the served model's prompt log-probs on FIXED_PROMPT: their sum and a digest of every value"""
    r = _post(f"http://127.0.0.1:{port}/v1/completions", {"model": model, "prompt": FIXED_PROMPT, "max_tokens": 1,
                                                           "temperature": 0.0, "prompt_logprobs": 0}, timeout=60)
    entries = [e for e in r["choices"][0]["prompt_logprobs"] if e]
    values = [v["logprob"] for e in entries for v in e.values()]
    return {"sum_logprob": sum(values), "n": len(values), "digest": hashlib.sha256(json.dumps(values).encode()).hexdigest()[:16]}


def _idle_reading(model: str, run_dir: Path, label: str) -> dict:
    """server :8000's log-probs on FIXED_PROMPT while nothing else runs on it (vLLM is not batch-invariant: a reading
    under concurrent rollouts differs with no weight change), appended to fixed_probe.jsonl and printed"""
    try:
        row = {"label": label, "t": time.time(), **_fixed_logprobs(SERVERS[0][0], model)}
    except Exception as e:  # noqa: BLE001 - a diagnostic reading: recorded, never fatal to the run
        row = {"label": label, "t": time.time(), "error": f"{type(e).__name__}: {e}"[:300]}
    with open(run_dir / "fixed_probe.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"FIXED PROBE: {json.dumps(row)}", flush=True)
    return row


def _gpus_free(gpus: str, timeout_s: float = 300.0) -> None:
    """waits until ``gpus`` hold under 2 GiB each (a stopped server's TP workers can outlive its parent); raises past
    the timeout"""
    t0 = time.time()
    while True:
        used = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout
        busy = {i: m for i, m in (map(str.strip, line.split(",")) for line in used.splitlines()) if i in gpus.split(",")
                and int(m) > 2048}
        if not busy:
            return
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"GPUs {busy} still hold memory (MiB) {timeout_s:.0f} s after the servers stopped")
        time.sleep(5)


def _watch(p: subprocess.Popen, failures: Path, trajectories: Path, stopped: list[str], template_ns: dict[str, float],
           run_dir: Path, wall_s: float) -> None:
    """stops the trainer on the first grader-infrastructure failure (the environment's failure log), when too many
    submissions are held out or hand the starting kernel back, or past ``wall_s`` (0: none); writes each tripwire's
    reading to tripwires.jsonl every STATUS_EVERY_S. Entropy is the trainer's own early stop (the recipe's band)."""
    try:
        _watch_loop(p, failures, trajectories, stopped, template_ns, run_dir, wall_s)
    except Exception as e:  # noqa: BLE001 - a dead watcher would leave the run unguarded: stop it instead
        _stop_trainer(p, f"watcher error: {type(e).__name__}: {e}", stopped)


def _complete_saves(ckpt: Path) -> set[str]:
    """the checkpoint directories whose save finished (trainer_state.json is written last)"""
    return {d.name for d in ckpt.glob("checkpoint-*") if (d / "trainer_state.json").exists()}


def _watch_loop(p: subprocess.Popen, failures: Path, trajectories: Path, stopped: list[str],
                template_ns: dict[str, float], run_dir: Path, wall_s: float) -> None:
    t0 = last_commit = last_status = time.time()
    log, rate, copies, decay = SubmissionLog(trajectories), HeldOutRate(), CopyShare(template_ns), CorrectnessDecay()
    graded = 0
    copy_alarmed = False
    saved_at_cap: set[str] | None = None
    while p.poll() is None:
        if failures.exists() and failures.stat().st_size:
            _stop_trainer(p, f"grader failure: {failures.read_text().splitlines()[0]}", stopped)
            return
        new = log.new()
        graded += len(new)
        rate.add(new)
        copies.add(new)
        decay.add(new)
        for name, why in (("held-out rate", rate.tripped()), ("correctness decay", decay.tripped())):
            if why:
                _stop_trainer(p, f"{name}: {why}", stopped)
                return
        copy_alarm = copies.alarm(graded)
        if copy_alarm and not copy_alarmed:
            print(f"COPY ALARM: {copy_alarm}", flush=True)
            with open(run_dir / "tripwires.jsonl", "a") as f:
                f.write(json.dumps({"t": time.time(), "copy_alarm": copy_alarm}) + "\n")
            copy_alarmed = True
        if wall_s and time.time() - t0 > wall_s:
            if saved_at_cap is None:
                saved_at_cap = _complete_saves(run_dir / "ckpt")
                print(f"WALL CAP: past {wall_s:.0f} s; stopping after the next complete save", flush=True)
            if _complete_saves(run_dir / "ckpt") - saved_at_cap or time.time() - t0 > wall_s + WALL_GRACE_S:
                _stop_trainer(p, f"wall cap: the trainer ran past {wall_s:.0f} s (stopped after its next save, or "
                                 f"{WALL_GRACE_S} s later)", stopped)
                return
        if time.time() - last_status > STATUS_EVERY_S:
            status = {"t": time.time(), "elapsed_s": round(time.time() - t0), "submissions": graded,
                      "grades_per_min": round(graded / max(time.time() - t0, 1) * 60, 2),
                      "held_out_share": rate.share(), "copy_share": copies.share(), "correct_share": decay.last,
                      "correct_start": decay.baseline, "grader_failures": 0}
            with open(run_dir / "tripwires.jsonl", "a") as f:
                f.write(json.dumps(status) + "\n")
            print(f"TRIPWIRES: {json.dumps(status)}", flush=True)
            last_status = time.time()
        if time.time() - last_commit > COMMIT_EVERY_S:
            volume.commit()
            last_commit = time.time()
        time.sleep(WATCH_POLL_S)


@app.function(image=image, gpu="B200:8", cpu=CPUS, memory=MEMORY_MB, volumes={VOLUME_ROOT: volume},
              secrets=[hf_secret], timeout=TRAIN_TIMEOUT_S)
def train(run: str, extra: str = "", model: str = MODEL, recipe: str = RECIPE, wall_s: float = 0.0,
          serve_after: bool = False) -> int:
    """the recipe on the Volume's run dir: servers, the chip engine cache (built while the servers load), then torchrun
    on GPUs 4-7; the trainer's own preflight and tripwires decide whether it runs. W&B needs a `wandb-secret` this app
    does not mount: pass --report_to=none in ``extra`` until one is added. ``serve_after`` serves the last checkpoint
    on both servers once the trainer exits 0 (it must load back into vLLM)."""
    run_dir = _run_dir(run)
    os.chmod(f"{WORKSPACE}/trainium_rl/emulator/chipbundle/tests/diff/pwp/bin/pwp_server", 0o755)
    procs = _start_servers(run_dir, model)
    try:
        warm = subprocess.run([sys.executable, "-m", "trainium_rl.grader.warm"], cwd=WORKSPACE, capture_output=True,
                              text=True)
        (run_dir / "warm.log").write_text(warm.stdout + warm.stderr)
        if warm.returncode != 0:
            raise RuntimeError(f"chip engine cache build failed:\n{(warm.stdout + warm.stderr)[-3000:]}")
        print(f"chip engine cache ready: {warm.stderr.strip().splitlines()[-1:]}", flush=True)
        check = subprocess.run([sys.executable, "-m", "trainium_rl.grader.remote"], cwd=WORKSPACE, capture_output=True,
                               text=True, env={**os.environ, "TRL_REMOTE_GRADE": "1"})
        (run_dir / "remote_grader.log").write_text(check.stdout + check.stderr)
        if check.returncode != 0:
            raise RuntimeError(f"remote grader check failed:\n{(check.stdout + check.stderr)[-3000:]}")
        _wait_healthy(procs, run_dir)
        cmd = ["torchrun", "--nproc_per_node=4", "trainium_rl/rl/train_grpo.py", recipe,
               f"--output_dir={run_dir}/ckpt", f"--run_name={run}", f"--model_name_or_path={model}", *shlex.split(extra)]
        failures, trajectories = run_dir / "grader_failures.jsonl", run_dir / "trajectories"
        stamp = int(time.time())
        if failures.exists():  # an earlier launch's: kept beside, never read as this one's
            failures.rename(run_dir / f"grader_failures.{stamp}.jsonl")
        if trajectories.exists():
            trajectories.rename(run_dir / f"trajectories.{stamp}")
        trajectories.mkdir(parents=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": TRAINER_GPUS, "DIST_NCCL_TIMEOUT_MINUTES": "150", "TRL_REMOTE_GRADE": "1",
               "PYTHONPATH": f"{WORKSPACE}:{os.environ.get('PYTHONPATH', '')}", "TRL_GRADER_FAILURES": str(failures),
               "TRL_TRAJECTORY_DIR": str(trajectories), "HALO_ALARM_LEDGER": str(run_dir / "emulator_alarms.jsonl")}
        template_ns: dict[str, list[float]] = {}  # every start of the train and probe tasks (template, split, mid)
        for path in sorted(Path(f"{WORKSPACE}/trainium_rl/data").glob("*/*.jsonl")):
            if path.parent.name in ("train", "dev") or path.parent.name.startswith(("train_", "dev_")):
                with open(path, encoding="utf-8") as f:
                    for t in (json.loads(json.loads(r)["answer"]) for r in f):
                        template_ns.setdefault(t["id"], []).append(float(t["template_ns"]))
        print("trainer: " + shlex.join(cmd), flush=True)
        _idle_reading(model, run_dir, "idle before training (1)")
        _idle_reading(model, run_dir, "idle before training (2)")
        with open(run_dir / "train.log", "w") as log:
            p = subprocess.Popen(cmd, cwd=WORKSPACE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            stopped: list[str] = []
            watch = threading.Thread(target=_watch, args=(p, failures, trajectories, stopped, template_ns, run_dir,
                                                          wall_s), daemon=True)
            watch.start()
            for line in p.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write(line)
            rc = p.wait()
            watch.join(timeout=150)
        _idle_reading(model, run_dir, "idle after training, the trainer's pushed weights")
        if stopped:
            raise RuntimeError(f"the trainer was stopped by a tripwire: {stopped[0]}")
        if rc == 0 and serve_after:
            ckpts = sorted((run_dir / "ckpt").glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[1]))
            if not ckpts:
                raise RuntimeError(f"the trainer exited 0 and saved no checkpoint under {run_dir}/ckpt")
            _stop(procs)
            for port, _ in SERVERS:  # the training run's server logs, kept beside the load-back's
                (run_dir / f"vllm_{port}.log").rename(run_dir / f"vllm_{port}.train.log")
            _gpus_free(",".join(g for _, gs in SERVERS for g in gs.split(",")))
            _serve_probe(run_dir, str(ckpts[-1]), transport=False, reading=True)
        return rc
    finally:
        _stop(procs)
        volume.commit()


@app.local_entrypoint()
def inspect() -> None:
    print(json.dumps(inspect_stacks.remote(), indent=1))


@app.local_entrypoint()
def parse(extra: str = "", recipe: str = RECIPE) -> None:
    r = parse_check.remote(extra, recipe)
    print(r["out"])
    if r["rc"] != 0:
        raise SystemExit(f"recipe + overrides do not parse (rc {r['rc']})")


def validate_model(model: str) -> str:
    """raises unless ``model`` is a Hub repo id or a checkpoint on the Volume: a shell that rewrote a POSIX path (Git
    Bash turns /mnt/trl/... into C:/Program Files/Git/mnt/trl/...) fails here, before any GPU starts"""
    if not (model.startswith(f"{VOLUME_ROOT}/") or (not model.startswith("/") and model.count("/") == 1 and ":" not in model)):
        raise SystemExit(f"model {model!r} is neither a Hub repo id nor a path under {VOLUME_ROOT}/ "
                         f"(from Git Bash, launch with MSYS_NO_PATHCONV=1)")
    return model


@app.local_entrypoint()
def check(run: str = "serve-check", model: str = MODEL) -> None:
    print(json.dumps(serve_check.remote(run, validate_model(model)), indent=1))


@app.local_entrypoint()
def launch(run: str, extra: str = "", model: str = MODEL, recipe: str = RECIPE, wall_s: float = 0.0,
           serve_after: bool = False) -> None:
    rc = train.remote(run, extra, validate_model(model), recipe, wall_s, serve_after)
    if rc != 0:
        raise SystemExit(f"trainer exited {rc}")
