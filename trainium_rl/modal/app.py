"""Modal jobs for the NKI kernel model: LoRA SFT on one B200 (FA4 carries gpt-oss's live sinks) and a vLLM sampler on
one H100 serving a checkpoint the way Halo serves gpt-oss for RL. Data and checkpoints live on the `trainium-rl`
Volume; grading never runs here (it runs on CPU beside the client).

  modal volume put trainium-rl <local sft dir> /data/<name>
  modal run trainium_rl/modal/app.py::sft --config trainium_rl/recipes/<config>.yaml --run <name>
  TRL_SERVE_MODEL=/mnt/trl/ckpt/<name> TRL_APP_NAME=trl-<name> modal deploy trainium_rl/modal/app.py   # its URL is the base_url
"""

import os
import subprocess
from pathlib import Path

import modal

HALO_TAG = "1.3.0"
VOLUME_ROOT = "/mnt/trl"
SERVE_MODEL = os.environ.get("TRL_SERVE_MODEL", "unsloth/gpt-oss-20b-BF16")
SERVE_REPLICAS = int(os.environ.get("TRL_SERVE_REPLICAS", "1"))  # H100s behind the one URL, read at deploy
SFT_TIMEOUT_S = 3 * 3600
SERVE_TIMEOUT_S = 2 * 3600
# the vLLM image's own PYTHONPATH (Halo's server patches): cleared in the image, where it hides Modal's runtime packages,
# and handed to the vllm process alone
VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"

app = modal.App(os.environ.get("TRL_APP_NAME", "trainium-rl"))  # one name per served checkpoint, read at deploy
volume = modal.Volume.from_name("trainium-rl", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
cache_env = {
    "HF_HOME": f"{VOLUME_ROOT}/hf",
    "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
    "HALO_DATA_ROOT": VOLUME_ROOT,
}

train_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_TAG}")
    .entrypoint([])
    .env({**cache_env, "TMPDIR": "/tmp", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("trainium_rl/recipes", "/workspace/trainium_rl/recipes")
    .add_local_file("trainium_rl/tools/wise_blend.py", "/workspace/trainium_rl/tools/wise_blend.py")
)
serve_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_TAG}")
    .entrypoint([])
    .run_commands("ln -sf \"$(command -v python3)\" /usr/local/bin/python")  # Modal reads the Python version off `python`
    # the container re-imports this module: the deploy's model reaches it only through the image's environment
    .env({**cache_env, "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "PYTHONPATH": "", "TRL_SERVE_MODEL": SERVE_MODEL})
    .add_local_file("jinja-templates/gpt-oss/gpt-oss-harmony.jinja", "/templates/gpt-oss-harmony.jinja")
)


@app.function(image=train_image, gpu="B200", volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=SFT_TIMEOUT_S)
def sft(config: str, run: str, extra: str = "") -> None:
    """Halo SFT from a recipe under trainium_rl/recipes; the checkpoint lands on the Volume at ckpt/<run>."""
    Path(f"{VOLUME_ROOT}/ckpt").mkdir(parents=True, exist_ok=True)
    cmd = [
        "python",
        "scripts/training/sft.py",
        f"/workspace/{config}",
        f"--output_dir={VOLUME_ROOT}/ckpt/{run}",
        "--report_to=none",
        *extra.split(),
    ]
    try:
        subprocess.run(cmd, cwd="/workspace", check=True)
    finally:
        volume.commit()


@app.function(image=train_image, cpu=8.0, memory=65536, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=4 * 3600)
def push_hf(path: str, name: str, repo_type: str, card: str) -> str:
    """a Volume directory pushed to a PUBLIC HuggingFace repo <the token's user>/<name> with ``card`` as its README;
    returns the repo id"""
    from huggingface_hub import HfApi  # noqa: PLC0415  (present only in the training image)
    api = HfApi()
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo, repo_type=repo_type, private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type=repo_type)
    api.upload_folder(folder_path=path, repo_id=repo, repo_type=repo_type,
                      ignore_patterns=["resume_adapter/**", "optimizer*", "scheduler*", "rng_state*", "*.pt", "*.pth",
                                       "trainer_state.json", "training_args.bin", "global_step*/**"])
    return repo


@app.function(image=train_image, cpu=8.0, memory=98304, volumes={VOLUME_ROOT: volume}, secrets=[hf_secret], timeout=3600)
def blend(tuned: str, alpha: float, out: str) -> None:
    """WiSE-FT blend of a checkpoint on the Volume toward the base (trainium_rl/tools/wise_blend.py), CPU only."""
    try:
        subprocess.run(["python", "/workspace/trainium_rl/tools/wise_blend.py", "--tuned", tuned, "--alpha", str(alpha),
                        "--out", out], check=True)
    finally:
        volume.commit()


@app.function(
    image=serve_image,
    gpu="H100",
    volumes={VOLUME_ROOT: volume},
    secrets=[hf_secret],
    timeout=SERVE_TIMEOUT_S,
    scaledown_window=300,
    max_containers=SERVE_REPLICAS,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(8000, startup_timeout=1200)
def serve() -> None:
    """The flags Halo's gpt-oss RL recipes serve with (agent-docs/models/gpt-oss.md, Serving for GRPO)."""
    subprocess.Popen(
        [
            "vllm",
            "serve",
            SERVE_MODEL,
            "--served-model-name",
            "policy",
            "--port",
            "8000",
            "--gpu-memory-utilization",
            "0.9",
            "--moe-backend",
            "triton",
            "--max-model-len",
            "131072",
            "--chat-template",
            "/templates/gpt-oss-harmony.jinja",
            "--enable-auto-tool-choice",
            "--tool-parser-plugin",
            "/opt/gpt_oss_text_tool_parser.py",
            "--tool-call-parser",
            "gpt_oss_text",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
        ],
        env={**os.environ, "PYTHONPATH": VLLM_PYTHONPATH},
    )
