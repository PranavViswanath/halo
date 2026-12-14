"""WiSE-FT weight blend: base + alpha * (tuned - base), tensor by tensor, into a servable checkpoint beside the tuned one.
Restores the base model's sampling breadth a fine-tune collapsed (Dang et al., arXiv 2504.10478) without training.

python -m trainium_rl.tools.wise_blend --tuned /mnt/trl/ckpt/sft_r1/checkpoint-62 --alpha 0.5 --out <dir>"""

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

BASE = "unsloth/gpt-oss-20b-BF16"
SKIP = {"resume_adapter", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin"}


def blend(tuned: Path, base_dir: Path, alpha: float, out: Path) -> int:
    """writes every tuned shard blended toward the base; raises on a tensor the base lacks or shapes that differ.
    Returns the tensor count."""
    weight_map = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out.mkdir(parents=True, exist_ok=True)
    handles: dict[str, object] = {}
    n = 0
    for shard in sorted(tuned.glob("*.safetensors")):
        blended = {}
        with safe_open(str(shard), framework="pt") as f:
            for key in list(f.keys()):  # a safetensors handle, not a dict: keys() is its API
                if key not in weight_map:
                    raise KeyError(f"{key} (in {shard.name}) is not a tensor of the base {BASE}")
                base_file = weight_map[key]
                if base_file not in handles:
                    handles[base_file] = safe_open(str(base_dir / base_file), framework="pt")
                t, b = f.get_tensor(key), handles[base_file].get_tensor(key)
                if t.shape != b.shape:
                    raise ValueError(f"{key}: tuned {tuple(t.shape)} vs base {tuple(b.shape)}")
                blended[key] = (b.float() + alpha * (t.float() - b.float())).to(t.dtype)
                n += 1
        save_file(blended, str(out / shard.name), metadata={"format": "pt"})
    for item in tuned.iterdir():
        if item.suffix != ".safetensors" and item.name not in SKIP and item.is_file():
            shutil.copy(item, out / item.name)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--alpha", type=float, required=True, help="0: the base, 1: the tuned model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base_dir = Path(snapshot_download(BASE, allow_patterns=["*.safetensors", "*.json"]))
    n = blend(Path(a.tuned), base_dir, a.alpha, Path(a.out))
    print(f"blended {n} tensors at alpha {a.alpha} -> {a.out}")


if __name__ == "__main__":
    main()
