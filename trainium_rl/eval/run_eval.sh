#!/usr/bin/env bash
# The judged eval of the NKI kernel model. Run inside the public Halo image from the root of the checkout:
#   bash trainium_rl/eval/run_eval.sh <base_url> <served model name> <output dir> [seed]
#   bash trainium_rl/eval/run_eval.sh --selftest            (toolchain + one graded reference kernel, no model)
# It installs the reward's pinned toolchain from public indexes (no token): neuronx-cc 2.29 and nki 0.8.0 from AWS's
# Neuron pip repository, numba 0.64.0 (the fast chip engine's) from PyPI, checks it with the selftest, then scores the
# model on the held-out tasks through the training environment's own grader.
set -euo pipefail
# the chip's numerics on the same SIMD paths on every host (trainium_rl/emulator/chip_reward.py SIMD_PIN_ENV)
export NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENBLAS_CORETYPE=Haswell
# the compiler's backend binary links libarchive (not in the Halo image): Ubuntu's own package
ldconfig -p | grep -q 'libarchive.so.13' || { apt-get update -qq && apt-get install -y -qq libarchive13 >/dev/null; }
pip install --quiet --root-user-action=ignore --extra-index-url https://pip.repos.neuron.amazonaws.com \
  "neuronx-cc==2.29.16866.0+afdc7c06" "nki==0.8.0" "numba==0.64.0"
chmod +x trainium_rl/emulator/chipbundle/tests/diff/pwp/bin/pwp_server  # a checkout can drop the bit
# model code runs jailed (bubblewrap, no network) where the container allows namespaces, else in a local subprocess
if [ -z "${HALO_SANDBOX_BACKEND:-}" ]; then
  # Halo's own bubblewrap sandbox built as the probe: its construction checks every namespace the jail uses
  if python -c "from halo.environments.sandbox.factory import build_sandbox; build_sandbox('bubblewrap')" 2>/dev/null; then export HALO_SANDBOX_BACKEND=bubblewrap; else export HALO_SANDBOX_BACKEND=local; fi
fi
echo "sandbox: $HALO_SANDBOX_BACKEND"
python -m trainium_rl.eval.selftest
[ "${1:-}" = "--selftest" ] && exit 0
base_url=$1 model=$2 out=$3 seed=${4:-0}
mkdir -p "$out"
python -m trainium_rl.eval.eval_nki --env_type nki_kernel --dataset "${NKI_EVAL_DATASET:-trainium_rl/data/eval}" \
  --split eval --base_url "$base_url" --model "$model" --num_examples 0 --num_samples 3 \
  --training_config trainium_rl/recipes/grpo-gptoss20b-nki-lora.yaml --env_kwargs '{"train_reward": "physical"}' \
  --output_path "$out/eval_seed$seed.json" --save_trajectories "$out/trajectories_seed$seed.jsonl"
