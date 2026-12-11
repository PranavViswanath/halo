#!/usr/bin/env bash
# One grading pod's share of a run, on the public Halo image (its checkout at /workspace): installs the reward's pinned
# toolchain once per pod, puts the received code ($CODE, root-owned) in the checkout, reads the keys from $SEC (a
# root-only directory on this pod's own disk), then runs the worker with results on this pod's disk.
#   bash /root/code/trainium_rl/runpod/run_shard.sh census --name census3 --base-url http://<ip>:<port>/v1 --shard 0 --shards 4
set -euo pipefail
CODE=${CODE:-/root/code}
SEC=${SEC:-/root/sec}
if [ ! -f /tmp/.trl_setup_done ]; then
  ldconfig -p | grep -q 'libarchive.so.13' || { apt-get update -qq && apt-get install -y -qq libarchive13 >/dev/null; }
  pip install --quiet --root-user-action=ignore --extra-index-url https://pip.repos.neuron.amazonaws.com \
    "neuronx-cc==2.29.16866.0+afdc7c06" "nki==0.8.0" "numba==0.64.0"
  touch /tmp/.trl_setup_done
fi
rm -rf /workspace/trainium_rl
cp -a "$CODE/trainium_rl" /workspace/trainium_rl
if [ -f "$SEC/openrouter" ]; then export OPENROUTER_API_KEY="$(cat "$SEC/openrouter")"; fi
if [ -f "$SEC/vllm" ]; then export VLLM_API_KEY="$(cat "$SEC/vllm")"; fi
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 TMPDIR=/tmp \
  HALO_CHIP_BUNDLE=/workspace/trainium_rl/emulator/chipbundle \
  HALO_SIM_WORKERS=7 HALO_CORNER_WORKERS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cd /workspace
exec python -m trainium_rl.runpod.worker "$@" --root /data --workspace /workspace
