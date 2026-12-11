#!/usr/bin/env bash
# One grading pod's share of a run, on the public Halo image (its checkout at /workspace) with the run's network volume at
# $VOL: installs the reward's pinned toolchain once per pod, copies the code from the volume, then runs the worker.
#   bash /vol/code/trainium_rl/runpod/run_shard.sh census --name census3 --base-url http://<ip>:<port>/v1 --shard 0 --shards 8
set -euo pipefail
VOL=${VOL:-/vol}
if [ ! -f /tmp/.trl_setup_done ]; then
  ldconfig -p | grep -q 'libarchive.so.13' || { apt-get update -qq && apt-get install -y -qq libarchive13 >/dev/null; }
  pip install --quiet --root-user-action=ignore --extra-index-url https://pip.repos.neuron.amazonaws.com \
    "neuronx-cc==2.29.16866.0+afdc7c06" "nki==0.8.0" "numba==0.64.0"
  touch /tmp/.trl_setup_done
fi
rm -rf /workspace/trainium_rl
cp -a "$VOL/code/trainium_rl" /workspace/trainium_rl
chmod +x /workspace/trainium_rl/emulator/chipbundle/tests/diff/pwp/bin/pwp_server  # a copy can drop the bit
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 TMPDIR=/tmp \
  HALO_CHIP_BUNDLE=/workspace/trainium_rl/emulator/chipbundle \
  HALO_SIM_WORKERS=7 HALO_CORNER_WORKERS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
cd /workspace
exec python -m trainium_rl.runpod.worker "$@" --root "$VOL" --workspace /workspace
