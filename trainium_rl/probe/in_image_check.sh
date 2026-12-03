#!/usr/bin/env bash
# Run inside the public Halo image from the repo root (mounted at /workspace), CPU only:
#   docker run --rm -v "$PWD":/workspace -w /workspace public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#       bash trainium_rl/probe/in_image_check.sh
# Checks the judged path: nki installs from AWS's index into the image's Python without disturbing Halo's pins,
# the simulator and CPU compiler run, and bubblewrap works for sandboxing.
set -uo pipefail
echo "== python / key pins (before)"
python --version
python - <<'P'
import importlib.metadata as m
for p in ["torch", "transformers", "trl", "numpy", "ml_dtypes", "vllm"]:
    try: print(p, m.version(p))
    except Exception: print(p, "absent")
P
echo "== install nki==0.8.0 (timed)"
t0=$(date +%s)
pip install -q --extra-index-url https://pip.repos.neuron.amazonaws.com "nki==0.8.0" 2>&1 | tail -3
echo "install seconds: $(( $(date +%s) - t0 ))"
echo "== key pins (after): numpy must not have moved"
python - <<'P'
import importlib.metadata as m
for p in ["torch", "transformers", "numpy", "ml_dtypes", "nki"]:
    try: print(p, m.version(p))
    except Exception: print(p, "absent")
P
echo "== probes"
for p in p1_simulate_and_predict p2_matmul_naive_vs_hoist p3_determinism_dtype; do
  echo "-- $p"; NEURON_LOGICAL_NC_CONFIG=1 python trainium_rl/probe/$p.py 2>&1 | tail -12
done
echo "== bubblewrap"
which bwrap && bwrap --ro-bind / / --dev /dev --proc /proc --unshare-net true && echo "bwrap OK" || echo "bwrap FAILED (needs --privileged or user namespaces in this container)"
echo "== nproc"; nproc
