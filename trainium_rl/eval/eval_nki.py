"""Halo's environment eval with the nki_kernel environment registered: the judged eval command.

python -m trainium_rl.eval.eval_nki --env_type nki_kernel --dataset <dir or hf id> --split eval \
    --base_url <OpenAI-compatible endpoint> --model <name> --num_examples 0 --num_samples 3 \
    --output_path <json> --save_trajectories <jsonl>
Reports mean reward (the fraction of the physical limit the kernel reaches on the digital Trainium2, limit / time in
(0, 1]; a failure scores 0, below every correct kernel: trainium_rl/grader/scoring.py score_v2), solve rate (correct on
every hidden case, judged on the compiled program) and outcome/pct_physical_limit per rollout.
"""

import trainium_rl.environment.nki_kernel  # noqa: F401  registers nki_kernel
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
