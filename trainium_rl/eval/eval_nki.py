"""Halo's environment eval with the nki_kernel environment registered: the judged eval command.

python -m trainium_rl.eval.eval_nki --env_type nki_kernel --dataset <dir or hf id> --split eval \
    --base_url <OpenAI-compatible endpoint> --model <name> --num_examples 0 --num_samples 3 \
    --output_path <json> --save_trajectories <jsonl>
Reports mean reward (0, or 0.6-1.0 by speed) and solve rate (correct on every hidden case).
"""

import trainium_rl.environment.nki_kernel  # noqa: F401  registers nki_kernel
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
