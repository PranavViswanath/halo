"""Halo's environment eval with the nki_kernel environment registered: the judged eval command.

python -m trainium_rl.eval.eval_nki --env_type nki_kernel --dataset <dir or hf id> --split eval \
    --base_url <OpenAI-compatible endpoint> --model <name> --num_examples 0 --num_samples 3 \
    --output_path <json> --save_trajectories <jsonl>
Reports mean reward (log2 speedup over the task's baseline on the digital Trainium2, clipped to [R_MIN, floor]; a
failure scores R_FAIL below every correct kernel: trainium_rl/grader/scoring.py score_v2) and solve rate (correct on
every hidden case, judged on the compiled program).
"""

import trainium_rl.environment.nki_kernel  # noqa: F401  registers nki_kernel
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
