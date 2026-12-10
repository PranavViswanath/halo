"""Environmental GRPO with the nki_kernel environment registered: Halo's own entry point, run where every Ray actor can
import trainium_rl (the environment is registered at import).

torchrun --nproc_per_node=4 trainium_rl/rl/train_grpo.py trainium_rl/recipes/grpo-gptoss20b-nki-lora.yaml
"""

import trainium_rl.environment.nki_kernel  # noqa: F401  registers nki_kernel
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    main()
