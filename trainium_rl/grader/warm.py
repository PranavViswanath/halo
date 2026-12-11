"""Build the chip engine cache once per grading host, after its checkout and before any grader runs:
python -m trainium_rl.grader.warm. A grade refuses to run without it (grade.verify_engine_cache)."""

import logging
import time

from trainium_rl.grader.grade import verify_engine_cache, warm_numba_cache
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, load_tasks_v2

logger = logging.getLogger(__name__)

# one starting kernel per family whose engine paths differ: MoE routing (f5), in-place paged attention (s2), fp8 matmuls
# (d2) and a Level-1 op (l4)
WARM_FAMILIES = ("f5", "s2", "d2", "l4")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    tasks = [t for split in ("train", "dev", "eval") for t in load_tasks_v2(split, [str(PRECOMPUTE)])]
    pick = [min((t for t in tasks if t["family"] == f), key=lambda t: t["template_score_sec"]) for f in WARM_FAMILIES]
    t0 = time.time()
    warm_numba_cache(pick)
    verify_engine_cache()
    logger.info(f"chip engine cache ready in {time.time() - t0:.0f} s ({[t['id'] for t in pick]})")


if __name__ == "__main__":
    main()
