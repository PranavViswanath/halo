# How a kernel is graded

A grade runs in a sandbox (bubblewrap, no network) and has four stages. The reward comes only from the episode's final
submission; drafts graded with `run_kernel` are feedback.

1. **Lint.** The source is refused before it runs if it touches the host, the grader or the clock.
2. **Every hidden case on the NKI simulator.** `nki.simulate` runs every hidden case: the smaller shapes and the
   production shape, under each input regime. The kernel must match the float64 reference within the task's tolerance
   on all of them. A kernel that fails scores 0 and is never compiled. This stage is where shape special-casing is
   caught: the simulator runs the same source the compiler gets.
3. **One compile, at the production shape.** `neuronx-cc` builds the program with the same flags as the baselines
   (LNC=2). The kernel is compiled once per grade, not once per hidden shape.
4. **The compiled program on the digital Trainium2** (chip bundle `e48131df`):
   - It runs on the production inputs and is timed. That time is the score.
   - The same compiled program then runs, untimed, on the production shape under **every other input regime the hidden
     cases use**: normal, large-magnitude, small-magnitude and outlier-channel activations, each from its own seed.
     Every task's hidden regimes are covered (`trainium_rl/tests/test_grading_path.py`).
   - Every one of those runs also carries the chip's **undefined-behaviour checks** on the compiled program: races,
     uninitialised reads, out-of-bounds accesses, hangs, and random values reaching an output. Any of them fails the
     kernel.

   So every input distribution, and every race or undefined-behaviour check, is judged on the program the compiler
   produced, which is where compiled code and source can disagree. Only the smaller shapes are judged on the simulator
   alone. Those shapes are never timed, so a lowering difference there cannot move the reward.

**Score.** `limit / time`, clipped to 1. The limit is the larger of the HBM-bytes floor and the compute floor; failures
score 0. A correct kernel above 90% of the limit is held out of training until audited (`trainium_rl/grader/scoring.py`).

**Determinism.** A grade is deterministic on a given host: the same kernel gets the same time every time. Across CPU
vendors the time can differ in the last bit of the float (one ULP: 172238.93771627263 ns on an AMD host against the
next representable double on an Intel host). It is not bit-identical across hosts.

**The chip engine cache.** The chip's fast engine is compiled once per grading host (`trainium_rl/grader/grade.py`,
`warm_numba_cache`). The cache is stamped with the chip bundle's hash, the numba version and the host CPU (llvm's CPU
name and feature set). A grade refuses a cache whose stamp differs, and the environment rebuilds it at start-up, so an
engine built for another chip or CPU is never used. With no cache at all, each grade compiles the engine itself: slower,
never stale.

**Fast-engine fallback.** One family falls back to the reference engine: b1 paged-KV decode at S4096, 6 of 227 tasks.
Its program has more split records than the fast engine holds. The time is the same; only the grade is slower.
