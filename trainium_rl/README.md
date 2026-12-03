# trainium_rl

Post-training gpt-oss-20b with Halo to write AWS Trainium (NKI) kernels. Separate from Halo itself; Apache-2.0.

| Folder | What |
|---|---|
| `probe/` | Toolchain checks: NKI 0.8 CPU simulator, CPU compile, compiler-predicted latency (run first, inside the Halo image) |
| `tasks/` | Seeded task generator: PyTorch reference, shapes, dtypes, naive template kernel, roofline |
| `grader/` | Gates G0 lint, G1/G2 simulate on hidden cases, G3 compile, G4 predicted latency; hack suite |
| `env/` | Halo `EnvironmentBase` subclass with `docs`, `run`, `submit` tools; registration wrapper |
| `data/` | Teacher trajectory generation and verification, SFT mix |
| `eval/` | The one `eval_command`: install nki, generate from seed, serve, score, JSON |
| `recipes/` | Halo configs: SFT LoRA, environmental GRPO |
| `modal/` | Modal launchers (smoke first, timeouts always) |

Pinned: `nki==0.8.0` from https://pip.repos.neuron.amazonaws.com (the PyPI `nki` is a placeholder).
