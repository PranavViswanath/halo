# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @PranavViswanath
- Branch of the public fork that holds the final code: work

## What changed and why

gpt-oss-20b (LoRA r64) is post-trained with Halo to write correct, fast NKI kernels for AWS Trainium2. The reward is a
deterministic digital Trainium2 (`trainium_rl/emulator`, chip hash 812ab21d). It checks every kernel against a float64
reference on every hidden case, times it, and scores the physical fraction: physical limit / kernel time, 0 if incorrect.
The 217 tasks come from production LLM serving blocks (train 127, dev 24, eval 66; the MLA family b3 is eval-only).
Training is SFT on chip-verified improvement steps from base and Kimi teacher episodes
(`trainium_rl/data/sft_rows.py`), then Halo's async environment GRPO: DAPO loss, win-only log-speedup reward,
best-of-draft scoring, 9 steps on the 57 train tasks where the AWS NKI Library expert kernel leaves the most room.
The released checkpoint is the final one, checkpoint-9.

## Result

66 eval tasks, 4 episodes per task on each side, same harness: 8 turns, 1 graded draft plus the submission,
best-of-draft, chip 812ab21d, vLLM serving. Training seed 1234.

| | Base | Trained |
|---|---|---|
| Physical fraction, pass@1 (headline) | 0.0768 | 0.1836 |
| Physical fraction, best of 4 | 0.1356 | 0.2123 |
| Correct on every hidden case, per episode | 0.511 | 0.788 |
| Faster than the starting kernel, per episode | 0.023 | 0.648 |
| Held-out b3 (MLA) family, pass@1 | 0.0494 | 0.2113 |
| Eval tasks where it beats the AWS NKI Library kernel (of 48 timed) | 0 | 1 |

The trained model beats AWS's expert kernel on b2-gptoss_tp8_B8_S4096 (gpt-oss decode attention over the KV cache), at up to 1.14x the expert's speed.
Returning the starting kernel unchanged would score 0.145.

## How to reproduce

```bash
bash trainium_rl/eval/run_eval.sh http://localhost:8000/v1 policy out 0
```

The eval scores any model served behind an OpenAI-compatible endpoint (`bash trainium_rl/eval/run_eval.sh --selftest`
checks the toolchain without a model). Training ran on Modal: SFT on 1 B200
(`trainium_rl/recipes/sft-gptoss20b-nki-lora-r6.yaml`), then GRPO on 8 B200 for about 130 minutes
(`trainium_rl/recipes/grpo-gptoss20b-nki-lora-expert2.yaml`, launched by `trainium_rl/modal/rl.py::launch`).
Model: https://huggingface.co/PranavViswanath/gpt-oss-20b-trainium2-nki. SFT data:
https://huggingface.co/datasets/PranavViswanath/trainium2-nki-kernel-sft.

Writeup: https://huggingface.co/spaces/PranavViswanath/trainium2-kernels

## What it builds on

Halo; gpt-oss-20b; AWS's NKI documentation and NKI Library kernels (timed as the expert reference only); Kimi K3.1 Pro
through OpenRouter as the teacher for part of the SFT data.

## Limits

Almost every win uses one lever, splitting the work across the two NeuronCores, now applied reliably. RL found no new
lever in 9 steps. 62 of the 66 eval tasks are train families at other shapes; b3 is the one fully held-out family. The
chip is an emulator, and its accuracy against silicon traces at hash 812ab21d is not re-measured in this submission.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PranavViswanath, 2026-12-03
