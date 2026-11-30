# tau2-retail

Post-training **Gemma 4 26B-A4B** (≈4B active parameters) to beat frontier-model results on
[τ²-bench](https://github.com/sierra-research/tau2-bench) **retail**, using
[Halo](https://github.com/whitecircle/halo) for SFT and RL. Team StateChange, White Circle Halo Competition (Dec 2026).

**Goal:** beat the best known retail score for this model (85.5% pass^1, Google, thinking on) and, above all, close the
consistency gap measured by **pass^4** (solve the same task 4 times in a row).

> Status: measured baseline + full data/eval/training pipeline working. SFT v1 (self-distillation) gave **no measurable change**
> (Δpass^4 = 0; not kept); next lever is RL (GRPO) and harder, review-gated synthetic data.
> The lab notebook [`docs/LOGBOOK.md`](docs/LOGBOOK.md) records every run, failure, fix and cost.

## Results so far

All on the 40 official retail **test** tasks × 4 trials, Gemma 4 26B-A4B-it served with Halo's vLLM image,
Gemma's recommended sampling (T=1.0, top_p 0.95, top_k 64).

| Run | User simulator | pass^1 | pass^2 | pass^3 | pass^4 |
|---|---|---|---|---|---|
| **Reference baseline (think on)** | GPT-5.5 (released-benchmark default) | **0.825** | **0.750** | **0.694** | **0.650** |
| Think on | Claude Haiku 5.5 | 0.750 | 0.642 | 0.569 | 0.525 |
| Think off* | Claude Haiku 5.5 | 0.738 | 0.621 | 0.550 | 0.500 |
| SFT v1: self-distillation LoRA (264 own winning trajectories) | GPT-5.5 | 0.812 | 0.746 | 0.694 | 0.650 |

\* optimistic: empty model turns were retried instead of scored as failures (fixed afterwards).

Takeaways: our harness reproduces Google's number within ~3 points; the user simulator alone moves pass^1 by 7.5 points
(always compare under the same simulator); the big gap is consistency (pass^1 0.825 → pass^4 0.650).

## The loop

```
 retail DB + policy ──► synthetic tasks ──► Gemma rollouts ×N ──► keep reward==1 ──► Halo LoRA SFT ──► eval (same protocol)
 (minus benchmark      (Claude writes;       (vLLM on rented GPU,   (+ answer-key      (1× H100)          (test-40 ×4 and
  customers)            gold executed,        simulated customer)     review, audit)                       official retail_50)
                        deduped)                                                                            └─► GRPO with Halo (next)
```

1. **Generate synthetic tasks** — `tau2kit/gen_tasks.py`. Code samples a real customer + orders from the retail DB
   (excluding every customer any official task uses); Claude Sonnet 5.5 writes the customer script and the exact gold
   tool calls; gold is executed against a fresh DB (broken gold rejected); fuzzy-deduped against all 114 official tasks.
   `--profile hard` stacks 2–3 complications per task (multi-item calls, two orders, conditional fallbacks, change of mind,
   partial policy refusals, ambiguous orders, payment constraints…) to match the benchmark's difficulty profile.
2. **Roll out Gemma** — `tau2kit/remote_eval.py` launches a Lambda GPU, serves Gemma with Halo's vLLM image, runs tau2 from
   the laptop through an SSH tunnel and always terminates the box. Each task is attempted several times.
3. **Select** — difficulty filter (keep tasks Gemma doesn't always solve), answer-key review, then
   `tau2kit/build_selfdistill.py` keeps only reward==1 conversations: one training row per selected assistant turn, history
   exactly as at inference (no past reasoning), target = Gemma's own turn **with its own reasoning**. Verified: the inference
   prompt is an exact token-prefix of every training row.
4. **Audit** — `tau2kit/audit.py`: contamination, winners-only, reasoning present, clean history, split-by-task, render check
   (`--selftest` must catch a contaminated fixture).
5. **Train** — Halo LoRA SFT, `configs/halo/sft-gemma4-26b-a4b-tau2-lora.yaml`, via `tau2kit/remote_train.py` (1× H100).
6. **Evaluate** — `tau2kit/evaluate.py` / `remote_eval.py` with pass^1..pass^k, tokens, cost, latency → `reports/`.

## Rules we hold ourselves to (see [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md))

- **No official retail task is ever used for training, selection or filtering — not even the "train" split.** The released
  leaderboard scores retail on the frozen `retail_50` subset, and 28 of its 50 tasks come from the `train` split.
- Synthetic tasks never reuse a benchmark customer or order; generator examples are hand-written.
- Baseline and fine-tuned models are compared under the identical protocol (tasks, trials, simulator, judges, sampling,
  server, thinking mode) with a decision rule fixed in advance.
- Infra failures are excluded from scores and resumed; model failures (e.g. empty turns) count as failures.

## Quick start

```bash
scripts/setup.sh                      # clones tau2-bench @ v2.0.0, creates .venv, installs deps
cp .env.example .env                  # ANTHROPIC_API_KEY, OPENROUTER_API_KEY, LAMBDA_API_KEY, WANDB_API_KEY (optional)

# local smoke test on a Mac (MLX, small model)
scripts/serve_mlx.sh &                # memory-guarded mlx_lm.server
.venv/bin/python -m tau2kit.evaluate --split test --num-tasks 5 --trials 1 --concurrency 1 --name smoke

# Gemma 4 26B-A4B on a rented GPU (auto-terminates), official-style user simulator
.venv/bin/python -m tau2kit.remote_eval --name gemma_ref --type gpu_1x_h100_pcie --thinking on \
    --split test --trials 4 --concurrency 16 --user-llm openrouter/openai/gpt-5.5 --min-openrouter-usd 10

# synthetic data → rollouts → SFT data → audit → train
.venv/bin/python -m tau2kit.gen_tasks --profile hard --n 250 --id-prefix hard --out data/synthetic/tasks_hard.json
.venv/bin/python -m tau2kit.remote_eval --name rollouts --tasks-file data/synthetic/tasks_hard.json --trials 4 ...
.venv/bin/python -m tau2kit.build_selfdistill runs/rollouts/results.json --out data/sft_selfdistill
.venv/bin/python -m tau2kit.audit --tasks data/synthetic/tasks.json data/synthetic/tasks_hard.json --sft data/sft_selfdistill
.venv/bin/python -m tau2kit.remote_train --name sft-v1 --wait --max-usd-per-hr 4.89

# observability
.venv/bin/python -m tau2kit.dashboard     # http://127.0.0.1:8765 — runs, spend, GPU boxes, training curves, trajectories
.venv/bin/python -m tau2kit.provenance    # every run with code versions, metrics and cost
```

## What runs where

| Where | What |
|---|---|
| Mac (Apple Silicon, MLX) | tau2 orchestration and grading, task generation, data building, audit, dashboard; small-model smoke tests |
| 1× H100 80GB | Gemma 4 26B-A4B LoRA SFT (48 GB bf16 base + LoRA r64) and fast evals |
| 2× A6000 (96 GB) | evals / rollouts (TP=2), cheapest option that fits the 26B model |
| 2–4× H100 | GRPO with Halo (trainer + vLLM rollout server) — next |

## Costs so far (Nov 27–30)

~$78 total: GPU (Lambda) $27, Anthropic API $16 (task generation, Claude teacher, Sonnet/Haiku user simulators),
OpenRouter (GPT-5.5 user simulator + judges) ~$35. Per-run numbers are in `reports/experiments.jsonl`; per-stage
breakdown and avoidable waste are in the logbook. Rules of thumb: GPT-5.5 as the customer ≈ $0.036/conversation,
Sonnet 5.5 ≈ $0.011, Haiku 5.5 ≈ $0.001; a 160-conversation eval of the 26B model ≈ 30–40 min on 2× A6000.

## Lessons worth sharing

- **Halo + Gemma 4 26B-A4B on one H100:** mount your repo somewhere other than `/workspace` (the image installs Halo
  there); `warmup_steps` not `warmup_ratio` (Transformers 5.x); absolute data/output paths (`halo launch` runs from its own
  repo); `project_name` sets the W&B project; Gemma 4 E4B's audio tower needs `attn_implementation: eager`.
- **Self-distillation with thinking models:** Gemma's template only renders reasoning after the last user message and tau2
  never sends reasoning back, so full-conversation SFT rows silently teach the model to stop thinking. Train one row per
  turn with clean history and the target's own reasoning (`configs/templates/gemma4-thinking-on.jinja`).
- **τ²-bench hidden dependencies:** communicate-info and NL-assertion judges default to OpenAI models; empty agent turns
  are retried as infra errors by default; synthetic tasks written naively are far easier than the benchmark (0.988 vs 0.825).
- **Ops:** guard on progress stalls, not just spend; check provider *account* balances before long runs; never let a
  launch failure leave a GPU billing.

## Repo layout

```
tau2kit/      gen_tasks, build_selfdistill, build_sft, audit, evaluate, remote_eval, remote_train,
              lambda_cloud, budget_guard, report, provenance, dashboard, wandb_log, serve (MLX)
configs/      halo/ (SFT config), templates/ (Gemma thinking-on chat template), lora_qwen3_4b.yaml (MLX)
scripts/      setup, serve_mlx, train_sft (MLX), remote/ (serve_vllm, train_halo_sft)
data/         synthetic/ task sets (+ meta). Model-generated conversation data (rollouts, SFT rows) is NOT published;
              regenerate it with the commands above (see docs/LOGBOOK.md for the exact runs).
reports/      per-run markdown/json reports, audit reports, experiments.jsonl (run registry)
docs/         METHODOLOGY.md (protocol), LOGBOOK.md (lab notebook)
```

## Next

1. Finish hard-task rollouts → answer-key review → build + audit SFT set → Halo LoRA SFT → eval vs reference
   (test-40 and official `retail_50`).
2. tau2-retail environment for Halo async GRPO (reward = tau2 reward) and RL on 2–4 H100s.

## License

MIT (see `LICENSE`). τ²-bench data and code are © Sierra, MIT-licensed; Gemma 4 is Apache 2.0.
