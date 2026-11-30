# Lab logbook — tau2-retail (team StateChange)

Chronological record of what was done, results, cost, failures, what we learned and what we changed.
Newest entries at the bottom. Machine-readable run records: `reports/experiments.jsonl`
(`python -m tau2kit.provenance`). Protocol: `docs/METHODOLOGY.md`.

Entry format: **What** · **Result** · **Cost** · **Failures → cause → lesson → fix (commit)**.

---

## 2026-11-27

### 22:59 — Repo + τ²-bench setup
- **What:** cloned `sierra-research/tau2-bench`, pinned to tag **v2.0.0** (`989d328`); venv with uv,
  `mlx-lm 0.32.2`. Found official retail splits: **train 74 / test 40** (base 114).
- **Decision:** never train on test; synthetic tasks exclude every benchmark user (see METHODOLOGY §2).
- Commit `fc513b4`.

### 23:03 — First local loop (Mac mini M4, 16 GB)
- **What:** served `mlx-community/Qwen3-4B-Instruct-2507-4bit` with `mlx_lm.server` (tool calling works),
  Claude Haiku 5.5 as user simulator, 1 test task.
- **Result:** loop works, ~2 min per task, user-sim ~$0.002/task.
- **Failure:** `temperature` → 400 on Haiku 5.5. **Lesson:** Claude 5.x models reject sampling params.
  **Fix:** user-sim args `{}`; `tau2kit/common.llm_args_for` never sends temperature to Anthropic (`fc513b4`).

### 23:09 — Synthetic task generator (Sonnet 5.5, effort low)
- **What:** DB-seeded scenarios (return, exchange, cancel, modify items/address/payment, user address,
  compound, policy refusals, tricky auth); Claude writes user scenario + gold actions; gold actions executed
  on a fresh env; fuzzy dedupe.
- **Result:** 50 accepted / 6 rejected in 1.2 min, **$0.68**; +6 auth tasks later ($0.09) → **56 tasks**.
- **Failure:** all 3 `auth_hard` tasks rejected — gold contained a deliberately failing lookup (wrong zip).
  **Lesson:** a failing *read* in gold is legitimate (no DB effect). **Fix:** drop failing reads from gold,
  reject only failing writes; `--append/--scenarios` to top up (`ffaa481`).
- **Failure:** `--append` overwrote the first run's cost in the meta file. **Fix:** keep a per-run list (`61a6e90`).

### 23:10 — First baseline attempt (Mac, 3 concurrent) → Metal OOM
- **Failure:** `[METAL] Insufficient Memory` on the MLX server; sims retried from scratch; 2 tasks failed
  permanently → would have been scored as model failures.
- **Cause (partly):** 3 concurrent 8–11k-token conversations (~1.5 GB KV each) + prompt cache.
- **Fix 1:** decode concurrency 2, prompt-cache-bytes cap, offline HF (`ffaa481`). Not sufficient (see 23:40).

### 23:15 — Teacher collection (Sonnet 5.5 effort low on 25 synthetic tasks)
- **Failure:** `thinking.type.enabled is not supported` — tau2 v2.0.0 only maps `reasoning_effort` to
  adaptive thinking for Opus 4.6+/Fable, and litellm sent the removed form to Sonnet 5.5.
  **Fix:** pass `thinking={"type":"adaptive"}` + `output_config={"effort":...}` directly (`ffaa481`).
- **Result:** **24/25 solved (pass^1 0.96)**, $0.59 incl. prompt caching (~$0.024/task) → 24 trajectories,
  187 train / 12 valid per-turn SFT examples (`data/sft/`).
- **Failure:** report showed teacher agent cost $0. **Cause:** tau2's sim-level `agent_cost` is None when any
  message lacks a cost (the fixed greeting). **Fix:** sum per-message costs (`61a6e90`).

### 23:27 — Observability
- Local dashboard (`python -m tau2kit.dashboard`, :8765): processes, run progress, pass^1, spend, Metal OOM
  count, training curves, trajectory viewer (`61a6e90`). W&B logging, optional via `WANDB_API_KEY` (`9089b32`).

### 23:40 — Baseline still failing: MLX server grew to 12 GB → root cause found
- **Failure:** 149 Metal OOMs even at concurrency 1; Mac swapping (6.3 GB swap used).
- **Cause:** in mlx-lm 0.32 `--prompt-cache-bytes` applies only on the batched path; the single-request path
  keeps up to `--prompt-cache-size` (default **10**) conversation KV caches (~1.5 GB each). MLX's allocator
  cache also holds freed buffers.
- **Lesson:** watch process RSS, not just flags. **Fix:** `tau2kit/serve.py` wrapper (MLX cache limit 1 GB,
  memory limit 9 GB) + `--prompt-cache-size 2`; server now steady at ~2.5 GB, **0 OOMs since** (`4875497`).
- **Also:** eval waits for server health, resumes only `infrastructure_error` sims (tau2 auto_resume keeps
  completed ones), retry delay 15 s; reports exclude infra failures from pass^k and list them (`4875497`).

## 2026-11-28

### 00:00 — `.env` corruption
- **Failure:** OpenRouter auth "User not found". **Cause:** `.env` had no trailing newline; an `echo >> .env`
  glued `WANDB_API_KEY=` onto the OpenRouter line. **Fix:** split lines (no secrets printed); key-entry command
  now adds a newline first. **Lesson:** check `.env` line structure after any manual edit.

### 00:15 — Hidden OpenAI dependencies in tau2 grading
- **Failure 1:** test tasks 36/38/39 → `AuthenticationError ... api.openai.com` after the full simulation.
  **Cause:** `communicate_info` is graded by a semantic judge, default `gpt-5.5` (OpenAI); we have no OpenAI key.
  **Fix:** same model via OpenRouter (`openrouter/openai/gpt-5.5`); `COMMUNICATE_SCORER=substring` fallback
  (`f11049b`). Resume correctly refused to mix scorers → baseline restarted fresh.
- **Failure 2:** still OpenAI auth errors. **Cause:** NL assertions (e.g. "Agent should tell the user the camera
  costs $481.50") are part of the reward for many test tasks and use a hard-wired module constant
  `DEFAULT_LLM_NL_ASSERTIONS = gpt-5.4-mini-2026-03-17`. **Fix:** patch the evaluator constant to
  `openrouter/openai/gpt-5.4-mini` (dated ID not on OpenRouter) (`aba9b40`).
- **Lesson:** smoke-test on tasks that exercise *every* reward component before a long run; tasks 5/9 only use
  the DB check.

### 00:30 — Decisions (with Akshay)
- Base model **Gemma 4 26B-A4B-it** (best open retail score reported: 85.5% think-on, Google self-reported;
  ~4B active params; Halo-validated for async GRPO + LoRA). Goal: **beat 85.5% pass^1 and win clearly on pass^4**.
- Post-training with **Halo**; compute on **Lambda** (≤ $4/hr single GPU; H100 SXM at $4.89 approved for SFT;
  ask before multi-GPU RL). Competition application submitted (invite pending).
- Strategy note: Google's number is think-on; Claude teacher traces contain no Gemma reasoning, so SFT only on
  them risks teaching Gemma to skip thinking → prefer **self-distillation** (Gemma's own successful think-on
  trajectories), Claude traces only for tasks Gemma can't solve.

### 00:47 — Lambda + Halo tooling (`0b23bb6`)
- `tau2kit/lambda_cloud.py` ($/hr guard, cost ledger), `tau2kit/remote_eval.py` (terminate in `finally`),
  `scripts/remote/serve_vllm.sh` (Halo vLLM image), Halo SFT config for 26B-A4B (unvalidated).

### 01:02 — Baseline: Qwen3-4B (Mac, MLX 4-bit) — tiny smoke test
- **Result:** **pass^1 0.40** on 20 test tasks × 1 trial, 0 infra errors, $0.024 user-sim, ~96 s/sim.
  Haiku 5.5 user sim. Not a publishable number.

### 01:05 — Lambda capacity
- **No H100 capacity** in any region (PCIe $3.79, SXM $4.89). Eval only needs memory → **2× A6000 (96 GB)
  $2.18/hr**, TP=2. A100 40 GB too small; GH200 is aarch64 (Halo images x86-only).

### 01:08 — Remote smoke (Gemma 4 26B-A4B, 2 tasks, think-on)
- **Failure:** vLLM didn't start: compose said `HALO_SCRATCH` missing. **Cause:** fresh box → user not yet in
  docker group → script used `sudo docker`, which drops env vars. **Fix:** write settings into the compose
  project's `.env` (`16cb1d5`). Box kept running (`--keep`), so no re-download.
- **Result:** **2/2 solved** (tasks 5, 9), ~75 s/sim, Halo vLLM image + gemma4 tool/reasoning parsers working.

### 01:12 — Gemma 4 26B-A4B baseline started
- 40 test tasks × 4 trials, think-on then think-off, concurrency 16, Haiku 5.5 user sim, Gemma sampling
  (T=1.0, top_p 0.95, top_k 64). Box auto-terminates after both.

### 01:25 — Provenance
- `docs/METHODOLOGY.md`, this logbook, `reports/experiments.jsonl` (auto-appended by eval / teacher / taskgen /
  GPU launch+terminate; earlier runs backfilled and marked `backfilled`).
- Note: the think-on baseline run started before provenance existed; its record is backfilled when it finishes.

### 01:26 — H100 watcher armed for the SFT validation run
- `tau2kit.remote_train --wait` polls Lambda every 60 s for `gpu_1x_h100_sxm5` / `gpu_1x_h100_pcie` (≤ $4.89/hr,
  approved by Akshay). On capacity: Halo SFT `configs/halo/sft-gemma4-26b-a4b-tau2-lora.yaml`, `--max_steps=20`, on the
  24 Claude teacher trajectories. **Purpose: pipeline validation only** (config loads, tool-call rows render, LoRA trains,
  adapter exports), not a model we'd evaluate seriously (Claude traces lack Gemma thinking; see 00:30 strategy note).

### 01:51 — **Baseline: Gemma 4 26B-A4B, think-on** (40 test × 4 trials)
- **Result:** **pass^1 0.750 · pass^2 0.642 · pass^3 0.569 · pass^4 0.525**; 0 infra errors (159 user_stop, 1 max_steps);
  38 min wall at concurrency 16 on 2× A6000; ~215 s/sim; user-sim $0.13.
- **vs Google's 85.5%:** we measure ~10 points lower. Likely causes to check (not yet verified): Haiku 5.5 user simulator vs
  the released benchmark's GPT-5.5, sampling (T=1.0), our max_steps 100, NL-assertion judge via OpenRouter alias.
  The publishable comparison re-runs with the GPT-5.5 user sim (METHODOLOGY §4).
- **Takeaway for training:** the big gap is consistency — pass^1→pass^4 drops 0.75→0.525. That's the target.

### 01:52 — Think-off baseline running
- **Observation:** tau2 retried task 40 after `AssistantMessage must have either content or tool_calls` (model returned an
  empty turn in think-off mode). tau2 counts it as a retried sim, not a score; watch for it in the report.

### 02:02 — **Baseline: Gemma 4 26B-A4B, think-off** (40 test × 4 trials)
- **Result:** **pass^1 0.738 · pass^2 0.621 · pass^3 0.550 · pass^4 0.500**; 12.7 min wall (4× faster than think-on, ~55 s/sim);
  user-sim $0.13. Box terminated automatically; baseline GPU total **1.2 h, $2.62** (2× A6000).
- **Methodology issue found:** in think-off mode Gemma sometimes returns an **empty turn** (no text, no tool call). tau2 raises
  `AssistantMessage must have either content or tool_calls`, which our runner treats as an infra failure and **re-runs the whole
  simulation**: 13 think-off sims were retried (17 retries; task 27 needed a resume round). Think-on had **0**.
  → The think-off numbers are **optimistic** (empty-turn episodes were replaced by fresh attempts instead of scored as failures).
  **Lesson:** a model-produced malformed turn is a model failure, not infra. **To fix before the next eval:** score such sims as
  reward 0 (keep retries only for genuine infra: connection/OOM/auth), and count them in the report.
- **Comparison:** think-on ≥ think-off at every k even with think-off's optimistic bias → **use think-on** as the primary mode.

### 02:20 — Fixes before the GPT-5.5 user-sim baseline
- **Empty agent turn → scored failure:** patched tau2 orchestrator step (`common._patch_empty_agent_turn`) so an empty
  turn ends the sim with `AGENT_ERROR` (tau2 scores reward 0) instead of an infra retry. Affects all future evals;
  the earlier think-off baseline stays marked optimistic.
- **Cost tracking for OpenRouter GPT-5.5 / gpt-5.4-mini:** registered OpenRouter list prices with litellm
  (GPT-5.5 $5 / $30 / $0.5 cached per M tokens; gpt-5.4-mini $0.75 / $4.5 / $0.075). Judge + user-sim costs now counted.
- **GPT-5.5 user-sim args:** `reasoning_effort: low` (= tau2 released-benchmark default), no temperature.
- **Cost estimate (from think-on run: 15.2k user input + 0.83k visible output tokens per sim, plus reasoning tokens):**
  ~$0.08–0.19 per sim → **~$13–30 for 40×4** — higher than the $5–10 first quoted; asked Akshay before launching.

### 02:18 — H100 watcher failure (no cost)
- **Failure:** `/instance-types` briefly showed H100 capacity, but `launch` returned `insufficient-capacity`; the watcher
  exited. Recorded in experiments.jsonl as `train … outcome: failed` with the error. No instance, no charge.
- **Lesson:** listed capacity is stale/raced. **Fix:** in `--wait` mode an `insufficient-capacity` launch error goes back to
  polling. Watcher re-armed.

### 02:30 — GPT-5.5 user-sim baseline launched (Akshay: option A, $30 cap)
- Gemma 4 26B-A4B think-on, 40 test × 4, user sim `openrouter/openai/gpt-5.5` (reasoning low, = released benchmark),
  2× A6000 (new box). This is the **reference baseline the fine-tuned model must beat**.
- `tau2kit/budget_guard.py`: every 60 s, actual + projected API $ from finished sims; stops the eval (SIGINT → box
  terminated in `finally`) if > $30 after ≥16 sims; decision recorded in experiments.jsonl.

### 02:44 — **SFT validation run #1 failed** (H100 PCIe, us-west-3, ~0.4 h, ~$1.5)
- **Failure:** `ModuleNotFoundError: No module named 'halo'` at `halo launch`. **Cause:** the Halo image installs Halo
  editable from `/workspace`; our script mounted the repo over `/workspace`, hiding it. All H100 time went to the image pull.
  Instance auto-terminated by `remote_train`'s `finally`; failure + error tail recorded in experiments.jsonl.
- **Lesson:** validate the container invocation on a cheap box before paying for an H100.
  **Fix:** mount the repo at `/tau2` (`-w /tau2`); `DRY_RUN=1` mode. Testing the fixed invocation on the already-running
  2× A6000 baseline box (CPU/disk only) before re-arming the H100 watcher.

### 03:13 — **Reference baseline: Gemma 4 26B-A4B, think-on, GPT-5.5 user sim** (40 test × 4)
- **Result:** **pass^1 0.825 · pass^2 0.750 · pass^3 0.694 · pass^4 0.650**; 0 infra errors, 0 empty-turn failures;
  29 min wall, 162 s/sim; API **$5.81** (budget guard projected $5.81 vs $30 cap). Box auto-terminated.
- **Finding:** the user simulator moves pass^1 by **+7.5 points** (Haiku 0.750 → GPT-5.5 0.825) and pass^4 by +12.5.
  Our setup is now within 3 points of Google's 85.5%. **This is the number to beat** (METHODOLOGY §6).
- **Mistake:** I ran the Halo dry-run test on this eval's box; `remote_eval` terminated it at the end of the eval (as designed),
  killing the test mid image-pull. **Lesson:** only put side work on a box whose lifetime you own (`--keep` or its own launch).
- **Next:** full-pipeline Halo SFT validation with **Gemma 4 E4B on 1× A6000** ($1.09/hr, `halo:blackwell` image per Halo's
  matrix for sm_80–89 single-GPU LoRA), then the 26B-A4B run on an H100.

### 03:25 — SFT validation #2 (Gemma 4 E4B, 1× A6000, ~0.2 h, ~$0.25) failed at config parse
- **Progress:** Halo now imports and starts (mount fix works). **Failure:** `HfArgumentParser: unused keys ['warmup_ratio']`
  (removed in Transformers 5.x, Halo image has 5.23). **Fix:** `warmup_steps: 2`.
- **Process change:** each fresh-box attempt costs a ~15 min image pull, so config errors are now debugged on one kept
  A6000 dev box (`tau2-halo-devbox`, $1.09/hr, manually terminated) with the image pulled once.
- **Failure (no cost):** a chained `rsync` returned success but copied nothing (seen twice). **Fix:** `remote_train` verifies
  the config + data exist on the box after rsync and retries once.

### 03:45 — Root cause of the "rsync copied nothing" failures: zsh, not rsync
- **Cause:** in my interactive zsh commands, `ubuntu@$IP:tau2-retail/` parses as `$IP` + the **`:t` history modifier**, so the
  destination became a *local* directory `ubuntu@<ip>au2-retail/` inside the repo (two such trees were even committed in
  `ffe…`-era commits; removed, `.gitignore` guard added). `tau2kit/remote_train.py` calls rsync without a shell and was never
  affected. **Lesson:** brace shell variables next to `:` (`"ubuntu@${IP}:path"`); verify remote state, not exit codes.
  The earlier "rsync verify" guard in remote_train stays (cheap).
- **Validation #3 progress:** config parsed; failed on `./data/sft/trajectories.jsonl` not found — `halo launch` runs from
  `/workspace` (its own repo), so relative paths resolve there. **Fix:** absolute container paths in the config
  (`/tau2/data/...`, `output_dir: /tau2/checkpoints/...`). Rerunning E4B on the dev box.

### 04:15 — **Halo SFT pipeline validated** (Gemma 4 E4B, 1× A6000 dev box, $0.91 total incl. 2 failed attempts)
- **Validation #4 failure first:** E4B's **audio tower** rejects `sdpa` attention (`Gemma4AudioModel does not support ... sdpa`).
  26B-A4B has no audio tower, so this is E4B-only. **Fix for the validation:** `--attn_implementation=eager`, max_length 8192.
- **Result (#5):** 10 LoRA steps, train loss 1.77 → 0.67, eval loss 0.575, 32k assistant tokens trained (tool-call turns render and
  train), checkpoint + adapter saved (111 MB), W&B logged. 24 rows loaded, 3 filtered as > 8192 tokens → 18 train / 3 eval.
  Adapter: `adapters/sft-gemma4-e4b-validate-claude24/` (validation only, not for eval).
- **W&B:** Halo sets the project from `project_name` (default `sft-tuning`), so the run went to `arakheja/sft-tuning` on the same
  CoreWeave host. **Fix:** `project_name: tau2-retail` in the config.
- **Known-good recipe so far:** `halo launch sft` inside the Halo image with the repo at `/tau2`, absolute `/tau2/...` data and
  output paths, `warmup_steps` (not `warmup_ratio`), `tools_field: tools`, LoRA q/k/v/o, Liger, grad checkpointing.
- **Next:** 26B-A4B on an H100 (`remote_train --wait`, hopper image, max_length 16384) to validate memory fit. Dev box terminated.

### 05:24 — **Gemma 4 26B-A4B LoRA SFT runs on 1× H100 80GB** (validation; 0.29 h, **$1.09**)
- Waited ~2 h for Lambda H100 capacity (watcher), then H100 PCIe us-west-3 $3.79/hr. Auto-terminated; adapter pulled back
  (`adapters/sft-gemma4-26b-validate-claude24/`, 127 MB). W&B project `tau2-retail`.
- **Result:** 24/24 rows kept at max_length 16384 (21 train / 3 eval), 9 optimizer steps (3 epochs × 21 / grad-accum 8),
  train loss 1.86 → 0.63, eval loss 0.62, 155 s train time. Base 25.85 B params bf16 = 48.2 GB; LoRA r64 q/k/v/o = 46 M trainable
  (0.18%). Fits in 80 GB with grad checkpointing + Liger.
- **Watch:** pre-clip grad-norm spikes (38.6, 47.9, 140.7) on a few steps — tiny dataset, LR 1e-4 with 2 warmup steps.
  For real runs: more warmup, keep `max_grad_norm` 1.0 (HF default), consider LR 5e-5.
- **Status:** the full Halo SFT path for the competition model is proven. This adapter was trained on Claude traces only and is
  **not** expected to beat baseline (no Gemma thinking in targets); it is not being evaluated.

### 06:10 — Failure analysis: test task 71 (0/4 in the GPT-5.5 reference baseline), asked by Akshay
- **Task:** Ivan Khan's order #W5270061 (shipping to his son in Washington DC; backpack + security camera + desk lamp) →
  change address to his default Charlotte address, lamp → black, backpack → medium polyester grey; at the final confirmation he
  switches payment from gift card to PayPal and drops the lamp. Gold: address change + backpack-only modify via PayPal.
- **Trial 3 (the one that "looked fine"):** user didn't know the order ID; Gemma **guessed the "most recent" order #W5782623**
  (last in the profile list) instead of finding the one shipping to DC. That order is already in Charlotte, has no lamp, and
  happens to contain the **same backpack item (2492465580)** — so the backpack change *succeeded on the wrong order*.
  The user sim then also dropped the address change. DB ≠ gold → reward 0. The conversation reads as a success; the DB is wrong.
- **Trials 0–2:** Gemma executed the modification right after "use the gift card" without a final itemised confirmation
  that included the payment method, so the customer's change of mind (PayPal, backpack only) came too late → both items
  modified on gift card.
- **Lessons (agent behaviours to train for):** (1) never guess which order — match the user's description (address, items)
  against each order's details; (2) re-confirm the *complete* action (items + payment) immediately before every write.
  Both are exactly what synthetic tasks + self-distillation/RL can target; add "ambiguous order" and "change of mind at
  confirmation" scenarios to the generator.

### 06:40 — Self-distillation round 1 started (approved by Akshay; GPT-5.5 user sim for all rollouts)
- **Generator:** added scenarios `ambiguous_order` (user doesn't know the order id; overlapping items) and `change_of_mind`
  (detail changes at final confirmation) from the task-71 analysis. **200 new tasks** (syn_0056–syn_0255), 22 rejected (20
  near-duplicates, 1 broken gold), **$3.11**, 3.3 min → `data/synthetic/tasks_round1.json`.
- **Audit tool** `tau2kit/audit.py` (contamination, winners-only, reasoning present, history clean, split-by-task, render);
  `--selftest` catches a deliberately contaminated fixture (PASS). Tasks audit: **PASS** (0 benchmark users/orders; max
  similarity to any benchmark task 83 < 85).
- **Self-distillation data design** (`tau2kit/build_selfdistill.py`): Gemma's template renders reasoning only for turns after
  the last user message and tau2 never sends reasoning back, so a full-conversation row would show earlier turns *without*
  reasoning and teach Gemma to skip thinking. Instead: one row per selected assistant turn; history without reasoning; target
  with Gemma's own `reasoning_content` (from saved vLLM responses); Halo `train_on_last_assistant_only`; template
  `configs/templates/gemma4-thinking-on.jinja` = hub template with `enable_thinking` default true (one-line diff).
  Verified locally with the real tokenizer: `<|think|>` present, exactly one thought block, and **the inference prompt is an
  exact prefix of the training row**. Guard: builder asserts no official test task appears in rollouts (tested: fires).
- **Rollouts launched:** Gemma 4 26B-A4B think-on, 200 tasks × 4, GPT-5.5 user sim, H100 PCIe $3.79/hr, concurrency 24,
  budget guard cap **$40** (est. ~$29 API).

### 19:57 — **Rollouts aborted: OpenRouter account ran out of credits** (H100 $7.71, mostly wasted)
- **What happened:** after 131 of 800 rollouts, every GPT-5.5 call failed with `This request requires more credits ...
  can only afford 64569 tokens`. The **OpenRouter account balance** (shared with other projects) was exhausted; our key's own
  spending limit was not the binding constraint. tau2 retried, then recorded 583
  `infrastructure_error` sims. Results.json stopped growing ~18:45; the H100 kept billing until I noticed at 19:57.
- **Why nothing stopped it:** the budget guard only watched *spend* (which stopped growing too), not *progress*.
- **Fixes:** (1) budget guard now also stops on a **stall** (no finished sim for 15 min) and escalates SIGINT→SIGTERM
  (tau2's thread pool ignored SIGINT) before terminating the box directly; (2) `remote_eval --min-openrouter-usd` refuses
  to launch if the **account** balance is below the expected API cost (`common.openrouter_balance()`).
- **Salvage:** 131 completed rollouts (129 wins, 1 trial each across 131 tasks) are kept; rerunning the same command
  resumes and re-runs only the 583 infra-failed + missing sims. Remaining API need ≈ $23 (rollouts) + $6 (final eval).
- **Lesson:** check provider account balances (not only key limits) before long paid runs; watch for stalls, not just cost.

### 21:56 — **Rollouts done; finding: our synthetic tasks are too easy** (round 1)
- **Run:** Gemma 4 26B-A4B think-on, 200 synthetic tasks × 4, GPT-5.5 user sim, resumed on 2× A6000 after credits were added.
  800/800, 0 infra errors, 74 min; API **$26.85** (incl. the 131 sims before the credit outage), GPU ~$3 (+$7.71 on the aborted H100).
- **Result on synthetic tasks:** pass^1 **0.988**, pass^4 **0.960** (vs **0.825 / 0.650** on the official test tasks).
  Solve histogram: **192 tasks 4/4, 6 tasks 3/4, 2 tasks 2/4, 0 tasks 0/4**. "Sometimes" tasks: 3 change_of_mind,
  2 refuse_policy, 1 auth_hard, 1 exchange, 1 modify_items. The new ambiguous_order scenario: 52/52.
- **Why so easy:** benchmark tasks average **1.54 write actions** and **39%** need ≥2 writes; ours average **0.91** and **6%**.
  The benchmark stacks conditions (several orders, several items, "if X isn't available pick Y", a change of mind) in one
  call; our generator mostly produced one clean request.
- **Implication:** self-distillation on this set would mostly re-teach behaviour Gemma already has (only 8 tasks carry
  consistency signal) → low expected gain. Paused before SFT to decide with Akshay.
- **Options:** (A) roll out on the **official train split** (74 tasks, benchmark difficulty; allowed by the official
  split); (B) regenerate **harder synthetic tasks** modelled on train-split structure (2–3 writes, conditionals, multi-order),
  keeping only tasks Gemma doesn't always solve (difficulty filtering); (C) SFT on current data anyway (cheap, low value).

### 22:30 — Option A (train on official `train` split) withdrawn — leaderboard contamination
- Checked the released text benchmark: retail is scored on frozen `retail_50`, of which **28 tasks are in the `train` split**.
  Sierra's standard-submission rule excludes models trained on τ-bench tasks/rewards/eval data. Training on `train` would
  contaminate the official number. **Rule tightened (METHODOLOGY §2): no official retail task of any split is used for
  training, selection or data filtering.** Future generator format examples will be hand-written.
- Also noted: our test-40 eval overlaps `retail_50` on only 22 tasks; add a `retail_50` eval for leaderboard-comparable numbers.
- Proposed instead: (B) harder synthetic tasks matching the benchmark's *aggregate* difficulty profile + difficulty filtering.

### 2026-11-29 — Option B: harder synthetic tasks + difficulty filter (approved by Akshay)
- **Generator v2** (`gen_tasks --profile hard`): users with ≥2 orders, 2–4 focus orders of mixed status, 2–3 stacked
  complications per task (conditional variant fallback, multi-item calls, two orders/two actions, change of mind,
  partial policy refusal, ambiguous order, payment constraint, identity twist, profile+order address, lookup+calculation),
  target 1–3 writes. **Format examples are now hand-written** (no official tasks in the prompt).
- **250 hard tasks** (`data/synthetic/tasks_hard.json`, ids `hard_0000…`), 17 rejected (9 near-dup, 8 broken gold),
  **$5.48**, 5.8 min. Difficulty profile: **1.69 writes/task, 54% with ≥2 writes** (benchmark 1.54 / 39%; round-1 0.91 / 6%).
- **Audit PASS** on all 506 synthetic tasks (unique ids; 0 benchmark users/orders; max similarity 83 < 85).
- **Difficulty filter launched:** Gemma think-on, 250 × 2 trials, **user sim = Claude Sonnet 5.5 at effort low**
  (Akshay's call: closer to GPT-5.5 than Haiku, cheaper, billed to Anthropic so the OpenRouter balance is kept for the
  GPT-5.5 rollouts + final eval). Measured ~$0.005 per first customer turn. Guard cap $20. 2× A6000.
- **Note:** earlier "wait until gen_tasks exits" loops matched their own command line with `pgrep -f` and never exited;
  killed. Use a pid (`kill -0 <pid>`) or a pattern the waiter can't match.

### 03:36 — Difficulty filter done (hard 250 × 2, Sonnet 5.5 user sim, effort low)
- **Result:** pass^1 **0.912**, pass^2 0.884 (round-1 synthetic 0.988; official test 0.825). 0 infra errors; 105 min;
  **Sonnet user sim $5.44** (~$0.011/sim, far below the $10–15 estimate), GPU ~$4.5 (2× A6000, auto-terminated).
- **Histogram:** 221 tasks 2/2, **14 tasks 1/2, 15 tasks 0/2** → 29 selected (`data/synthetic/tasks_hard_selected.json`).
- **Hardest complications:** payment constraint 0.84, change of mind at confirmation 0.86, multi-item single call 0.90.
- **Next:** GPT-5.5 × 4 rollouts on the 29 (~$4 OpenRouter), then a Sonnet **answer-key validity review** of every task
  Gemma solves only sometimes (a "win" on a wrong gold would teach wrong behaviour), then build SFT data + audit.

### 03:45 — OpenRouter spend gap
- The OpenRouter account balance dropped by more than our tracked GPT-5.5 usage explains. Per-call pricing verified exact
  (our cost == OpenRouter-reported cost for a probe call).
- **Likely causes:** the key/account was shared with another project; partially billed sims discarded as infra errors during
  the credit outage + whole-sim retries (tau2 keeps no messages for them, so our tracker can't count them).
- **Fix:** evaluate.py snapshots the key's billed usage before/after each run → `openrouter_billed_usd` in the registry
  (ground truth next to our estimate). Moved to a dedicated tau2-retail OpenRouter key.

### 04:10 — Lambda box stuck in "booting" (2× A6000, ~0.4 h, ~$0.80)
- `launch()` waited 20 min, raised "did not become active" and **left the instance billing**: `remote_eval` had no `inst`
  yet, so its `finally` couldn't terminate it. Caught by the watcher; terminated by hand. No OpenRouter spend ($0.01).
- **Fix:** `launch()` now terminates a box that never becomes active before raising. Relaunched the hard-29 rollouts.

### 04:58 — Hard-29 GPT-5.5 rollouts stopped again by OpenRouter credits
- 27/116 sims done (pass^1 0.42 on them — genuinely hard), 89 infra-failed on "requires more credits"; box auto-terminated.
- **Billing evidence:** the eval process's own key-usage snapshot = **$1.95** (our tracker $1.54; the gap = partially billed,
  discarded sims). Key usage over the whole watcher window (incl. ~20 min of box setup with no GPT-5.5 calls of ours) was
  higher → the key was also used by another project. **Fix:** dedicated tau2-retail key; balance preflight + stall guard.

### Nov 30 — Hard-29 rollouts complete; answer-key review; SFT v1 dataset built and audited
- **Hard-29 × 4 (GPT-5.5 customer):** 116/116, 0 infra errors, pass^1 0.422 / pass^4 0.241. 13 tasks 0/4, 9 sometimes, 7 always.
  Dedicated OpenRouter key: billed $5.00 vs tracker $5.03 for the resumed part → accounting now matches.
- **Answer-key review** (`tau2kit/review_tasks.py`, Sonnet 5.5, $1.23): hard (22 not-always tasks) → **6 valid, 3 ambiguous,
  13 invalid**; round-1 (8) → 6 valid, 1 ambiguous, 1 invalid. **12 of 13 "never solved" hard tasks had wrong gold**, mostly
  the "payment constraint" complication (script claims the gift card can't cover the difference; the data says it can) and
  address-after-item-modification ordering (policy forbids). 2 "sometimes" tasks (hard_0133 3/4, hard_0100 1/4) were
  invalid → their "wins" matched wrong gold and are excluded. **Lesson:** the difficulty filter alone surfaces broken tasks
  as "hard"; review must gate training data. Generator v3 should compute balances in code and run the reviewer on every task.
- **SFT v1 dataset** (`build_selfdistill`, review-gated): 18 sometimes tasks (wins ×2 = 132 trajectories) + 132 easy
  (1 per task, capped at 50%), 18 tasks excluded by review → **264 trajectories, 2005 train / 100 valid rows**, split by task.
  **Audit: 9/9 PASS** (0 official tasks; winners only; reasoning on every target; clean history; render prefix check).
- **Arrow schema merge bug (found + fixed):** saving/loading rows through `datasets` (which Halo's jsonl loader also uses)
  unions all tool schemas → every tool rendered with all 19 parameters (prompt 19.4k → 26.5k chars), silently diverging from
  inference. Fix: store `messages`/`tools` as JSON strings (Halo `json.loads` them); verified 0/21 render mismatches.
  The two earlier pipeline-validation SFT runs used jsonl and were affected (they were never evaluated).
- Config: `configs/halo/sft-gemma4-26b-a4b-selfdistill-v1.yaml` (LoRA r64, LR 5e-5, warmup 15, 1 epoch ≈ 250 steps).

### Nov 30 — SFT v1 launch #1 failed at my own file check (H100 PCIe, ~10 min, ~$0.60)
- `remote_train`'s post-rsync check required `<data>/trajectories.jsonl`, which only the old Claude dataset has; the
  self-distill folder has train/valid jsonl + hf/. The guard raised, the box was terminated. **Fix:** check that the config
  exists and the data directory is non-empty. Relaunched.

### Nov 30 — Repo made public (Akshay's decision)
- Model-generated conversation data moved to `data_private/` (ignored, local only); synthetic task specs stay public.
- History rewritten with `git filter-repo` to drop `data/sft/` (Claude teacher conversations), `wandb/` run files and the
  zsh-misexpanded `ubuntu@*` copies from every commit; final tree verified byte-identical; branch force-pushed
  (f064aa6 → 017155e); `main` unaffected. Post-rewrite scan: 0 secrets, 0 conversation/W&B files in any commit.
- PR #1 merged into `main`; repo visibility → **public**: https://github.com/akshay-rakheja/tau2-retail
- Work continues on `feat/starter-kit` in the same worktree/session.

### Nov 30 — **SFT v1 trained** (Gemma 4 26B-A4B LoRA, self-distillation; H100 PCIe)
- 251 steps (1 epoch, 2005 rows), 78 min train. **eval_loss 0.316 → 0.157 (step 50) → flat ~0.153** (100 held-out rows from
  13 unseen tasks); train_loss avg 0.160. No overfitting signal. Box auto-terminated; adapter
  `adapters/sft-gemma4-26b-selfdistill-v1/checkpoint-251` (LoRA r64 q/k/v/o, 230 tensors, language model only, 92 MB).
- **Eval launched** (pre-registered protocol): test-40 × 4, think-on, GPT-5.5 user sim, same judges/sampling, Halo vLLM
  image with the adapter loaded via `--enable-lora`, 2× A6000 (same hardware as the reference). Decision rule:
  keep if pass^4 ≥ +5 pts and pass^1 ≥ −2 pts vs 0.825 / 0.650.

### Nov 30 — **SFT v1 eval: no measurable change → not kept**
- test-40 × 4, GPT-5.5 user sim, adapter served via vLLM LoRA (served id `sft-v1`, confirmed in responses), 2× A6000,
  0 infra errors, 37.5 min; API $5.67 (billed $5.30); GPU ~$2.
- **SFT v1: 0.812 / 0.746 / 0.694 / 0.650** vs reference **0.825 / 0.750 / 0.694 / 0.650** (pass^1..4).
  Pre-registered rule (Δpass^4 ≥ +5, Δpass^1 ≥ −2) **not met**. Per task: 5 better (12 3→4, 27 2→3, 55 2→4, 68 3→4,
  71 0→1), 5 worse (5 4→3, 60 3→0, 64 1→0, 97 4→3, 100 4→2), 30 same; solve histograms nearly identical. Turns ~8% longer.
- **Interpretation:** self-distillation on our own winners mostly re-teaches behaviour Gemma already has: eval loss hit its
  floor by step 50, and only 18 valid "sometimes" tasks carried consistency signal (the review removed many hard tasks as
  broken). The ±5-task churn is consistent with sampling noise at 4 trials.
- **What this tells us:** to move pass^k we need (a) much more valid hard-task signal (generator v3: code-computed balances
  + review gate on every task) and/or (b) RL that optimises the reward directly on the "sometimes" tasks (GRPO with Halo).
- W&B report: "Gemma 4 26B-A4B on τ²-bench retail: baseline vs SFT v1" (project tau2-retail).

### Dec 1 — Generator v3 + Halo GRPO environment (Akshay approved steps 1 & 2)
- **Generator v3** (`gen_tasks --profile hard`): seed data now carries code-computed facts (every variant's price difference,
  gift-card balances, original payment methods, order totals) with a rule that the script must agree with them; new code
  check rejects any write on an order after its items were modified (policy); `review_tasks` gains a generation-time mode
  (review every task, `--keep-valid-to`). **Probe: 11/12 valid (92%)** vs 9/22 valid among reviewed v2 hard tasks.
  Full batch: 300 tasks + review of all (running).
- **Halo environment `tau2_retail`** (`tau2kit/halo_env/tau2_retail_env.py`): subclass of AsyncNativeToolUseEnvironment;
  per-episode retail DB with tau2's own tools (tau2-format results/errors), tau2's own UserSimulator as the customer, ends on
  the customer's stop like tau2, grade = tau2 DB check (gold replay + DB hash). System prompt = tau2 LLMAgent prompt.
  Pure objective reward (tool pay/penalties 0). Known deviation: no fixed agent greeting (would force Halo's
  re-tokenization fallback).
- **Tests:** CPU (`tests/test_halo_env.py`, scripted customer): gold tool calls → 1.0, no changes → 0.0, tau2 error format,
  16 tools, tau2 system prompt — 3/3 pass. **Live** (`tau2kit/halo_env/drive_env.py`, Claude as agent, real Sonnet 5.5
  customer): 4/4 valid hard tasks → reward 1.0, 11–17 turns, customer cost ~$0.025/episode. Registry patch (how Ray
  actors see the env) verified locally: registers on import, builds from config kwargs, rejects typos.
- **GRPO config** `configs/halo/grpo-gemma4-26b-a4b-tau2-lora.yaml` (from Halo's gemma4 LoRA recipe: KL-free DAPO + IS bands,
  group 8, 4 tasks × 8 episodes per step, LR 2e-6, 40 steps) and launcher `scripts/remote/train_halo_grpo.sh` (GPU1 vLLM
  rollout server with our template, GPU0 trainer; registers the env inside the container). `remote_train --script/--secrets`.
  Trainer integration untested until the first 2-GPU session.

### Dec 1 — v3 generation run lost at 285/300 (≈$10 Anthropic)
- **Failure:** the generator spun at 100% CPU after 285 accepted tasks: every newly sampled seed overlapped an already-used
  order, and the batch-building loop had no bound. Output is only written at the end, so the 285 tasks were in memory only;
  an lldb salvage attempt was blocked by macOS process-attach restrictions. Process killed; tasks lost.
- **Fixes:** every accepted task is appended to `<out>.partial.jsonl` immediately (a rerun resumes from it); seed sampling
  gives up after 5000 overlapping candidates and ends the run gracefully. Also: watcher loops now wait on a PID, not
  `pgrep -f <pattern>` (the pattern matched the watcher itself, twice).
- Relaunched v3 with n=250 + review of every task.

### Dec 1 — v3 tasks done; GRPO task pool built
- **v3:** 250 hard tasks (8 rejected at generation: 4 broken gold, 4 near-dup), $5.71, 5.6 min; **review of every task:
  212 valid (85%) / 26 invalid / 12 ambiguous**, $6.83 → `data/synthetic/tasks_v3_valid.json`.
- **Audit PASS on all 756 synthetic tasks** (unique ids; 0 benchmark users/orders; max similarity 83 < 85).
- **GRPO pool** (`data/grpo/hf`, ignored): 212 valid v3 + 12 valid "sometimes" tasks from earlier rounds = **224 tasks**,
  one row each `{prompt: id, task: json}`. No official task (builder asserts).
- Waiting for Akshay's OK on a 2× H100 ($9.58/hr) GRPO smoke run.
