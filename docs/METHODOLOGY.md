# Evaluation & training methodology

How every number in this repo is produced, so a baseline and a fine-tuned model are
compared on exactly the same footing. If a run deviates from this protocol, the deviation
goes in its `reports/experiments.jsonl` record and in `docs/LOGBOOK.md`.

## 1. Benchmark and version

- **τ²-bench**, retail domain, text, half-duplex. Pinned to tag **v2.0.0**
  (`989d3285ae669e49503324bdb9981bf14fccedeb`, `scripts/setup.sh`).
- Official task splits in `data/tau2/domains/retail/split_tasks.json`:
  **train = 74, test = 40** (base = 114 = train ∪ test).
- **Reported scores use the 40 `test` tasks only.** Smoke tests on subsets are labeled as such.
- For numbers comparable to the public leaderboard, also evaluate on the official frozen **`retail_50`** subset
  (`data/tau2/task_subsets/retail_50.json`; 22 of its tasks overlap our test-40).

## 2. Contamination rules (never train on test)

1. No official **test** task (instructions, gold actions, or trajectories on it) is ever used for training,
   teacher collection, task generation prompts, or hyper-parameter selection.
   `tau2kit.collect_teacher` asserts this.
2. Synthetic tasks (`tau2kit.gen_tasks`):
   - exclude every DB user referenced by **any** official task (train or test), so no synthetic task
     targets a benchmark customer or order;
   - prompt format examples come from the **train** split only;
   - fuzzy-dedupe (`rapidfuzz.token_set_ratio ≥ 85` → reject) against all official tasks and each other.
3. Model selection / early stopping uses a **held-out synthetic split only**.
4. **The official `train` split is off-limits too.** The released leaderboard benchmark (`text-v1`) scores retail on the
   frozen subset `retail_50`, and **28 of its 50 tasks come from the `train` split** (22 from `test`). Sierra's rules define a
   standard submission as "a model that was not trained on τ-bench tasks, rewards or evaluation data". So **no official
   retail task (any split, 114 total) is ever used for training, data selection or model selection.**
5. The generator's format examples will be hand-written (not official tasks) from round 2 on. Round-1 tasks used 3 official
   train-split tasks as *format* examples in the generator prompt (no content copied; deduped against all 114).

## 3. Agent setup

- Agent = tau2 `llm_agent` (stock system prompt: instructions + retail policy, stock retail tools).
  No prompt changes between baseline and fine-tuned runs. Any prompt change is a separate,
  logged experiment.
- **Gemma 4 26B-A4B-it** served by Halo's vLLM image (`halo:vllm-0.32.0-1.3.0rc2`, same server
  Halo RL uses), tool parser `gemma4`, reasoning parser `gemma4`, stock hub chat template,
  max model length 32768.
- Sampling = Gemma's recommended defaults: `temperature=1.0, top_p=0.95, top_k=64`.
  (pass^k is only meaningful with sampling; greedy would make trials near-identical.)
- Thinking: evaluated **both** `enable_thinking=true` ("think-on") and `false` ("think-off").
  Google's published 85.5% retail number is think-on.
- Max 100 steps per simulation (tau2 default for our runner), seed 300 (+ tau2's per-trial seeds).

## 4. User simulator and judges

| Role | Dev runs | Publishable runs |
|---|---|---|
| User simulator | `anthropic/claude-haiku-5-5` (cheap) | **`openai/gpt-5.5` via OpenRouter, reasoning low** (= tau2 released-benchmark default) |
| communicate_info judge | `openrouter/openai/gpt-5.5`, reasoning low (tau2 default model) | same |
| NL-assertion judge | `openrouter/openai/gpt-5.4-mini` (tau2 default model `gpt-5.4-mini-2026-03-17`; OpenRouter only has the undated alias) | same |

The user simulator strongly affects scores. **Baseline and fine-tuned models are only compared under
the same user simulator.** Any number we publish is re-run with the GPT-5.5 user simulator.

## 5. Metrics

- **reward** per simulation: tau2's product of the task's `reward_basis` components
  (DB state match, NL assertions, communicate_info). Success = reward == 1.
- **pass^k** (τ-bench definition): per task with n trials and c successes, `C(c,k)/C(n,k)`, averaged
  over tasks. pass^1 = mean success rate. We run **n = 4 trials** and report pass^1…pass^4.
- Also per run: tokens (agent/user, in/out), $ (API + GPU rental), mean latency, terminations.
- **Infra failures** (`termination_reason = infrastructure_error`: server down, OOM, auth) are **excluded**
  from pass^k and listed separately; the run is resumed until there are none. A run with unresolved
  infra failures is not reported as a score.

## 6. Comparing baseline vs fine-tuned

Same tasks (all 40 test), same n=4, same user simulator, same judges, same sampling, same thinking mode,
same server/image. Report the delta per pass^k with the per-task table. With 40 tasks × 4 trials,
pass^1 has a standard error of roughly ±3–4 points; treat smaller differences as noise unless repeated.

## 7. Training data and methods

1. **Synthetic tasks** from the retail DB + policy (`tau2kit.gen_tasks`); gold actions are executed against
   a fresh env and rejected if a write fails, if a non-refusal task leaves the DB unchanged, or if a refusal
   task changes it.
2. **Trajectory collection**: run an agent (Claude teacher, or Gemma itself = self-distillation /
   rejection sampling) on synthetic tasks; keep only reward == 1 trajectories (`tau2kit.build_sft`).
3. **SFT with Halo** (`configs/halo/`), loss on every assistant turn (tool calls included).
4. **RL with Halo** async GRPO with a custom tau2-retail environment (reward = tau2 reward) — planned.

## 8. Provenance

Every eval/teacher/train run appends a record to `reports/experiments.jsonl` (`tau2kit.provenance`):
timestamp, run name, kind, git commit + dirty flag, tau2 commit, agent/user/judges, agent args, task
source, n tasks × trials, metrics, cost, infra errors, results path, W&B URL. Narrative, failures and
lessons go in `docs/LOGBOOK.md`.
