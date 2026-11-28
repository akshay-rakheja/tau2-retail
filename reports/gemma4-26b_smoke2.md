# gemma4-26b_smoke2

- results: `runs/gemma4-26b_smoke2/results.json`
- agent: `openai/google/gemma-4-26B-A4B-it`  |  user simulator: `anthropic/claude-haiku-5-5`
- tasks: 2  |  trials/task: 1
- cost: agent $0.0000 + user-sim $0.0022 = $0.0022 (local MLX agent = $0)
- terminations: {'user_stop': 2}  (infra/error terminations: 0)
- latency: mean 75.5s per simulation, sum 2.5 min
- task source: official retail `test` split
- wall clock: 1.3 min (concurrency 2)

| pass^1 |
|---|
| 1.000 |

## Per task

| task | succ/n | p^1 | agent tok in/out | user tok in/out | agent $ | user $ | latency s | agent turns |
|---|---|---|---|---|---|---|---|---|
| 5 | 1/1 | 1.00 | 106275/5827 | 22754/1152 | 0.0000 | 0.0012 | 79 | 16.0 |
| 9 | 1/1 | 1.00 | 95047/5144 | 9697/1335 | 0.0000 | 0.0010 | 72 | 14.0 |
