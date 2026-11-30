# smoke_api

- results: `runs/smoke_api/results.json`
- agent: `openai/mlx-community/Qwen3-4B-Instruct-2507-4bit`  |  user simulator: `anthropic/claude-haiku-5-5`
- tasks: 2  |  trials/task: 1
- cost: agent $0.0000 + user-sim $0.0027 = $0.0027 (local MLX agent = $0)
- latency: mean 145.8s per simulation, sum 4.9 min
- task source: official retail `test` split
- wall clock: 2.6 min (concurrency 2)

| pass^1 |
|---|
| 0.500 |

## Per task

| task | succ/n | p^1 | agent tok in/out | user tok in/out | agent $ | user $ | latency s | agent turns |
|---|---|---|---|---|---|---|---|---|
| 5 | 0/1 | 0.00 | 142217/1545 | 25042/2314 | 0.0000 | 0.0018 | 152 | 19.0 |
| 9 | 1/1 | 1.00 | 119425/1248 | 16956/732 | 0.0000 | 0.0009 | 139 | 17.0 |
