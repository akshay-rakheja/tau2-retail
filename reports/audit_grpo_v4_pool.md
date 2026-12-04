# Audit: data/synthetic/tasks_grpo_learnable_clean.json, data/synthetic/tasks_v4_learnable.json + data/grpo_v4_pool

**Overall: PASS**

| check | result | detail |
|---|---|---|
| tasks.unique_ids | PASS | 106 tasks across 2 file(s); duplicate ids: none |
| contamination.tasks | PASS | 106 synthetic tasks, 52 benchmark users excluded, offending: none |
| contamination.similarity | PASS | max reason_for_call similarity to any benchmark task = 83 (v3_0165), threshold 85 |
