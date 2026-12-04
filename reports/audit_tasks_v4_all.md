# Audit: data/synthetic/tasks_v4.json + data/tasks_v4_all

**Overall: PASS**

| check | result | detail |
|---|---|---|
| tasks.unique_ids | PASS | 264 tasks across 1 file(s); duplicate ids: none |
| contamination.tasks | PASS | 264 synthetic tasks, 52 benchmark users excluded, offending: none |
| contamination.similarity | PASS | max reason_for_call similarity to any benchmark task = 84 (v4_0219), threshold 85 |
