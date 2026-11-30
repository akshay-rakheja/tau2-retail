# Audit: data/synthetic/tasks.json, data/synthetic/tasks_hard.json + data/sft_selfdistill

**Overall: PASS**

| check | result | detail |
|---|---|---|
| tasks.unique_ids | PASS | 506 tasks across 2 file(s); duplicate ids: none |
| contamination.tasks | PASS | 506 synthetic tasks, 52 benchmark users excluded, offending: none |
| contamination.similarity | PASS | max reason_for_call similarity to any benchmark task = 83 (syn_0250), threshold 85 |
| contamination.sft | PASS | 2105 rows from 150 tasks; official ids: none; non-synthetic: none |
| sft.winners_only | PASS | rows whose source sim is missing: 0; from a reward<1 sim: 0 |
| sft.reasoning | PASS | target turns without reasoning: 0/2105 |
| sft.history_clean | PASS | history assistant turns carrying reasoning: 0 |
| sft.split_by_task | PASS | train tasks 137, valid tasks 13, overlap none |
| sft.render | PASS | 8 rows rendered; token lengths 4700–13433; failures none |
