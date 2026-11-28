# Audit: data/synthetic/tasks.json + data/sft_selfdistill

**Overall: PASS**

| check | result | detail |
|---|---|---|
| contamination.tasks | PASS | 256 synthetic tasks, 52 benchmark users excluded, offending: none |
| contamination.similarity | PASS | max reason_for_call similarity to any benchmark task = 83 (syn_0250), threshold 85 |
