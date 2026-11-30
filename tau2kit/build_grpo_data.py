"""GRPO prompt pool: one row per task {prompt: task_id, task: <task JSON>} saved as a HF dataset (Halo reads it).

    python -m tau2kit.build_grpo_data --tasks data/synthetic/tasks_v3_valid.json [--only <ids file>] --out data/grpo/hf

Only answer-key-reviewed ("valid") tasks belong here: RL will exploit any wrong gold. Official tasks are refused.
"""

import argparse
import json

from tau2kit import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--exclude-review", nargs="*", default=[], help="review files; drop tasks whose verdict != valid")
    ap.add_argument("--out", default="data/grpo/hf")
    a = ap.parse_args()
    import datasets

    bench_ids = {t.id for t in common.load_benchmark_tasks("base")}
    bad = set()
    for f in a.exclude_review:
        bad |= {k for k, v in json.loads((common.REPO / f).read_text()).items() if v["verdict"] != "valid"}
    tasks = [t for f in a.tasks for t in json.loads((common.REPO / f).read_text())]
    assert not any(t["id"] in bench_ids for t in tasks), "official benchmark task in GRPO pool"
    rows = [{"prompt": t["id"], "task": json.dumps(t)} for t in tasks if t["id"] not in bad]
    ds = datasets.DatasetDict({"train": datasets.Dataset.from_list(rows)})
    ds.save_to_disk(str(common.REPO / a.out))
    print(f"{len(rows)} tasks -> {a.out} (dropped {len(tasks) - len(rows)} by review)")


if __name__ == "__main__":
    main()
