"""Live GRPO visualizer data: per-step metrics, every scored attempt (reward + advantage), and LoRA adapter growth.

Served by tau2kit.dashboard at /grpo (page) and /grpo/data (JSON, re-read every poll). A background thread
(`start_sync`) pulls new step files and checkpoints from the Modal volume `tau2-grpo-ckpt` every 60 s into
runs/<run>/ (gitignored); adapter math runs on numpy straight from the safetensors bytes (no torch needed).

Adapter math (PEFT LoRA): effective weight W' = W + s * B @ A with s = lora_alpha / r. For each module we report
||s*B@A||_F (how far the layer has moved from the base model) and the change since the previous checkpoint,
computed exactly from small Gram matrices: ||B A||_F^2 = trace((B^T B)(A A^T)), never forming the big matrix.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from tau2kit.common import REPO, RUNS

RUN = os.environ.get("TAU2_GRPO_RUN", "grpo-v4-r1")
VOLUME = "tau2-grpo-ckpt"
MODAL = str(REPO / ".venv/bin/modal")
LOG = os.environ.get("TAU2_GRPO_LOG")  # optional local stream log (fresher than the volume's train.log)
CONFIG = REPO / "configs/halo/grpo-gemma4-26b-a4b-tau2-lora.yaml"
_STATE: dict = {"last_sync": None, "sync_error": None}
_LOCK = threading.Lock()


def run_dir() -> Path:
    d = RUNS / RUN / "grpo_viz"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- sync from Modal
def _modal(*args, timeout=600) -> str:
    env = {k: v for k, v in os.environ.items() if k != "MODAL_IMAGE_BUILDER_VERSION"}
    return subprocess.run([MODAL, *args], capture_output=True, text=True, timeout=timeout, env=env).stdout


def _ls(path: str) -> list[str]:
    return [l.strip() for l in _modal("volume", "ls", VOLUME, path).splitlines() if l.strip().startswith(RUN)]


def sync_once() -> None:
    d = run_dir()
    base = f"{RUN}/checkpoints"
    # step files (one parquet per step)
    have = {p.name for p in (d / "completions").glob("completions_*")} if (d / "completions").exists() else set()
    (d / "completions").mkdir(exist_ok=True)
    for p in _ls(f"{base}/completions"):
        name = p.rsplit("/", 1)[-1]
        if name not in have:
            _modal("volume", "get", VOLUME, p, str(d / "completions") + "/", "--force")
    # checkpoints: adapter weights + trainer state only (skip the optimizer)
    (d / "ckpt").mkdir(exist_ok=True)
    for p in _ls(base):
        name = p.rsplit("/", 1)[-1]
        if not name.startswith("checkpoint-"):
            continue
        out = d / "ckpt" / name
        if (out / "adapter_model.safetensors").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        for f in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
            _modal("volume", "get", VOLUME, f"{p}/{f}", str(out) + "/", "--force")
    # trainer log from the volume (committed every 5 min) unless a fresher local stream log is configured
    if not LOG:
        _modal("volume", "get", VOLUME, f"{RUN}/train.log", str(d) + "/", "--force")
    _adapter_stats()  # compute + cache stats for any new checkpoint


def _sync_loop():
    while True:
        try:
            sync_once()
            _STATE["sync_error"] = None
        except Exception as e:  # noqa: BLE001
            _STATE["sync_error"] = repr(e)[:300]
        _STATE["last_sync"] = time.time()
        time.sleep(60)


def start_sync() -> None:
    threading.Thread(target=_sync_loop, daemon=True).start()


# ---------------------------------------------------------------- metrics
def metrics() -> list[dict]:
    path = Path(LOG) if LOG else run_dir() / "train.log"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        if "'grad_norm'" not in line or "EnvironmentActor" in line:
            continue
        try:
            d = ast.literal_eval(line[line.index("{"):line.rindex("}") + 1])
        except Exception:
            continue
        rows.append({k: _num(v) for k, v in d.items()})
    for i, r in enumerate(rows, 1):
        r["step"] = i
    return rows


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# ---------------------------------------------------------------- attempts (rollouts)
WRITE_TOOLS = ("cancel_pending_order", "exchange_delivered_order_items", "return_delivered_order_items",
               "modify_pending_order_items", "modify_pending_order_address", "modify_pending_order_payment",
               "modify_user_address")


def _step_files() -> list[Path]:
    return sorted((run_dir() / "completions").glob("completions_*/rank*.parquet"))


def attempts() -> list[dict]:
    import pyarrow.parquet as pq

    out = []
    for f in _step_files():
        df = pq.read_table(f).to_pandas()
        for i, row in df.iterrows():
            c = row["completion"] or ""
            out.append({
                "step": int(row["step"]), "i": int(i), "task": row["prompt"], "reward": float(row["environment_reward"]),
                "adv": float(row["advantage"]), "chars": len(c),
                "turns": c.count("[assistant]"), "tool_calls": c.count("<tool_call "),
                "writes": sum(c.count(f"<tool_call {w}>") for w in WRITE_TOOLS),
                "transfer": "<tool_call transfer_to_human_agents>" in c,
            })
    return out


def transcript(step: int, i: int) -> dict:
    import pyarrow.parquet as pq

    f = next(p for p in _step_files() if p.parent.name == f"completions_{step:05d}")
    row = pq.read_table(f).to_pandas().iloc[i]
    return {"step": step, "i": i, "task": row["prompt"], "reward": float(row["environment_reward"]),
            "adv": float(row["advantage"]), "completion": row["completion"]}


def groups(att: list[dict]) -> list[dict]:
    """Per step and task: the 8 attempts, the group mean, and the advantage arithmetic."""
    by = {}
    for a in att:
        by.setdefault((a["step"], a["task"]), []).append(a)
    steps = {}
    for a in att:
        steps.setdefault(a["step"], []).append(a["reward"])
    out = []
    for (s, t), xs in sorted(by.items()):
        rs = np.array([x["reward"] for x in xs])
        batch = np.array(steps[s])
        std = max(float(batch.std(ddof=1)) if len(batch) > 1 else 0.0, 0.2)
        out.append({"step": s, "task": t, "rewards": rs.tolist(), "advs": [x["adv"] for x in xs],
                    "idx": [x["i"] for x in xs], "mean": float(rs.mean()), "batch_std": std,
                    "degenerate": bool(rs.min() == rs.max())})
    return out


# ---------------------------------------------------------------- adapter math
def _load_bf16_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    data = memoryview(raw)[8 + n:]
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        b, e = v["data_offsets"]
        buf = np.frombuffer(data[b:e], dtype=np.uint16 if v["dtype"] == "BF16" else np.float32)
        arr = (buf.astype(np.uint32) << 16).view(np.float32) if v["dtype"] == "BF16" else buf
        out[k] = arr.reshape(v["shape"]).astype(np.float64)
    return out


def _pairs(w: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    res = {}
    for k in w:
        if ".lora_A." in k:
            mod = k.split(".lora_A.")[0]
            res[mod] = (w[k], w[k.replace(".lora_A.", ".lora_B.")])
    return res


def _fro_ba(A, B) -> float:
    return float(np.sqrt(max(np.trace((B.T @ B) @ (A @ A.T)), 0.0)))


def _sv_ba(A, B, k=12) -> list[float]:
    qb, rb = np.linalg.qr(B)
    qa, ra = np.linalg.qr(A.T)
    return np.linalg.svd(rb @ ra.T, compute_uv=False)[:k].tolist()


def _modkey(mod: str) -> tuple[int, str]:
    m = re.search(r"layers\.(\d+)\..*?(q_proj|k_proj|v_proj|o_proj)", mod)
    return (int(m.group(1)), m.group(2)) if m else (-1, mod)


def _adapter_stats() -> list[dict]:
    d = run_dir()
    cache = d / "adapter_stats.json"
    stats = json.loads(cache.read_text()) if cache.exists() else []
    done = {s["checkpoint"] for s in stats}
    cks = sorted((d / "ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    prev = None
    for ck in cks:
        f = ck / "adapter_model.safetensors"
        if not f.exists():
            continue
        step = int(ck.name.split("-")[1])
        if step in done and step != cks[-1].name:
            prev = ck
            continue
        if step in done:
            prev = ck
            continue
        cfg = json.loads((ck / "adapter_config.json").read_text())
        s = cfg["lora_alpha"] / cfg["r"]
        cur = _pairs(_load_bf16_safetensors(f))
        old = _pairs(_load_bf16_safetensors(prev / "adapter_model.safetensors")) if prev else None
        mods = []
        for mod, (A, B) in cur.items():
            layer, proj = _modkey(mod)
            norm = s * _fro_ba(A, B)
            delta = None
            if old and mod in old:
                A0, B0 = old[mod]
                delta = s * _fro_ba(np.vstack([A, A0]), np.hstack([B, -B0]))
            mods.append({"layer": layer, "proj": proj, "norm": norm, "delta": delta,
                         "b_max": float(np.abs(B).max()), "shape": [int(B.shape[0]), int(A.shape[1])]})
        top = max(cur.items(), key=lambda kv: s * _fro_ba(*kv[1]))
        stats.append({"checkpoint": step, "scale": s, "rank": cfg["r"], "modules": mods,
                      "total_norm": float(np.sqrt(sum(m["norm"] ** 2 for m in mods))),
                      "total_delta": (float(np.sqrt(sum(m["delta"] ** 2 for m in mods))) if old else None),
                      "top_module": "L%d %s" % _modkey(top[0]), "top_sv": [s * x for x in _sv_ba(*top[1])]})
        prev = ck
    stats.sort(key=lambda x: x["checkpoint"])
    cache.write_text(json.dumps(stats))
    return stats


def config_summary() -> dict:
    keys = ("num_generations", "gradient_accumulation_steps", "max_steps", "learning_rate", "lr_scheduler_type",
            "warmup_steps", "lora_r", "lora_alpha", "loss_type", "scale_rewards", "scale_rewards_std_floor",
            "balance_token_mass", "drop_degenerate_groups", "epsilon", "rollout_temperature", "max_turns")
    out = {}
    for line in CONFIG.read_text().splitlines():
        m = re.match(r"^(\w+):\s*([^#]+)", line)
        if m and m.group(1) in keys:
            out[m.group(1)] = m.group(2).strip()
    out["max_steps"] = "28 (run override)"
    out["user_llm"] = "openrouter/openai/gpt-5.5"
    return out


def data() -> dict:
    with _LOCK:
        att = attempts()
        stats_path = run_dir() / "adapter_stats.json"
        return {"run": RUN, "metrics": metrics(), "attempts": att, "groups": groups(att),
                "adapters": json.loads(stats_path.read_text()) if stats_path.exists() else [],
                "config": config_summary(), "last_sync": _STATE["last_sync"], "sync_error": _STATE["sync_error"],
                "now": time.time()}
