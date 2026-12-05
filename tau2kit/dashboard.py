"""Local observability dashboard (stdlib only, nothing leaves the machine).

    python -m tau2kit.dashboard            # http://127.0.0.1:8765
    python -m tau2kit.dashboard --port 9000

Shows: running processes, every run in runs/ (progress, pass^1, cost, latency),
total API spend, MLX LoRA training curves (runs/train_*.log), the MLX server
log tail, and a trajectory viewer for any simulation.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tau2kit.common import REPO, RUNS

E = html.escape
PROCS = {
    "mlx server": "mlx_lm.server",
    "eval": "tau2kit.evaluate",
    "teacher": "tau2kit.collect_teacher",
    "task gen": "tau2kit.gen_tasks",
    "training (local MLX)": "mlx_lm.lora",
    "remote eval (GPU)": "tau2kit.remote_eval",
    "remote training (GPU)": "tau2kit.remote_train",
    "budget guard": "tau2kit.budget_guard",
    "task review": "tau2kit.review_tasks",
    "fuse": "mlx_lm.fuse",
}
TRAIN_RE = re.compile(r"Iter (\d+): Train loss ([\d.]+).*?Learning Rate ([\d.e+-]+).*?It/sec ([\d.]+).*?Tokens/sec ([\d.]+).*?Peak mem ([\d.]+) GB")
VAL_RE = re.compile(r"Iter (\d+): Val loss ([\d.]+)")
# Halo / HF Trainer logs: {'loss': 0.83, 'grad_norm': ..., 'learning_rate': 1e-04, 'epoch': 0.12}
HF_RE = re.compile(r"\{'loss': '?([\d.]+)'?.*?'learning_rate': '?([\d.e+-]+)'?.*?'epoch': '?([\d.]+)")
HF_EVAL_RE = re.compile(r"\{'eval_loss': '?([\d.]+)'?.*?'epoch': '?([\d.]+)")

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#e4e4e4;--ok:#1a7f37;--bad:#c62828;--acc:#2f5fd0;--card:#fafafa}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#e8e8e8;--mut:#999;--line:#2c2c2c;--ok:#4cc26b;--bad:#ef6b6b;--acc:#7aa2ff;--card:#1b1b1b}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:16px 20px;max-width:1200px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 8px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:500}a{color:var(--acc);text-decoration:none}.ok{color:var(--ok)}.bad{color:var(--bad)}.mut{color:var(--mut)}
.cards{display:flex;gap:12px;flex-wrap:wrap}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:140px}
.card b{display:block;font-size:20px}.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:120px;display:inline-block;vertical-align:middle}
.bar i{display:block;height:100%;background:var(--acc)}pre{background:var(--card);border:1px solid var(--line);padding:8px;overflow-x:auto;font-size:12px;max-height:340px}
.msg{border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin:6px 0;white-space:pre-wrap;word-break:break-word}
.user{border-left:4px solid #b07cff}.assistant{border-left:4px solid var(--acc)}.tool{border-left:4px solid var(--mut);font-size:12px;color:var(--mut)}
.pill{display:inline-block;padding:0 6px;border-radius:9px;border:1px solid var(--line);font-size:12px}
svg text{fill:var(--mut);font-size:11px}
"""


def _procs():
    try:
        out = subprocess.run(["ps", "-Ao", "pid,etime,%mem,command"], capture_output=True, text=True).stdout
    except Exception:
        return []
    rows = []
    for line in out.splitlines()[1:]:
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        for label, pat in PROCS.items():
            if pat in parts[3] and "grep" not in parts[3] and "dashboard" not in parts[3]:
                rows.append((label, parts[0], parts[1], parts[2], parts[3][:160]))
    return rows


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _run_summary(d: dict, log: Path | None):
    sims = d.get("simulations") or []
    n_tasks = len(d.get("tasks") or [])
    trials = (d.get("info") or {}).get("num_trials") or 1
    rewards = [((s.get("reward_info") or {}).get("reward") or 0.0) for s in sims]
    from tau2kit.report import _msg_cost

    cost_a = sum(s.get("agent_cost") or _msg_cost(s.get("messages"), "assistant") for s in sims)
    cost_u = sum(s.get("user_cost") or _msg_cost(s.get("messages"), "user") for s in sims)
    dur = [s.get("duration") or 0 for s in sims]
    info = d.get("info") or {}
    return dict(
        done=len(sims), total=n_tasks * trials,
        pass1=(sum(r >= 1 - 1e-6 for r in rewards) / len(rewards)) if rewards else None,
        cost_a=cost_a, cost_u=cost_u, lat=(sum(dur) / len(dur)) if dur else None,
        agent=(info.get("agent_info") or {}).get("llm", "?"), user=(info.get("user_info") or {}).get("llm", "?"),
        mtime=d.get("timestamp", ""),
    )


def _runs():
    out = []
    for p in sorted(RUNS.glob("*/results.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        d = _load(p)
        if d:
            out.append((p.parent.name, _run_summary(d, None), p.stat().st_mtime))
    return out


def _other_spend():
    """API spend outside tau2 runs (task generation)."""
    total, items = 0.0, []
    for m in (REPO / "data").glob("**/*.meta.json"):
        d = _load(m) or {}
        runs = d.get("runs") or [{"est_cost_usd": d.get("est_cost_usd"), "n_accepted": d.get("n_accepted")}]
        c = sum(r.get("est_cost_usd") or 0 for r in runs)
        total += c
        items.append((str(m.relative_to(REPO)), c))
    return total, items


def _train_logs():
    out = []
    for p in sorted(RUNS.glob("train_*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
        txt = p.read_text(errors="ignore")
        tr = [tuple(map(float, m.groups())) for m in TRAIN_RE.finditer(txt)]
        va = [tuple(map(float, m.groups())) for m in VAL_RE.finditer(txt)]
        if not tr:  # Halo/HF format: x = log step index; keep (it, loss, lr, it/s, tok/s, mem) shape
            tr = [(i + 1, float(m[1]), float(m[2]), 0.0, 0.0, 0.0) for i, m in enumerate(HF_RE.finditer(txt))]
            n = len(tr) or 1
            ep_max = max([float(m[3]) for m in HF_RE.finditer(txt)] or [1.0]) or 1.0
            va = [(float(m[2]) / ep_max * n, float(m[1])) for m in HF_EVAL_RE.finditer(txt)]
        out.append((p.name, tr, va, txt.splitlines()[-12:]))
    return out


def _chart(series: list[tuple[str, list[tuple[float, float]], str]], w=560, h=200):
    pts = [p for _, s, _ in series for p in s]
    if not pts:
        return "<p class=mut>no points yet</p>"
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts) or 1
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    y0, y1 = (y0 - 0.05, y1 + 0.05) if y0 == y1 else (y0, y1)
    pad = 36
    sx = lambda x: pad + (x - x0) / ((x1 - x0) or 1) * (w - pad - 8)  # noqa: E731
    sy = lambda y: 8 + (1 - (y - y0) / (y1 - y0)) * (h - 30)  # noqa: E731
    g = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         f'<text x="2" y="14">{y1:.3f}</text><text x="2" y="{h - 22}">{y0:.3f}</text>',
         f'<text x="{pad}" y="{h - 4}">iter {x0:.0f}</text><text x="{w - 60}" y="{h - 4}">iter {x1:.0f}</text>']
    for name, s, color in series:
        if s:
            d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s)
            g.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{d}"/>')
            g += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.5" fill="{color}"/>' for x, y in s]
    g.append("</svg>")
    legend = " ".join(f'<span class=pill style="border-color:{c}">{E(n)}</span>' for n, s, c in series if s)
    return "".join(g) + f"<div>{legend}</div>"


def _tail(path: Path, n=12):
    try:
        return "\n".join(path.read_text(errors="ignore").splitlines()[-n:])
    except Exception:
        return ""


def page_index():
    runs = _runs()
    gen_cost, gen_items = _other_spend()
    run_cost = sum(r["cost_a"] + r["cost_u"] for _, r, _ in runs)
    from tau2kit.lambda_cloud import ledger_summary

    gpus = ledger_summary()
    gpu_cost = sum(g["usd"] for g in gpus)
    gpu_running = [g for g in gpus if g["running"]]
    procs = _procs()
    ooms = _tail(RUNS / "mlx_server.log", 100000).count("Insufficient Memory")
    h = [f"<h1>tau2-retail · live</h1><div class=mut>auto-refresh 10s · {E(str(REPO))} · <a href=/grpo><b>live GRPO view →</b></a></div>",
         "<div class=cards style='margin-top:12px'>",
         f"<div class=card>API spend (runs)<b>${run_cost:.3f}</b></div>",
         f"<div class=card>API spend (task gen)<b>${gen_cost:.3f}</b></div>",
         f"<div class=card>GPU rental (Lambda)<b>${gpu_cost:.2f}</b></div>",
         f"<div class=card>Total<b>${run_cost + gen_cost + gpu_cost:.3f}</b></div>",
         f"<div class=card>GPU boxes running<b class={'bad' if gpu_running else 'ok'}>{len(gpu_running)}</b></div>",
         f"<div class=card>Active processes<b>{len(procs)}</b></div>",
         f"<div class=card>MLX Metal OOMs (server log)<b class={'bad' if ooms else 'ok'}>{ooms}</b></div></div>",
         "<h2>Processes</h2>"]
    if procs:
        h.append("<table><tr><th>what</th><th>pid</th><th>elapsed</th><th>%mem</th><th>command</th></tr>")
        h += [f"<tr><td>{E(a)}</td><td>{b}</td><td>{c}</td><td>{d}</td><td class=mut>{E(e)}</td></tr>" for a, b, c, d, e in procs]
        h.append("</table>")
    else:
        h.append("<p class=mut>nothing running</p>")

    if gpus:
        h.append("<h2>GPU instances (runs/lambda_instances.jsonl)</h2><table><tr><th>id</th><th>type</th><th>region</th>"
                 "<th>$/hr</th><th>hours</th><th>$</th><th>state</th></tr>")
        for g in sorted(gpus, key=lambda g: g["launched_at"], reverse=True):
            st = "<b class=bad>RUNNING</b>" if g["running"] else "terminated"
            h.append(f"<tr><td class=mut>{E(g['id'][:12])}</td><td>{E(g['type'])}</td><td>{E(g.get('region', ''))}</td>"
                     f"<td>{g['usd_per_hr']:.2f}</td><td>{g['hours']:.2f}</td><td>{g['usd']:.2f}</td><td>{st}</td></tr>")
        h.append("</table>")
    h.append("<h2>Runs (runs/*/results.json)</h2><table><tr><th>run</th><th>progress</th><th>pass^1</th>"
             "<th>agent</th><th>user sim</th><th>$ agent</th><th>$ user</th><th>mean latency</th></tr>")
    for name, r, _ in runs:
        frac = r["done"] / r["total"] if r["total"] else 0
        p1 = "–" if r["pass1"] is None else f"{r['pass1']:.3f}"
        h.append(f"<tr><td><a href='/run?name={E(name)}'>{E(name)}</a></td>"
                 f"<td><span class=bar><i style='width:{frac * 100:.0f}%'></i></span> {r['done']}/{r['total']}</td>"
                 f"<td><b>{p1}</b></td><td class=mut>{E(r['agent'])}</td><td class=mut>{E(r['user'])}</td>"
                 f"<td>{r['cost_a']:.4f}</td><td>{r['cost_u']:.4f}</td>"
                 f"<td>{'' if r['lat'] is None else format(r['lat'], '.0f') + 's'}</td></tr>")
    h.append("</table>")
    if gen_items:
        h.append("<div class=mut style='margin-top:6px'>task generation: " + ", ".join(f"{E(a)} ${c:.3f}" for a, c in gen_items) + "</div>")

    h.append("<h2>Training (runs/train_*.log)</h2>")
    tl = _train_logs()
    if not tl:
        h.append("<p class=mut>no training logs yet — scripts/train_sft.sh writes runs/train_&lt;name&gt;.log</p>")
    for name, tr, va, tail in tl:
        last = tr[-1] if tr else None
        h.append(f"<h3 style='font-size:14px'>{E(name)}</h3>")
        if last:
            h.append(f"<div class=mut>iter {last[0]:.0f} · train loss {last[1]:.3f} · lr {last[2]:.2e} · "
                     f"{last[4]:.0f} tok/s · peak mem {last[5]:.1f} GB</div>")
        h.append(_chart([("train loss", [(t[0], t[1]) for t in tr], "#2f5fd0"),
                         ("val loss", [(v[0], v[1]) for v in va], "#e8710a")]))
        h.append(f"<pre>{E(chr(10).join(tail))}</pre>")

    h.append("<h2>Logs</h2>")
    for lg in ["mlx_server.log", "baseline.log", "teacher.log", "gen_tasks.log"]:
        p = RUNS / lg
        if p.exists():
            lines = [ln for ln in _tail(p, 200).splitlines() if "DEBUG" not in ln][-8:]
            h.append(f"<div class=mut>runs/{lg}</div><pre>{E(chr(10).join(lines))}</pre>")
    return "".join(h)


def page_run(name: str):
    d = _load(RUNS / name / "results.json")
    if not d:
        return "<p>run not found</p>"
    r = _run_summary(d, None)
    h = [f"<a href='/'>← all runs</a><h1>{E(name)}</h1>",
         f"<div class=mut>agent {E(r['agent'])} · user {E(r['user'])} · {r['done']}/{r['total']} sims · "
         f"pass^1 {'–' if r['pass1'] is None else format(r['pass1'], '.3f')}</div>",
         "<table><tr><th>#</th><th>task</th><th>trial</th><th>reward</th><th>DB match</th><th>turns</th>"
         "<th>termination</th><th>latency</th><th>$</th></tr>"]
    for i, s in enumerate(d.get("simulations") or []):
        ri = s.get("reward_info") or {}
        rw = ri.get("reward") or 0
        db = (ri.get("db_check") or {}).get("db_match")
        turns = sum(1 for m in s.get("messages") or [] if m.get("role") == "assistant")
        cls = "ok" if rw >= 1 - 1e-6 else "bad"
        h.append(f"<tr><td><a href='/sim?name={E(name)}&i={i}'>{i}</a></td><td>{E(str(s['task_id']))}</td>"
                 f"<td>{s.get('trial')}</td><td class={cls}><b>{rw:.0f}</b></td><td>{db}</td><td>{turns}</td>"
                 f"<td class=mut>{E(str(s.get('termination_reason')))}</td><td>{(s.get('duration') or 0):.0f}s</td>"
                 f"<td>{(s.get('agent_cost') or 0) + (s.get('user_cost') or 0):.4f}</td></tr>")
    h.append("</table>")
    return "".join(h)


def page_sim(name: str, i: int):
    d = _load(RUNS / name / "results.json")
    s = (d or {}).get("simulations", [])[i]
    task = next((t for t in d.get("tasks", []) if str(t.get("id")) == str(s["task_id"])), {})
    ri = s.get("reward_info") or {}
    instr = ((task.get("user_scenario") or {}).get("instructions")) or {}
    gold = [(a["name"], a.get("arguments")) for a in (task.get("evaluation_criteria") or {}).get("actions") or []]
    h = [f"<a href='/run?name={E(name)}'>← {E(name)}</a><h1>task {E(str(s['task_id']))} · trial {s.get('trial')} · "
         f"<span class={'ok' if (ri.get('reward') or 0) >= 1 - 1e-6 else 'bad'}>reward {ri.get('reward')}</span></h1>",
         f"<div class=mut>DB match: {(ri.get('db_check') or {}).get('db_match')} · termination: "
         f"{E(str(s.get('termination_reason')))} · {(s.get('duration') or 0):.0f}s</div>",
         "<h2>User scenario</h2><pre>" + E(json.dumps(instr, indent=1)) + "</pre>",
         "<h2>Gold actions</h2><pre>" + E("\n".join(f"{n}({json.dumps(a)})" for n, a in gold)) + "</pre>",
         "<h2>Conversation</h2>"]
    for m in s.get("messages") or []:
        role = m.get("role")
        body = E(m.get("content") or "")
        if m.get("tool_calls"):
            body += "".join(f"<div>🔧 <b>{E(tc['name'])}</b>({E(json.dumps(tc.get('arguments')))})</div>" for tc in m["tool_calls"])
        u = m.get("usage") or {}
        meta = f" <span class=mut>[{u.get('prompt_tokens')}→{u.get('completion_tokens')} tok]</span>" if u else ""
        h.append(f"<div class='msg {E(role or '')}'><b>{E(role or '')}</b>{meta}\n{body}</div>")
    return "".join(h)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path.startswith("/grpo"):
            return self._grpo(u.path, q)
        try:
            if u.path == "/run":
                body, refresh = page_run(q["name"]), 15
            elif u.path == "/sim":
                body, refresh = page_sim(q["name"], int(q["i"])), 0
            elif u.path == "/":
                body, refresh = page_index(), 10
            else:
                self.send_response(404)
                self.end_headers()
                return
        except Exception as e:  # keep the dashboard up whatever the files look like
            body, refresh = f"<pre>{E(repr(e))}</pre>", 10
        meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
        doc = (f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
               f"<title>tau2-retail live</title>{meta}<style>{CSS}</style></head><body>{body}</body></html>")
        b = doc.encode()
        self.send_response(200)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _grpo(self, path: str, q: dict):
        """Live GRPO view (tau2kit/grpo_viz.py): page, JSON data, one transcript."""
        from tau2kit import grpo_viz

        try:
            if path in ("/grpo", "/grpo/"):
                return self._send((Path(__file__).parent / "grpo_viz.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/grpo/data":
                return self._send(json.dumps(grpo_viz.data()).encode(), "application/json")
            if path == "/grpo/t":
                return self._send(json.dumps(grpo_viz.transcript(int(q["step"]), int(q["i"]))).encode(), "application/json")
        except Exception as e:  # noqa: BLE001
            return self._send(json.dumps({"error": repr(e)}).encode(), "application/json", 500)
        return self._send(b"not found", "text/plain", 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-grpo-sync", action="store_true", help="don't pull GRPO steps/checkpoints from Modal")
    a = ap.parse_args()
    if not a.no_grpo_sync:
        from tau2kit import grpo_viz

        grpo_viz.start_sync()
    print(f"dashboard: http://127.0.0.1:{a.port}  (live GRPO view: /grpo)")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
