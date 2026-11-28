#!/usr/bin/env bash
# One-time setup: clone tau2-bench at a pinned commit, create .venv, install deps.
set -euo pipefail
cd "$(dirname "$0")/.."
TAU2_REF="${TAU2_REF:-989d3285ae669e49503324bdb9981bf14fccedeb}"   # tag v2.0.0 (2026-10-19)
if [ ! -d third_party/tau2-bench ]; then
  mkdir -p third_party
  git clone -q https://github.com/sierra-research/tau2-bench third_party/tau2-bench
fi
git -C third_party/tau2-bench fetch -q --tags
git -C third_party/tau2-bench checkout -q "$TAU2_REF"
[ -d .venv ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e third_party/tau2-bench -e .
.venv/bin/tau2 check-data
[ -f .env ] || echo "WARNING: no .env (needs ANTHROPIC_API_KEY)"
echo "setup done"
