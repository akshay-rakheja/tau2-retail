"""mlx_lm.server with memory guards for small Macs.

    python -m tau2kit.serve --model <model> [any mlx_lm.server flags]
        [--mlx-cache-limit-gb 1] [--mlx-memory-limit-gb 9]

Why: (1) MLX keeps freed GPU buffers in its allocator cache, which grows without
bound over long multi-turn evals; we cap it. (2) In mlx-lm 0.32 the
--prompt-cache-bytes limit only applies on the batched path, so
scripts/serve_mlx.sh also caps the number of cached conversations
(--prompt-cache-size). Without these the server grew to 12 GB on a 16 GB Mac and
requests failed with Metal 'Insufficient Memory'.
"""

import argparse
import sys

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=1.0)
    ap.add_argument("--mlx-memory-limit-gb", type=float, default=9.0)
    ours, rest = ap.parse_known_args()
    mx.set_cache_limit(int(ours.mlx_cache_limit_gb * 2**30))
    mx.set_memory_limit(int(ours.mlx_memory_limit_gb * 2**30))
    print(f"MLX cache limit {ours.mlx_cache_limit_gb} GB, memory limit {ours.mlx_memory_limit_gb} GB", flush=True)
    from mlx_lm import server

    sys.argv = ["mlx_lm.server", *rest]
    server.main()


if __name__ == "__main__":
    main()
