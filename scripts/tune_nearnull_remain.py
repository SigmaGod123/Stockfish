#!/usr/bin/env python3
"""Tune a near-null margin based on the null-search depth, depth - R.

The margin is 57 + factor * clamp(depth - R - center, -4, 4).
Normal search is unchanged unless SF_NEARNULL_REMAIN_FACTOR is set.

Usage:
    python3 scripts/tune_nearnull_remain.py --limit 50 --depths 15 16 17 18 19
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tune_nearnull_r import bench_fens, repo_root, run_engine, searches

FACTORS = (-8, -4, -2, 2, 4, 8)
CENTERS = (-2, -1, 0, 1, 2, 3)


def measure(engine: Path, fens: list[str], depth: int, extra: dict[str, str]) -> list[tuple[int, str]]:
    env = os.environ.copy()
    env.update(extra)
    found = searches(run_engine(engine, fens, depth, env))
    if len(found) != len(fens):
        raise SystemExit("error: search did not finish every position")
    return found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=str(repo_root() / "src" / "stockfish"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--depths", type=int, nargs="+", default=[15, 16, 17, 18, 19])
    parser.add_argument("--centers", type=int, nargs="+", default=list(CENTERS))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = Path(args.engine)
    if not engine.is_file():
        raise SystemExit(f"error: engine not found: {engine}")

    fens = bench_fens(args.limit)
    print(
        "Tuning 57 + factor * clamp(depth - R - center, -4, 4) "
        f"on {len(fens)} positions."
    )

    for depth in args.depths:
        base = measure(engine, fens, depth, {})
        base_nodes = sum(nodes for nodes, _ in base)
        print()
        print(f"depth {depth}: baseline nodes {base_nodes}")
        best = None
        for center in args.centers:
            for factor in FACTORS:
                changed = measure(
                    engine,
                    fens,
                    depth,
                    {
                        "SF_NEARNULL_REMAIN_FACTOR": str(factor),
                        "SF_NEARNULL_REMAIN_CENTER": str(center),
                    },
                )
                nodes = sum(n for n, _ in changed)
                moves = sum(a[1] != b[1] for a, b in zip(base, changed))
                delta = (nodes - base_nodes) / base_nodes if base_nodes else 0.0
                print(
                    f"  center={center} factor={factor}: nodes {nodes} ({delta:+.2%})  "
                    f"best-move changes {moves}/{len(fens)}"
                )
                if best is None or nodes < best[0]:
                    best = (nodes, center, factor)
        print(f"  lowest nodes at depth {depth}: center={best[1]} factor={best[2]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
