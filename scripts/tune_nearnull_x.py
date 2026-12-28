#!/usr/bin/env python3
"""Tune the near-null center x in 57 - 4 * clamp(R - x).

R is the null-move reduction. The tested margin clamps R - x to [-4, 4],
so the margin stays between 41 and 73. Normal search is unchanged unless
SF_NEARNULL_X is set.

Usage:
    python3 scripts/tune_nearnull_x.py
    python3 scripts/tune_nearnull_x.py --limit 50 --depths 15 16 17
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tune_nearnull_r import bench_fens, repo_root, run_engine, searches

CENTERS = (8, 9, 10, 11, 12, 13)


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
    parser.add_argument("--delta-min", type=int, default=-4)
    parser.add_argument("--delta-max", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = Path(args.engine)
    if not engine.is_file():
        raise SystemExit(f"error: engine not found: {engine}")

    fens = bench_fens(args.limit)
    print(
        f"Tuning x in 57 - 4 * clamp(R - x, {args.delta_min}, {args.delta_max}) "
        f"on {len(fens)} positions."
    )

    for depth in args.depths:
        base = measure(engine, fens, depth, {})
        base_nodes = sum(nodes for nodes, _ in base)
        print()
        print(f"depth {depth}: baseline nodes {base_nodes}")
        best_x = None
        best_nodes = None
        for center in CENTERS:
            changed = measure(
                engine,
                fens,
                depth,
                {
                    "SF_NEARNULL_X": str(center),
                    "SF_NEARNULL_DELTA_MIN": str(args.delta_min),
                    "SF_NEARNULL_DELTA_MAX": str(args.delta_max),
                },
            )
            nodes = sum(n for n, _ in changed)
            moves = sum(a[1] != b[1] for a, b in zip(base, changed))
            delta = (nodes - base_nodes) / base_nodes if base_nodes else 0.0
            print(f"  x={center}: nodes {nodes} ({delta:+.2%})  best-move changes {moves}/{len(fens)}")
            if best_nodes is None or nodes < best_nodes:
                best_nodes = nodes
                best_x = center
        print(f"  lowest nodes at depth {depth}: x={best_x}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
