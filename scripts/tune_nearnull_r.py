#!/usr/bin/env python3
"""Check a near-null margin that depends on the null-move reduction.

After a null move fails low, search reduces the rest of the node by one ply
when the null score is at least beta - 57. The null search itself is reduced
by R, which changes with depth and evaluation. This script records those
near misses by R, then applies margins that grow or shrink with R.

The engine must be built from the matching sources. Normal search is unchanged
unless SF_NEARNULL_R_SCALE or SF_NEARNULL_R_PROP is set.

Usage:
    python3 scripts/tune_nearnull_r.py
    python3 scripts/tune_nearnull_r.py --depth 10 --limit 40
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

STATS_RE = re.compile(r"info string nearnull_r(.*)")
BUCKET_RE = re.compile(r"(\d+):(\d+):(\d+):(\d+):(\d+):(\d+):(\d+):(\d+):(\d+)")
NODES_RE = re.compile(r"\bnodes (\d+)\b")
BEST_RE = re.compile(r"^bestmove (\S+)")
FEN_RE = re.compile(r'"([1-8pnbrqkPNBRQK/]+ [wb] [^"]+)"')

SCALES = (-8, -4, 4, 8)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def bench_fens(limit: int) -> list[str]:
    text = (repo_root() / "src" / "benchmark.cpp").read_text(encoding="utf-8")
    fens = FEN_RE.findall(text)
    if not fens:
        raise SystemExit("error: no benchmark positions found in src/benchmark.cpp")
    return fens[:limit] if limit else fens


def run_engine(engine: Path, fens: list[str], depth: int, env: dict[str, str]) -> str:
    proc = subprocess.Popen(
        [str(engine)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(command: str) -> None:
        proc.stdin.write(command + "\n")
        proc.stdin.flush()

    output: list[str] = []

    def read_until(token: str) -> None:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise SystemExit("error: engine closed its output before " + token)
            output.append(line)
            if line.startswith(token):
                return

    send("uci")
    read_until("uciok")
    send("setoption name Threads value 1")
    send("setoption name Hash value 16")
    for fen in fens:
        send("ucinewgame")
        send(f"position fen {fen}")
        send(f"go depth {depth}")
        read_until("bestmove")
    send("quit")
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"error: engine exited with {proc.returncode}")
    return "".join(output)


def searches(output: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    nodes = 0
    for line in output.splitlines():
        match = NODES_RE.search(line)
        if match and line.startswith("info "):
            nodes = int(match.group(1))
        best = BEST_RE.match(line)
        if best:
            found.append((nodes, best.group(1)))
            nodes = 0
    return found


def collect(engine: Path, fens: list[str], depth: int) -> dict[int, dict[str, int]]:
    env = os.environ.copy()
    env["SF_NEARNULL_R_COLLECT"] = "1"
    output = run_engine(engine, fens, depth, env)

    buckets: dict[int, dict[str, int]] = {}
    searches_seen = 0
    for line in output.splitlines():
        stats = STATS_RE.search(line)
        if not stats:
            continue
        searches_seen += 1
        for match in BUCKET_RE.finditer(stats.group(1)):
            bucket = int(match.group(1))
            slot = buckets.setdefault(
                bucket,
                {"fail": 0, "fire": 0, "miss": 0, "b0": 0, "b1": 0, "b2": 0, "b3": 0, "b4": 0},
            )
            slot["fail"] += int(match.group(2))
            slot["fire"] += int(match.group(3))
            slot["miss"] += int(match.group(4))
            for band in range(5):
                slot[f"b{band}"] += int(match.group(5 + band))
    if searches_seen != len(fens):
        raise SystemExit(
            f"error: expected {len(fens)} searches, got {searches_seen}. "
            "Rebuild the engine from the tuning sources."
        )
    return buckets


def compare(engine: Path, fens: list[str], depth: int, base: list[tuple[int, str]], extra: dict[str, str]) -> tuple[int, int, int]:
    env = os.environ.copy()
    env.update(extra)
    changed = searches(run_engine(engine, fens, depth, env))
    if len(base) != len(fens) or len(changed) != len(fens):
        raise SystemExit("error: comparison did not finish every position")
    base_nodes = sum(nodes for nodes, _ in base)
    changed_nodes = sum(nodes for nodes, _ in changed)
    move_changes = sum(a[1] != b[1] for a, b in zip(base, changed))
    return base_nodes, changed_nodes, move_changes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=str(repo_root() / "src" / "stockfish"))
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N bench positions")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = Path(args.engine)
    if not engine.is_file():
        raise SystemExit(f"error: engine not found: {engine}")

    fens = bench_fens(args.limit)
    print(f"Collecting near-null fail-lows on {len(fens)} positions at depth {args.depth}.")
    buckets = collect(engine, fens, args.depth)
    if not buckets:
        print("No null-move fail-lows were recorded.")
        return 1

    print()
    print("R  fail  fire  fire%  mean miss  miss<=20  21-40  41-57  58-80  81+")
    total_fail = total_fire = weighted_r = 0
    for bucket in sorted(buckets):
        slot = buckets[bucket]
        fail = slot["fail"]
        fire = slot["fire"]
        mean_miss = slot["miss"] / fail if fail else 0.0
        fire_pct = 100.0 * fire / fail if fail else 0.0
        total_fail += fail
        total_fire += fire
        weighted_r += bucket * fail
        print(
            f"{bucket:2d} {fail:5d} {fire:5d} {fire_pct:5.1f} {mean_miss:9.1f} "
            f"{slot['b0']:8d} {slot['b1']:6d} {slot['b2']:6d} {slot['b3']:6d} {slot['b4']:5d}"
        )

    mean_r = weighted_r / total_fail
    print()
    print(f"fail-lows {total_fail}  near-null fires {total_fire}  mean R {mean_r:.2f}")

    print()
    print("Applying margins that depend on R and comparing nodes and best moves.")
    base = searches(run_engine(engine, fens, args.depth, os.environ.copy()))
    candidates = [(f"scale {scale}", {"SF_NEARNULL_R_SCALE": str(scale)}) for scale in SCALES]
    candidates.append(("proportional R/10", {"SF_NEARNULL_R_PROP": "1"}))

    improved = False
    for name, extra in candidates:
        base_nodes, changed_nodes, move_changes = compare(engine, fens, args.depth, base, extra)
        delta = (changed_nodes - base_nodes) / base_nodes if base_nodes else 0.0
        print(
            f"{name}: nodes {base_nodes} -> {changed_nodes} ({delta:+.2%})  "
            f"best-move changes {move_changes}/{len(fens)}"
        )
        if changed_nodes < base_nodes:
            improved = True

    if improved:
        print("At least one margin reduced nodes. A smaller tree is not a strength result.")
        return 0
    print("None of the tested margins reduced nodes.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
