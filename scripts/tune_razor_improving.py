#!/usr/bin/env python3
"""Check skipping razoring when improving, without playing games.

Razoring returns a quiescence value when the static evaluation is far below
alpha. The candidate skips that return when the position is improving.
Verification still razors, then searches the node and counts a miss when the
full search fails high after quiescence would have failed low.

The engine must be built from the matching sources. Normal search is unchanged
unless SF_RAZOR_IMPROVING or SF_RAZOR_IMPROVING_VERIFY is set.

Usage:
    python3 scripts/tune_razor_improving.py
    python3 scripts/tune_razor_improving.py --depth 10 --limit 40
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

STATS_RE = re.compile(r"info string razor_improving tried (\d+) bad (\d+)")
NODES_RE = re.compile(r"\bnodes (\d+)\b")
BEST_RE = re.compile(r"^bestmove (\S+)")
FEN_RE = re.compile(r'"([1-8pnbrqkPNBRQK/]+ [wb] [^"]+)"')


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


def measure_verify(engine: Path, fens: list[str], depth: int) -> tuple[int, int]:
    env = os.environ.copy()
    env["SF_RAZOR_IMPROVING_VERIFY"] = "1"
    output = run_engine(engine, fens, depth, env)

    tried = bad = count = 0
    for line in output.splitlines():
        stats = STATS_RE.search(line)
        if stats:
            tried += int(stats.group(1))
            bad += int(stats.group(2))
            count += 1
    if count != len(fens):
        raise SystemExit(
            f"error: expected {len(fens)} searches, got {count}. "
            "Rebuild the engine from the tuning sources."
        )
    return tried, bad


def measure_apply(engine: Path, fens: list[str], depth: int) -> tuple[int, int, int]:
    base = searches(run_engine(engine, fens, depth, os.environ.copy()))
    env = os.environ.copy()
    env["SF_RAZOR_IMPROVING"] = "1"
    changed = searches(run_engine(engine, fens, depth, env))
    if len(base) != len(fens) or len(changed) != len(fens):
        raise SystemExit("error: apply comparison did not finish every position")

    base_nodes = sum(nodes for nodes, _ in base)
    changed_nodes = sum(nodes for nodes, _ in changed)
    move_changes = sum(a[1] != b[1] for a, b in zip(base, changed))
    return base_nodes, changed_nodes, move_changes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=str(repo_root() / "src" / "stockfish"))
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N bench positions")
    parser.add_argument(
        "--max-miss-rate",
        type=float,
        default=0.01,
        help="largest miss rate accepted before applying the skip (default: 0.01)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = Path(args.engine)
    if not engine.is_file():
        raise SystemExit(f"error: engine not found: {engine}")

    fens = bench_fens(args.limit)
    print(f"Verifying skipped razoring on {len(fens)} positions at depth {args.depth}.")
    print("A miss is a full search that fails high after razoring would have failed low.")
    tried, bad = measure_verify(engine, fens, args.depth)
    miss_rate = (bad / tried) if tried else 0.0
    print()
    print(f"tried {tried}  bad {bad}  miss rate {miss_rate:.4f}")
    if not tried:
        print("No improving razor positions were reached.")
        return 1

    print()
    print("Applying the skip and comparing nodes and best moves.")
    base_nodes, changed_nodes, move_changes = measure_apply(engine, fens, args.depth)
    node_delta = (changed_nodes - base_nodes) / base_nodes if base_nodes else 0.0
    print(
        f"nodes {base_nodes} -> {changed_nodes} ({node_delta:+.2%})  "
        f"best-move changes {move_changes}/{len(fens)}"
    )

    if miss_rate <= args.max_miss_rate and changed_nodes < base_nodes:
        print("Miss rate is low and the skip reduces nodes.")
        return 0
    print("The skip does not look safe enough to apply from this check alone.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
