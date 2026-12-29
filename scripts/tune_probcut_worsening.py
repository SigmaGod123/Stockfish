#!/usr/bin/env python3
"""Check shallower ProbCut when the opponent worsens, without playing games.

When improving is false and opponentWorsening is true, ProbCut normally searches
at depth - 3. The candidate searches at depth - 5, matching the depth already
used when improving is true. Verification keeps the normal depth and compares
the two searches:

- a false cutoff: the shallower search fails high, the normal one does not
- a missed cutoff: the normal search fails high, the shallower one does not

The engine must be built from the matching sources. Normal search is unchanged
unless SF_PROBCUT_WORSENING is set.

Usage:
    python3 scripts/tune_probcut_worsening.py
    python3 scripts/tune_probcut_worsening.py --depth 10 --limit 40
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

STATS_RE = re.compile(r"info string probcut_worsening tried (\d+) false (\d+) missed (\d+)")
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


def measure(engine: Path, fens: list[str], depth: int) -> tuple[int, int, int]:
    env = os.environ.copy()
    env["SF_PROBCUT_WORSENING"] = "1"
    env["SF_PROBCUT_WORSENING_VERIFY"] = "1"
    output = run_engine(engine, fens, depth, env)

    tried = false = missed = searches = 0
    for line in output.splitlines():
        stats = STATS_RE.search(line)
        if stats:
            tried += int(stats.group(1))
            false += int(stats.group(2))
            missed += int(stats.group(3))
            searches += 1
    if searches != len(fens):
        raise SystemExit(
            f"error: expected {len(fens)} searches, got {searches}. "
            "Rebuild the engine from the tuning sources."
        )
    return tried, false, missed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=str(repo_root() / "src" / "stockfish"))
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N bench positions")
    parser.add_argument(
        "--max-false-rate",
        type=float,
        default=0.01,
        help="largest false-cutoff rate accepted (default: 0.01)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = Path(args.engine)
    if not engine.is_file():
        raise SystemExit(f"error: engine not found: {engine}")

    fens = bench_fens(args.limit)
    print(
        f"Verifying shallower ProbCut on {len(fens)} positions at depth {args.depth}."
    )
    print("A false cutoff is a fail-high from depth - 5 that depth - 3 rejects.")
    tried, false, missed = measure(engine, fens, args.depth)
    false_rate = (false / tried) if tried else 0.0
    miss_rate = (missed / tried) if tried else 0.0
    print()
    print(f"tried {tried}  false {false}  false rate {false_rate:.4f}  "
          f"missed {missed}  miss rate {miss_rate:.4f}")
    if not tried:
        print("No ProbCut searches matched opponentWorsening.")
        return 1
    if false_rate <= args.max_false_rate:
        print(f"False-cutoff rate is at or below {args.max_false_rate:.2%}.")
        return 0
    print(f"False-cutoff rate is above {args.max_false_rate:.2%}.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
