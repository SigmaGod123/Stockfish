#!/usr/bin/env python3
"""Choose the capture-history pruning multiplier without playing games.

For each candidate multiplier the engine searches the benchmark positions.
A capture whose history is below -mult * depth is still searched, and the
search counts a miss when that capture raises alpha. The chosen multiplier
is the largest one whose miss rate stays at or below --max-bad-rate.

The engine must be built from the matching sources. Normal play is unchanged
unless SF_CAPTURE_HIST_MULT is set.

Usage:
    python3 scripts/tune_capture_hist_prune.py
    python3 scripts/tune_capture_hist_prune.py --depth 8 --limit 40
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

STATS_RE = re.compile(
    r"info string capture_hist_prune mult (\d+) candidates (\d+) bad (\d+)"
)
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
    # Search runs on worker threads, so each command waits until the engine is ready.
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


def measure(engine: Path, fens: list[str], depth: int, mult: int, verify: bool) -> tuple[int, int, int]:
    env = os.environ.copy()
    env["SF_CAPTURE_HIST_MULT"] = str(mult)
    if verify:
        env["SF_CAPTURE_HIST_VERIFY"] = "1"
    else:
        env.pop("SF_CAPTURE_HIST_VERIFY", None)

    output = run_engine(engine, fens, depth, env)
    candidates = bad = 0
    searches = 0
    for line in output.splitlines():
        stats = STATS_RE.search(line)
        if stats:
            candidates += int(stats.group(2))
            bad += int(stats.group(3))
            searches += 1
    if searches != len(fens):
        raise SystemExit(
            f"error: expected {len(fens)} searches, got {searches}. "
            "Rebuild the engine from the tuning sources."
        )
    return candidates, bad


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=str(repo_root() / "src" / "stockfish"))
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="use only the first N bench positions")
    parser.add_argument(
        "--max-bad-rate",
        type=float,
        default=0.01,
        help="largest miss rate accepted when choosing the multiplier (default: 0.01)",
    )
    parser.add_argument(
        "--mults",
        default="32,64,128,256,512,768,1024,1536,2048",
        help="comma-separated multipliers to try",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    engine = Path(args.engine)
    if not engine.is_file():
        raise SystemExit(f"error: engine not found: {engine}")

    fens = bench_fens(args.limit)
    mults = [int(part) for part in args.mults.split(",") if part.strip()]
    print(
        f"Verifying {len(mults)} multipliers on {len(fens)} positions at depth {args.depth}."
    )
    print("A miss is a capture the prune would skip that still raises alpha.")
    print()
    print(f"{'mult':>6}  {'candidates':>10}  {'misses':>8}  {'miss rate':>9}")

    chosen = None
    for mult in mults:
        candidates, bad = measure(engine, fens, args.depth, mult, verify=True)
        rate = (bad / candidates) if candidates else 0.0
        print(f"{mult:6d}  {candidates:10d}  {bad:8d}  {rate:9.4f}")
        if candidates and rate <= args.max_bad_rate:
            chosen = mult

    print()
    if chosen is None:
        print(
            f"No multiplier kept the miss rate at or below {args.max_bad_rate:.2%}."
        )
        return 1

    print(
        f"Chosen multiplier: {chosen} "
        f"(largest value with miss rate <= {args.max_bad_rate:.2%})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
