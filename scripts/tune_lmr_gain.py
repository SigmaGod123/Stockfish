#!/usr/bin/env python3
"""Tune a re-search of heavily reduced LMR moves whose score rose far above the static eval.

The first LMR search fails low. If the reduction was more than --red plies and the
score beat the child's static evaluation by more than x, the move is searched again
with the reduction cut by --plies. The search is unchanged when SF_LMR_GAIN_X is unset.

Each setting searches "go depth 19" once per position and reads every depth from the
iteration output, which matches a separate search to that depth.

Usage:
    python3 scripts/tune_lmr_gain.py --collect
    python3 scripts/tune_lmr_gain.py --reds 1 2 3 --xs 32 64 96 --plies 1 2
"""

from __future__ import annotations

import argparse
import math
import os
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEN_RE = re.compile(r'"([1-8pnbrqkPNBRQK/]+ [wb] [^"]+)"')
INFO_RE = re.compile(r"^info depth (\d+) .*? nodes (\d+) .*? pv (\S+)")


def bench_fens(count: int) -> list[str]:
    fens = FEN_RE.findall((ROOT / "src" / "benchmark.cpp").read_text(encoding="utf-8"))
    return fens[:count]


def run(engine: Path, fens: list[str], depth: int, extra: dict[str, str], hash_mb: int = 16):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SF_LMR_")}
    env.update(extra)
    proc = subprocess.Popen(
        [str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    )
    assert proc.stdin and proc.stdout

    def send(text: str) -> None:
        proc.stdin.write(text + "\n")
        proc.stdin.flush()

    send(f"setoption name Threads value 1\nsetoption name Hash value {hash_mb}")
    results, stats = [], []
    for fen in fens:
        send(f"ucinewgame\nposition fen {fen}\ngo depth {depth}")
        depths: dict[int, tuple[int, str]] = {}
        while True:
            line = proc.stdout.readline()
            if not line:
                raise SystemExit(f"error: engine stopped on {fen}")
            if line.startswith("bestmove"):
                break
            if line.startswith("info string lmr_gain"):
                stats.append(line.split()[3:])
            elif "bound" not in line and (found := INFO_RE.match(line)):
                depths[int(found[1])] = (int(found[2]), found[3])
        results.append(depths)
    send("quit")
    proc.wait()
    return results, stats


def compare(base, changed, depth: int) -> str:
    pairs = [(b[depth], c[depth]) for b, c in zip(base, changed) if depth in b and depth in c]
    logs = [math.log(c[0] / b[0]) for b, c in pairs if b[0] and c[0]]
    mean = statistics.mean(logs)
    error = 1.96 * statistics.stdev(logs) / math.sqrt(len(logs))
    total = sum(c[0] for _, c in pairs) / sum(b[0] for b, _ in pairs) - 1
    moves = sum(b[1] != c[1] for b, c in pairs)
    return (f"total {total:+7.2%}  per position {math.exp(mean) - 1:+7.2%} "
            f"[{math.exp(mean - error) - 1:+.1%}, {math.exp(mean + error) - 1:+.1%}]  "
            f"best-move changes {moves}/{len(pairs)}")


def report(stats: list[list[str]]) -> None:
    red: dict[tuple[int, int, int], int] = {}
    gain: dict[int, list[int]] = {}
    for line in stats:
        for item in line:
            parts = item.split(":")
            if parts[0] == "r":
                key = (int(parts[1]), int(parts[2]), int(parts[3]))
                red[key] = red.get(key, 0) + int(parts[4])
            else:
                slot = gain.setdefault(int(parts[1]), [0, 0])
                slot[0] += int(parts[2])
                slot[1] += int(parts[3])

    print("  reduction (plies): fail lows, and fail highs, at PV and other nodes")
    for r in range(1, 12):
        low = sum(red.get((r, pv, 0), 0) for pv in (0, 1))
        high = sum(red.get((r, pv, 1), 0) for pv in (0, 1))
        if low + high:
            print(f"    {r:2d}: fail low {low:8d}  fail high {high:7d}  "
                  f"fail-high rate {high / (low + high):5.1%}")

    lows = sum(v[0] for v in gain.values())
    highs = sum(v[1] for v in gain.values())
    print(f"  score gain over the child's static evaluation, moves that improved: "
          f"{lows} fail lows, {highs} fail highs")
    print("  a fail low is a miss only if a deeper search would beat alpha; this table "
          "shows how rare fail highs are once the gain is large")
    for x in (0, 16, 32, 48, 64, 96, 128, 192, 256):
        bucket = x // 16
        low = sum(v[0] for g, v in gain.items() if g >= bucket)
        high = sum(v[1] for g, v in gain.items() if g >= bucket)
        if low + high:
            print(f"    gain > {x:3d}: fail low {low:8d}  fail high {high:6d}  "
                  f"fail highs are {high / (low + high):5.1%} of them")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "src" / "stockfish")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--depth", type=int, default=19)
    parser.add_argument("--depths", type=int, nargs="+", default=[15, 16, 17, 18, 19])
    parser.add_argument("--reds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--xs", type=int, nargs="+", default=[32, 64, 96, 128, 192, 256])
    parser.add_argument("--plies", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--eval", type=int, default=1, help="1: child static eval, 0: eval before the move")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    fens = bench_fens(args.count)

    if args.collect:
        _, stats = run(args.engine, fens, args.depth, {"SF_LMR_GAIN_COLLECT": "1"})
        print(f"depth {args.depth}, {len(fens)} positions")
        report(stats)
        return

    settings = [(red, x, plies) for plies in args.plies for red in args.reds for x in args.xs]
    with ThreadPoolExecutor(args.jobs) as pool:
        base_job = pool.submit(run, args.engine, fens, args.depth, {})
        control_job = pool.submit(run, args.engine, fens, args.depth, {}, 24)
        jobs = {
            key: pool.submit(run, args.engine, fens, args.depth, {
                "SF_LMR_GAIN_RED": str(key[0]),
                "SF_LMR_GAIN_X": str(key[1]),
                "SF_LMR_GAIN_PLIES": str(key[2]),
                "SF_LMR_GAIN_EVAL": str(args.eval),
            })
            for key in settings
        }
        base = base_job.result()[0]
        control = control_job.result()[0]
        found = {key: job.result()[0] for key, job in jobs.items()}

    for depth in args.depths:
        nodes = sum(b[depth][0] for b in base if depth in b)
        print(f"\ndepth {depth}: baseline nodes {nodes}")
        print(f"  unchanged, hash 24: {compare(base, control, depth)}")
        for key in settings:
            red, x, plies = key
            print(f"  red>{red} x>{x:3d} plies {plies}: {compare(base, found[key], depth)}")


if __name__ == "__main__":
    main()
