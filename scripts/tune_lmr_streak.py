#!/usr/bin/env python3
"""Tune n for: reduce one ply more in LMR once the last n searched siblings failed low.

Each setting runs "go depth <max>" once per position. Single-threaded search is
deterministic, so the info line that closes each iteration gives the node count
and best move that a separate search to that depth would give.

Usage:
    python3 scripts/tune_lmr_streak.py --collect
    python3 scripts/tune_lmr_streak.py --limits 1 2 3 4 6 8 12 16
"""

from __future__ import annotations

import argparse
import json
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


def bench_fens() -> list[str]:
    return FEN_RE.findall((ROOT / "src" / "benchmark.cpp").read_text(encoding="utf-8"))


def pick(which: str, count: int) -> list[str]:
    fens = bench_fens()
    if which == "first":
        return fens[:count]
    rest = fens[count:]
    return [rest[i * len(rest) // count] for i in range(count)]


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
            if line.startswith("info string lmr_streak"):
                stats.append(line.split()[3:])
            elif "bound" not in line and (found := INFO_RE.match(line)):
                depths[int(found[1])] = (int(found[2]), found[3])
        results.append(depths)
    send("quit")
    proc.wait()
    return results, stats


def compare(base, changed, depth: int) -> dict[str, float]:
    pairs = [(b[depth], c[depth]) for b, c in zip(base, changed) if depth in b and depth in c]
    logs = [math.log(c[0] / b[0]) for b, c in pairs]
    mean = statistics.mean(logs)
    error = 1.96 * statistics.stdev(logs) / math.sqrt(len(logs))
    total = sum(c[0] for _, c in pairs) / sum(b[0] for b, _ in pairs) - 1
    return {
        "total": total,
        "geo": math.exp(mean) - 1,
        "lo": math.exp(mean - error) - 1,
        "hi": math.exp(mean + error) - 1,
        "moves": sum(b[1] != c[1] for b, c in pairs),
        "positions": len(pairs),
    }


def report_accuracy(stats: list[list[str]], limits: list[int]) -> None:
    names = ("PV", "cut", "all")
    table: dict[tuple[int, int, int, int], list[int]] = {}
    for line in stats:
        for item in line:
            *key, low, high = map(int, item.split(":"))
            slot = table.setdefault(tuple(key), [0, 0])
            slot[0] += low
            slot[1] += high

    def show(title: str, kind: int, nodes: tuple[int, ...], bands: tuple[int, ...]) -> None:
        rows = [(k[3], v) for k, v in table.items()
                if k[0] == kind and k[1] in nodes and k[2] in bands]
        low = sum(v[0] for _, v in rows)
        high = sum(v[1] for _, v in rows)
        if not low or not high:
            return
        print(f"  {title}: {low + high} moves, {low / (low + high):.2%} fail low")
        for n in limits:
            hit_low = sum(v[0] for b, v in rows if b >= n)
            hit_high = sum(v[1] for b, v in rows if b >= n)
            if not hit_low + hit_high:
                continue
            tpr, fpr = hit_low / low, hit_high / high
            print(f"    >= {n:2d}: fires {(hit_low + hit_high) / (low + high):6.1%}  "
                  f"right {hit_low / (hit_low + hit_high):6.2%}  "
                  f"fail lows caught {tpr:6.1%}  fail highs hit {fpr:6.1%}  "
                  f"balanced accuracy {(tpr + 1 - fpr) / 2:6.1%}")

    every = (0, 1, 2, 3)
    show("streak, all nodes", 0, (0, 1, 2), every)
    show("move count, all nodes", 1, (0, 1, 2), every)
    show("move count, PV nodes", 1, (0,), every)
    for node in range(3):
        show(f"streak, {names[node]} nodes", 0, (node,), every)
    for band, text in enumerate(("2-3", "4-6", "7-10", "11+")):
        show(f"streak, node depth {text}", 0, (0, 1, 2), (band,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "src" / "stockfish")
    parser.add_argument("--set", choices=("first", "holdout"), default="first")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--depths", type=int, nargs="+", default=[15, 16, 17, 18, 19])
    parser.add_argument("--limits", type=int, nargs="+",
                        default=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--collect", action="store_true",
                        help="measure fail-low accuracy on the unchanged search")
    parser.add_argument("--reference", type=int, default=0,
                        help="also compare best moves with an unchanged search to this depth")
    parser.add_argument("--pv-only", action="store_true", help="apply the rule at PV nodes only")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    fens = pick(args.set, args.count)

    if args.collect:
        with ThreadPoolExecutor(args.jobs) as pool:
            jobs = {d: pool.submit(run, args.engine, fens, d, {"SF_LMR_STREAK_COLLECT": "1"})
                    for d in sorted(args.depths, reverse=True)}
            for depth in args.depths:
                print(f"\ndepth {depth}")
                report_accuracy(jobs[depth].result()[1], args.limits)
        return

    top = max(args.depths)
    with ThreadPoolExecutor(args.jobs) as pool:
        reference = pool.submit(run, args.engine, fens, args.reference, {}) \
            if args.reference else None
        base_job = pool.submit(run, args.engine, fens, top, {})
        pv = {"SF_LMR_STREAK_PV": "1"} if args.pv_only else {}
        jobs = {n: pool.submit(run, args.engine, fens, top, {"SF_LMR_STREAK": str(n), **pv})
                for n in args.limits}
        # An unchanged search with another hash size shows how large pure noise is.
        control_job = pool.submit(run, args.engine, fens, top, {}, 24)
        base = base_job.result()[0]
        found = {n: job.result()[0] for n, job in jobs.items()}
        control = control_job.result()[0]
        deep = reference.result()[0] if reference else None

    if args.json:
        args.json.write_text(json.dumps({"base": base, "limits": found, "deep": deep}))

    def agree(results, depth: int) -> int:
        return sum(depth in r and r[depth][1] == d[args.reference][1]
                   for r, d in zip(results, deep) if args.reference in d)

    for depth in args.depths:
        print(f"\ndepth {depth}: baseline nodes {sum(b[depth][0] for b in base if depth in b)}"
              + (f", agrees with depth {args.reference} on {agree(base, depth)}" if deep else ""))
        for n in [*args.limits, "control"]:
            results = control if n == "control" else found[n]
            r = compare(base, results, depth)
            print(f"  n={n:>2}: total nodes {r['total']:+7.2%}  per position {r['geo']:+7.2%} "
                  f"[{r['lo']:+.1%}, {r['hi']:+.1%}]  "
                  f"best-move changes {r['moves']}/{r['positions']}"
                  + (f"  agrees with deep {agree(results, depth)}" if deep else ""))


if __name__ == "__main__":
    main()
