#!/usr/bin/env python3
"""Tune the numeric constants in the LMR near-alpha re-search.

The search conditions are left as they are. Only these literals move:

    value < alpha + margin
    newDepth - d > depth_gap
    r > r_min
    rd = newDepth - depth_cut
    ss->reduction = newDepth - rd   # always equals depth_cut; not tuned separately

Not SPSA. Coordinate descent on a fixed grid, then a finer grid, with a few
random restarts, for a wall-clock budget (default 20 minutes of search, after
the instrumented binary is built).

Accuracy (measure mode runs the skipped full re-search for labels):

    precision   = TP / (TP + FP)
                  "if the reduced search fails low, does full depth also fail low?"
    false_skip  = FP / (TP + FP)
                  "if not" — reduced fails low but full would have failed high
    accuracy    = precision - FP_WEIGHT * false_skip
                = (TP - FP_WEIGHT * FP) / (TP + FP)
                  false skips are weighted harder than correct skips

Node term (avoids overfitting a single bench depth):

    For each depth in SCORE_DEPTHS, gain_d = (baseline_d - nodes_d) / baseline_d
    node_term = 0.5 * mean(gains) + 0.5 * min(gains)
                so a depth-15 penalty cannot be hidden by a depth-13 win

Score = node_term * accuracy * support
    support = min(1, skips / 40)

The repo copy of src/search.cpp is not modified during the search (except the
local clarity edit of ss->reduction). A throwaway git worktree is built under
the system temp directory.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CURRENT = {
    "margin": 10,
    "depth_gap": 5,
    "r_min": 5120,
    "depth_cut": 2,
}

# Coarse grid. depth_cut must be <= depth_gap so the intermediate search is
# strictly deeper than the LMR search that just failed high.
# ss->reduction is always newDepth - rd (= depth_cut); it is not free.
COARSE = {
    "margin": [2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40],
    "depth_gap": [2, 3, 4, 5, 6, 7, 8, 10, 12],
    "r_min": [3072, 5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288],
    "depth_cut": [1, 2, 3, 4, 5],
}

# Depths used in the objective. 13 and 15 are required; 12/14 catch mid-range drift.
SCORE_DEPTHS = (12, 13, 14, 15)
# Stats (TP/FP) are gathered at these depths and pooled.
MEASURE_DEPTHS = (13, 15)
# False-skip (reduced FL, full FH) is weighted harder than a correct skip,
# but not so hard that the search collapses to a never-fire gate.
FP_WEIGHT = 1.5

DEPTH_TIMEOUT = {12: 120, 13: 180, 14: 260, 15: 420}

OLD_BLOCK = """\
            // Intermediate re-search when a heavily reduced LMR search only just
            // fails high. Often filters false fail-highs and skips full depth.
            if (value < alpha + 10 && value > alpha && newDepth - d > 5 && r > 5120)
            {
                const Depth rd = newDepth - 2;
                ss->reduction  = 2;
                value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, rd, true);
                ss->reduction  = 0;
                d = rd;
            }
"""

NEW_BLOCK = """\
            // Intermediate re-search when a heavily reduced LMR search only just
            // fails high. Often filters false fail-highs and skips full depth.
            // LMR_TUNE_INSTRUMENT: literals come from the environment. Measure
            // mode also runs the full re-search that a fail-low intermediate
            // would skip, and records whether that prediction was right.
            if (value < alpha + lmrTune.margin && value > alpha && newDepth - d > lmrTune.depthGap
                && r > lmrTune.rMin)
            {
                const Depth rd = newDepth - lmrTune.depthCut;
                ss->reduction  = newDepth - rd;
                value          = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, rd, true);
                ss->reduction  = 0;

                if (lmrTune.measure)
                {
                    const Value inter       = value;
                    Depth       nd          = newDepth;
                    const bool  doDeeper    = rd < nd && inter > bestValue + 58;
                    const bool  doShallower = inter < bestValue + 8;
                    nd += doDeeper - doShallower;
                    Value full = inter;
                    if (nd > rd)
                        full = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, nd, !cutNode);

                    const bool predFalse   = inter <= alpha;
                    const bool actualFalse = full <= alpha;
                    lmrTune.triggers.fetch_add(1, std::memory_order_relaxed);
                    if (predFalse && actualFalse)
                        lmrTune.tp.fetch_add(1, std::memory_order_relaxed);
                    else if (predFalse)
                        lmrTune.fp.fetch_add(1, std::memory_order_relaxed);
                    else if (actualFalse)
                        lmrTune.fn.fetch_add(1, std::memory_order_relaxed);
                    else
                        lmrTune.tn.fetch_add(1, std::memory_order_relaxed);
                }

                d = rd;
            }
"""

TUNE_STRUCT = """\
struct LmrTune {
    int  margin   = 10;
    int  depthGap = 5;
    int  rMin     = 5120;
    int  depthCut = 2;
    bool measure  = false;

    std::atomic<uint64_t> triggers{0};
    std::atomic<uint64_t> tp{0};
    std::atomic<uint64_t> fp{0};
    std::atomic<uint64_t> fn{0};
    std::atomic<uint64_t> tn{0};
};

LmrTune lmrTune;

void lmr_tune_dump() {
    const char* path = std::getenv("SF_LMR_STATFILE");
    if (!path || !path[0])
        return;
    FILE* f = std::fopen(path, "w");
    if (!f)
        return;
    std::fprintf(f, "%llu %llu %llu %llu %llu\\n",
                 (unsigned long long) lmrTune.triggers.load(),
                 (unsigned long long) lmrTune.tp.load(),
                 (unsigned long long) lmrTune.fp.load(),
                 (unsigned long long) lmrTune.fn.load(),
                 (unsigned long long) lmrTune.tn.load());
    std::fclose(f);
}

void lmr_tune_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto env_int = [](const char* name, int def) {
            const char* v = std::getenv(name);
            return v ? std::atoi(v) : def;
        };
        lmrTune.margin   = env_int("SF_LMR_MARGIN", lmrTune.margin);
        lmrTune.depthGap = env_int("SF_LMR_DEPTH_GAP", lmrTune.depthGap);
        lmrTune.rMin     = env_int("SF_LMR_RMIN", lmrTune.rMin);
        lmrTune.depthCut = env_int("SF_LMR_DEPTH_CUT", lmrTune.depthCut);
        lmrTune.measure  = env_int("SF_LMR_MEASURE", 0) != 0;
        std::atexit(lmr_tune_dump);
    });
}

"""

print_lock = threading.Lock()
cache_lock = threading.Lock()
cache: dict[tuple, dict] = {}


def log(msg: str) -> None:
    with print_lock:
        print(msg, flush=True)


def feasible(p: dict) -> bool:
    return 1 <= p["depth_cut"] <= p["depth_gap"]


def key_of(p: dict) -> tuple:
    return (
        p["margin"],
        p["depth_gap"],
        p["r_min"],
        p["depth_cut"],
    )


def to_msys(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive[0].lower()
    rest = str(resolved)[2:].replace("\\", "/")
    return f"/{drive}{rest}"


def patch_search(src: Path) -> None:
    text = src.read_text(encoding="utf-8")
    if "LMR_TUNE_INSTRUMENT" not in text:
        if OLD_BLOCK not in text:
            raise SystemExit("search.cpp no longer has the expected LMR block; tuner was not updated")
        text = text.replace(OLD_BLOCK, NEW_BLOCK, 1)
        needle = "using SearchedList                  = ValueList<Move, SEARCHEDLIST_CAPACITY>;\n"
        if needle not in text:
            raise SystemExit("could not find the insertion point for the tuner state")
        text = text.replace(needle, needle + "\n" + TUNE_STRUCT, 1)
        old_inc = "#include <cstdlib>\n"
        text = text.replace(
            old_inc,
            "#include <cstdlib>\n#include <cstdio>\n#include <mutex>\n",
            1,
        )
        old_sig = """Value Search::Worker::search(
  Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode) {

    constexpr bool PvNode   = nodeType != NonPV;
"""
        new_sig = """Value Search::Worker::search(
  Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode) {

    lmr_tune_init();

    constexpr bool PvNode   = nodeType != NonPV;
"""
        if old_sig not in text:
            raise SystemExit("could not find Worker::search to install tuner init")
        text = text.replace(old_sig, new_sig, 1)
        src.write_text(text, encoding="utf-8", newline="\n")


def prepare_worktree() -> Path:
    wt = Path(tempfile.gettempdir()) / "sf_lmr_tune"
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(wt)],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    if wt.exists():
        shutil.rmtree(wt, ignore_errors=True)
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), "HEAD"],
        cwd=REPO,
        check=True,
        text=True,
    )
    for net in (REPO / "src").glob("*.nnue"):
        shutil.copy2(net, wt / "src" / net.name)
    patch_search(wt / "src" / "search.cpp")
    return wt


def build(wt: Path) -> Path:
    exe = wt / "src" / "stockfish.exe"
    src = wt / "src" / "search.cpp"
    if exe.exists() and src.exists() and exe.stat().st_mtime >= src.stat().st_mtime:
        log(f"built {exe}")
        return exe
    bash = Path(r"C:\msys64\usr\bin\bash.exe")
    if not bash.exists():
        raise SystemExit(f"msys bash not found at {bash}")
    src = to_msys(wt / "src")
    # usr/bin/bash is the MSYS shell; the mingw compiler lives in ucrt64.
    cmd = f"export PATH=/ucrt64/bin:$PATH && cd {src} && make -j8 build ARCH=x86-64-avx2 COMP=mingw"
    log("building instrumented binary...")
    proc = subprocess.run(
        [str(bash), "-lc", cmd],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        text_out = proc.stdout + "\n" + proc.stderr
        err_lines = [
            ln
            for ln in text_out.splitlines()
            if "error:" in ln.lower() or "command not found" in ln or "Error" in ln
        ]
        tail = "\n".join((err_lines or text_out.splitlines())[-60:])
        raise SystemExit(f"build failed:\n{tail}")
    exe = wt / "src" / "stockfish.exe"
    if not exe.exists():
        raise SystemExit("build succeeded but stockfish.exe is missing")
    log(f"built {exe}")
    return exe


def run_engine(exe: Path, params: dict, depth: int, measure: bool, timeout: int) -> tuple[int, dict]:
    env = os.environ.copy()
    env["SF_LMR_MARGIN"] = str(params["margin"])
    env["SF_LMR_DEPTH_GAP"] = str(params["depth_gap"])
    env["SF_LMR_RMIN"] = str(params["r_min"])
    env["SF_LMR_DEPTH_CUT"] = str(params["depth_cut"])
    env["SF_LMR_MEASURE"] = "1" if measure else "0"
    stat = Path(tempfile.gettempdir()) / f"sf_lmr_stat_{uuid.uuid4().hex}.txt"
    if measure:
        env["SF_LMR_STATFILE"] = str(stat)
    else:
        env.pop("SF_LMR_STATFILE", None)
    proc = subprocess.run(
        [str(exe), "bench", "16", "1", str(depth), "default", "depth"],
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-500:] or proc.stdout[-500:] or f"exit {proc.returncode}")
    # The per-position log is on stdout. The final "Nodes searched" line is on stderr.
    match = re.search(r"Nodes searched\s*:\s*(\d+)", proc.stdout + "\n" + proc.stderr)
    if not match:
        raise RuntimeError(
            "bench did not report a node count\n"
            + (proc.stderr[-400:] or proc.stdout[-400:])
        )
    nodes = int(match.group(1))
    stats = {"triggers": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    if measure:
        if not stat.exists():
            raise RuntimeError("measure run did not write a stat file")
        parts = stat.read_text(encoding="utf-8").split()
        stat.unlink(missing_ok=True)
        if len(parts) != 5:
            raise RuntimeError(f"bad stat file: {parts}")
        stats = {
            "triggers": int(parts[0]),
            "tp": int(parts[1]),
            "fp": int(parts[2]),
            "fn": int(parts[3]),
            "tn": int(parts[4]),
        }
    return nodes, stats


def score_of(nodes_by_depth: dict[int, int], stats: dict, baselines: dict[int, int]) -> dict:
    skips = stats["tp"] + stats["fp"]
    actual_false = stats["tp"] + stats["fn"]
    precision = stats["tp"] / skips if skips else 0.0
    false_skip = stats["fp"] / skips if skips else 0.0
    recall = stats["tp"] / actual_false if actual_false else 0.0
    # Correct skip still counts; a false skip (reduced FL, full FH) costs more.
    accuracy = precision - FP_WEIGHT * false_skip

    gains = {}
    for depth, nodes in nodes_by_depth.items():
        base = baselines[depth]
        gains[depth] = (base - nodes) / base if base else 0.0
    gain_list = [gains[d] for d in SCORE_DEPTHS]
    gain_mean = sum(gain_list) / len(gain_list)
    gain_min = min(gain_list)
    node_term = 0.5 * gain_mean + 0.5 * gain_min

    support = min(1.0, skips / 40.0)
    score = node_term * accuracy * support
    return {
        "nodes_by_depth": dict(nodes_by_depth),
        "gains": gains,
        "gain_mean": gain_mean,
        "gain_min": gain_min,
        "node_term": node_term,
        "precision": precision,
        "false_skip": false_skip,
        "accuracy": accuracy,
        "recall": recall,
        "support": support,
        "score": score,
        "nodes": nodes_by_depth.get(13, next(iter(nodes_by_depth.values()))),
        **stats,
    }


def fmt_params(p: dict) -> str:
    return (
        f"margin={p['margin']} gap={p['depth_gap']} r_min={p['r_min']} "
        f"cut={p['depth_cut']}"
    )


def fmt_gains(gains: dict[int, float]) -> str:
    return " ".join(f"d{d}:{gains[d] * 100:+.1f}%" for d in SCORE_DEPTHS)


def evaluate(exe: Path, params: dict, baselines: dict[int, int]) -> dict:
    key = key_of(params)
    with cache_lock:
        hit = cache.get(key)
    if hit is not None:
        return hit

    nodes_by_depth = {}
    for depth in SCORE_DEPTHS:
        nodes, _ = run_engine(
            exe, params, depth, measure=False, timeout=DEPTH_TIMEOUT[depth]
        )
        nodes_by_depth[depth] = nodes

    pooled = {"triggers": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for depth in MEASURE_DEPTHS:
        _, stats = run_engine(
            exe, params, depth, measure=True, timeout=DEPTH_TIMEOUT[depth]
        )
        for name in pooled:
            pooled[name] += stats[name]

    result = {"params": dict(params), **score_of(nodes_by_depth, pooled, baselines)}
    with cache_lock:
        cache[key] = result
    log(
        f"  {fmt_params(params)}  {fmt_gains(result['gains'])}  "
        f"node_term={result['node_term'] * 100:+.2f}%  "
        f"prec={result['precision']:.3f}  false_skip={result['false_skip']:.3f}  "
        f"acc={result['accuracy']:.3f}  skips={result['tp'] + result['fp']}  "
        f"tp={result['tp']} fp={result['fp']}  score={result['score']:.5f}"
    )
    return result


def better(a: dict, b: dict) -> bool:
    if a["score"] != b["score"]:
        return a["score"] > b["score"]
    if a["accuracy"] != b["accuracy"]:
        return a["accuracy"] > b["accuracy"]
    if a["gain_min"] != b["gain_min"]:
        return a["gain_min"] > b["gain_min"]
    return a["nodes"] < b["nodes"]


def line_values(current: dict, fine: bool) -> dict[str, list[int]]:
    if not fine:
        return COARSE
    margin = current["margin"]
    gap = current["depth_gap"]
    rmin = current["r_min"]
    return {
        "margin": list(range(max(1, margin - 4), min(48, margin + 4) + 1)),
        "depth_gap": list(range(max(1, gap - 2), min(12, gap + 2) + 1)),
        "r_min": list(range(max(1024, rmin - 1024), min(14336, rmin + 1024) + 1, 256)),
        "depth_cut": [1, 2, 3, 4, 5],
    }


def candidates_for(current: dict, name: str, values: list[int]) -> list[dict]:
    out = []
    seen = set()
    for value in values:
        trial = dict(current)
        trial[name] = value
        if not feasible(trial):
            continue
        key = key_of(trial)
        if key in seen:
            continue
        seen.add(key)
        out.append(trial)
    return out


def eval_many(
    exe: Path,
    params_list: list[dict],
    baselines: dict[int, int],
    workers: int,
) -> list[dict]:
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate, exe, params, baselines) for params in params_list]
        for fut in as_completed(futures):
            results.append(fut.result())
    return results


def pick_best(results: list[dict]) -> dict:
    best = results[0]
    for item in results[1:]:
        if better(item, best):
            best = item
    return best


def clamp_param(trial: dict) -> dict:
    trial = dict(trial)
    trial["margin"] = min(48, max(1, int(trial["margin"])))
    trial["depth_gap"] = min(12, max(1, int(trial["depth_gap"])))
    trial["r_min"] = min(14336, max(1024, int(trial["r_min"])))
    trial["depth_cut"] = min(trial["depth_gap"], max(1, int(trial["depth_cut"])))
    return trial


def random_points(rng, n: int) -> list[dict]:
    points = []
    seen = set()
    while len(points) < n:
        trial = clamp_param({name: rng.choice(values) for name, values in COARSE.items()})
        key = key_of(trial)
        if key in seen:
            continue
        seen.add(key)
        points.append(trial)
    return points


def mutate_point(current: dict, rng) -> dict:
    trial = dict(current)
    name = rng.choice(("margin", "depth_gap", "r_min", "depth_cut"))
    if name == "margin":
        trial[name] += rng.choice((-8, -4, -2, -1, 1, 2, 4, 8))
    elif name == "depth_gap":
        trial[name] += rng.choice((-2, -1, 1, 2))
    elif name == "r_min":
        trial[name] += rng.choice((-2048, -1024, -512, -256, 256, 512, 1024, 2048))
    else:
        trial[name] += rng.choice((-2, -1, 1, 2))
    return clamp_param(trial)


def uncached(points: list[dict]) -> list[dict]:
    fresh = []
    seen = set()
    with cache_lock:
        cached = set(cache)
    for params in points:
        key = key_of(params)
        if key in cached or key in seen:
            continue
        seen.add(key)
        fresh.append(params)
    return fresh


def tune(exe: Path, minutes: float, workers: int, baselines: dict[int, int]) -> dict:
    import random

    rng = random.Random(0x1A4)
    deadline = time.monotonic() + minutes * 60
    best = evaluate(exe, CURRENT, baselines)
    cycle = 0
    while time.monotonic() < deadline:
        cycle += 1
        if cycle <= 2:
            ranges = line_values(best["params"], fine=cycle == 2)
            log(f"cycle {cycle} ({'fine' if cycle == 2 else 'coarse'}), best score {best['score']:.5f}")
            for name in ("margin", "depth_gap", "r_min", "depth_cut"):
                if time.monotonic() >= deadline:
                    break
                trials = uncached(candidates_for(best["params"], name, ranges[name]))
                if not trials:
                    continue
                results = eval_many(exe, trials, baselines, workers)
                winner = pick_best(results + [best])
                if better(winner, best):
                    best = winner
                    log(f"  new best via {name}: {fmt_params(best['params'])} score={best['score']:.5f}")
            continue

        log(
            f"joint samples, best score {best['score']:.5f} "
            f"({fmt_params(best['params'])}), evals={len(cache)}"
        )
        points = []
        while len(points) < 8 and time.monotonic() < deadline:
            draw = mutate_point(best["params"], rng) if rng.random() < 0.65 else random_points(rng, 1)[0]
            points.append(draw)
        trials = uncached(points)
        if not trials:
            continue
        results = eval_many(exe, trials, baselines, workers)
        winner = pick_best(results + [best])
        if better(winner, best):
            best = winner
            log(f"  new best via sample: {fmt_params(best['params'])} score={best['score']:.5f}")
    return best


def report_config(exe: Path, label: str, params: dict, baselines: dict[int, int]) -> dict:
    result = evaluate(exe, params, baselines)
    log(
        f"  {label:6} {fmt_params(params)}  {fmt_gains(result['gains'])}  "
        f"prec={result['precision']:.3f} false_skip={result['false_skip']:.3f} "
        f"acc={result['accuracy']:.3f} score={result['score']:.5f}"
    )
    for depth in SCORE_DEPTHS:
        log(
            f"         d{depth}: nodes={result['nodes_by_depth'][depth]}  "
            f"baseline={baselines[depth]}  gain={result['gains'][depth] * 100:+.2f}%"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=20.0)
    # Each eval already runs several benches; keep concurrency modest.
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    wt = prepare_worktree()
    exe = build(wt)

    off = dict(CURRENT)
    off["margin"] = 0

    log(f"measuring filter-off baselines at depths {list(SCORE_DEPTHS)}...")
    baselines = {}
    for depth in SCORE_DEPTHS:
        nodes, _ = run_engine(exe, off, depth, measure=False, timeout=DEPTH_TIMEOUT[depth])
        baselines[depth] = nodes
        log(f"  baseline d{depth}: {nodes}")

    log(
        f"tuning for {args.minutes:.0f} minutes on depths {list(SCORE_DEPTHS)} "
        f"(stats from {list(MEASURE_DEPTHS)}), FP_WEIGHT={FP_WEIGHT}, workers={args.workers}"
    )
    started = time.monotonic()
    best = tune(exe, args.minutes, args.workers, baselines)
    elapsed = time.monotonic() - started

    ranked = sorted(
        cache.values(),
        key=lambda item: (item["score"], item["accuracy"], item["gain_min"], -item["nodes"]),
        reverse=True,
    )
    log("")
    log("top 8:")
    for item in ranked[:8]:
        log(
            f"  {item['score']:.5f}  {fmt_params(item['params'])}  "
            f"{fmt_gains(item['gains'])}  prec={item['precision']:.3f} "
            f"false_skip={item['false_skip']:.3f} acc={item['accuracy']:.3f}"
        )

    p = best["params"]
    log("")
    log("TUNED VALUES (not written into src/search.cpp)")
    log(f"  alpha margin      {p['margin']:6d}   was {CURRENT['margin']}    (value < alpha + margin)")
    log(f"  depth gap         {p['depth_gap']:6d}   was {CURRENT['depth_gap']}     (newDepth - d > depth_gap)")
    log(f"  r minimum         {p['r_min']:6d}   was {CURRENT['r_min']}  (r > r_min)")
    log(f"  depth cut         {p['depth_cut']:6d}   was {CURRENT['depth_cut']}     (rd = newDepth - depth_cut)")
    log(f"  ss->reduction     {p['depth_cut']:6d}   (= newDepth - rd; not free)")
    log("")
    log("final comparison:")
    report_config(exe, "yours", CURRENT, baselines)
    report_config(exe, "tuned", best["params"], baselines)
    log(f"objective score={best['score']:.5f}")
    log(f"evaluations={len(cache)}  tune_time={elapsed / 60:.1f} min  worktree={wt}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    main()
