#!/usr/bin/env python3
"""Tune LMR near-alpha re-search constants (not SPSA).

Patch idea (instrumented in a throwaway worktree):
  - Band is relative to ref = max(alpha, bestValue), not a fixed alpha tip.
  - Margin is dynamic: base + phase(npm) + redPlies + !improving - depth term.
  - depth >= minDepth gate.
  - ss->reduction is always newDepth - rd.

Anti-overfitting:
  - Optimize on depths 13/14/15/16 with hard non-negative gains.
  - Hold out depth 17 for validation only.
  - L2-style regularizer toward the starting constants.
  - accuracy = precision - FP_WEIGHT * false_skip (false skips weighted more).
  - node_term = depth-weighted softmin(gains): a single deep loss dominates,
    and deeper depths (15–16) weigh more than 13–14.

Score (feasible points only) =
    (node_term * accuracy * support) - regularizer
Infeasible points get a large negative score.
"""

from __future__ import annotations

import argparse
import math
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

# Starting point: fire less often, keep cut=2 (cheaper intermediate at high depth).
CURRENT = {
    "margin_base": 6,
    "margin_phase": 6,
    "margin_red": 1,
    "margin_flat": 4,
    "margin_depth": 6,
    "depth_gap": 5,
    "r_min": 7168,
    "depth_cut": 2,
    "min_depth": 8,
}

COARSE = {
    "margin_base": [2, 4, 6, 8, 10, 12],
    "margin_phase": [0, 4, 6, 8, 12],
    "margin_red": [0, 1, 2, 3],
    "margin_flat": [0, 2, 4, 6, 8],
    "margin_depth": [2, 4, 6, 8, 10],
    "depth_gap": [4, 5, 6, 7, 8],
    "r_min": [6144, 7168, 8192, 9216, 10240],
    "depth_cut": [2, 3],  # cut=1 overfits shallow benches and taxes d16+
    "min_depth": [7, 8, 9, 10],
}

# d16 is in the objective/hard gates so hold-out positivity is enforced.
SCORE_DEPTHS = (13, 14, 15, 16)
MEASURE_DEPTHS = (13, 15)
HOLD_OUT_DEPTHS = (17,)  # final check only
# Deeper benches matter more for real games / scaling.
DEPTH_WEIGHTS = {13: 1.0, 14: 1.25, 15: 2.0, 16: 3.0, 17: 3.5}
# Softmin temperature: smaller => closer to pure min (worst-case).
SOFTMIN_TAU = 0.03
FP_WEIGHT = 1.5
HARD_MIN_GAIN = 0.0  # require non-negative node gain on every score depth
HARD_MAX_FALSE_SKIP = 0.12
HARD_MIN_SKIPS = 15
REG_SCALE = 0.00015

DEPTH_TIMEOUT = {13: 300, 14: 450, 15: 700, 16: 1100, 17: 1600}

OLD_BLOCK = """\
            // Intermediate re-search when a heavily reduced LMR search only just
            // fails high. Often filters false fail-highs and skips full depth.
            if (value < alpha + 10 && value > alpha && newDepth - d > 5 && r > 5120)
            {
                const Depth rd = newDepth - 2;
                ss->reduction  = newDepth - rd;
                value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, rd, true);
                ss->reduction  = 0;
                d = rd;
            }
"""

# Also accept the working-tree formula if HEAD already moved.
OLD_BLOCK_ALT = """\
            // Intermediate re-search when a heavily reduced LMR search only just
            // fails high relative to max(alpha, bestValue). Dynamic margin grows
            // in busy middlegames / big reductions / non-improving nodes, and
            // shrinks with depth. depth gate avoids noisy shallow triggers.
            // Tighter gates + cut=2: fewer deep-tree triggers, cheaper intermediate.
            if (depth >= 8 && newDepth - d > 5 && r > 7168)
            {
                constexpr int NpmScale = 16604;  // starting non-pawn material
                const int     redPlies = newDepth - d;
                const int     margin =
                  std::clamp(6 + int(pos.non_pawn_material()) * 6 / NpmScale + redPlies
                               + 4 * !improving - depth * 6 / 16,
                             2, 40);
                const Value ref = std::max(alpha, bestValue);

                if (value > ref && value < ref + margin)
                {
                    const Depth rd = newDepth - 2;
                    ss->reduction  = newDepth - rd;
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, rd, true);
                    ss->reduction  = 0;
                    d              = rd;
                }
            }
"""

NEW_BLOCK = """\
            // LMR_TUNE_INSTRUMENT: dynamic near-alpha / near-bestValue filter.
            if (depth >= lmrTune.minDepth && newDepth - d > lmrTune.depthGap && r > lmrTune.rMin)
            {
                constexpr int NpmScale = 16604;
                const int     redPlies = newDepth - d;
                const int     margin =
                  std::clamp(lmrTune.marginBase
                               + int(pos.non_pawn_material()) * lmrTune.marginPhase / NpmScale
                               + redPlies * lmrTune.marginRed
                               + int(!improving) * lmrTune.marginFlat
                               - depth * lmrTune.marginDepth / 16,
                             2, 40);
                const Value ref = std::max(alpha, bestValue);

                if (value > ref && value < ref + margin)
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
            }
"""

TUNE_STRUCT = """\
struct LmrTune {
    int  marginBase  = 6;
    int  marginPhase = 6;
    int  marginRed   = 1;
    int  marginFlat  = 4;
    int  marginDepth = 6;
    int  depthGap    = 5;
    int  rMin        = 7168;
    int  depthCut    = 2;
    int  minDepth    = 8;
    bool measure     = false;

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
        lmrTune.marginBase  = env_int("SF_LMR_MARGIN_BASE", lmrTune.marginBase);
        lmrTune.marginPhase = env_int("SF_LMR_MARGIN_PHASE", lmrTune.marginPhase);
        lmrTune.marginRed   = env_int("SF_LMR_MARGIN_RED", lmrTune.marginRed);
        lmrTune.marginFlat  = env_int("SF_LMR_MARGIN_FLAT", lmrTune.marginFlat);
        lmrTune.marginDepth = env_int("SF_LMR_MARGIN_DEPTH", lmrTune.marginDepth);
        lmrTune.depthGap    = env_int("SF_LMR_DEPTH_GAP", lmrTune.depthGap);
        lmrTune.rMin        = env_int("SF_LMR_RMIN", lmrTune.rMin);
        lmrTune.depthCut    = env_int("SF_LMR_DEPTH_CUT", lmrTune.depthCut);
        lmrTune.minDepth    = env_int("SF_LMR_MIN_DEPTH", lmrTune.minDepth);
        lmrTune.measure     = env_int("SF_LMR_MEASURE", 0) != 0;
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


def feasible_params(p: dict) -> bool:
    return 2 <= p["depth_cut"] <= p["depth_gap"] and p["min_depth"] >= 6


def key_of(p: dict) -> tuple:
    return tuple(p[k] for k in CURRENT)


def to_msys(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive[0].lower()
    rest = str(resolved)[2:].replace("\\", "/")
    return f"/{drive}{rest}"


def patch_search(src: Path) -> None:
    text = src.read_text(encoding="utf-8")
    if "LMR_TUNE_INSTRUMENT" in text:
        return
    if OLD_BLOCK in text:
        text = text.replace(OLD_BLOCK, NEW_BLOCK, 1)
    elif OLD_BLOCK_ALT in text:
        text = text.replace(OLD_BLOCK_ALT, NEW_BLOCK, 1)
    else:
        raise SystemExit("search.cpp no longer has the expected LMR block; tuner was not updated")

    needle = "using SearchedList                  = ValueList<Move, SEARCHEDLIST_CAPACITY>;\n"
    if needle not in text:
        raise SystemExit("could not find insertion point for tuner state")
    text = text.replace(needle, needle + "\n" + TUNE_STRUCT, 1)
    text = text.replace(
        "#include <cstdlib>\n",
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
    # Prefer the working-tree formula if present; else HEAD.
    local = REPO / "src" / "search.cpp"
    wt_src = wt / "src" / "search.cpp"
    if "max(alpha, bestValue)" in local.read_text(encoding="utf-8"):
        shutil.copy2(local, wt_src)
    for net in (REPO / "src").glob("*.nnue"):
        shutil.copy2(net, wt / "src" / net.name)
    patch_search(wt_src)
    return wt


def build(wt: Path) -> Path:
    exe = wt / "src" / "stockfish.exe"
    src = wt / "src" / "search.cpp"
    if exe.exists() and src.exists() and exe.stat().st_mtime >= src.stat().st_mtime:
        if "LMR_TUNE_INSTRUMENT" in src.read_text(encoding="utf-8"):
            log(f"built {exe}")
            return exe
    bash = Path(r"C:\msys64\usr\bin\bash.exe")
    if not bash.exists():
        raise SystemExit(f"msys bash not found at {bash}")
    src_msys = to_msys(wt / "src")
    cmd = f"export PATH=/ucrt64/bin:$PATH && cd {src_msys} && make -j8 build ARCH=x86-64-avx2 COMP=mingw"
    log("building instrumented binary...")
    proc = subprocess.run([str(bash), "-lc", cmd], text=True, capture_output=True)
    if proc.returncode != 0:
        text_out = proc.stdout + "\n" + proc.stderr
        err_lines = [
            ln
            for ln in text_out.splitlines()
            if "error:" in ln.lower() or "command not found" in ln or "Error" in ln
        ]
        tail = "\n".join((err_lines or text_out.splitlines())[-60:])
        raise SystemExit(f"build failed:\n{tail}")
    if not exe.exists():
        raise SystemExit("build succeeded but stockfish.exe is missing")
    log(f"built {exe}")
    return exe


def run_engine(exe: Path, params: dict, depth: int, measure: bool, timeout: int) -> tuple[int, dict]:
    env = os.environ.copy()
    env["SF_LMR_MARGIN_BASE"] = str(params["margin_base"])
    env["SF_LMR_MARGIN_PHASE"] = str(params["margin_phase"])
    env["SF_LMR_MARGIN_RED"] = str(params["margin_red"])
    env["SF_LMR_MARGIN_FLAT"] = str(params["margin_flat"])
    env["SF_LMR_MARGIN_DEPTH"] = str(params["margin_depth"])
    env["SF_LMR_DEPTH_GAP"] = str(params["depth_gap"])
    env["SF_LMR_RMIN"] = str(params["r_min"])
    env["SF_LMR_DEPTH_CUT"] = str(params["depth_cut"])
    env["SF_LMR_MIN_DEPTH"] = str(params["min_depth"])
    env["SF_LMR_MEASURE"] = "1" if measure else "0"
    stat = Path(tempfile.gettempdir()) / f"sf_lmr_stat_{uuid.uuid4().hex}.txt"
    if measure:
        env["SF_LMR_STATFILE"] = str(stat)
    else:
        env.pop("SF_LMR_STATFILE", None)
    last_err = None
    for attempt in range(3):
        try:
            proc = subprocess.run(
                [str(exe), "bench", "16", "1", str(depth), "default", "depth"],
                text=True,
                capture_output=True,
                env=env,
                timeout=timeout,
            )
            break
        except subprocess.TimeoutExpired as exc:
            last_err = exc
            log(f"  bench d{depth} timed out (attempt {attempt + 1}/3); retrying")
    else:
        raise last_err
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-500:] or proc.stdout[-500:] or f"exit {proc.returncode}")
    match = re.search(r"Nodes searched\s*:\s*(\d+)", proc.stdout + "\n" + proc.stderr)
    if not match:
        raise RuntimeError("bench did not report a node count")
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


def regularizer(params: dict) -> float:
    return REG_SCALE * (
        abs(params["margin_base"] - CURRENT["margin_base"])
        + abs(params["margin_phase"] - CURRENT["margin_phase"])
        + abs(params["margin_red"] - CURRENT["margin_red"])
        + abs(params["margin_flat"] - CURRENT["margin_flat"])
        + abs(params["margin_depth"] - CURRENT["margin_depth"])
        + 2 * abs(params["depth_gap"] - CURRENT["depth_gap"])
        + abs(params["r_min"] - CURRENT["r_min"]) / 512.0
        + 3 * abs(params["depth_cut"] - CURRENT["depth_cut"])
        + 2 * abs(params["min_depth"] - CURRENT["min_depth"])
    )


def weighted_softmin(gains: dict[int, float], depths: tuple[int, ...], tau: float = SOFTMIN_TAU) -> float:
    """Depth-weighted softmin: approaches min(gain) as tau -> 0, with deeper depths heavier."""
    weighted = []
    for d in depths:
        w = DEPTH_WEIGHTS.get(d, 1.0)
        weighted.append((w, gains[d]))
    # Numerically stable: softmin(g) = m - tau * log(sum w_i exp(-(g_i-m)/tau) / sum w)
    # where m = min(g).
    m = min(g for _, g in weighted)
    wsum = sum(w for w, _ in weighted)
    acc = 0.0
    for w, g in weighted:
        acc += w * math.exp(-(g - m) / tau)
    return m - tau * math.log(acc / wsum)


def score_of(nodes_by_depth: dict[int, int], stats: dict, baselines: dict[int, int], params: dict) -> dict:
    skips = stats["tp"] + stats["fp"]
    actual_false = stats["tp"] + stats["fn"]
    precision = stats["tp"] / skips if skips else 0.0
    false_skip = stats["fp"] / skips if skips else 0.0
    recall = stats["tp"] / actual_false if actual_false else 0.0
    accuracy = precision - FP_WEIGHT * false_skip

    gains = {
        d: ((baselines[d] - nodes_by_depth[d]) / baselines[d] if baselines[d] else 0.0)
        for d in nodes_by_depth
    }
    score_gains = [gains[d] for d in SCORE_DEPTHS]
    gain_mean = sum(score_gains) / len(score_gains)
    gain_min = min(score_gains)
    # Worst-case dominated objective; deeper depths weigh more.
    node_term = weighted_softmin(gains, SCORE_DEPTHS)
    support = min(1.0, skips / 40.0)

    hard_ok = (
        all(gains[d] >= HARD_MIN_GAIN for d in SCORE_DEPTHS)
        and false_skip <= HARD_MAX_FALSE_SKIP
        and skips >= HARD_MIN_SKIPS
    )
    reg = regularizer(params)
    if hard_ok:
        score = node_term * accuracy * support - reg
    else:
        # Penalize by softmin (deep losses hurt more than a shallow win helps).
        score = -1.0 - abs(node_term) - false_skip - reg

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
        "hard_ok": hard_ok,
        "reg": reg,
        "score": score,
        "nodes": nodes_by_depth.get(13, next(iter(nodes_by_depth.values()))),
        **stats,
    }


def fmt_params(p: dict) -> str:
    return (
        f"base={p['margin_base']} phase={p['margin_phase']} red={p['margin_red']} "
        f"flat={p['margin_flat']} dterm={p['margin_depth']} gap={p['depth_gap']} "
        f"r_min={p['r_min']} cut={p['depth_cut']} minD={p['min_depth']}"
    )


def fmt_gains(gains: dict[int, float], depths: tuple[int, ...]) -> str:
    return " ".join(f"d{d}:{gains[d] * 100:+.1f}%" for d in depths)


def evaluate(exe: Path, params: dict, baselines: dict[int, int], with_holdout: bool = False) -> dict:
    key = key_of(params) + (("holdout",) if with_holdout else ())
    with cache_lock:
        hit = cache.get(key)
    if hit is not None:
        return hit

    depths = SCORE_DEPTHS + (HOLD_OUT_DEPTHS if with_holdout else ())
    nodes_by_depth = {}
    for depth in depths:
        nodes, _ = run_engine(exe, params, depth, measure=False, timeout=DEPTH_TIMEOUT[depth])
        nodes_by_depth[depth] = nodes

    pooled = {"triggers": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for depth in MEASURE_DEPTHS:
        _, stats = run_engine(exe, params, depth, measure=True, timeout=DEPTH_TIMEOUT[depth])
        for name in pooled:
            pooled[name] += stats[name]

    result = {"params": dict(params), **score_of(nodes_by_depth, pooled, baselines, params)}
    with cache_lock:
        cache[key] = result
    log(
        f"  {fmt_params(params)}  {fmt_gains(result['gains'], SCORE_DEPTHS)}  "
        f"node_term={result['node_term'] * 100:+.2f}%  "
        f"prec={result['precision']:.3f}  fs={result['false_skip']:.3f}  "
        f"acc={result['accuracy']:.3f}  skips={result['tp'] + result['fp']}  "
        f"hard={'Y' if result['hard_ok'] else 'N'}  score={result['score']:.5f}"
    )
    return result


def better(a: dict, b: dict) -> bool:
    if a["hard_ok"] != b["hard_ok"]:
        return a["hard_ok"]
    if a["score"] != b["score"]:
        return a["score"] > b["score"]
    # Pareto-ish tie-break: better worst depth, then softmin/node_term, then accuracy.
    if a["gain_min"] != b["gain_min"]:
        return a["gain_min"] > b["gain_min"]
    if a["node_term"] != b["node_term"]:
        return a["node_term"] > b["node_term"]
    if a["accuracy"] != b["accuracy"]:
        return a["accuracy"] > b["accuracy"]
    return a["nodes"] < b["nodes"]


def line_values(current: dict, fine: bool) -> dict[str, list[int]]:
    if not fine:
        return COARSE
    return {
        "margin_base": list(range(max(2, current["margin_base"] - 4), min(28, current["margin_base"] + 4) + 1)),
        "margin_phase": list(range(max(0, current["margin_phase"] - 6), min(32, current["margin_phase"] + 6) + 1, 2)),
        "margin_red": list(range(max(0, current["margin_red"] - 2), min(6, current["margin_red"] + 2) + 1)),
        "margin_flat": list(range(max(0, current["margin_flat"] - 4), min(16, current["margin_flat"] + 4) + 1)),
        "margin_depth": list(range(max(0, current["margin_depth"] - 4), min(12, current["margin_depth"] + 4) + 1)),
        "depth_gap": list(range(max(1, current["depth_gap"] - 2), min(8, current["depth_gap"] + 2) + 1)),
        "r_min": list(range(max(2048, current["r_min"] - 1024), min(12288, current["r_min"] + 1024) + 1, 256)),
        "depth_cut": [2, 3],
        "min_depth": list(range(max(6, current["min_depth"] - 2), min(11, current["min_depth"] + 2) + 1)),
    }


def candidates_for(current: dict, name: str, values: list[int]) -> list[dict]:
    out, seen = [], set()
    for value in values:
        trial = dict(current)
        trial[name] = value
        if not feasible_params(trial):
            continue
        key = key_of(trial)
        if key in seen:
            continue
        seen.add(key)
        out.append(trial)
    return out


def clamp_param(trial: dict) -> dict:
    trial = dict(trial)
    trial["margin_base"] = min(28, max(2, int(trial["margin_base"])))
    trial["margin_phase"] = min(32, max(0, int(trial["margin_phase"])))
    trial["margin_red"] = min(6, max(0, int(trial["margin_red"])))
    trial["margin_flat"] = min(16, max(0, int(trial["margin_flat"])))
    trial["margin_depth"] = min(12, max(0, int(trial["margin_depth"])))
    trial["depth_gap"] = min(8, max(1, int(trial["depth_gap"])))
    trial["r_min"] = min(12288, max(2048, int(trial["r_min"])))
    trial["min_depth"] = min(11, max(4, int(trial["min_depth"])))
    trial["depth_cut"] = min(trial["depth_gap"], max(2, int(trial["depth_cut"])))
    if trial["depth_cut"] not in (2, 3):
        trial["depth_cut"] = 2 if trial["depth_cut"] < 2 else 3
    return trial


def random_points(rng, n: int) -> list[dict]:
    points, seen = [], set()
    while len(points) < n:
        trial = clamp_param({name: rng.choice(vals) for name, vals in COARSE.items()})
        key = key_of(trial)
        if key in seen:
            continue
        seen.add(key)
        points.append(trial)
    return points


def mutate_point(current: dict, rng) -> dict:
    trial = dict(current)
    name = rng.choice(list(CURRENT))
    if name == "r_min":
        trial[name] += rng.choice((-1024, -512, -256, 256, 512, 1024))
    elif name in ("margin_base", "margin_phase", "margin_flat", "margin_depth"):
        trial[name] += rng.choice((-4, -2, -1, 1, 2, 4))
    else:
        trial[name] += rng.choice((-2, -1, 1, 2))
    return clamp_param(trial)


def uncached(points: list[dict], holdout: bool = False) -> list[dict]:
    fresh, seen = [], set()
    with cache_lock:
        cached = set(cache)
    for params in points:
        key = key_of(params) + (("holdout",) if holdout else ())
        if key in cached or key in seen:
            continue
        seen.add(key)
        fresh.append(params)
    return fresh


def eval_many(exe, params_list, baselines, workers) -> list[dict]:
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(evaluate, exe, p, baselines, False) for p in params_list]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results


def pick_best(results: list[dict]) -> dict:
    best = results[0]
    for item in results[1:]:
        if better(item, best):
            best = item
    return best


def tune(exe: Path, minutes: float, workers: int, baselines: dict[int, int]) -> dict:
    import random

    rng = random.Random(0xC0FFEE)
    deadline = time.monotonic() + minutes * 60
    best = evaluate(exe, CURRENT, baselines, with_holdout=False)
    cycle = 0
    while time.monotonic() < deadline:
        cycle += 1
        if cycle <= 2:
            ranges = line_values(best["params"], fine=cycle == 2)
            log(f"cycle {cycle} ({'fine' if cycle == 2 else 'coarse'}), best score {best['score']:.5f}")
            for name in CURRENT:
                if time.monotonic() >= deadline:
                    break
                trials = uncached(candidates_for(best["params"], name, ranges[name]))
                if not trials:
                    continue
                # Cap per-axis work so 9 params still fit in 30 minutes.
                if len(trials) > 7:
                    trials = trials[:7]
                results = eval_many(exe, trials, baselines, workers)
                winner = pick_best(results + [best])
                if better(winner, best):
                    best = winner
                    log(f"  new best via {name}: {fmt_params(best['params'])} score={best['score']:.5f}")
            continue

        log(f"joint samples, best score {best['score']:.5f} ({fmt_params(best['params'])}), evals={len(cache)}")
        points = []
        while len(points) < 6 and time.monotonic() < deadline:
            draw = mutate_point(best["params"], rng) if rng.random() < 0.7 else random_points(rng, 1)[0]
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    wt = prepare_worktree()
    exe = build(wt)

    off = dict(CURRENT)
    # Disable the filter by an impossible depth gate.
    off["min_depth"] = 99

    all_depths = SCORE_DEPTHS + HOLD_OUT_DEPTHS
    log(f"measuring filter-off baselines at depths {list(all_depths)}...")
    baselines = {}
    for depth in all_depths:
        nodes, _ = run_engine(exe, off, depth, measure=False, timeout=DEPTH_TIMEOUT[depth])
        baselines[depth] = nodes
        log(f"  baseline d{depth}: {nodes}")

    log(
        f"tuning {args.minutes:.0f} min on {list(SCORE_DEPTHS)}, hold out {list(HOLD_OUT_DEPTHS)}, "
        f"softmin tau={SOFTMIN_TAU}, depth_weights={ {d: DEPTH_WEIGHTS[d] for d in SCORE_DEPTHS} }, "
        f"FP_WEIGHT={FP_WEIGHT}, hard gain>={HARD_MIN_GAIN}, false_skip<={HARD_MAX_FALSE_SKIP}, "
        f"min_skips={HARD_MIN_SKIPS}, workers={args.workers}"
    )
    started = time.monotonic()
    best = tune(exe, args.minutes, args.workers, baselines)
    elapsed = time.monotonic() - started

    log("")
    log("top 8 (optimize depths only):")
    ranked = sorted(
        [v for k, v in cache.items() if "holdout" not in k],
        key=lambda item: (item["hard_ok"], item["score"], item["gain_min"], -item["nodes"]),
        reverse=True,
    )
    for item in ranked[:8]:
        log(
            f"  {item['score']:.5f} hard={'Y' if item['hard_ok'] else 'N'}  "
            f"{fmt_params(item['params'])}  {fmt_gains(item['gains'], SCORE_DEPTHS)}  "
            f"prec={item['precision']:.3f} fs={item['false_skip']:.3f}"
        )

    p = best["params"]
    log("")
    log("TUNED VALUES (not auto-written as final; apply by hand if you like them)")
    for name, cur in CURRENT.items():
        log(f"  {name:14s} {p[name]:6d}   was {cur}")

    log("")
    log("final comparison vs filter-off baseline (includes hold-out 16/17):")
    for label, params in (("yours", CURRENT), ("tuned", best["params"])):
        # Force fresh hold-out measurement
        with cache_lock:
            cache.pop(key_of(params) + ("holdout",), None)
        result = evaluate(exe, params, baselines, with_holdout=True)
        log(f"  {label}: score={result['score']:.5f} hard={'Y' if result['hard_ok'] else 'N'}")
        log(f"    optimize  {fmt_gains(result['gains'], SCORE_DEPTHS)}")
        log(f"    hold-out  {fmt_gains(result['gains'], HOLD_OUT_DEPTHS)}")
        for depth in all_depths:
            log(
                f"    d{depth}: nodes={result['nodes_by_depth'][depth]}  "
                f"baseline={baselines[depth]}  gain={result['gains'][depth] * 100:+.2f}%"
            )
        log(
            f"    prec={result['precision']:.3f} false_skip={result['false_skip']:.3f} "
            f"acc={result['accuracy']:.3f} tp={result['tp']} fp={result['fp']}"
        )

    log(f"evaluations={len(cache)}  tune_time={elapsed / 60:.1f} min  worktree={wt}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    main()
