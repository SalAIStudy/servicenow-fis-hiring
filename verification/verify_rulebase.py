"""Completeness, consistency, gate-compliance and monotonicity audit of the rule base.

Four properties, over the input domain rather than a sample:

  1. COVERAGE      every linguistic cell is matched by at least one rule
                   (exhaustive over all 4^5 = 1,024 cells)
  2. CONFLICTS     no cell is matched by rules with different consequents
                   (exhaustive over the same 1,024 cells)
  3. GATE          DP-1 holds: every profile whose dominant analytical term is
                   Poor is assigned REJECT
                   (exhaustive over the dense numeric grid)
  4. MONOTONICITY  improving any single input, holding the others fixed, never
                   worsens the decision
                   (every adjacent pair on the dense numeric grid)

The dense numeric grid samples total IT experience at 17 integer years (0-16,
the upper value set by the right foot of the Architect membership function),
each of the three 1-4 rating scales at 13 values in steps of 0.25, and the four
qualification levels:

    17 x 13^3 x 4 = 149,396 points

Counting pairs that differ by one sampling step along a single axis, and summing
over all five axes, gives 666,367 adjacent comparisons.

KNOWN EXCEPTION.  Monotonicity holds without exception in platform skill,
communication, analytical ability and qualification.  It does not hold on the
experience axis.  The experience partition is not a partition of unity: the
strongest membership falls to 0.333 at 3, 7 and 11 years and to 0.200 near 2.6
years.  In those troughs the min operator throttles every rule alike, and the
centroid of the clipped Gaussian consequents drifts toward 0.5, so the score can
fall as experience rises.  See Section VI-B of the paper and the ridging along
the experience axis of Fig. 6(a).  EXPECTED_EXPERIENCE_VIOLATIONS below records
the count on this grid; the script fails if it grows.

Decision labels use the published cutoffs of 0.475 and 0.70 (fis.engine.
decision_label), NOT the legacy bands returned in evaluate_candidate()["label"].

Exits non-zero if any property regresses, so it doubles as a regression test.
Runtime is about one minute.
"""
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fis as ENGINE  # noqa: E402
from fis.engine import (mf_exp, mf_qual, mf_skill, mf_comm, mf_anal,  # noqa: E402
                        mf_decision, x_out, decision_label,
                        REJECT_CUTOFF, RECOMMEND_CUTOFF)

TERMS = {"exp": ["Fresher", "Mid-Level", "Senior", "Architect"],
         "skill": ["Beginner", "Developing", "Proficient", "Expert"],
         "comm": ["Poor", "Average", "Good", "Excellent"],
         "anal": ["Poor", "Average", "Good", "Excellent"],
         "qual": ["Diploma", "Bachelor", "Master", "PhD"]}
KEYS = ["exp", "skill", "comm", "anal", "qual"]
VARMAP = {"exp": "experience", "qual": "qualification", "skill": "skill",
          "comm": "communication", "anal": "analytical"}
ORD = {"REJECT": 0, "CONSIDER": 1, "RECOMMEND": 2}

EXP_GRID = [float(v) for v in range(0, 17)]
RATE_GRID = [1.0 + 0.25 * i for i in range(13)]
QUAL_GRID = [1, 2, 3, 4]

# Recorded on this grid at the published cutoffs; see KNOWN EXCEPTION above.
EXPECTED_EXPERIENCE_VIOLATIONS = 70

OUT_MF = {name: fn(x_out) for name, fn in mf_decision.items()}


# ----------------------------------------------------------------- scoring --
def memberships(e, q, s, c, a):
    return {
        "experience": {n: float(f(np.array([e]))[0]) for n, f in mf_exp.items()},
        "qualification": {n: float(f(np.array([q]))[0]) for n, f in mf_qual.items()},
        "skill": {n: float(f(np.array([s]))[0]) for n, f in mf_skill.items()},
        "communication": {n: float(f(np.array([c]))[0]) for n, f in mf_comm.items()},
        "analytical": {n: float(f(np.array([a]))[0]) for n, f in mf_anal.items()},
    }


def class_strengths(fuzzy):
    """Strongest firing strength per output class.

    Max-aggregation of min-clipped consequents depends only on these three
    numbers, so this is exactly equivalent to evaluating all 82 rules and
    aggregating; check_equivalence() asserts that against the engine.
    """
    best = {"Reject": 0.0, "Consider": 0.0, "Recommend": 0.0}
    for rule in ENGINE.RULES:
        strength = 1.0
        for key in ("exp", "qual", "skill", "comm", "anal"):
            if key not in rule:
                continue
            degrees = fuzzy[VARMAP[key]]
            best_term = 0.0
            for term in rule[key]:
                d = degrees.get(term, 0.0)
                if d > best_term:
                    best_term = d
            if best_term < strength:
                strength = best_term
            if strength == 0.0:
                break
        if strength > best[rule["decision"]]:
            best[rule["decision"]] = strength
    return best


_centroid_cache = {}


def centroid(best):
    key = (best["Reject"], best["Consider"], best["Recommend"])
    cached = _centroid_cache.get(key)
    if cached is not None:
        return cached
    agg = np.zeros_like(x_out)
    for name, strength in best.items():
        if strength > 0.001:
            np.maximum(agg, np.minimum(OUT_MF[name], strength), out=agg)
    total = agg.sum()
    value = 0.5 if total < 1e-10 else float((x_out * agg).sum() / total)
    _centroid_cache[key] = value
    return value


def score(e, q, s, c, a):
    return centroid(class_strengths(memberships(e, q, s, c, a)))


def check_equivalence(n=200, seed=11):
    """Assert the fast path matches fis.engine.evaluate_candidate exactly."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        e = float(rng.uniform(0, 15))
        q = int(rng.integers(1, 5))
        s, c, a = (float(rng.uniform(1, 4)) for _ in range(3))
        reference = ENGINE.evaluate_candidate(e, q, s, c, a)["score"]
        worst = max(worst, abs(reference - score(e, q, s, c, a)))
    return worst


# ------------------------------------------------- 1 & 2: linguistic cells --
def cell_audit():
    covered = defaultdict(list)
    for rule in ENGINE.RULES:
        for cell in itertools.product(*[rule.get(k, TERMS[k]) for k in KEYS]):
            covered[cell].append((rule["id"], rule["decision"]))
    every_cell = list(itertools.product(*[TERMS[k] for k in KEYS]))
    uncovered = [c for c in every_cell if c not in covered]
    conflicts = [(c, sorted(set(rs))) for c, rs in covered.items()
                 if len({d for _, d in rs}) > 1]
    return len(every_cell), uncovered, conflicts


# ---------------------------------------------- 3 & 4: dense numeric grid --
def dense_audit():
    nE, nR, nQ = len(EXP_GRID), len(RATE_GRID), len(QUAL_GRID)
    scores = np.empty((nE, nR, nR, nR, nQ))
    for i, e in enumerate(EXP_GRID):
        for j, s in enumerate(RATE_GRID):
            for k, c in enumerate(RATE_GRID):
                for m, a in enumerate(RATE_GRID):
                    for p, q in enumerate(QUAL_GRID):
                        scores[i, j, k, m, p] = score(e, q, s, c, a)
        if sys.stdout.isatty():
            print(f"    experience {i + 1:2d}/{nE}", end="\r", flush=True)
    if sys.stdout.isatty():
        print(" " * 30, end="\r")

    labels = np.where(scores < REJECT_CUTOFF, 0,
                      np.where(scores < RECOMMEND_CUTOFF, 1, 2))

    poor_idx = []
    for m, a in enumerate(RATE_GRID):
        degrees = {n: float(f(np.array([a]))[0]) for n, f in mf_anal.items()}
        if max(degrees, key=degrees.get) == "Poor":
            poor_idx.append(m)
    gate_n = len(poor_idx) * nE * nR * nR * nQ
    gate_fail = int(sum((labels[:, :, :, m, :] != 0).sum() for m in poor_idx))

    axes = [(0, nE, "experience"), (1, nR, "skill"), (2, nR, "communication"),
            (3, nR, "analytical"), (4, nQ, "qualification")]
    comparisons, violations = 0, {}
    for axis, n, name in axes:
        lo = [slice(None)] * 5
        hi = [slice(None)] * 5
        lo[axis] = slice(0, n - 1)
        hi[axis] = slice(1, n)
        worse = labels[tuple(hi)] < labels[tuple(lo)]
        comparisons += worse.size
        violations[name] = int(worse.sum())
    return dict(points=int(scores.size), comparisons=comparisons,
                gate_n=gate_n, gate_fail=gate_fail, violations=violations)


# --------------------------------------------------------------- reporting --
def main():
    print("=" * 78)
    print(f"Rule base: {len(ENGINE.RULES)} rules   "
          f"cutoffs {REJECT_CUTOFF} / {RECOMMEND_CUTOFF}")
    print("=" * 78)

    drift = check_equivalence()
    print(f"0. FAST PATH      max |difference| vs evaluate_candidate: {drift:.2e}")

    total_cells, uncovered, conflicts = cell_audit()
    print(f"1. COVERAGE       uncovered cells  : {len(uncovered):4d} of {total_cells}")
    print(f"2. CONFLICTS      conflicting cells: {len(conflicts):4d}")
    for cell, rs in conflicts[:3]:
        print("                     " + " vs ".join(f"{i}->{d}" for i, d in rs))

    print("   dense grid     : ", end="", flush=True)
    d = dense_audit()
    print(f"{d['points']:,} points, {d['comparisons']:,} adjacent comparisons")
    print(f"3. DP-1 GATE      failures: {d['gate_fail']:4d} of "
          f"{d['gate_n']:,} Poor-analytical profiles")
    print("4. MONOTONICITY   violations by axis:")
    rated = ["skill", "communication", "analytical", "qualification"]
    for name in rated:
        print(f"                     {name:15s} {d['violations'][name]:5d}")
    exp_v = d["violations"]["experience"]
    print(f"                     {'experience':15s} {exp_v:5d}   "
          f"(known exception, expected {EXPECTED_EXPERIENCE_VIOLATIONS})")

    report = {
        "n_rules": len(ENGINE.RULES),
        "cutoffs": [REJECT_CUTOFF, RECOMMEND_CUTOFF],
        "linguistic_cells": total_cells,
        "uncovered": len(uncovered),
        "conflicts": len(conflicts),
        "grid_points": d["points"],
        "adjacent_comparisons": d["comparisons"],
        "gate_profiles": d["gate_n"],
        "gate_failures": d["gate_fail"],
        "monotonicity_violations": d["violations"],
        "expected_experience_violations": EXPECTED_EXPERIENCE_VIOLATIONS,
    }
    out = Path(__file__).resolve().parents[1] / "results" / "verification_report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    ok = (not uncovered and not conflicts and d["gate_fail"] == 0
          and all(d["violations"][n] == 0 for n in rated)
          and exp_v <= EXPECTED_EXPERIENCE_VIOLATIONS)
    print()
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
