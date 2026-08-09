"""Completeness, consistency, gate-compliance and monotonicity audit of the rule base.

Four checks, all exhaustive or dense-sampled over the input domain:
  1. COVERAGE      every linguistic cell has at least one rule
  2. CONFLICTS     no cell has rules with different consequents
  3. GATE          DP-1 holds: unambiguously Poor analytical always REJECTs
  4. MONOTONICITY  improving any attribute never worsens the decision
"""
import itertools
import json
import random
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fis as ENGINE  # noqa: E402

T = {"exp": ["Fresher", "Mid-Level", "Senior", "Architect"],
     "skill": ["Beginner", "Developing", "Proficient", "Expert"],
     "comm": ["Poor", "Average", "Good", "Excellent"],
     "anal": ["Poor", "Average", "Good", "Excellent"],
     "qual": ["Diploma", "Bachelor", "Master", "PhD"]}
KEYS = ["exp", "skill", "comm", "anal", "qual"]
FULL = list(itertools.product(*[T[k] for k in KEYS]))
ORD = {"REJECT": 0, "CONSIDER": 1, "RECOMMEND": 2}

EXP_G = [0.5, 2.0, 4.0, 5.5, 7.5, 9.5, 11.5, 13.5, 15.0]
SC = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
QG = [1, 2, 3, 4]


def cells_of(rule):
    return itertools.product(*[rule.get(k, T[k]) for k in KEYS])


def audit(mod, name):
    cov = defaultdict(list)
    for r in ENGINE.RULES:
        for c in cells_of(r):
            cov[c].append((r["id"], r["decision"]))

    uncovered = [c for c in FULL if c not in cov]
    conflicts = []
    for c, rs in cov.items():
        if len({d for _, d in rs}) > 1:
            conflicts.append((c, sorted(set(rs))))

    # gate: analytical unambiguously Poor
    gate_fail = []
    for e in [0.5, 1.5, 2.5, 5.0, 9.0, 13.0]:
        for q in QG:
            for s in SC:
                for c in [1.0, 2.0, 3.0, 4.0]:
                    for a in [1.0, 1.1]:
                        r = ENGINE.evaluate_candidate(e, q, s, c, a, verbose=False)
                        if r["label"] != "REJECT":
                            gate_fail.append((e, q, s, c, a, round(r["score"], 4),
                                              r["label"], len(r["active_rules"])))

    # monotonicity over a fixed random sample (same sample for both engines)
    random.seed(7)
    grid = [(e, q, s, c, a) for e in EXP_G for q in QG for s in SC
            for c in SC for a in SC]
    sample = random.sample(grid, 6000)
    cache = {}

    def ev(v):
        if v not in cache:
            cache[v] = ENGINE.evaluate_candidate(*v, verbose=False)
        return cache[v]

    mono = defaultdict(list)
    for v in sample:
        r0 = ev(v)
        for idx, gridvals, var in [(0, EXP_G, "experience"), (1, QG, "qualification"),
                                   (2, SC, "skill"), (3, SC, "communication"),
                                   (4, SC, "analytical")]:
            higher = [g for g in gridvals if g > v[idx]]
            if not higher:
                continue
            w = list(v)
            w[idx] = higher[0]
            r1 = ev(tuple(w))
            if ORD[r1["label"]] < ORD[r0["label"]]:
                mono[var].append((v, var, v[idx], higher[0], r0["label"], r1["label"],
                                  round(r0["score"], 4), round(r1["score"], 4)))

    return dict(name=name, n_rules=len(ENGINE.RULES), uncovered=uncovered,
                conflicts=conflicts, gate_fail=gate_fail, mono=dict(mono))


def show(a):
    print("=" * 78)
    print(f"{a['name']}  —  {a['n_rules']} rules")
    print("=" * 78)
    print(f"1. COVERAGE       uncovered cells : {len(a['uncovered']):4d} of {len(FULL)}")
    if a["uncovered"]:
        regions = sorted({(c[0], c[1]) for c in a["uncovered"]})
        for reg in regions:
            n = sum(1 for c in a["uncovered"] if (c[0], c[1]) == reg)
            print(f"                     {reg[0]} x {reg[1]}: {n} cells")
    print(f"2. CONFLICTS      conflicting cells: {len(a['conflicts']):4d}")
    seen = set()
    for c, rs in a["conflicts"]:
        k = tuple(rs)
        if k in seen:
            continue
        seen.add(k)
        print("                     " + " vs ".join(f"{i}->{d}" for i, d in rs))
    print(f"3. DP-1 GATE      Poor-analytical profiles not rejected: "
          f"{len(a['gate_fail']):4d}")
    for x in a["gate_fail"][:3]:
        print(f"                     exp {x[0]} qual {x[1]} skill {x[2]} comm {x[3]} "
              f"anal {x[4]} -> {x[5]} {x[6]} ({x[7]} rules)")
    tot = sum(len(v) for v in a["mono"].values())
    print(f"4. MONOTONICITY   violations (6000-point sample): {tot:4d}")
    for var in ["experience", "qualification", "skill", "communication", "analytical"]:
        n = len(a["mono"].get(var, []))
        print(f"                     {var:15s} {n:3d}")
        for x in a["mono"].get(var, [])[:2]:
            print(f"                        {x[0]}  {x[1]} {x[2]}->{x[3]}  "
                  f"{x[4]}({x[6]}) -> {x[5]}({x[7]})")
    print()


if __name__ == "__main__":
    result = audit(ENGINE, "82-rule base")
    show(result)
    (Path(__file__).resolve().parents[1] / "results" / "verification_report.json").write_text(json.dumps(
        {k: (len(v) if isinstance(v, (list, dict)) else v)
         for k, v in result.items() if k != "name"}, indent=2))
    ok = (not result["uncovered"] and not result["conflicts"]
          and not result["gate_fail"]
          and not any(result["mono"].values()))
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)
