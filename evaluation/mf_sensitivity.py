"""
mf_analysis.py — parameter justification for the membership functions.

No expert-elicitation record exists for the original parameters, so an empirical
justification cannot be manufactured. What CAN be established, and is arguably
stronger, is threefold:

  1. STRUCTURAL   the parameters are not arbitrary — they follow a uniform
                  strong-partition construction that is verifiable from the
                  numbers themselves (coverage, partition of unity, crossover
                  placement, symmetry).
  2. EMPIRICAL    the exact breakpoints do not drive the results — perturbing
                  every breakpoint and measuring decision stability over the
                  468-profile corpus shows how much of the output depends on
                  the specific values chosen.
  3. HONEST       whatever is irregular is reported rather than rationalised.

Outputs feed Appendix B and the parameter-justification subsection.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fis as ENGINE  # noqa: E402
import json
import sys

import numpy as np
import pandas as pd

from fis.engine import trapmf, trimf  # noqa: E402

SEED = 2026
RECAL = (0.475, 0.70)

# ---------------------------------------------------------------------------
# The parameter set, written out declaratively so it can be perturbed
# ---------------------------------------------------------------------------
SPEC = {
    "Total IT Experience": dict(universe=(0, 15), terms=[
        ("Fresher", "trap", [-2, 0, 1, 3]),
        ("Mid-Level", "tri", [2, 5, 8]),
        ("Senior", "tri", [6, 9, 12]),
        ("Architect", "trap", [10, 13, 15, 17])]),
    "Qualification": dict(universe=(1, 4), terms=[
        ("Diploma", "trap", [0.5, 0.5, 1, 1.75]),
        ("Bachelor", "tri", [1, 2, 3]),
        ("Master", "tri", [2, 3, 4]),
        ("PhD", "trap", [3.25, 4, 4.5, 4.5])]),
    "Platform Skill Maturity": dict(universe=(1, 4), terms=[
        ("Beginner", "trap", [0.5, 0.5, 1, 1.75]),
        ("Developing", "tri", [1, 2, 3]),
        ("Proficient", "tri", [2, 3, 4]),
        ("Expert", "trap", [3.25, 4, 4.5, 4.5])]),
    "Communication Skills": dict(universe=(1, 4), terms=[
        ("Poor", "trap", [0.5, 0.5, 1, 1.75]),
        ("Average", "tri", [1, 2, 3]),
        ("Good", "tri", [2, 3, 4]),
        ("Excellent", "trap", [3.25, 4, 4.5, 4.5])]),
    "Analytical & Problem Solving": dict(universe=(1, 4), terms=[
        ("Poor", "trap", [0.5, 0.5, 1, 1.75]),
        ("Average", "tri", [1, 2, 3]),
        ("Good", "tri", [2, 3, 4]),
        ("Excellent", "trap", [3.25, 4, 4.5, 4.5])]),
}
OUT_SPEC = [("Reject", 0.0, 0.17), ("Consider", 0.5, 0.17), ("Recommend", 1.0, 0.17)]


def mf(kind, p):
    return (lambda x: trimf(x, p)) if kind == "tri" else (lambda x: trapmf(x, p))


# ---------------------------------------------------------------------------
# 1. Structural audit
# ---------------------------------------------------------------------------
def structural(spec):
    rows = []
    for var, d in spec.items():
        lo, hi = d["universe"]
        x = np.linspace(lo, hi, 4001)
        M = np.array([mf(k, p)(x) for _, k, p in d["terms"]])
        tot = M.sum(axis=0)
        gaps = int((M.max(axis=0) < 1e-9).sum())
        # crossover heights between consecutive terms
        cross = []
        for i in range(len(d["terms"]) - 1):
            a, b = M[i], M[i + 1]
            j = np.argmin(np.abs(a - b) + (a < 1e-6) * 10)
            cross.append(round(float((a[j] + b[j]) / 2), 3))
        # does every term reach full membership somewhere?
        peaks = [round(float(m.max()), 3) for m in M]
        rows.append(dict(variable=var,
                         terms=len(d["terms"]),
                         coverage_gaps=gaps,
                         partition_min=round(float(tot.min()), 4),
                         partition_max=round(float(tot.max()), 4),
                         partition_of_unity=bool(np.allclose(tot, 1.0, atol=0.02)),
                         crossover_heights=str(cross),
                         all_terms_reach_1=all(abs(p - 1) < 1e-6 for p in peaks),
                         support_outside_universe=any(
                             (min(p) < lo - 1e-9) or (max(p) > hi + 1e-9)
                             for _, _, p in d["terms"])))
    return pd.DataFrame(rows)


st = structural(SPEC)
print("=" * 96)
print("1. STRUCTURAL AUDIT OF THE MEMBERSHIP FUNCTIONS")
print("=" * 96)
print(st.to_string(index=False))

# term-level table for Appendix B
terms = []
for var, d in SPEC.items():
    lo, hi = d["universe"]
    for name, kind, p in d["terms"]:
        core = (p[1], p[2]) if kind == "trap" else (p[1], p[1])
        terms.append(dict(variable=var, term=name,
                          type="Trapezoidal" if kind == "trap" else "Triangular",
                          parameters=("trapmf(%s)" if kind == "trap" else "trimf(%s)")
                          % ", ".join(str(v) for v in p),
                          core_from=core[0], core_to=core[1],
                          support_from=p[0], support_to=p[-1],
                          clipped_to_universe=(max(p[0], lo), min(p[-1], hi))))
tdf = pd.DataFrame(terms)

# ---------------------------------------------------------------------------
# 2. Perturbation sensitivity — do the exact breakpoints matter?
# ---------------------------------------------------------------------------
corpus = pd.read_csv(str(ROOT / "corpus" / "profiles_468.csv"))
lab = pd.read_csv(str(ROOT / "evaluation" / "reference_labels.csv"))
from sklearn.metrics import cohen_kappa_score  # noqa: E402
LAB = ["REJECT", "CONSIDER", "RECOMMEND"]


def cut(s, lo=RECAL[0], hi=RECAL[1]):
    return "REJECT" if s < lo else ("CONSIDER" if s < hi else "RECOMMEND")


def build_engine(spec, out_spec):
    """Return an evaluate(exp,qual,skill,comm,anal) -> score using given params."""
    banks = {}
    for key, var in [("experience", "Total IT Experience"),
                     ("qualification", "Qualification"),
                     ("skill", "Platform Skill Maturity"),
                     ("communication", "Communication Skills"),
                     ("analytical", "Analytical & Problem Solving")]:
        banks[key] = {n: mf(k, p) for n, k, p in spec[var]["terms"]}
    x_out = np.linspace(0, 1, 500)
    outs = {n: np.exp(-0.5 * ((x_out - m) / s) ** 2) for n, m, s in out_spec}
    VAR = {"exp": "experience", "qual": "qualification", "skill": "skill",
           "comm": "communication", "anal": "analytical"}

    def ev(e, q, s, c, a):
        fz = {"experience": {n: float(f(np.array([e]))[0]) for n, f in banks["experience"].items()},
              "qualification": {n: float(f(np.array([q]))[0]) for n, f in banks["qualification"].items()},
              "skill": {n: float(f(np.array([s]))[0]) for n, f in banks["skill"].items()},
              "communication": {n: float(f(np.array([c]))[0]) for n, f in banks["communication"].items()},
              "analytical": {n: float(f(np.array([a]))[0]) for n, f in banks["analytical"].items()}}
        agg = np.zeros_like(x_out)
        for r in ENGINE.RULES:
            st_ = [max(fz[VAR[k]].get(t, 0.0) for t in r[k])
                   for k in ("exp", "qual", "skill", "comm", "anal") if k in r]
            w = min(st_) if st_ else 0.0
            if w > 0.001:
                agg = np.maximum(agg, np.minimum(outs[r["decision"]], w))
        return 0.5 if agg.sum() < 1e-10 else float((x_out * agg).sum() / agg.sum())
    return ev


def perturb(spec, delta_frac, rng):
    """Jitter every interior breakpoint by U(-d, d), d = delta_frac x universe width.
    Ordering within each MF is restored by sorting, so the MFs stay valid."""
    new = {}
    for var, d in spec.items():
        lo, hi = d["universe"]
        w = hi - lo
        ts = []
        for n, k, p in d["terms"]:
            q = [v + rng.uniform(-delta_frac * w, delta_frac * w) for v in p]
            ts.append((n, k, sorted(q)))
        new[var] = dict(universe=d["universe"], terms=ts)
    return new


base_scores = corpus.score.values
base_dec = np.array([cut(s) for s in base_scores])
truth = lab.reference_label.values
pid = {p: i for i, p in enumerate(corpus.profile_id)}
lab_idx = np.array([pid[p] for p in lab.profile_id])

rng = np.random.default_rng(SEED)
rob = []
N_REP = 20
for frac in [0.01, 0.025, 0.05, 0.10]:
    flips, shifts, kaps = [], [], []
    for _ in range(N_REP):
        ev = build_engine(perturb(SPEC, frac, rng), OUT_SPEC)
        sc = np.array([ev(r.experience_years, r.qualification, r.skill,
                          r.communication, r.analytical) for r in corpus.itertuples()])
        dec = np.array([cut(s) for s in sc])
        flips.append(float((dec != base_dec).mean()))
        shifts.append(float(np.abs(sc - base_scores).mean()))
        kaps.append(float(cohen_kappa_score(truth, dec[lab_idx], labels=LAB)))
    rob.append(dict(perturbation=f"+/-{frac*100:.1f}% of range",
                    mean_decision_change=round(float(np.mean(flips)), 4),
                    worst_decision_change=round(float(np.max(flips)), 4),
                    mean_abs_score_shift=round(float(np.mean(shifts)), 4),
                    kappa_mean=round(float(np.mean(kaps)), 4),
                    kappa_min=round(float(np.min(kaps)), 4),
                    kappa_max=round(float(np.max(kaps)), 4)))
rob = pd.DataFrame(rob)
base_kappa = cohen_kappa_score(truth, base_dec[lab_idx], labels=LAB)
print()
print("=" * 96)
print(f"2. MF PERTURBATION SENSITIVITY  ({N_REP} replicates each, 468 profiles, "
      f"cutoffs {RECAL[0]}/{RECAL[1]})")
print("=" * 96)
print(f"unperturbed kappa = {base_kappa:.4f}")
print(rob.to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Output MF width sensitivity (the sigma = 0.17 choice)
# ---------------------------------------------------------------------------
outw = []
for sig in [0.10, 0.13, 0.17, 0.20, 0.25]:
    ev = build_engine(SPEC, [(n, m, sig) for n, m, _ in OUT_SPEC])
    sc = np.array([ev(r.experience_years, r.qualification, r.skill,
                      r.communication, r.analytical) for r in corpus.itertuples()])
    dec = np.array([cut(s) for s in sc])
    outw.append(dict(sigma=sig, distinct_scores=int(pd.Series(sc.round(4)).nunique()),
                     exactly_half=int((np.abs(sc - 0.5) < 1e-9).sum()),
                     decision_change_vs_base=round(float((dec != base_dec).mean()), 4),
                     kappa=round(float(cohen_kappa_score(truth, dec[lab_idx],
                                                         labels=LAB)), 4)))
outw = pd.DataFrame(outw)
print()
print("=" * 96)
print("3. OUTPUT-MF WIDTH SENSITIVITY (sigma; paper uses 0.17)")
print("=" * 96)
print(outw.to_string(index=False))

st.to_csv("mf_structural_audit.csv", index=False)
tdf.to_csv("mf_parameter_table.csv", index=False)
rob.to_csv("mf_perturbation.csv", index=False)
outw.to_csv("output_mf_width.csv", index=False)
json.dump(dict(base_kappa=float(base_kappa),
               structural=st.to_dict("records"),
               perturbation=rob.to_dict("records"),
               output_width=outw.to_dict("records")),
          open("mf_analysis.json", "w"), indent=2)
print("\nwrote mf_structural_audit.csv, mf_parameter_table.csv, mf_perturbation.csv, "
      "output_mf_width.csv, mf_analysis.json")
