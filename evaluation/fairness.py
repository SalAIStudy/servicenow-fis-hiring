"""
Adverse-impact and proxy-bias transmission analysis.

The corpus contains NO protected attributes. That is a deliberate design property
of the framework, not an oversight, and it means observed disparity cannot be
measured — there is nothing to measure it against. What CAN be measured, and what
the reviewer is actually pointing at, is **proxy-bias transmission**: if a rated
input is systematically distorted for some group, how much of that distortion
reaches the decision?

Three analyses:

  1. ATTRIBUTE INFLUENCE   how much each input moves the decision. An input with
                           high influence transmits any bias in its measurement
                           proportionally.
  2. ADVERSE IMPACT        simulate a rating distortion on communication (accent /
                           non-native speech penalties are a documented rater
                           effect) and on qualification (unequal access to
                           postgraduate study), then compute selection-rate ratios
                           against the four-fifths rule.
  3. MODEL COMPARISON      run the same simulation through every comparator. A
                           model that transmits less bias is safer to deploy
                           regardless of its agreement score.

This is a SIMULATION of measurement bias, not an observed disparity. It must be
described as such in the paper.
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 2026
RECAL = (0.475, 0.70)
LABELS = ["REJECT", "CONSIDER", "RECOMMEND"]
ORD = {l: i for i, l in enumerate(LABELS)}
FEATS = ["experience_years", "qualification", "skill", "communication", "analytical"]

corpus = pd.read_csv(str(ROOT / "corpus" / "profiles_468.csv"))
lab = pd.read_csv(ROOT / "evaluation" / "reference_labels.csv")
lab = lab.merge(corpus[["profile_id"] + FEATS], on="profile_id", how="left")

WA_W = {"skill": 0.35, "analytical": 0.25, "experience_years": 0.20,
        "communication": 0.15, "qualification": 0.05}


def wa(row):
    n = {"experience_years": min(row[0], 15.0) / 15.0, "qualification": (row[1] - 1) / 3,
         "skill": (row[2] - 1) / 3, "communication": (row[3] - 1) / 3,
         "analytical": (row[4] - 1) / 3}
    return sum(WA_W[k] * n[k] for k in WA_W)


def cut(s, lo, hi):
    return 0 if s < lo else (1 if s < hi else 2)


Xl = lab[FEATS].values
yl = np.array([ORD[l] for l in lab.reference_label])
dt3 = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(Xl, yl)
lr = make_pipeline(StandardScaler(),
                   LogisticRegression(max_iter=2000, random_state=SEED)).fit(Xl, yl)

fis_cache = {}


def proposed(A):
    out = np.empty(len(A), dtype=int)
    for i, r in enumerate(A):
        k = tuple(np.round(r, 4))
        if k not in fis_cache:
            fis_cache[k] = ENGINE.evaluate_candidate(*r, verbose=False)["score"]
        out[i] = cut(fis_cache[k], *RECAL)
    return out


_cache = {}



MODELS = {
    "Proposed framework": proposed,
    "Weighted additive": lambda A: np.array([cut(wa(r), 0.40, 0.60) for r in A]),
    "Decision tree (depth 3)": lambda A: dt3.predict(A),
    "Logistic regression": lambda A: lr.predict(A),
}

BASE = corpus[FEATS].values.copy()

# ---------------------------------------------------------------------------
# 1. Attribute influence
# ---------------------------------------------------------------------------
print("=" * 92)
print("1. ATTRIBUTE INFLUENCE — decisions changed when ONE attribute is shifted")
print("=" * 92)
infl = []
for name, fn in MODELS.items():
    base = fn(BASE)
    row = {"model": name}
    for j, feat in enumerate(FEATS):
        A = BASE.copy()
        step = 1.5 if feat == "experience_years" else 0.5
        lo_c, hi_c = (0, 15) if feat == "experience_years" else (1, 4)
        A[:, j] = np.clip(A[:, j] - step, lo_c, hi_c)
        row[feat] = round(float((fn(A) != base).mean()), 4)
    infl.append(row)
infl = pd.DataFrame(infl)
print(infl.to_string(index=False))
print("\n(a one-notch downward shift: -0.5 on the 1-4 scales, -1.5 years on experience)")

# ---------------------------------------------------------------------------
# 2. Adverse impact simulation
# ---------------------------------------------------------------------------
# Group B is identical to Group A in true ability. Only the MEASUREMENT of one
# attribute is distorted, which is what rater bias does. Selection-rate ratios
# below 0.80 breach the four-fifths rule used in US adverse-impact practice.
print()
print("=" * 92)
print("2. ADVERSE IMPACT — simulated measurement bias, four-fifths rule")
print("=" * 92)
rows = []
for attr, j, deltas, story in [
        ("communication", 3, [0.25, 0.50, 0.75],
         "accent / non-native speech penalty in interview ratings"),
        ("qualification", 1, [0.5, 1.0],
         "unequal access to postgraduate study")]:
    for d in deltas:
        A = BASE.copy()
        lo_c, hi_c = (1, 4)
        A[:, j] = np.clip(A[:, j] - d, lo_c, hi_c)
        for name, fn in MODELS.items():
            ref = fn(BASE)
            grp = fn(A)
            rec_a = float((ref == 2).mean())
            rec_b = float((grp == 2).mean())
            adv_a = float((ref >= 1).mean())
            adv_b = float((grp >= 1).mean())
            rows.append(dict(attribute=attr, bias=d, model=name,
                             recommend_ref=round(rec_a, 4),
                             recommend_grp=round(rec_b, 4),
                             recommend_ratio=round(rec_b / rec_a, 4) if rec_a else np.nan,
                             advance_ref=round(adv_a, 4), advance_grp=round(adv_b, 4),
                             advance_ratio=round(adv_b / adv_a, 4) if adv_a else np.nan,
                             decisions_changed=round(float((grp != ref).mean()), 4),
                             breaches_4_5=bool((rec_b / rec_a) < 0.8) if rec_a else None,
                             mechanism=story))
imp = pd.DataFrame(rows)
for attr in ["communication", "qualification"]:
    sub = imp[imp.attribute == attr]
    print(f"\n--- {attr} ---")
    print(sub[["bias", "model", "recommend_ref", "recommend_grp", "recommend_ratio",
               "advance_ratio", "decisions_changed", "breaches_4_5"]].to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Where does the framework's own design help or hurt?
# ---------------------------------------------------------------------------
print()
print("=" * 92)
print("3. DP-2 CHECK — does 'skill absorbs communication weakness' reduce transmission?")
print("=" * 92)
A = BASE.copy()
A[:, 3] = np.clip(A[:, 3] - 0.5, 1, 4)
ref, grp = proposed(BASE), proposed(A)
sk = corpus.skill.values
bands = [("Beginner (<1.45)", sk < 1.45), ("Developing (1.45-2.5)", (sk >= 1.45) & (sk < 2.5)),
         ("Proficient (2.5-3.55)", (sk >= 2.5) & (sk < 3.55)), ("Expert (>=3.55)", sk >= 3.55)]
band_rows = []
for nm, m in bands:
    band_rows.append(dict(skill_band=nm, n=int(m.sum()),
                          decisions_changed=round(float((grp[m] != ref[m]).mean()), 4)))
bd = pd.DataFrame(band_rows)
print(bd.to_string(index=False))
print("\nDP-2 predicts transmission should FALL as platform skill rises.")

infl.to_csv("attribute_influence.csv", index=False)
imp.to_csv("adverse_impact.csv", index=False)
bd.to_csv("dp2_transmission.csv", index=False)
json.dump(dict(influence=infl.to_dict("records"), impact=imp.to_dict("records"),
               dp2=bd.to_dict("records")), open("fairness.json", "w"), indent=2)
print("\nwrote attribute_influence.csv, adverse_impact.csv, dp2_transmission.csv, fairness.json")
