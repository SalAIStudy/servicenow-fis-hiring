"""Baseline comparison: agreement against the reference labels, plus an audit of
the properties each method holds over the whole input domain.

Five comparators, deliberately spanning the trained/untrained divide:

  1. Majority class          trivial floor
  2. Weighted additive (WA)  untrained, compensatory scorecard — standard HR practice
  3. Decision tree           supervised, depth-limited (interpretable-by-claim)
  4. Decision tree (deep)    supervised, unconstrained
  5. Logistic regression     supervised, multinomial
  ---
     Proposed framework      untrained, knowledge-based

Two things make this comparison honest rather than flattering:

  * The supervised models are scored on OUT-OF-FOLD predictions (stratified 5-fold,
    repeated 5x). Scoring them in-sample against labels they were fitted on would
    be leakage, and would overstate them by a wide margin.
  * They are also audited on the SAME properties the FIS was audited on —
    monotonicity and gate compliance over a 13,720-point grid. Agreement is not
    the only axis a hiring system is judged on, and a model that cannot be shown
    to be monotone is not deployable regardless of its kappa.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fis as ENGINE  # noqa: E402
import itertools
import json
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


LABELS = ["REJECT", "CONSIDER", "RECOMMEND"]
ORD = {l: i for i, l in enumerate(LABELS)}
INV = {i: l for l, i in ORD.items()}
SEED = 2026
FEATS = ["experience_years", "qualification", "skill", "communication", "analytical"]
RECAL = (0.475, 0.70)

lab = pd.read_csv(str(ROOT / "evaluation" / "reference_labels.csv"))
corpus = pd.read_csv(str(ROOT / "corpus" / "profiles_468.csv"))
lab = lab.merge(corpus[["profile_id"] + FEATS], on="profile_id", how="left")

X = lab[FEATS].values
y = np.array([ORD[l] for l in lab.reference_label])

WA_W = {"skill": 0.35, "analytical": 0.25, "experience_years": 0.20,
        "communication": 0.15, "qualification": 0.05}


def wa_score(row):
    n = {"experience_years": min(row[0], 15.0) / 15.0,
         "qualification": (row[1] - 1) / 3.0, "skill": (row[2] - 1) / 3.0,
         "communication": (row[3] - 1) / 3.0, "analytical": (row[4] - 1) / 3.0}
    return sum(WA_W[k] * n[k] for k in WA_W)


def cut(s, lo=0.40, hi=0.60):
    return 0 if s < lo else (1 if s < hi else 2)


# ---------------------------------------------------------------------------
# Out-of-fold predictions for the supervised models
# ---------------------------------------------------------------------------
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
MODELS = {
    "Majority class": DummyClassifier(strategy="most_frequent"),
    "Decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=SEED),
    "Decision tree (unpruned)": DecisionTreeClassifier(random_state=SEED),
    "Logistic regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
}

preds = {}
for name, m in MODELS.items():
    folds = []
    for rep in range(5):
        cv1 = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED + rep)
        folds.append(cross_val_predict(m, X, y, cv=cv1))
    preds[name] = folds  # 5 repeats of out-of-fold predictions

preds["Weighted additive (untrained)"] = [np.array([cut(wa_score(r)) for r in X])] * 1
lab["_score"] = [ENGINE.score(*r) for r in lab[FEATS].values]
lab["_decision"] = lab._score.map(ENGINE.decision_label)
preds["Proposed framework"] = [np.array([ORD[l] for l in lab._decision])]


def metrics(p, y):
    d = np.abs(p - y)
    rep = classification_report(y, p, labels=[0, 1, 2], output_dict=True,
                                zero_division=0)
    return dict(accuracy=float((p == y).mean()),
                kappa=float(cohen_kappa_score(y, p, labels=[0, 1, 2])),
                kappa_q=float(cohen_kappa_score(y, p, labels=[0, 1, 2],
                                                weights="quadratic")),
                macro_f1=rep["macro avg"]["f1-score"],
                reject_precision=rep["0"]["precision"],
                severe=int((d == 2).sum()))


rows = []
for name, folds in preds.items():
    ms = [metrics(p, y) for p in folds]
    agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    agg["kappa_sd"] = float(np.std([m["kappa"] for m in ms]))
    agg["model"] = name
    agg["trained_on_labels"] = name in MODELS and name != "Majority class"
    rows.append(agg)
res = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Property audit on the SAME grid used for the FIS
# ---------------------------------------------------------------------------
E = [0.5, 2.0, 4.0, 5.5, 7.0, 8.5, 10.0, 11.5, 13.5, 15.0]
S = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
Q = [1, 2, 3, 4]
GRID = np.array(list(itertools.product(E, Q, S, S, S)), dtype=float)
IDX = {tuple(np.round(g, 4)): i for i, g in enumerate(GRID)}
AXES = [(0, E), (1, Q), (2, S), (3, S), (4, S)]


def grid_audit(pred_fn, name):
    lab_grid = pred_fn(GRID)
    viol = 0
    comps = 0
    for ax, vals in AXES:
        nxt = {v: [w for w in vals if w > v] for v in vals}
        move = np.array([nxt[v][0] if nxt[v] else np.nan for v in GRID[:, ax]])
        mask = ~np.isnan(move)
        g2 = GRID.copy()
        g2[:, ax] = np.where(mask, move, GRID[:, ax])
        tgt = np.array([IDX.get(tuple(np.round(r, 4)), -1) for r in g2])
        ok = mask & (tgt >= 0)
        comps += int(ok.sum())
        viol += int((lab_grid[tgt[ok]] < lab_grid[ok]).sum())
    # DP-1 gate: analytical <= 1.1 must be REJECT
    gate = GRID[:, 4] <= 1.1
    gate_fail = int((lab_grid[gate] != 0).sum())
    return dict(model=name, monotonicity_violations=viol, comparisons=comps,
                gate_failures=gate_fail, gate_n=int(gate.sum()))


fitted = {}
for name, m in MODELS.items():
    mm = m.__class__(**m.get_params()) if not hasattr(m, "steps") else m
    mm.fit(X, y)
    fitted[name] = mm

audits = []
audits.append(grid_audit(lambda G: np.array([cut(wa_score(r)) for r in G]),
                         "Weighted additive (untrained)"))
for name, mm in fitted.items():
    audits.append(grid_audit(lambda G, mm=mm: mm.predict(G), name))
for name, mod, cutoffs in [("Proposed framework", ENGINE, RECAL)]:
    cache = {}

    def fn(G, mod=mod, cutoffs=cutoffs, cache=cache):
        out = np.empty(len(G), dtype=int)
        for i, r in enumerate(G):
            k = tuple(r)
            if k not in cache:
                cache[k] = mod.evaluate_candidate(*r, verbose=False)["score"]
            out[i] = cut(cache[k], *cutoffs)
        return out
    audits.append(grid_audit(fn, name))
aud = pd.DataFrame(audits)

# ---------------------------------------------------------------------------
# Interpretability / deployability properties
# ---------------------------------------------------------------------------
PROPS = {
    "Majority class": (0, "no", "no", "no"),
    "Weighted additive (untrained)": (5, "weights only", "no", "no"),
    "Decision tree (depth 3)": (int(fitted["Decision tree (depth 3)"].tree_.node_count),
                                "path", "no", "yes"),
    "Decision tree (unpruned)": (int(fitted["Decision tree (unpruned)"].tree_.node_count),
                                 "path", "no", "yes"),
    "Logistic regression": (X.shape[1] * 3 + 3, "coefficients", "no", "yes"),
    "Proposed framework": (82, "rule trace", "verified", "no"),
    "_unused": (82, "rule trace", "verified", "no"),
}
prop = pd.DataFrame([{"model": k, "parameters_or_rules": v[0],
                      "per_decision_explanation": v[1],
                      "policy_constraints": v[2], "requires_labelled_data": v[3]}
                     for k, v in PROPS.items()])

table = (res.merge(aud, on="model", how="left").merge(prop, on="model", how="left"))
order = ["Majority class", "Weighted additive (untrained)", "Decision tree (depth 3)",
         "Decision tree (unpruned)", "Logistic regression",
         "Proposed framework"]
table["_o"] = table.model.map({m: i for i, m in enumerate(order)})
table = table.sort_values("_o").drop(columns="_o").reset_index(drop=True)

pd.set_option("display.width", 200)
print("=" * 118)
print("BASELINE COMPARISON — agreement (out-of-fold for supervised models)")
print("=" * 118)
show = table[["model", "trained_on_labels", "accuracy", "kappa", "kappa_sd", "kappa_q",
              "macro_f1", "reject_precision", "severe"]].copy()
for c in ["accuracy", "kappa", "kappa_sd", "kappa_q", "macro_f1", "reject_precision"]:
    show[c] = show[c].round(4)
print(show.to_string(index=False))

print()
print("=" * 118)
print("PROPERTY AUDIT — same 13,720-point grid used for the FIS")
print("=" * 118)
print(table[["model", "monotonicity_violations", "comparisons", "gate_failures",
             "gate_n", "parameters_or_rules", "per_decision_explanation",
             "policy_constraints", "requires_labelled_data"]].to_string(index=False))

print()
print("Depth-3 decision tree, in full:")
print(export_text(fitted["Decision tree (depth 3)"],
                  feature_names=FEATS, class_names=LABELS))

table.to_csv("baseline_comparison.csv", index=False)
json.dump(table.to_dict("records"), open("baseline_comparison.json", "w"), indent=2)
with open("decision_tree_depth3.txt", "w") as f:
    f.write(export_text(fitted["Decision tree (depth 3)"], feature_names=FEATS,
                        class_names=LABELS))
for name in ["Decision tree (depth 3)", "Logistic regression",
             "Proposed framework", "Weighted additive (untrained)"]:
    p = preds[name][0]
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
        f"cm_{name.split('(')[0].strip().replace(' ', '_').lower()}.csv")
print("\nwrote baseline_comparison.csv/.json, decision_tree_depth3.txt, cm_*.csv")
