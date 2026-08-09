"""
generate_profiles.py — Stratified generation of the 468-profile evaluation
dataset for FMLDS2026 Paper #125.

Protocol
--------
The dataset is a STRATIFIED SYNTHETIC CORPUS, not a random draw. It is built to
(a) cover the full five-dimensional input space at a density sufficient for
statistical analysis, and (b) reproduce the applicant-mix of a real niche
enterprise-platform (ServiceNow) requisition pipeline.

N = 468 = 30 retained + 438 generated

  * 30 retained  : every distinct profile published in V5 (20 case-study
                   profiles + 15 design-principle edge cases, 5 of which are
                   duplicates of case-study profiles). Retaining them keeps the
                   revised results backward-compatible with the submitted paper.
  * 438 generated: stratified across 16 strata = 4 experience tiers x 4 platform
                   skill levels, allocated by largest-remainder rounding of an
                   applicant-pool prior (Table below), then sampled
                   conditionally within each stratum.

Within a stratum:
  experience  ~ U(tier dominance interval)          -> 1 decimal
  skill       ~ U(term dominance interval)          -> 1 decimal
  qualification ~ Categorical(1..4), conditioned on experience tier
  communication, analytical ~ bivariate truncated normal on [1,4],
                   rho = 0.35, mean shifted upward with experience tier

"Dominance interval" = the sub-range of the universe of discourse on which the
intended linguistic term has the highest membership degree. Sampling there
(rather than at MF vertices) means the corpus exercises the membership
functions at non-vertex points, which is what makes the robustness and
sensitivity analyses meaningful.

Seed is fixed (SEED = 2026) so the corpus is exactly reproducible.
"""
import numpy as np
import pandas as pd

import fis as F

SEED = 2026
N_TOTAL = 468

# ---------------------------------------------------------------------------
# 1. Dominance intervals (derived analytically from the MF definitions)
# ---------------------------------------------------------------------------
EXP_INTERVAL = {
    "Fresher":   (0.0, 2.4),    # Fresher mu > Mid-Level mu below ~2.6
    "Mid-Level": (3.0, 6.9),    # Fresher mu = 0 above 3.0; Mid = Senior at 7.0
    "Senior":    (7.1, 10.9),   # Senior = Architect at 11.0
    "Architect": (11.1, 15.0),
}
SKILL_INTERVAL = {
    "Beginner":   (1.0, 1.4),   # Beginner = Developing at ~1.43
    "Developing": (1.5, 2.45),  # Developing = Proficient at 2.5
    "Proficient": (2.55, 3.5),  # Proficient = Expert at ~3.57
    "Expert":     (3.6, 4.0),
}

# ---------------------------------------------------------------------------
# 2. Applicant-pool prior
# ---------------------------------------------------------------------------
# Marginal over experience tier: a niche-platform pipeline is dominated by
# mid-level applicants; true architects are scarce.
EXP_MARGINAL = {"Fresher": 0.20, "Mid-Level": 0.38, "Senior": 0.28, "Architect": 0.14}

# Platform skill conditioned on tenure: platform depth accrues with tenure, and
# a Fresher claiming Expert platform maturity is near-implausible (DP-7) but is
# retained at low weight so the corpus still probes that corner.
SKILL_GIVEN_EXP = {
    "Fresher":   {"Beginner": 0.45, "Developing": 0.35, "Proficient": 0.18, "Expert": 0.02},
    "Mid-Level": {"Beginner": 0.15, "Developing": 0.30, "Proficient": 0.40, "Expert": 0.15},
    "Senior":    {"Beginner": 0.12, "Developing": 0.23, "Proficient": 0.42, "Expert": 0.23},
    "Architect": {"Beginner": 0.09, "Developing": 0.19, "Proficient": 0.42, "Expert": 0.30},
}

# Qualification conditioned on tenure (1=Diploma, 2=Bachelor, 3=Master, 4=PhD)
QUAL_GIVEN_EXP = {
    "Fresher":   [0.10, 0.62, 0.26, 0.02],
    "Mid-Level": [0.09, 0.60, 0.28, 0.03],
    "Senior":    [0.06, 0.55, 0.34, 0.05],
    "Architect": [0.04, 0.50, 0.39, 0.07],
}

# Mean of the (communication, analytical) pair by tenure, on the 1-4 scale.
# Centred on the scale midpoint (2.5) with a small tenure shift, i.e. the prior
# makes NO assumption that the applicant pool skews strong or weak. This matters:
# an outcome-driven soft-skill prior would let the corpus manufacture whatever
# Reject/Consider/Recommend balance the authors wanted.
SOFT_MEAN_GIVEN_EXP = {
    "Fresher":   (2.40, 2.40),
    "Mid-Level": (2.50, 2.50),
    "Senior":    (2.60, 2.60),
    "Architect": (2.65, 2.65),
}
SOFT_SD = 0.80
SOFT_RHO = 0.35   # communication and analytical are related but not redundant


# ---------------------------------------------------------------------------
# 3. Allocation
# ---------------------------------------------------------------------------
def allocate(n):
    """Largest-remainder allocation of n profiles across the 16 strata."""
    raw = {}
    for e, we in EXP_MARGINAL.items():
        for s, ws in SKILL_GIVEN_EXP[e].items():
            raw[(e, s)] = n * we * ws
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    short = n - sum(counts.values())
    order = sorted(raw, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True)
    for k in order[:short]:
        counts[k] += 1
    return counts


def sample_soft(rng, tier, size):
    """Bivariate truncated normal for (communication, analytical) on [1,4]."""
    mc, ma = SOFT_MEAN_GIVEN_EXP[tier]
    cov = np.array([[SOFT_SD ** 2, SOFT_RHO * SOFT_SD ** 2],
                    [SOFT_RHO * SOFT_SD ** 2, SOFT_SD ** 2]])
    out = np.empty((size, 2))
    filled = 0
    while filled < size:
        draw = rng.multivariate_normal([mc, ma], cov, size=size * 3)
        ok = draw[(draw[:, 0] >= 1.0) & (draw[:, 0] <= 4.0) &
                  (draw[:, 1] >= 1.0) & (draw[:, 1] <= 4.0)]
        take = min(len(ok), size - filled)
        out[filled:filled + take] = ok[:take]
        filled += take
    return np.round(out, 1)


# ---------------------------------------------------------------------------
# 4. Retained V5 profiles
# ---------------------------------------------------------------------------
V5_CASE_STUDY = [
    ("Fresh Graduate",              1,  2, 1.0, 2.0, 2.0),
    ("Fresher Poor Analytical",     1,  2, 1.5, 3.0, 1.0),
    ("Fresher Beginner Good Anal",  1,  2, 1.0, 1.0, 3.5),
    ("Mid Beginner Poor Comm",      5,  2, 1.0, 1.0, 2.5),
    ("Mid Developing Avg+Avg",      5,  2, 2.0, 2.0, 2.0),
    ("Mid Proficient Avg+Avg",      5,  2, 3.0, 2.0, 2.0),
    ("Mid Proficient Avg+Avg+MS",   5,  3, 3.0, 2.0, 2.0),
    ("Mid Proficient Good+Good",    5,  2, 3.0, 3.0, 3.0),
    ("Mid Expert Poor Comm",        5,  2, 4.0, 1.0, 3.0),
    ("Mid Expert Avg Comm",         5,  2, 4.0, 2.0, 3.0),
    ("Senior Beginner",             9,  2, 1.0, 3.0, 3.0),
    ("Senior Developing",           9,  2, 2.0, 3.0, 3.0),
    ("Senior Proficient Poor+Good", 9,  2, 3.0, 1.0, 3.0),
    ("Sr Prof Poor+Good+Master",    9,  3, 3.0, 1.0, 3.0),
    ("Senior Proficient Balanced",  9,  2, 3.0, 3.0, 3.0),
    ("Senior Expert Strong",        9,  2, 4.0, 3.5, 3.5),
    ("Architect Beginner Poor",    13,  2, 1.0, 1.0, 2.5),
    ("Architect Developing",       13,  2, 2.0, 3.0, 3.0),
    ("Architect Proficient",       13,  3, 3.0, 3.0, 3.0),
    ("Architect Expert Elite",     13,  4, 4.0, 4.0, 4.0),
]

V5_EDGE_CASES = [
    ("Poor Analytical gate (any profile)",  5, 2, 3.0, 3.0, 1.0, "DP-1"),
    ("Poor Analytical + Expert skill",      9, 3, 4.0, 4.0, 1.0, "DP-1"),
    ("Expert absorbs Poor Comm",            5, 2, 4.0, 1.0, 3.0, "DP-2"),
    ("Proficient absorbs Poor Comm",        9, 2, 3.0, 1.0, 3.0, "DP-2"),
    ("Beginner can't absorb Poor Comm",     5, 2, 1.0, 1.0, 3.0, "DP-2"),
    ("Fresher max = Consider (Proficient)", 1, 3, 3.0, 4.0, 4.0, "DP-3"),
    ("Fresher max = Consider (Developing)", 1, 4, 2.0, 4.0, 4.0, "DP-3"),
    ("Skill group modifies outcome",        5, 2, 2.0, 3.0, 3.0, "DP-4"),
    ("Same soft skills, Proficient -> Rec", 5, 2, 3.0, 3.0, 3.0, "DP-4"),
    ("Master boosts Consider -> Recommend", 5, 3, 3.0, 2.0, 2.0, "DP-5"),
    ("Analytical weight at Beginner level", 1, 2, 1.0, 2.0, 3.5, "DP-6"),
    ("Beginner never Recommend",            9, 3, 1.0, 4.0, 4.0, "DP-8"),
    ("Developing never Recommend",         13, 4, 2.0, 4.0, 4.0, "DP-8"),
    ("PhD booster at borderline",           5, 4, 3.0, 2.0, 2.0, "DP-5"),
    ("Architect Expert Elite",             13, 4, 4.0, 4.0, 4.0, "All"),
]

QUAL_LABEL = {1: "Diploma", 2: "Bachelor", 3: "Master", 4: "PhD"}


def dominant_term(mf_dict, value):
    degs = {t: float(f(np.array([value]))[0]) for t, f in mf_dict.items()}
    return max(degs, key=degs.get)


def build():
    rng = np.random.default_rng(SEED)
    rows = []

    # --- retained V5 profiles (deduplicated on the input vector) -----------
    seen = {}
    for name, e, q, sk, c, a in V5_CASE_STUDY:
        key = (float(e), int(q), float(sk), float(c), float(a))
        seen[key] = dict(archetype=name, source="V5_CaseStudy", validates_dp="")
    for desc, e, q, sk, c, a, dp in V5_EDGE_CASES:
        key = (float(e), int(q), float(sk), float(c), float(a))
        if key in seen:
            seen[key]["source"] = "V5_CaseStudy+EdgeCase"
            seen[key]["validates_dp"] = dp
        else:
            seen[key] = dict(archetype=desc, source="V5_EdgeCase", validates_dp=dp)

    for (e, q, sk, c, a), meta in seen.items():
        rows.append(dict(experience_years=e, qualification=q, skill=sk,
                         communication=c, analytical=a, stratum="(retained)", **meta))

    n_generated = N_TOTAL - len(rows)
    counts = allocate(n_generated)

    # --- generated profiles ------------------------------------------------
    for (tier, skill_term), k in counts.items():
        if k == 0:
            continue
        lo, hi = EXP_INTERVAL[tier]
        exp = np.round(rng.uniform(lo, hi, k), 1)
        slo, shi = SKILL_INTERVAL[skill_term]
        skill = np.round(rng.uniform(slo, shi, k), 1)
        qual = rng.choice([1, 2, 3, 4], size=k, p=QUAL_GIVEN_EXP[tier])
        soft = sample_soft(rng, tier, k)
        for i in range(k):
            rows.append(dict(
                experience_years=float(exp[i]),
                qualification=int(qual[i]),
                skill=float(skill[i]),
                communication=float(soft[i, 0]),
                analytical=float(soft[i, 1]),
                stratum=f"{tier} x {skill_term}",
                archetype=f"{tier} / {skill_term}",
                source="Generated",
                validates_dp="",
            ))

    df = pd.DataFrame(rows)

    # --- score every profile through the FIS -------------------------------
    recs = []
    for r in df.itertuples():
        res = F.evaluate_candidate(r.experience_years, r.qualification, r.skill,
                                   r.communication, r.analytical, verbose=False)
        active = res["active_rules"]
        recs.append(dict(
            fis_score=round(res["score"], 4),
            fis_decision=res["label"],
            n_active_rules=len(active),
            top_rule=active[0]["id"] if active else "",
            top_rule_group=active[0]["group"] if active else "",
            top_rule_strength=round(active[0]["strength"], 4) if active else 0.0,
        ))
    df = pd.concat([df, pd.DataFrame(recs)], axis=1)

    # --- linguistic labels --------------------------------------------------
    df["exp_term"] = [dominant_term(F.mf_exp, v) for v in df.experience_years]
    df["skill_term"] = [dominant_term(F.mf_skill, v) for v in df.skill]
    df["comm_term"] = [dominant_term(F.mf_comm, v) for v in df.communication]
    df["anal_term"] = [dominant_term(F.mf_anal, v) for v in df.analytical]
    df["qual_term"] = df.qualification.map(QUAL_LABEL)
    df.loc[df.stratum == "(retained)", "stratum"] = (
        df.loc[df.stratum == "(retained)"].exp_term + " x " +
        df.loc[df.stratum == "(retained)"].skill_term)

    # --- deterministic ordering + IDs --------------------------------------
    df["_src_order"] = df.source.map(
        {"V5_CaseStudy": 0, "V5_CaseStudy+EdgeCase": 0, "V5_EdgeCase": 1, "Generated": 2})
    df = df.sort_values(["_src_order", "exp_term", "skill_term", "fis_score"],
                        kind="mergesort").drop(columns="_src_order").reset_index(drop=True)
    df.insert(0, "profile_id", [f"P{i:03d}" for i in range(1, len(df) + 1)])

    # --- blind SME labelling subset ----------------------------------------
    # Class-balanced: 40 per FIS decision class (120 total), spread across strata
    # within each class. Balancing (rather than sampling proportionally) is
    # deliberate: REJECT is the minority class in the pool, and an unbalanced
    # sample would not support a stable per-class agreement statistic. Metrics
    # are therefore reported MACRO-averaged, with the pool-level class
    # distribution stated separately.
    per_class = 40
    picks = []
    for decision, grp in df.groupby("fis_decision", sort=False):
        n = min(per_class, len(grp))
        # spread within class across strata: order by stratum, take every k-th
        g = grp.sample(frac=1.0, random_state=SEED).sort_values("stratum", kind="mergesort")
        step = max(1, len(g) // n)
        picks.extend(g.iloc[::step].head(n).profile_id.tolist())
    df["label_sample"] = df.profile_id.isin(picks)

    # blank columns the SMEs fill in
    for col in ["expert_1", "expert_2", "expert_3", "expert_consensus", "sme_notes"]:
        df[col] = ""

    cols = ["profile_id", "source", "stratum", "archetype", "validates_dp",
            "experience_years", "qualification", "skill", "communication", "analytical",
            "exp_term", "qual_term", "skill_term", "comm_term", "anal_term",
            "fis_score", "fis_decision", "n_active_rules", "top_rule", "top_rule_group",
            "top_rule_strength", "label_sample",
            "expert_1", "expert_2", "expert_3", "expert_consensus", "sme_notes"]
    return df[cols], counts


if __name__ == "__main__":
    df, counts = build()
    df.to_csv("Profiles_468.csv", index=False)
    print(f"N = {len(df)}")
    print(df.source.value_counts().to_string())
    print(df.fis_decision.value_counts().to_string())
    print(f"labelling subset: {int(df.label_sample.sum())}")
