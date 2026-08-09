"""Mamdani fuzzy inference engine for niche technology professional hiring.

Implements the system described in "A Fuzzy Logic-based Decision Support
Framework for Niche Technology Professional Hiring: A ServiceNow Case Study".

Five inputs -> 82 IF-THEN rules -> centroid defuzzification -> score in [0, 1].
Decision cutoffs are 0.475 and 0.70 (derived in Section VI-D of the paper):

    score < 0.475            REJECT
    0.475 <= score < 0.70    CONSIDER
    score >= 0.70            RECOMMEND

Operators: AND = min, OR = max, implication = min-clipping, aggregation = max,
defuzzification = centroid. Nothing here is fitted to data; every parameter is
a stated design choice.
"""
import numpy as np

from .rules import RULES as rules
def trimf(x, params):
    """Triangular membership function.
    params = [a, b, c] where a < b < c
    Returns membership degree in [0, 1].
    """
    a, b, c = params
    return np.maximum(0, np.minimum((x - a) / (b - a + 1e-10), (c - x) / (c - b + 1e-10)))

def trapmf(x, params):
    """Trapezoidal membership function.
    params = [a, b, c, d] where a < b <= c < d
    Returns membership degree in [0, 1].
    """
    a, b, c, d = params
    return np.maximum(0, np.minimum(
        np.minimum((x - a) / (b - a + 1e-10), 1),
        (d - x) / (d - c + 1e-10)
    ))

def gaussmf(x, mean, sigma):
    """Gaussian membership function.
    Returns membership degree in [0, 1].
    """
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)

# ── Universe of Discourse ──────────────────────────────────
x_exp   = np.linspace(0, 15, 300)    # Total IT Experience (years)
x_qual  = np.linspace(0.5, 4.5, 300) # Qualification (1-4 scale)
x_skill = np.linspace(0.5, 4.5, 300) # Platform Skill Maturity
x_comm  = np.linspace(0.5, 4.5, 300) # Communication Skills
x_anal  = np.linspace(0.5, 4.5, 300) # Analytical & Problem Solving
x_out   = np.linspace(0, 1, 500)     # Hiring Decision output

# ── Input MFs: Total IT Experience ────────────────────────
mf_exp = {
    'Fresher':   lambda x: trapmf(x, [-2, 0, 1, 3]),
    'Mid-Level': lambda x: trimf(x, [2, 5, 8]),
    'Senior':    lambda x: trimf(x, [6, 9, 12]),
    'Architect': lambda x: trapmf(x, [10, 13, 15, 17])
}

# ── Input MFs: Qualification ──────────────────────────────
mf_qual = {
    'Diploma':   lambda x: trapmf(x, [0.5, 0.5, 1, 1.75]),
    'Bachelor':  lambda x: trimf(x, [1, 2, 3]),
    'Master':    lambda x: trimf(x, [2, 3, 4]),
    'PhD':       lambda x: trapmf(x, [3.25, 4, 4.5, 4.5])
}

# ── Input MFs: Platform Skill Maturity ────────────────────
mf_skill = {
    'Beginner':   lambda x: trapmf(x, [0.5, 0.5, 1, 1.75]),
    'Developing': lambda x: trimf(x, [1, 2, 3]),
    'Proficient': lambda x: trimf(x, [2, 3, 4]),
    'Expert':     lambda x: trapmf(x, [3.25, 4, 4.5, 4.5])
}

# ── Input MFs: Communication Skills ──────────────────────
mf_comm = {
    'Poor':      lambda x: trapmf(x, [0.5, 0.5, 1, 1.75]),
    'Average':   lambda x: trimf(x, [1, 2, 3]),
    'Good':      lambda x: trimf(x, [2, 3, 4]),
    'Excellent': lambda x: trapmf(x, [3.25, 4, 4.5, 4.5])
}

# ── Input MFs: Analytical & Problem Solving ───────────────
mf_anal = {
    'Poor':      lambda x: trapmf(x, [0.5, 0.5, 1, 1.75]),
    'Average':   lambda x: trimf(x, [1, 2, 3]),
    'Good':      lambda x: trimf(x, [2, 3, 4]),
    'Excellent': lambda x: trapmf(x, [3.25, 4, 4.5, 4.5])
}

# ── Output MFs: Hiring Decision ──────────────────────────
mf_decision = {
    'Reject':    lambda x: gaussmf(x, 0.0, 0.17),
    'Consider':  lambda x: gaussmf(x, 0.5, 0.17),
    'Recommend': lambda x: gaussmf(x, 1.0, 0.17)
}

def fuzzify(crisp_inputs):
    """
    Fuzzify all 5 crisp inputs into membership degrees.

    Parameters:
        crisp_inputs: dict with keys 'experience', 'qualification', 'skill',
                      'communication', 'analytical'

    Returns:
        dict of dicts: {variable: {term: membership_degree}}
    """
    exp_val  = crisp_inputs['experience']
    qual_val = crisp_inputs['qualification']
    sk_val   = crisp_inputs['skill']
    comm_val = crisp_inputs['communication']
    anal_val = crisp_inputs['analytical']

    fuzzy = {
        'experience': {name: float(func(np.array([exp_val]))[0]) for name, func in mf_exp.items()},
        'qualification': {name: float(func(np.array([qual_val]))[0]) for name, func in mf_qual.items()},
        'skill': {name: float(func(np.array([sk_val]))[0]) for name, func in mf_skill.items()},
        'communication': {name: float(func(np.array([comm_val]))[0]) for name, func in mf_comm.items()},
        'analytical': {name: float(func(np.array([anal_val]))[0]) for name, func in mf_anal.items()}
    }
    return fuzzy

# ══════════════════════════════════════════════════════════
def evaluate_rules(fuzzy_vals):
    """
    Evaluate all 82 rules and return firing strengths.

    Parameters:
        fuzzy_vals: dict from fuzzify() function

    Returns:
        list of (rule_id, group, firing_strength, decision) tuples
    """
    var_map = {
        'exp': 'experience',
        'qual': 'qualification',
        'skill': 'skill',
        'comm': 'communication',
        'anal': 'analytical'
    }

    fired_rules = []

    for rule in rules:
        # Compute firing strength via AND (min) of all conditions
        strengths = []

        for cond_key in ['exp', 'qual', 'skill', 'comm', 'anal']:
            if cond_key not in rule:
                continue

            terms = rule[cond_key]
            var_name = var_map[cond_key]

            # OR (max) across multiple terms for same variable
            term_degrees = [fuzzy_vals[var_name].get(t, 0.0) for t in terms]
            strengths.append(max(term_degrees))

        # AND (min) across all conditions
        firing_strength = min(strengths) if strengths else 0.0

        fired_rules.append({
            'id': rule['id'],
            'group': rule['group'],
            'strength': firing_strength,
            'decision': rule['decision']
        })

    return fired_rules


def aggregate_and_defuzzify(fired_rules):
    """
    Mamdani inference: implication (min-clip), aggregation (max),
    centroid defuzzification.

    Returns:
        crisp_output: float (0-1)
        aggregated_mf: array (for visualization)
        decision_label: str
    """
    aggregated = np.zeros_like(x_out)

    for rule in fired_rules:
        if rule['strength'] > 0.001:
            # Implication: clip output MF at firing strength
            output_mf = mf_decision[rule['decision']](x_out)
            clipped = np.minimum(output_mf, rule['strength'])
            # Aggregation: max
            aggregated = np.maximum(aggregated, clipped)

    # Defuzzification: Centroid (Center of Gravity)
    if np.sum(aggregated) < 1e-10:
        crisp_output = 0.5  # Default if no rules fire
    else:
        crisp_output = np.sum(x_out * aggregated) / np.sum(aggregated)

    # Classify
    if crisp_output < 0.40:
        label = 'REJECT'
    elif crisp_output < 0.60:
        label = 'CONSIDER'
    else:
        label = 'RECOMMEND'

    return crisp_output, aggregated, label


def evaluate_candidate(experience, qualification, skill, communication, analytical, verbose=False):
    """
    Complete FIS pipeline for a single candidate.

    Returns:
        dict with score, label, fired_rules, fuzzy_values
    """
    inputs = {
        'experience': experience,
        'qualification': qualification,
        'skill': skill,
        'communication': communication,
        'analytical': analytical
    }

    # Step 1: Fuzzify
    fuzzy = fuzzify(inputs)

    # Step 2: Evaluate rules
    fired = evaluate_rules(fuzzy)

    # Step 3: Aggregate & defuzzify
    score, agg_mf, label = aggregate_and_defuzzify(fired)

    # Active rules (strength > 0)
    active = [r for r in fired if r['strength'] > 0.001]
    active.sort(key=lambda r: r['strength'], reverse=True)

    if verbose:
        print(f"  Score: {score:.4f} → {label}")
        print(f"  Active rules: {len(active)} of {len(fired)}")
        if active:
            top3 = active[:3]
            for r in top3:
                print(f"    {r['id']:4s} ({r['group']:20s}) → {r['decision']:9s}  strength={r['strength']:.4f}")

    return {
        'score': score,
        'label': label,
        'active_rules': active,
        'fuzzy': fuzzy,
        'aggregated_mf': agg_mf
    }


REJECT_CUTOFF, RECOMMEND_CUTOFF = 0.475, 0.70


def decision_label(score):
    """Map a defuzzified score to its decision band."""
    if score < REJECT_CUTOFF:
        return "REJECT"
    if score < RECOMMEND_CUTOFF:
        return "CONSIDER"
    return "RECOMMEND"


def score(experience, qualification, skill, communication, analytical):
    """Convenience wrapper: return just the defuzzified score."""
    return evaluate_candidate(experience, qualification, skill,
                              communication, analytical)["score"]
