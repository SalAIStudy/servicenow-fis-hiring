"""Mamdani FIS for niche technology professional hiring."""
from .engine import (REJECT_CUTOFF, RECOMMEND_CUTOFF, decision_label,
                     evaluate_candidate, fuzzify, score)
from .rules import RULES

__all__ = ["RULES", "evaluate_candidate", "score", "decision_label", "fuzzify",
           "REJECT_CUTOFF", "RECOMMEND_CUTOFF"]
__version__ = "1.0.0"
