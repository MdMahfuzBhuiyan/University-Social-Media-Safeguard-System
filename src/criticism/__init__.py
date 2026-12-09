"""Public package init."""
from .direction import CriticismSignal, detect as detect_direction
from .lexicons import (
    CONSTRUCTIVE_CUES,
    DESTRUCTIVE_INSULTS_BN,
    DESTRUCTIVE_INSULTS_BANGLISH,
    DESTRUCTIVE_INSULTS_EN,
    OVERBROAD_VERDICTS,
    PERSONAL_ATTACK_IMPERATIVES,
    RUMOR_MARKERS,
    SARCASM_MARKERS,
    UNFOUNDED_ACCUSATIONS,
)
from .policy import ACTIONS, Policy, PolicyDecision
from .rewriter import RewriteResult, llm_rewrite, rule_rewrite
from .target import TargetSignal, detect as detect_target

__all__ = [
    "CriticismSignal",
    "detect_direction",
    "TargetSignal",
    "detect_target",
    "Policy",
    "PolicyDecision",
    "ACTIONS",
    "RuleRewrite",  # not exposed, but a forward-compat
    "rule_rewrite",
    "llm_rewrite",
    "RewriteResult",
    "CONSTRUCTIVE_CUES",
    "DESTRUCTIVE_INSULTS_BN",
    "DESTRUCTIVE_INSULTS_BANGLISH",
    "DESTRUCTIVE_INSULTS_EN",
    "OVERBROAD_VERDICTS",
    "PERSONAL_ATTACK_IMPERATIVES",
    "RUMOR_MARKERS",
    "SARCASM_MARKERS",
    "UNFOUNDED_ACCUSATIONS",
]
