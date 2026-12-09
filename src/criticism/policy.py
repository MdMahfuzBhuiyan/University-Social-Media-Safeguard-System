"""University policy -> action engine.

Reads `configs/policy.yaml` and resolves a (cat, sev, direction, target)
tuple to one of: allow, suggest_rewrite, warn_user, reduce_visibility,
hold_for_review, escalate.

The rule list is small (~15 rules) and intentionally human-readable.
The first rule whose `when` block matches wins.  Each rule can have:

    - category        : single class name, "any", or list
    - severity_le / _ge : numeric bounds on the S2-severity bucket
                          (0 = Acceptable, 1 = Harmful -- 0..1 in this
                          project because we collapsed to S2 binary)
    - target          : "person" | "institution" | "service" | "none" | "any"
    - criticism_direction : "constructive" | "destructive" | "sarcastic" |
                            "neutral" | "any"
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ACTIONS = {
    "allow",
    "suggest_rewrite",
    "warn_user",
    "reduce_visibility",
    "hold_for_review",
    "escalate",
}


@dataclass
class PolicyDecision:
    action: str
    reason: str
    rule: str  # index of the rule that fired

    def to_dict(self) -> dict:
        return {"action": self.action, "reason": self.reason, "rule": self.rule}


class Policy:
    def __init__(self, rules: list[dict]):
        self.rules = rules
        for i, r in enumerate(rules):
            assert r["action"] in ACTIONS, f"unknown action: {r['action']} in rule {i}"
            assert "when" in r, f"rule {i} missing 'when'"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Policy":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(data.get("actions", []))

    def _match(self, when: dict, ctx: dict) -> bool:
        # category
        cat = when.get("category", "any")
        if cat != "any":
            cats = cat if isinstance(cat, list) else [cat]
            if ctx.get("category") not in cats:
                return False
        # severity
        if "severity_le" in when and ctx.get("severity", 0) > when["severity_le"]:
            return False
        if "severity_ge" in when and ctx.get("severity", 0) < when["severity_ge"]:
            return False
        # target
        tgt = when.get("target", "any")
        if tgt != "any" and ctx.get("target") != tgt:
            return False
        # criticism direction
        d = when.get("criticism_direction", "any")
        if d != "any" and ctx.get("criticism_direction") != d:
            return False
        return True

    def decide(self, ctx: dict) -> PolicyDecision:
        for i, r in enumerate(self.rules):
            if self._match(r["when"], ctx):
                return PolicyDecision(
                    action=r["action"], reason=r.get("reason", ""), rule=f"rule[{i}]"
                )
        # fallback (should never happen if the yaml has a default rule)
        return PolicyDecision(action="allow", reason="no rule matched", rule="default")
