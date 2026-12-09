"""Interactive single-input classifier for the constructive-vs-destructive
criticism module.

Usage:
    python -m src.criticism.interactive

Type a post (Bangla / Banglish / English) and press Enter.  The script
prints the (target, direction, action) tuple and (if destructive) a
civil rewrite.  Type `quit` or press Ctrl-C to exit.
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from src.criticism.pipeline import get_pipeline


BANNER = """
=================================================================
 University Social Media Safeguard
 Constructive vs Destructive -- interactive demo
=================================================================
 Type any post (Bangla / Banglish / English).
 Type `quit` to exit.
"""


def _print_result(r) -> None:
    print()
    print(f"  target            : {r.target}"
          + (f"  (+ {', '.join(r.target_secondary)})" if r.target_secondary else ""))
    print(f"  direction         : {r.criticism_direction}")
    print(f"  is_criticism      : {r.is_criticism}")
    print(f"  category (v12)    : {r.category}  (conf={r.category_confidence:.2f})")
    print(f"  severity          : {r.severity_label}  (conf={r.severity_confidence:.2f})")
    print()
    print(f"  >>> ACTION: {r.action.upper()}")
    print(f"      reason  : {r.action_reason}")
    if r.rewrite_changed:
        print()
        print(f"      rewrite : {r.rewrite}")
    print(f"      latency : {r.latency_ms:.1f} ms")


def main() -> int:
    print(BANNER)
    print("Loading model + policy (one-time, ~5 s)...")
    p = get_pipeline()
    print("Ready.\n")
    while True:
        try:
            text = input("post> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            print("Bye.")
            return 0
        r = p.analyze(text)
        _print_result(r)
        print("-" * 64)


if __name__ == "__main__":
    raise SystemExit(main())
