#!/usr/bin/env python3
"""MANUAL LIVE SMOKE TEST — CONSUMES ADAPTION CREDITS. DO NOT RUN IN CI/TESTS.

Usage (Windows PowerShell, explicit user execution only):
    $env:FIRELINE_ADAPTION_ENABLED = "true"
    $env:ADAPTION_API_KEY = "<your-key>"
    $env:ADAPTION_MODEL_ID = "stack/fireline-ops-analyst"
    .\.venv\Scripts\python.exe scripts/manual_adaption_smoke_test.py --confirm-spend-credits
"""
from __future__ import annotations

import argparse
import json
import sys

from fireline.analyst import AdaptionSettings, OpsAnalystService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-spend-credits",
        action="store_true",
        help="Required safety flag acknowledging one live Adaption API call.",
    )
    parser.add_argument("--scenario", default="CAL01", choices=("CAL01", "BLIND01", "BLIND02"))
    parser.add_argument("--checkpoint", type=int, default=18, choices=(18, 30, 42, 54, 66))
    parser.add_argument(
        "--question",
        default="Why is this forecast PRIOR_ONLY and what evidence is missing?",
    )
    args = parser.parse_args(argv)
    if not args.confirm_spend_credits:
        print("ABORTED: pass --confirm-spend-credits to perform one live Adaption call.", file=sys.stderr)
        return 2

    service = OpsAnalystService(AdaptionSettings.from_env())
    status = service.get_status()
    print("Status:", json.dumps(status, indent=2))
    if not status["available"]:
        return 1

    code, body = service.analyze({
        "scenario_id": args.scenario,
        "checkpoint_step": args.checkpoint,
        "question": args.question,
    })
    print(f"HTTP {code}:")
    print(json.dumps(body, indent=2))
    return 0 if code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
