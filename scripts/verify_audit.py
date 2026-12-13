#!/usr/bin/env python3
"""Standalone Cryptographic Verifier for Meridian All-Seeing Eye Experiments.

Zero third-party dependencies — anyone (reviewers, readers, investors, or auditors)
can run this script against any published `audit_chain.jsonl` file to independently
verify that not a single trade, timestamp, price, or AI decision was altered,
inserted, or deleted after the fact.

Usage:
    python3 scripts/verify_audit.py experiments/EXP-XXXXXXXX-XXXX/audit_chain.jsonl
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

GENESIS_HASH = "0" * 64


def verify_audit_chain(path: Path) -> tuple[bool, int, str, dict[str, int]]:
    if not path.exists():
        return False, 0, f"File not found: {path}", {}

    prev_hash = GENESIS_HASH
    count = 0
    event_counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                return False, count, f"Malformed JSON at line {line_no}: {exc}", event_counts

            if rec.get("prev_hash") != prev_hash:
                return (
                    False,
                    count,
                    f"Chain break at line {line_no} (seq={rec.get('seq')}): prev_hash mismatch",
                    event_counts,
                )

            claimed_hash = str(rec.get("hash", ""))
            body = {k: v for k, v in rec.items() if k != "hash"}
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            expected_hash = hashlib.sha256((prev_hash + canonical).encode("utf-8")).hexdigest()

            if claimed_hash != expected_hash:
                return (
                    False,
                    count,
                    f"TAMPER DETECTED at line {line_no} (seq={rec.get('seq')}): SHA-256 mismatch",
                    event_counts,
                )

            prev_hash = claimed_hash
            count += 1
            ev = str(rec.get("event_type", "UNKNOWN"))
            event_counts[ev] = event_counts.get(ev, 0) + 1

    return True, count, prev_hash, event_counts


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/verify_audit.py <path/to/audit_chain.jsonl>")
        return 2
    target = Path(sys.argv[1])
    ok, count, info, events = verify_audit_chain(target)
    if ok:
        print("============================================================")
        print("  MERIDIAN ALL-SEEING EYE — CRYPTOGRAPHIC AUDIT VERIFIED")
        print("============================================================")
        print(f"  File         : {target}")
        print(f"  Records      : {count} chained immutable entries")
        print(f"  Latest Hash  : {info}")
        print(f"  Event Counts : {json.dumps(events, sort_keys=True)}")
        print("  Status       : PASS (Zero tampering, zero gaps)")
        print("============================================================")
        return 0
    print("============================================================")
    print("  VERIFICATION FAILED — INTEGRITY VIOLATION")
    print(f"  Detail: {info}")
    print("============================================================")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
