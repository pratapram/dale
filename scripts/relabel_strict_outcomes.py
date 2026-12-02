"""One-off migration: rename the strict arm's grading vocabulary in place.

Run:  uv run python -m scripts.relabel_strict_outcomes \
        notes/paper/benchmarks/infiagent_dabench/runs/strict_full_terra.json

The strict arm originally scored answers under three numbered tiers. T3 accepted
a value found by searching the fields of a single-record handle, which is the
grader identifying the answer rather than the model, so it was dropped; and the
numbering was replaced with names that say what they mean.

  T1-named-field          -> named-field
  T2-size-as-count        -> row-count
  T3-single-record-field  -> (no longer a delivery route)
  outcome correct-T3-only -> outcome unlabelled-answer

**Why a relabel rather than a re-run.** The rules for the two surviving routes
are byte-identical before and after; the only change is that T3 no longer
confers correctness. Under the old code a task whose fields were satisfied only
via T3 was already labelled `correct-T3-only` and already excluded from the
headline, so the mapping above is exact rather than an approximation. Re-running
257 tasks to reproduce labels that can be derived with certainty would spend
money to learn nothing.

The file is rewritten via a scratch file and an atomic replace, and the script
is idempotent: running it twice changes nothing the second time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROUTE_RENAMES = {
    "T1-named-field": "named-field",
    "T2-size-as-count": "row-count",
}
#: Dropped entirely — it was never a way for the model to deliver an answer.
DROPPED_ROUTE = "T3-single-record-field"


def migrate(path: Path) -> dict[str, int]:
    records = json.loads(path.read_text())
    counts = {"outcomes_renamed": 0, "routes_renamed": 0, "routes_dropped": 0}

    for record in records:
        if record.get("outcome") == "correct-T3-only":
            record["outcome"] = "unlabelled-answer"
            counts["outcomes_renamed"] += 1

        tiers = record.get("tiers") or []
        kept: list[str] = []
        for tier in tiers:
            if tier == DROPPED_ROUTE:
                counts["routes_dropped"] += 1
                continue
            if tier in ROUTE_RENAMES:
                counts["routes_renamed"] += 1
                kept.append(ROUTE_RENAMES[tier])
            else:
                kept.append(tier)
        record["tiers"] = kept

        for field in record.get("fields") or []:
            tier = field.pop("tier", None) if "tier" in field else field.get("route")
            if tier == DROPPED_ROUTE:
                # The value was present but unnamed: preserve it under the
                # field that now records exactly that, rather than losing it.
                field["route"] = None
                field.setdefault("unlabelled", field.get("found"))
                field["found"] = None
            elif tier in ROUTE_RENAMES:
                field["route"] = ROUTE_RENAMES[tier]
            else:
                field["route"] = tier
            field.setdefault("unlabelled", None)

    scratch = path.with_suffix(path.suffix + ".partial")
    scratch.write_text(json.dumps(records, indent=2), encoding="utf-8")
    scratch.replace(path)
    return counts


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 1
    for name in sys.argv[1:]:
        path = Path(name)
        if not path.exists():
            print(f"skipping {path}: not found", file=sys.stderr)
            continue
        counts = migrate(path)
        print(
            f"{path}: {counts['outcomes_renamed']} outcome(s) -> unlabelled-answer, "
            f"{counts['routes_renamed']} route(s) renamed, "
            f"{counts['routes_dropped']} T3 route(s) dropped"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
