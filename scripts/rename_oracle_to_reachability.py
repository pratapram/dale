"""One-off rename: "oracle" -> "reachability search" across the DABench eval.

Run:  uv run python -m scripts.rename_oracle_to_reachability

In software testing an *oracle* is the component that supplies the correct
answer. The DABench labels already do that; this instrument supplies a *route*
to an answer that is already known. The borrowed word promised something the
code does not do, and every explanation of it needed a paragraph of setup, so it
was renamed to what it does.

**Nothing about the instrument changed.** The search space, the relevance gate,
the permutation null and the reachable/deliverable distinction are all
identical. Results produced before the rename remain valid and comparable; only
the vocabulary moved.

Replacements are an ordered, explicit list rather than a regex sweep, because
`oracle` appears in prose, in identifiers, in a CLI flag and in printed output,
and each needs a different replacement. The script prints what it changed and is
idempotent.
"""

from __future__ import annotations

from pathlib import Path

#: Order matters: longer and more specific patterns first, so that a general
#: prose replacement cannot corrupt an import path or a flag name.
REPLACEMENTS: list[tuple[str, str]] = [
    # Module and CLI identifiers
    ("eval.dabench.run_oracle", "eval.dabench.run_reachability"),
    ("eval.dabench.oracle", "eval.dabench.reachability"),
    ("eval/dabench/oracle.py", "eval/dabench/reachability.py"),
    ("eval/dabench/run_oracle.py", "eval/dabench/run_reachability.py"),
    ("run_oracle", "run_reachability"),
    # The CLI flag and the variable it lands in
    ('"--oracle"', '"--reachability"'),
    ("args.oracle", "args.reachability"),
    ("--oracle ", "--reachability "),
    # Printed headings
    ("ORACLE CEILING", "REACHABILITY SEARCH"),
    ("ORACLE (model-free proof)  x  LIVE AGENT", "REACHABILITY SEARCH (model-free)  x  LIVE AGENT"),
    ("oracle: reachable", "proved reachable"),
    ("oracle: not proven", "not proven"),
    ("the oracle PROVED possible", "the search PROVED possible"),
    ("Agent solved what the oracle could not prove", "Agent solved what the search could not prove"),
    ("Oracle proved it, agent answered wrong", "Search proved it, agent answered wrong"),
    # Prose
    ("the model-free oracle", "the model-free reachability search"),
    ("The oracle never enumerates", "The search never enumerates"),
    ("the oracle's search", "the search"),
    ("the oracle searched", "the search covered"),
    ("what the oracle", "what the search"),
    ("the oracle had proved", "the search had proved"),
    ("the oracle needs", "the search needs"),
    ("the oracle's own false positives", "the search's own false positives"),
    ("the oracle", "the reachability search"),
    ("Oracle", "Reachability search"),
    ("oracle", "reachability search"),
]

TARGETS = [
    "eval/dabench/run_reachability.py",
    "eval/dabench/run_crosscheck.py",
    "eval/dabench/run_report.py",
    "eval/dabench/tables.py",
    "eval/dabench/run_compare.py",
    "eval/dabench/strict.py",
    "docs/superpowers/specs/2026-09-04-dabench-output-contract-arms.md",
]


def main() -> int:
    for name in TARGETS:
        path = Path(name)
        if not path.exists():
            print(f"skipping {path}: not found")
            continue
        original = path.read_text(encoding="utf-8")
        text = original
        for old, new in REPLACEMENTS:
            text = text.replace(old, new)
        if text == original:
            print(f"{path}: unchanged")
            continue
        changed = sum(1 for a, b in zip(original.splitlines(), text.splitlines()) if a != b)
        path.write_text(text, encoding="utf-8")
        print(f"{path}: {changed} line(s) changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
