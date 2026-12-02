"""CLI: the strict arm against the loose arm, on identical tasks.

Run:  uv run --extra agent python -m eval.dabench.run_compare \
        --strict notes/paper/benchmarks/infiagent_dabench/runs/strict_sample30.json \
        --loose  notes/paper/benchmarks/infiagent_dabench/runs/dale_full_terra.json

Costs nothing.

The two arms differ in exactly one thing, and it is the thing worth measuring.
The loose arm (`run_dabench.py`) replaces the paragraph in
`src/dale/agent/prompt.py` that says the final output must point at the result
and never restate it, and gives the model typed string fields to write values
into. The strict arm (`run_strict.py`) leaves `build_agent` alone, so
`output_type` stays `DaleResult`, the model must point at a handle, and the
answer is read host-side out of the registry.

So the gap between them is not noise and not difficulty. It is the share of
DALE's benchmark performance that depends on the model being allowed to state a
value rather than point at one — which is the guarantee the design is built to
provide, measured rather than asserted.

Comparison is restricted to the tasks present in both files, and the tasks are
listed, so a small strict sample can be compared against a full loose run
without quietly comparing different task sets.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.run_compare")
    parser.add_argument("--strict", required=True, type=Path)
    parser.add_argument("--loose", required=True, type=Path)
    parser.add_argument("--show", type=int, default=20)
    args = parser.parse_args()

    strict = _by_task(json.loads(args.strict.read_text()))
    loose = _by_task(json.loads(args.loose.read_text()))
    shared = sorted(set(strict) & set(loose))

    if not shared:
        raise SystemExit("no tasks appear in both files")

    print(f"Comparing {len(shared)} task(s) present in both arms.\n")
    print("=" * 70)
    print("STRICT (real DaleResult contract)  vs  LOOSE (model may state values)")
    print("=" * 70)

    strict_counts = collections.Counter(_verdict(strict[t]) for t in shared)
    loose_counts = collections.Counter(_verdict(loose[t]) for t in shared)

    print(f"\n{'outcome':<22}{'strict':>10}{'loose':>10}")
    for outcome in sorted(set(strict_counts) | set(loose_counts)):
        print(f"{outcome:<22}{strict_counts.get(outcome, 0):>10}{loose_counts.get(outcome, 0):>10}")

    s_ok = strict_counts.get("correct", 0)
    l_ok = loose_counts.get("correct", 0)
    total = len(shared)
    print(f"\ncorrect: strict {s_ok}/{total} ({s_ok / total:.1%})   loose {l_ok}/{total} ({l_ok / total:.1%})")
    print(
        f"gap: {l_ok - s_ok} task(s) — answers the loose arm produced that the real "
        "output contract cannot carry"
    )

    # The crossover cell: solved when allowed to state a value, not solved when
    # required to point at one. This is the population the whole comparison is
    # about, so it is listed rather than summarized.
    crossover = [t for t in shared if _verdict(loose[t]) == "correct" and _verdict(strict[t]) != "correct"]
    reverse = [t for t in shared if _verdict(strict[t]) == "correct" and _verdict(loose[t]) != "correct"]

    print(f"\nLoose solved, strict did not: {len(crossover)}")
    for task_id in crossover[: args.show]:
        loose_run, strict_run = loose[task_id], strict[task_id]
        computed = loose_run.get("model_computed_fields", 0)
        print(
            f"  task {task_id:<5} fields={loose_run.get('answer_field_count') or len(loose_run.get('expected', {})):<2} "
            f"strict={_verdict(strict_run):<10} "
            f"strict_ops={strict_run.get('operation_calls', 0):<3} "
            f"model_computed_fields={computed}"
        )
    if len(crossover) > args.show:
        print(f"  ... +{len(crossover) - args.show} more")

    if reverse:
        print(f"\nStrict solved, loose did not: {len(reverse)}  {reverse[: args.show]}")

    # Work done then thrown away. A decline after several operation calls is a
    # different thing from a decline on sight: the pipeline ran and the contract
    # could not carry its result.
    worked_then_declined = [
        t
        for t in shared
        if _verdict(strict[t]) == "declined" and strict[t].get("operation_calls", 0) >= 2
    ]
    print(f"\nStrict declined AFTER doing work (>=2 operation calls): {len(worked_then_declined)}")
    for task_id in worked_then_declined[: args.show]:
        print(f"  task {task_id:<5} {strict[task_id]['operation_calls']} op calls before declining")

    # Multi-field answers, which the single-pointer contract cannot express
    # when the values are computed scalars.
    multi = [t for t in shared if _fields(loose[t]) > 1]
    single = [t for t in shared if _fields(loose[t]) == 1]
    print("\nby answer-field count (strict arm)")
    for label, group in (("one field", single), ("several fields", multi)):
        if group:
            ok = sum(1 for t in group if _verdict(strict[t]) == "correct")
            print(f"  {label:<16} {ok}/{len(group)} correct ({ok / len(group):.0%})")


def _by_task(records: list[dict]) -> dict[int, dict]:
    """First trial per task. Comparing arms needs one verdict each, and taking
    the first trial rather than the best avoids letting a lucky repeat stand in
    for typical behaviour."""
    out: dict[int, dict] = {}
    for record in records:
        out.setdefault(record["task_id"], record)
    return out


def _verdict(record: dict) -> str:
    outcome = record.get("outcome", "?")
    return "correct" if outcome == "correct" else outcome


def _fields(record: dict) -> int:
    return record.get("answer_field_count") or len(record.get("expected", {})) or 1


if __name__ == "__main__":
    main()
