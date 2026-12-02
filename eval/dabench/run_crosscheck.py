"""CLI: cross-check the live DALE run against the model-free reachability search.

Run:  uv run --extra agent python -m eval.dabench.run_crosscheck \
        --reachability notes/paper/benchmarks/infiagent_dabench/reports/reachability_gated.json \
        --run    notes/paper/benchmarks/infiagent_dabench/runs/dale_full_terra.json

Costs nothing; both inputs already exist.

Two instruments measured the same 257 tasks. The reachability search searched operation
sequences with no model involved and proved which answers the catalog can
produce. The live run asked the agent, which either answered or declined. Where
they disagree is where the information is:

  reachability search reachable + agent declined  -> the agent gave up on solvable work
  reachability search silent    + agent correct   -> a route the search never tried,
                                        so the coverage floor rises
  reachability search reachable + agent wrong     -> a model failure, not a catalog limit

None of those three is visible from either instrument alone, which is the
reason for running both.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.run_crosscheck")
    parser.add_argument("--reachability", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--show", type=int, default=12, help="task ids to list per cell")
    args = parser.parse_args()

    reach = {t["task_id"]: t for t in json.loads(args.reachability.read_text())["tasks"]}
    run = {r["task_id"]: r for r in json.loads(args.run.read_text())}

    shared = sorted(set(reach) & set(run))
    print(f"Cross-checking {len(shared)} tasks.\n")

    cells: dict[tuple[bool, str], list[int]] = collections.defaultdict(list)
    for task_id in shared:
        reachable = reach[task_id]["reachable"]
        outcome = run[task_id]["outcome"]
        cells[(reachable, outcome)].append(task_id)

    print("=" * 68)
    print("REACHABILITY SEARCH (model-free)  x  LIVE AGENT")
    print("=" * 68)
    header = f"\n{'':<22}{'correct':>10}{'wrong':>10}{'declined':>10}{'other':>10}"
    print(header)
    for reachable, label in ((True, "proved reachable"), (False, "not proven")):
        row = [
            len(cells[(reachable, "correct")]),
            len(cells[(reachable, "wrong")]),
            len(cells[(reachable, "declined")]),
            sum(
                len(ids)
                for (r, outcome), ids in cells.items()
                if r == reachable and outcome not in {"correct", "wrong", "declined"}
            ),
        ]
        print(f"{label:<22}{row[0]:>10}{row[1]:>10}{row[2]:>10}{row[3]:>10}")

    print("\n" + "-" * 68)
    # Splitting this cell is not cosmetic. An earlier version glossed every
    # "reachable but declined" task as the agent giving up, which was wrong:
    # #0 is reachable (describe gives the mean) and NOT deliverable (a mean is
    # in no handle), so declining it is the correct behaviour under the real
    # output contract. Only the deliverable ones are agent failures.
    declined_reachable = cells[(True, "declined")]
    deliverable_declined = [t for t in declined_reachable if reach[t].get("deliverable")]
    contract_declined = [t for t in declined_reachable if not reach[t].get("deliverable")]

    _cell(
        "Agent declined work it could actually have DELIVERED",
        deliverable_declined,
        args.show,
        "The value is a handle's row count or a named field, so the contract "
        "could have carried it. These are genuine agent failures.",
    )
    _cell(
        "Agent declined work that is computable but NOT deliverable",
        contract_declined,
        args.show,
        "The catalog can compute the value but it lives only in a describe tool "
        "return, which is in no handle. Declining is correct here; this is the "
        "output contract, not the agent.",
    )
    _cell(
        "Agent solved what the search could not prove",
        cells[(False, "correct")],
        args.show,
        "The search never enumerates compute_field chains, so these are real "
        "routes it could not see. The coverage floor rises by this many.",
    )
    _cell(
        "Search proved it, agent answered wrong",
        cells[(True, "wrong")],
        args.show,
        "A route existed and the agent took a different, wrong one.",
    )

    # Cost of declining. A closed action space that spends heavily before
    # reporting it cannot do something is paying for the discovery, and that
    # price belongs in the cost table rather than only in the accuracy table.
    declined = [r for r in run.values() if r["outcome"] == "declined"]
    answered = [r for r in run.values() if r["outcome"] in {"correct", "wrong"}]
    print("\n" + "-" * 68)
    print("COST OF FINDING OUT IT CANNOT BE DONE\n")
    for label, group in (("declined", declined), ("attempted", answered)):
        if not group:
            continue
        tokens = sum(r["input_tokens"] for r in group) / len(group)
        calls = sum(r["operation_calls"] for r in group) / len(group)
        print(f"  {label:<12} {len(group):>4} tasks, {tokens:>8,.0f} input tokens, {calls:>4.1f} op calls each")
    if declined:
        worst = sorted(declined, key=lambda r: -r["operation_calls"])[:5]
        print("\n  most work before declining:")
        for r in worst:
            print(f"    task {r['task_id']:<5} {r['operation_calls']:>3} op calls, {r['input_tokens']:,} in")

    # Where the answer came from, split by whether the search had proved a
    # pure-operation route existed.
    correct = [r for r in run.values() if r["outcome"] == "correct"]
    # The strict arm has no channel for the model to state a value, so it
    # records no leak field and there is nothing here to split.
    leaked = [r for r in correct if r.get("model_computed_fields", 0) > 0]
    print("\n" + "-" * 68)
    print("WHERE CORRECT ANSWERS CAME FROM\n")
    print(f"  operations produced it     {len(correct) - len(leaked):>3}/{len(correct)}")
    print(f"  model did the arithmetic   {len(leaked):>3}/{len(correct)}")
    total = len(run)
    print(
        f"\n  answered entirely within the closed action space: "
        f"{len(correct) - len(leaked)}/{total} ({(len(correct) - len(leaked)) / total:.1%})"
    )

    by_concept: dict[str, list[int]] = collections.defaultdict(list)
    for r in run.values():
        for concept in r["concepts"]:
            by_concept[concept].append(1 if r["outcome"] == "correct" else 0)
    print("\n" + "-" * 68)
    print("ACCURACY BY CONCEPT\n")
    for concept, marks in sorted(by_concept.items(), key=lambda kv: -len(kv[1])):
        hits = sum(marks)
        print(f"  {concept:<34} {hits:>3}/{len(marks):<4} ({hits / len(marks):.0%})")

    by_level: dict[str, list[int]] = collections.defaultdict(list)
    for r in run.values():
        by_level[r["level"]].append(1 if r["outcome"] == "correct" else 0)
    print("\nACCURACY BY DIFFICULTY\n")
    for level in ("easy", "medium", "hard"):
        marks = by_level.get(level, [])
        if marks:
            print(f"  {level:<8} {sum(marks):>3}/{len(marks):<4} ({sum(marks) / len(marks):.0%})")


def _cell(title: str, ids: list[int], show: int, gloss: str) -> None:
    print(f"\n{title}: {len(ids)}")
    print(f"  {gloss}")
    if ids:
        listed = ", ".join(str(i) for i in ids[:show])
        more = f", +{len(ids) - show} more" if len(ids) > show else ""
        print(f"  tasks: {listed}{more}")


if __name__ == "__main__":
    main()
