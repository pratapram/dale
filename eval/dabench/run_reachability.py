"""CLI: which DABench answers the frozen catalog can actually produce.

Run:  uv run --extra agent python -m eval.dabench.run_reachability
      uv run --extra agent python -m eval.dabench.run_reachability --json reports/reachability.json

Costs nothing. No model, no API key, no network — every number here comes from
executing real operations against the official tables, so it can be re-run for
free whenever the catalog changes.

The headline it prints is a **floor** on coverage, not an estimate: the search
does not enumerate `compute_field` chains, so genuinely expressible multi-step
tasks are counted as unreachable. See `eval/dabench/reachability.py` for the bounds.

Flags:
  --json PATH   write the full per-task verdict table as JSON.
  --limit N     only judge the first N tables, for a quick smoke run.
  --show-routes print the winning operation sequence for each reachable field.
  --no-gate     drop the relevance gate (see below).
  --null        permutation control: judge every task's answers against a
                *different* table's data. Nothing there can be a real route, so
                whatever still matches is coincidence, and the rate is this
                instrument's false-positive rate. Run it whenever the headline
                is quoted; a coverage number without it is not interpretable.

Why the gate and the null exist: the first version of this tool matched on
value alone and scored two Machine Learning tasks reachable — a regression's
predicted agent count matched to some column's mean of 4, and a mean squared
error matched to the mean of a `chill` column filtered to one wind direction.
Both nonsense, both in the direction that flatters DALE. The frozen negative
control caught it. The gate requires every column a route reads to be named in
the question; the null measures what still slips through.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

from eval.dabench import source
from eval.dabench.reachability import TaskVerdict, judge
from eval.dabench.tables import load_table

#: DABench task 0 is `mean Fare` over `test_ave.csv`, official answer 34.65.
#: It is the canary for the whole evaluation: if DALE's `describe` mean does not
#: reproduce it, the arithmetic disagrees with the benchmark's reference
#: implementation and no accuracy number downstream means anything.
CANARY_TASK = 0
CANARY_ANSWER = "34.65"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.run_reachability")
    parser.add_argument("--json", metavar="PATH", default=None, help="write full verdicts as JSON")
    parser.add_argument("--limit", type=int, default=None, metavar="N", help="only N tables")
    parser.add_argument("--show-routes", action="store_true", help="print winning routes")
    parser.add_argument("--no-gate", action="store_true", help="drop the relevance gate")
    parser.add_argument(
        "--null",
        action="store_true",
        help="permutation control: judge each task against another table's data",
    )
    args = parser.parse_args()

    tasks = source.load_tasks()
    print(f"Loaded {len(tasks)} tasks, {sum(len(t.answers) for t in tasks)} answer fields.\n")

    by_file: dict[str, list] = collections.defaultdict(list)
    for task in tasks:
        by_file[task.file_name].append(task)

    directory = source.tables_dir()
    names = sorted(by_file)
    if args.limit is not None:
        names = names[: args.limit]

    # In null mode each table is asked to answer the *previous* file's tasks.
    # Deterministic, so the control is reproducible, and a cyclic shift keeps
    # every task assigned to exactly one decoy.
    assignment = {
        name: by_file[names[(index - 1) % len(names)] if args.null else name]
        for index, name in enumerate(names)
    }
    if args.null:
        print("PERMUTATION NULL: every task judged against another table's data.")
        print("Anything reported reachable here is a coincidence by construction.\n")

    verdicts: list[TaskVerdict] = []
    failed_tables: list[tuple[str, str]] = []

    for index, file_name in enumerate(names, start=1):
        path = directory / file_name
        started = time.perf_counter()
        if not path.exists():
            failed_tables.append((file_name, "file not present"))
            print(f"  [{index}/{len(names)}] {file_name}: MISSING", flush=True)
            continue

        table = load_table(path, file_name)
        if table.load_error:
            failed_tables.append((file_name, table.load_error))
            print(f"  [{index}/{len(names)}] {file_name}: LOAD FAILED — {table.load_error}", flush=True)
            continue

        subject = assignment[file_name]
        table_verdicts = judge(table, subject, gate=not args.no_gate)
        verdicts.extend(table_verdicts)
        hits = sum(1 for v in table_verdicts if v.reachable)
        elapsed = time.perf_counter() - started
        print(
            f"  [{index}/{len(names)}] {file_name}: {table.row_count:,} rows, "
            f"{len(table.columns)} cols, {hits}/{len(table_verdicts)} tasks reachable "
            f"in {elapsed:.1f}s",
            flush=True,
        )
        # Release the records before the next table; some of these are large and
        # holding all 52 at once is unnecessary.
        table.records = []
        table.columns = {}

    if not args.null:
        _canary(tasks, directory)
    print(render(verdicts, failed_tables, total_tasks=len(tasks), show_routes=args.show_routes))

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_serialize(verdicts, failed_tables), indent=2), encoding="utf-8")
        print(f"\nWrote {out}")


def _canary(tasks: list, directory: Path) -> None:
    task = next((t for t in tasks if t.id == CANARY_TASK), None)
    if task is None:
        print("\nCanary: task 0 not present, skipped.")
        return
    table = load_table(directory / task.file_name, task.file_name)
    if table.load_error:
        print(f"\nCanary: FAILED to load {task.file_name} — {table.load_error}")
        return
    column = table.columns.get("Fare")
    mean = column.describe.get("mean") if column else None
    ok = mean is not None and abs(round(mean, 2) - float(CANARY_ANSWER)) < 1e-9
    verdict = "OK" if ok else "MISMATCH"
    print(f"\nCanary (task 0, mean Fare, official {CANARY_ANSWER}): {verdict} — describe gave {mean}")
    if not ok:
        print(
            "  Arithmetic disagrees with the benchmark's reference implementation. "
            "Characterize this before quoting any accuracy number."
        )


def render(
    verdicts: list[TaskVerdict],
    failed_tables: list[tuple[str, str]],
    *,
    total_tasks: int,
    show_routes: bool = False,
) -> str:
    lines: list[str] = ["", "=" * 72, "REACHABILITY SEARCH — a floor on catalog coverage", "=" * 72]

    reachable = [v for v in verdicts if v.reachable]
    strict = [v for v in reachable if v.strictly_reachable]
    leaky = [v for v in reachable if v.requires_model_arithmetic]

    lines.append(f"\ntasks judged:                 {len(verdicts)} of {total_tasks}")
    lines.append(
        f"mechanically reachable:       {len(reachable)}/{total_tasks} "
        f"({len(reachable) / total_tasks:.1%})"
    )
    lines.append(
        f"  ...without model arithmetic: {len(strict)}/{total_tasks} "
        f"({len(strict) / total_tasks:.1%})"
    )
    lines.append(f"  ...needing model arithmetic: {len(leaky)}")

    # The number that is actually comparable to the strict arm. Reachable says
    # the catalog can compute the value; deliverable says DALE can also emit it,
    # which requires the value to be a handle's size or a field of a record in a
    # handle. A `describe` mean is reachable and not deliverable, and that gap
    # is the output contract.
    deliverable = [v for v in verdicts if v.deliverable]
    lines.append("")
    lines.append(
        f"DELIVERABLE (reachable AND expressible as a DaleResult):  "
        f"{len(deliverable)}/{total_tasks} ({len(deliverable) / total_tasks:.1%})"
    )
    lines.append(
        f"  reachable but NOT deliverable: {len(reachable) - len(deliverable)} "
        "— the catalog computes the value, the contract cannot carry it"
    )
    emits: collections.Counter = collections.Counter()
    for verdict in reachable:
        for field in verdict.fields:
            emits[field.emits or "not emittable (describe tool return)"] += 1
    for kind, count in emits.most_common():
        lines.append(f"    {kind:<44} {count} field(s)")

    fields = [f for v in verdicts for f in v.fields]
    field_hits = [f for f in fields if f.reachable]
    lines.append(
        f"answer fields reachable:      {len(field_hits)}/{len(fields)} "
        f"({len(field_hits) / len(fields):.1%})" if fields else "answer fields reachable: n/a"
    )

    if failed_tables:
        lines.append(f"\ntables DALE could not load:   {len(failed_tables)}")
        for name, why in failed_tables:
            lines.append(f"  {name}: {why}")

    lines.append("\nby difficulty")
    for level in ("easy", "medium", "hard"):
        subset = [v for v in verdicts if v.level == level]
        hits = sum(1 for v in subset if v.reachable)
        if subset:
            lines.append(f"  {level:<8} {hits:>3}/{len(subset):<3} ({hits / len(subset):.0%})")

    lines.append("\nby concept (a task can carry several)")
    concept_total: collections.Counter = collections.Counter()
    concept_hit: collections.Counter = collections.Counter()
    for verdict in verdicts:
        for concept in verdict.concepts:
            concept_total[concept] += 1
            if verdict.reachable:
                concept_hit[concept] += 1
    for concept, total in concept_total.most_common():
        hits = concept_hit[concept]
        lines.append(f"  {concept:<34} {hits:>3}/{total:<3} ({hits / total:.0%})")

    lines.append("\nroutes used by reachable fields")
    route_ops: collections.Counter = collections.Counter()
    for verdict in reachable:
        for field in verdict.fields:
            route_ops[" + ".join(field.operations) or "(registry state only)"] += 1
    for route, count in route_ops.most_common():
        lines.append(f"  {count:>4}  {route}")

    if show_routes:
        lines.append("\nreachable tasks in detail")
        for verdict in reachable:
            lines.append(f"  task {verdict.task_id} ({verdict.level}, {verdict.file_name})")
            for field in verdict.fields:
                flag = "  [model arithmetic]" if field.requires_model_arithmetic else ""
                lines.append(f"      {field.field} = {field.label}: {field.route}{flag}")

    return "\n".join(lines)


def _serialize(verdicts: list[TaskVerdict], failed_tables: list[tuple[str, str]]) -> dict:
    return {
        "failed_tables": [{"file": name, "error": why} for name, why in failed_tables],
        "tasks": [
            {
                "task_id": v.task_id,
                "file_name": v.file_name,
                "level": v.level,
                "concepts": list(v.concepts),
                "reachable": v.reachable,
                "deliverable": v.deliverable,
                "strictly_reachable": v.strictly_reachable,
                "requires_model_arithmetic": v.requires_model_arithmetic,
                "note": v.note,
                "fields": [
                    {
                        "field": f.field,
                        "label": f.label,
                        "reachable": f.reachable,
                        "verified": f.verified,
                        "requires_model_arithmetic": f.requires_model_arithmetic,
                        "route": f.route,
                        "emits": f.emits,
                        "deliverable": f.deliverable,
                        "operations": list(f.operations),
                    }
                    for f in v.fields
                ],
            }
            for v in verdicts
        ],
    }


if __name__ == "__main__":
    sys.exit(main())
