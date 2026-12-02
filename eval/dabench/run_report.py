"""CLI: merge one or more DABench run files and report the full result.

Run:  uv run --extra agent python -m eval.dabench.run_report \
        --run notes/paper/benchmarks/infiagent_dabench/runs/dale_full_terra.json \
        --run notes/paper/benchmarks/infiagent_dabench/runs/dale_trials23_terra.json \
        --reachability notes/paper/benchmarks/infiagent_dabench/reports/reachability_gated.json

Costs nothing. `--run` is repeatable so trials collected in separate batches can
be pooled: an earlier single-trial run and a later two-trial run are three
trials of the same configuration, and re-running the first one to make the file
tidy would spend money to learn nothing.

**Pooling is only legitimate when the configuration is identical.** The merge
therefore refuses outright when the run files disagree on the model, and refuses
when they do not all cover the same task set — either would silently mix two
experiments into one average. Trial numbers are reassigned per task in file
order, since a file's own numbering is local to that batch.

The report answers the five things the evaluation was asked for, and keeps the
coverage denominator attached to the accuracy figure throughout: an accuracy
quoted alone invites exactly the misreading this benchmark exists to prevent.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.run_report")
    parser.add_argument("--run", action="append", required=True, type=Path, metavar="PATH")
    parser.add_argument("--reachability", type=Path, default=None, metavar="PATH")
    parser.add_argument("--json", type=Path, default=None, metavar="PATH")
    args = parser.parse_args()

    per_task = load_runs(args.run)
    runs = [r for group in per_task.values() for r in group]
    trials = {len(group) for group in per_task.values()}

    print(f"Pooled {len(runs)} runs over {len(per_task)} tasks from {len(args.run)} file(s).")
    if len(trials) > 1:
        print(
            f"  WARNING: uneven trial counts {sorted(trials)}. Rates below are over runs, "
            "so tasks with more trials carry more weight."
        )
    print()

    report = summarize(per_task)
    print(render(report, per_task))

    if args.reachability:
        print(crosscheck(per_task, json.loads(args.reachability.read_text())["tasks"]))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")


def load_runs(paths: list[Path]) -> dict[int, list[dict]]:
    per_task: dict[int, list[dict]] = collections.defaultdict(list)
    models: set[str] = set()
    task_sets: list[set[int]] = []

    for path in paths:
        records = json.loads(path.read_text())
        models.update(r["model"] for r in records)
        task_sets.append({r["task_id"] for r in records})
        for record in records:
            per_task[record["task_id"]].append(record)

    if len(models) > 1:
        raise SystemExit(
            f"refusing to pool runs from different models: {sorted(models)}. "
            "Averaging two models into one accuracy figure describes neither."
        )
    if len({frozenset(s) for s in task_sets}) > 1:
        smallest = min(task_sets, key=len)
        largest = max(task_sets, key=len)
        raise SystemExit(
            "refusing to pool runs over different task sets: "
            f"{len(largest) - len(smallest)} task(s) appear in one file and not another. "
            "Pooling them would weight some tasks more than others."
        )

    for task_id, group in per_task.items():
        for index, record in enumerate(group, start=1):
            record["trial"] = index
    return dict(per_task)


def summarize(per_task: dict[int, list[dict]]) -> dict:
    runs = [r for group in per_task.values() for r in group]
    total_runs = len(runs)
    tasks = len(per_task)

    outcomes = collections.Counter(r["outcome"] for r in runs)
    correct_runs = [r for r in runs if r["outcome"] == "correct"]
    leaked_runs = [r for r in correct_runs if r["model_computed_fields"] > 0]

    always = [t for t, g in per_task.items() if all(r["outcome"] == "correct" for r in g)]
    never = [t for t, g in per_task.items() if not any(r["outcome"] == "correct" for r in g)]
    sometimes = [t for t in per_task if t not in set(always) and t not in set(never)]
    unstable = [t for t, g in per_task.items() if len({r["outcome"] for r in g}) > 1]

    # A task counts as answered inside the closed action space only if it was
    # correct with no model-side arithmetic on EVERY trial that got it right.
    # The weaker reading ("at least one clean trial") would let a single lucky
    # route stand in for the system's behaviour.
    clean_tasks = [
        t
        for t, g in per_task.items()
        if any(r["outcome"] == "correct" for r in g)
        and all(r["model_computed_fields"] == 0 for r in g if r["outcome"] == "correct")
    ]

    return {
        "tasks": tasks,
        "runs": total_runs,
        "outcomes": dict(outcomes),
        "correct_runs": len(correct_runs),
        "declined_runs": outcomes.get("declined", 0),
        "leaked_runs": len(leaked_runs),
        "always_correct": sorted(always),
        "sometimes_correct": sorted(sometimes),
        "never_correct": len(never),
        "unstable": sorted(unstable),
        "clean_tasks": sorted(clean_tasks),
        "input_tokens": sum(r["input_tokens"] for r in runs),
        "output_tokens": sum(r["output_tokens"] for r in runs),
        "operation_calls": sum(r["operation_calls"] for r in runs),
    }


def render(report: dict, per_task: dict[int, list[dict]]) -> str:
    tasks, runs = report["tasks"], report["runs"]
    always, sometimes = len(report["always_correct"]), len(report["sometimes_correct"])
    clean = len(report["clean_tasks"])

    lines = ["=" * 70, "DALE ON DABENCH — pooled", "=" * 70, ""]
    lines.append(f"tasks {tasks}, runs {runs}")
    lines.append("")
    lines.append("1. COVERAGE (the denominator that must travel with every rate below)")
    lines.append(f"   correct on every trial     {always}/{tasks} ({always / tasks:.1%})")
    lines.append(f"   correct on some trials     {sometimes}/{tasks}")
    lines.append(f"   never correct              {report['never_correct']}/{tasks}")
    lines.append(
        f"   declined (agent's own report) {report['declined_runs']}/{runs} runs "
        f"({report['declined_runs'] / runs:.1%})"
    )
    lines.append("")
    lines.append("2. ACCURACY AMONG ATTEMPTED")
    attempted = runs - report["declined_runs"]
    if attempted:
        lines.append(
            f"   {report['correct_runs']}/{attempted} runs "
            f"({report['correct_runs'] / attempted:.1%})"
        )
    lines.append("")
    lines.append("3. WHERE THE ANSWER CAME FROM")
    lines.append(
        f"   correct runs finished by model arithmetic  {report['leaked_runs']}/"
        f"{report['correct_runs']} ({report['leaked_runs'] / max(1, report['correct_runs']):.1%})"
    )
    lines.append(
        f"   tasks solved entirely inside the action space  {clean}/{tasks} ({clean / tasks:.1%})"
    )
    lines.append("      (correct at least once, and never needing model arithmetic when correct)")
    lines.append("")
    lines.append("4. STABILITY")
    lines.append(
        f"   changed verdict across trials  {len(report['unstable'])}/{tasks} "
        f"({len(report['unstable']) / tasks:.1%})"
    )
    lines.append(
        f"   a single-trial run would have reported between {always} and {always + sometimes} "
        f"correct out of {tasks}, on luck alone"
    )
    if report["unstable"]:
        shown = ", ".join(str(t) for t in report["unstable"][:25])
        more = f", +{len(report['unstable']) - 25} more" if len(report["unstable"]) > 25 else ""
        lines.append(f"   unstable tasks: {shown}{more}")
    lines.append("")
    lines.append("5. COST AND INTERACTION (per run)")
    lines.append(f"   input tokens     {report['input_tokens']:,} total, {report['input_tokens'] / runs:,.0f} each")
    lines.append(f"   output tokens    {report['output_tokens']:,} total, {report['output_tokens'] / runs:,.0f} each")
    lines.append(f"   operation calls  {report['operation_calls']:,} total, {report['operation_calls'] / runs:.1f} each")

    all_runs = [r for group in per_task.values() for r in group]
    declined = [r for r in all_runs if r["outcome"] == "declined"]
    attempted_runs = [r for r in all_runs if r["outcome"] in {"correct", "wrong"}]
    for label, group in (("declining", declined), ("attempting", attempted_runs)):
        if group:
            tok = sum(r["input_tokens"] for r in group) / len(group)
            calls = sum(r["operation_calls"] for r in group) / len(group)
            lines.append(f"   {label:<12} {tok:>8,.0f} input tokens, {calls:>4.1f} op calls each")

    codes = collections.Counter(
        r["blocked_code"] for r in declined if r.get("blocked_code")
    )
    if codes:
        lines.append("")
        lines.append("   why it declined")
        for code, count in codes.most_common():
            lines.append(f"     {code:<24} {count}")

    return "\n".join(lines)


def crosscheck(per_task: dict[int, list[dict]], reach_tasks: list[dict]) -> str:
    reach = {t["task_id"]: t for t in reach_tasks}
    lines = ["", "-" * 70, "CROSS-CHECK AGAINST THE MODEL-FREE ORACLE", ""]

    cells: dict[tuple[bool, str], list[int]] = collections.defaultdict(list)
    for task_id, group in per_task.items():
        if task_id not in reach:
            continue
        ever_correct = any(r["outcome"] == "correct" for r in group)
        ever_declined = any(r["outcome"] == "declined" for r in group)
        verdict = "correct" if ever_correct else ("declined" if ever_declined else "wrong")
        cells[(reach[task_id]["reachable"], verdict)].append(task_id)

    lines.append(f"{'':<24}{'ever correct':>14}{'never, declined':>18}{'never, wrong':>14}")
    for reachable, label in ((True, "proved reachable"), (False, "not proven")):
        lines.append(
            f"{label:<24}{len(cells[(reachable, 'correct')]):>14}"
            f"{len(cells[(reachable, 'declined')]):>18}"
            f"{len(cells[(reachable, 'wrong')]):>14}"
        )

    gave_up = cells[(True, "declined")]
    found = cells[(False, "correct")]
    lines.append("")
    lines.append(
        f"Agent never solved {len(gave_up)} task(s) the reachability search proved possible: "
        + (", ".join(str(t) for t in gave_up) or "none")
    )
    lines.append(
        "  Discount these for the search's own false positives: a zero-valued answer "
        "collides with null_rate on any column without nulls, which is the shape every "
        "survivor of the permutation null took."
    )
    lines.append("")
    lines.append(
        f"Agent solved {len(found)} task(s) the reachability search could not prove — the compute_field "
        "chains its search never enumerates. The coverage floor rises by this many."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
