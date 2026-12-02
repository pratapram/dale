"""CLI: run DABench tasks through DALE and grade the answers.

Run:  uv run --env-file .env --extra agent python -m eval.dabench.run_dabench --limit 10
      uv run --env-file .env --extra agent python -m eval.dabench.run_dabench \
          --model openai:gpt-5.6-terra --json runs/dale_full.json

Costs real inference. Start with `--limit` to measure per-task cost before
committing to all 257: each request carries the whole 17-operation tool schema,
and a multi-step task pays that on every turn, so the total is not a small
multiple of one task.

Every task is attempted, including ones no analysis says are expressible. That
is the point. A task the catalog cannot express should come back `declined` —
the model setting `status="blocked"` with a reason code — and that self-report
is the measurement. Filtering the list down to a pre-judged subset first would
replace the system's own account of its reach with ours.

Flags:
  --model ID     pydantic-ai model id (default openai:gpt-5.6-terra).
  --limit N      run only the first N tasks, in id order. Use for the pilot.
  --tasks IDS    comma-separated task ids, e.g. 0,58,114. Overrides --limit.
  --max-requests N   cap model requests per task (pydantic-ai's default is 50).
  --json PATH    write per-task results.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    from pydantic_ai.usage import RunUsage, UsageLimits

    import dale
    from dale.agent.log import ActionLog
    from eval.dabench import source
    from eval.dabench.agent import build_dabench_agent, build_task_prompt
    from eval.dabench.answer import answer_model, answers_from
    from eval.dabench.grading import grade, strip_answer_notation
    from eval.dabench.leak import classify
    from eval.dabench.tables import handle_name_for
except ImportError as exc:  # pragma: no cover - environment guard
    if not (exc.name == "pydantic_ai" or (exc.name or "").startswith("pydantic_ai.")):
        raise
    print(
        "Missing the 'pydantic-ai' package. Install the agent extra:\n  uv sync --extra agent\n",
        file=sys.stderr,
    )
    raise SystemExit(1)

DEFAULT_MODEL = "openai:gpt-5.6-terra"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.run_dabench")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
    parser.add_argument("--limit", type=int, default=None, metavar="N")
    parser.add_argument("--tasks", default=None, metavar="IDS", help="comma-separated task ids")
    parser.add_argument("--max-requests", type=int, default=None, metavar="N")
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        metavar="N",
        help="independent trials per task (default 1). Applied uniformly to every "
        "task: the design document forbids task-specific repetition in a headline "
        "metric, because repeating only the tasks that failed turns a stability "
        "measurement into a second chance.",
    )
    parser.add_argument("--json", metavar="PATH", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse trials already in --json and only run what is missing. A long "
        "batch that dies at 76%% should not cost its 76%% again.",
    )
    args = parser.parse_args()

    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1 (a trial needs at least one request)")
    if args.trials < 1:
        parser.error("--trials must be at least 1")

    tasks = source.load_tasks()
    if args.tasks:
        wanted = {int(part) for part in args.tasks.split(",") if part.strip()}
        tasks = [task for task in tasks if task.id in wanted]
        if missing := wanted - {task.id for task in tasks}:
            parser.error(f"no such task id(s): {sorted(missing)}")
    elif args.limit is not None:
        tasks = tasks[: args.limit]

    directory = source.tables_dir()
    limits = UsageLimits(request_limit=args.max_requests) if args.max_requests else None

    total_runs = len(tasks) * args.trials
    print(
        f"Running {len(tasks)} task(s) x {args.trials} trial(s) = {total_runs} runs "
        f"against {args.model}.\n",
        flush=True,
    )
    # Checkpointing. Results are flushed after every task, not at the end,
    # because a batch this long will sometimes be interrupted and the run is
    # only expensive once. An earlier version wrote the file only on completion
    # and lost 391 finished runs when it was stopped at 76%: the log survived,
    # but the leak verdicts and operation traces did not, and those are the
    # parts that cannot be reconstructed from a progress line.
    results: list[dict] = []
    already: dict[int, int] = {}
    if args.resume and args.json and Path(args.json).exists():
        results = json.loads(Path(args.json).read_text())
        for record in results:
            already[record["task_id"]] = already.get(record["task_id"], 0) + 1
        print(
            f"Resuming: {len(results)} run(s) already on disk across "
            f"{len(already)} task(s).\n",
            flush=True,
        )

    def checkpoint() -> None:
        if not args.json:
            return
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target and replace, so an interrupt during the write
        # cannot leave a half-written file where a complete one used to be.
        scratch = out.with_suffix(out.suffix + ".partial")
        scratch.write_text(json.dumps(results, indent=2), encoding="utf-8")
        scratch.replace(out)

    done = 0
    for index, task in enumerate(tasks, start=1):
        outcomes = []
        have = already.get(task.id, 0)
        if have >= args.trials:
            done += args.trials
            continue
        for trial in range(have + 1, args.trials + 1):
            result = run_one(task, directory, model=args.model, usage_limits=limits)
            result["trial"] = trial
            results.append(result)
            outcomes.append(result["outcome"])
            done += 1
            suffix = f" t{trial}" if args.trials > 1 else ""
            print(
                f"  [{done}/{total_runs}] task {task.id:<4}{suffix} {result['outcome']:<12} "
                f"in {result['wall_clock_s']:.1f}s — {result['input_tokens']:,} in / "
                f"{result['output_tokens']:,} out, {result['operation_calls']} op call(s)",
                flush=True,
            )
            if result["error"]:
                print(f"        error: {result['error']}", flush=True)
        if args.trials > 1 and len(set(outcomes)) > 1:
            # Flagged live because an unstable task is the most interesting
            # thing this run can find, and it is invisible in a mean.
            print(f"        UNSTABLE across trials: {' / '.join(outcomes)}", flush=True)
        checkpoint()

    print(render(results))
    checkpoint()
    if args.json:
        print(f"\nWrote {args.json}")


def run_one(task, directory: Path, *, model: str, usage_limits=None) -> dict:
    """One task, start to finish, in a registry of its own."""
    registry = dale.DataRegistry(files=dale.FileRegistry())
    action_log = ActionLog()
    started = time.perf_counter()
    usage = RunUsage()
    error = None
    outcome = "run-error"
    answers: dict[str, str | None] = {}
    status = "ok"
    blocked_code = None
    note = None
    leaks: list[dict] = []

    try:
        path = directory / task.file_name
        registry.files.register(task.file_name, path)
        dale.call_operation(
            registry,
            "load_csv",
            {
                "file": task.file_name,
                "name": handle_name_for(task.file_name),
                "description": f"rows loaded from {task.file_name}",
            },
        )
        action_log.seed_from_registry(registry)

        answer_type, aliases = answer_model(task)
        agent = build_dabench_agent(registry, action_log, answer_type, model=model)
        run = agent.run_sync(
            build_task_prompt(task.question, task.constraints, task.answer_format),
            deps=registry,
            usage=usage,
            usage_limits=usage_limits,
        )
        output = run.output
        status = getattr(output, "status", "ok")
        blocked_code = getattr(output, "code", None)
        note = getattr(output, "note", None)
        answers = answers_from(output, aliases)
        result = grade(task, answers, status=status, blocked_code=blocked_code)
        outcome = result.outcome
        # Scan the same values the grader compared, so the leak verdict is
        # about the answer as graded rather than as typed.
        unwrapped = {
            name: (strip_answer_notation(str(value))[0] if value is not None else None)
            for name, value in answers.items()
        }
        leaks = [
            {
                "field": verdict.field,
                "value": verdict.value,
                "seen_strict": verdict.seen_strict,
                "seen_loose": verdict.seen_loose,
                "computed_by_model": verdict.computed_by_model,
                "routes": list(verdict.routes),
            }
            for verdict in classify(action_log, unwrapped)
        ]
    except Exception as exc:  # noqa: BLE001 - a failed run is data, not a crash
        error = f"{type(exc).__name__}: {exc}"

    return {
        "task_id": task.id,
        "level": task.level,
        "concepts": list(task.concepts),
        "file_name": task.file_name,
        "model": model,
        "outcome": outcome,
        "status": status,
        "blocked_code": blocked_code,
        "note": note,
        "answers": answers,
        "expected": dict(task.answers),
        "leaks": leaks,
        "model_computed_fields": sum(1 for leak in leaks if leak["computed_by_model"]),
        # The design document requires the operation trace be retained per run,
        # and it is also the only way to tell a leak verdict from a scanner bug:
        # "the value was never in a tool return" is only meaningful if you can
        # see which returns there were.
        "trace": [
            {
                "step": entry.step,
                "operation": entry.operation,
                "params": _truncate(entry.params),
                "status": entry.status,
                "result": _truncate(entry.result),
            }
            for entry in action_log.entries
        ],
        "error": error,
        "wall_clock_s": time.perf_counter() - started,
        "input_tokens": usage.input_tokens or 0,
        "output_tokens": usage.output_tokens or 0,
        "requests": getattr(usage, "requests", 0) or 0,
        "operation_calls": len(action_log.entries),
    }


def _truncate(payload, *, limit: int = 600):
    """Shrink a logged payload so a 257-task trace file stays readable.

    Only long strings and long lists are cut; every scalar the leak scanner
    could have matched on is preserved, so the saved trace still supports the
    verdict it is stored to justify.
    """
    if isinstance(payload, dict):
        return {key: _truncate(value, limit=limit) for key, value in payload.items()}
    if isinstance(payload, list):
        head = [_truncate(value, limit=limit) for value in payload[:20]]
        return head + [f"...{len(payload) - 20} more"] if len(payload) > 20 else head
    if isinstance(payload, str) and len(payload) > limit:
        return payload[:limit] + f"...[{len(payload) - limit} more chars]"
    return payload


def render(results: list[dict]) -> str:
    total = len(results)
    if not total:
        return "\nNo tasks run."

    counts: dict[str, int] = {}
    for result in results:
        counts[result["outcome"]] = counts.get(result["outcome"], 0) + 1

    correct = counts.get("correct", 0)
    declined = counts.get("declined", 0)
    attempted = total - declined

    lines = ["", "=" * 68, "DALE ON DABENCH", "=" * 68, ""]
    lines.append(f"tasks run:                 {total}")
    lines.append(f"correct:                   {correct}/{total} ({correct / total:.1%})")
    lines.append(
        f"declined as out of reach:  {declined}/{total} ({declined / total:.1%})"
        "  <- the agent's own report"
    )
    if attempted:
        lines.append(
            f"correct of those attempted: {correct}/{attempted} ({correct / attempted:.1%})"
        )
    lines.append("\noutcomes")
    for outcome, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {outcome:<14} {count}")

    inp = sum(r["input_tokens"] for r in results)
    out = sum(r["output_tokens"] for r in results)
    calls = sum(r["operation_calls"] for r in results)
    seconds = sum(r["wall_clock_s"] for r in results)
    # `total` counts runs, not tasks. With --trials > 1 those differ, and a
    # per-task label on a per-run number would understate the real cost of a
    # task by exactly the trial count.
    lines.append("\ncost and interaction (per run)")
    lines.append(f"  input tokens         {inp:,} total, {inp / total:,.0f} per run")
    lines.append(f"  output tokens        {out:,} total, {out / total:,.0f} per run")
    lines.append(f"  operation calls      {calls:,} total, {calls / total:.1f} per run")
    lines.append(f"  wall clock           {seconds:.0f}s total, {seconds / total:.1f}s per run")

    # The headline this evaluation exists for: of the answers DALE got right,
    # how many did the operations actually produce, and how many did the model
    # finish itself? A correctness score alone cannot tell these apart, and for
    # a system whose claim is that computation stays host-side, the difference
    # is the claim.
    correct_results = [r for r in results if r["outcome"] == "correct"]
    if correct_results:
        clean = [r for r in correct_results if r["model_computed_fields"] == 0]
        leaky = [r for r in correct_results if r["model_computed_fields"] > 0]
        lines.append("\nwhere the answer came from (correct tasks only)")
        lines.append(
            f"  operations produced it     {len(clean)}/{len(correct_results)} "
            f"({len(clean) / len(correct_results):.0%})"
        )
        lines.append(
            f"  model did the arithmetic   {len(leaky)}/{len(correct_results)} "
            f"({len(leaky) / len(correct_results):.0%})"
        )
        if leaky:
            lines.append("  tasks finished by the model: " + ", ".join(
                str(r["task_id"]) for r in leaky[:20]
            ))

    # Stability. With one trial per task a boundary task looks decided; it is
    # not. This block reports how often the same task, run again unchanged,
    # gives a different verdict — and separates tasks that are reliably solved
    # from tasks that merely were solved once.
    per_task: dict[int, list[dict]] = {}
    for result in results:
        per_task.setdefault(result["task_id"], []).append(result)
    trials = max(len(runs) for runs in per_task.values())

    if trials > 1:
        always = sum(1 for runs in per_task.values() if all(r["outcome"] == "correct" for r in runs))
        never = sum(1 for runs in per_task.values() if not any(r["outcome"] == "correct" for r in runs))
        sometimes = len(per_task) - always - never
        unstable = [tid for tid, runs in per_task.items() if len({r["outcome"] for r in runs}) > 1]

        lines.append(f"\nstability across {trials} trials ({len(per_task)} tasks)")
        lines.append(
            f"  correct every time         {always}/{len(per_task)} "
            f"({always / len(per_task):.1%})"
        )
        lines.append(f"  correct sometimes          {sometimes}/{len(per_task)}")
        lines.append(f"  never correct              {never}/{len(per_task)}")
        lines.append(
            f"  changed verdict at all     {len(unstable)}/{len(per_task)} "
            f"({len(unstable) / len(per_task):.1%})"
        )
        if unstable:
            lines.append(
                "  unstable tasks: " + ", ".join(str(t) for t in sorted(unstable)[:25])
                + (f", +{len(unstable) - 25} more" if len(unstable) > 25 else "")
            )
        lines.append(
            f"\n  A single-trial run would have reported somewhere between "
            f"{always} and {always + sometimes} correct out of {len(per_task)}, "
            f"depending only on luck."
        )

    blocked: dict[str, int] = {}
    for result in results:
        if result["outcome"] == "declined" and result["blocked_code"]:
            blocked[result["blocked_code"]] = blocked.get(result["blocked_code"], 0) + 1
    if blocked:
        lines.append("\nwhy it declined")
        for code, count in sorted(blocked.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {code:<24} {count}")

    return "\n".join(lines)


if __name__ == "__main__":
    main()
