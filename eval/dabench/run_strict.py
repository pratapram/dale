"""CLI: DABench against DALE under its real, unmodified output contract.

Run:  uv run --env-file .env --extra agent python -m eval.dabench.run_strict \
        --model openai:gpt-5.6-terra --trials 3 \
        --json notes/paper/benchmarks/infiagent_dabench/runs/strict_terra.json

The difference from `run_dabench.py` is the whole point: this calls
`dale.agent.build_agent` with no `system_prompt` override, so `output_type`
stays `DaleResult` and the model must point at a handle instead of stating a
value. The answer is read host-side out of the registry. See
`eval/dabench/strict.py` for the frozen three-tier grading rule and for why the
single-pointer contract is expected to be the binding constraint.

Flags mirror `run_dabench.py`: --model, --trials, --tasks, --limit,
--max-requests, --json, --resume. Results checkpoint after every task.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

try:
    from pydantic_ai.usage import RunUsage, UsageLimits

    import dale
    from dale.agent import build_agent
    from dale.agent.log import ActionLog
    from eval.dabench import source
    from eval.dabench.strict import DELIVERABLE, grade_strict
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

#: Outcomes that are not correct but are also not a wrong answer. Reported
#: separately because they say different things: the contract could not carry
#: the answer, versus the pipeline produced the wrong number.
NOT_CORRECT = ("unlabelled-answer", "wrong", "no-handle", "bad-handle", "run-error")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.run_strict")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trials", type=int, default=1, metavar="N")
    parser.add_argument("--limit", type=int, default=None, metavar="N")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="a deterministic sample of N tasks, stratified evenly across easy/"
        "medium/hard. Prefer this to --limit: task ids are sparse and ordered by "
        "the benchmark's own grouping, so the first N are not a sample of it.",
    )
    parser.add_argument(
        "--seed", type=int, default=20260904, metavar="S", help="sample seed (default 20260904)"
    )
    parser.add_argument("--tasks", default=None, metavar="IDS")
    parser.add_argument("--max-requests", type=int, default=None, metavar="N")
    parser.add_argument("--json", metavar="PATH", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1")
    if args.trials < 1:
        parser.error("--trials must be at least 1")

    tasks = source.load_tasks()
    if args.tasks:
        wanted = {int(p) for p in args.tasks.split(",") if p.strip()}
        tasks = [t for t in tasks if t.id in wanted]
        if missing := wanted - {t.id for t in tasks}:
            parser.error(f"no such task id(s): {sorted(missing)}")
    elif args.sample is not None:
        tasks = stratified_sample(tasks, args.sample, seed=args.seed)
        print(
            f"Stratified sample of {len(tasks)} tasks (seed {args.seed}): "
            + ", ".join(f"{level} {sum(1 for t in tasks if t.level == level)}"
                        for level in ("easy", "medium", "hard"))
            + "\n"
        )
    elif args.limit is not None:
        tasks = tasks[: args.limit]

    directory = source.tables_dir()
    limits = UsageLimits(request_limit=args.max_requests) if args.max_requests else None

    results: list[dict] = []
    already: dict[int, int] = {}
    if args.resume and args.json and Path(args.json).exists():
        results = json.loads(Path(args.json).read_text())
        for record in results:
            already[record["task_id"]] = already.get(record["task_id"], 0) + 1
        print(f"Resuming: {len(results)} run(s) already on disk.\n", flush=True)

    def checkpoint() -> None:
        if not args.json:
            return
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        scratch = out.with_suffix(out.suffix + ".partial")
        scratch.write_text(json.dumps(results, indent=2), encoding="utf-8")
        scratch.replace(out)

    total_runs = len(tasks) * args.trials
    print(
        f"STRICT ARM — DaleResult unchanged, answer read from the registry.\n"
        f"Running {len(tasks)} task(s) x {args.trials} trial(s) = {total_runs} runs "
        f"against {args.model}.\n",
        flush=True,
    )

    done = 0
    for task in tasks:
        have = already.get(task.id, 0)
        if have >= args.trials:
            done += args.trials
            continue
        for trial in range(have + 1, args.trials + 1):
            result = run_one(task, directory, model=args.model, usage_limits=limits)
            result["trial"] = trial
            results.append(result)
            done += 1
            print(
                f"  [{done}/{total_runs}] task {task.id:<4} t{trial} "
                f"{result['outcome']:<12} tiers={','.join(result['tiers']) or '-':<24} "
                f"{result['input_tokens']:,} in, {result['operation_calls']} op call(s)",
                flush=True,
            )
            if result["error"]:
                print(f"        error: {result['error']}", flush=True)
        checkpoint()

    print(render(results))
    checkpoint()
    if args.json:
        print(f"\nWrote {args.json}")


def stratified_sample(tasks: list, size: int, *, seed: int) -> list:
    """An even sample across difficulty, deterministic for a given seed.

    Even rather than proportional, because the interesting behaviour is at the
    hard end and the three strata are nearly equal in the benchmark anyway
    (82/87/88). Seeded so the same sample can be re-run and extended, and so the
    tasks were chosen before their results were seen.
    """
    import random

    by_level: dict[str, list] = {}
    for task in tasks:
        by_level.setdefault(task.level, []).append(task)

    chosen: list = []
    levels = sorted(by_level)
    per_level = max(1, size // len(levels))
    for level in levels:
        pool = sorted(by_level[level], key=lambda t: t.id)
        rng = random.Random(f"{seed}:{level}")
        chosen.extend(rng.sample(pool, min(per_level, len(pool))))

    # Top up deterministically if integer division left the sample short.
    if len(chosen) < size:
        rest = [t for t in sorted(tasks, key=lambda t: t.id) if t not in chosen]
        rng = random.Random(f"{seed}:topup")
        chosen.extend(rng.sample(rest, min(size - len(chosen), len(rest))))

    return sorted(chosen, key=lambda t: t.id)


def run_one(task, directory: Path, *, model: str, usage_limits=None) -> dict:
    registry = dale.DataRegistry(files=dale.FileRegistry())
    action_log = ActionLog()
    started = time.perf_counter()
    usage = RunUsage()
    error = None
    outcome = "run-error"
    handle = None
    status = "ok"
    blocked_code = None
    note = None
    tiers: list[str] = []
    fields: list[dict] = []

    try:
        registry.files.register(task.file_name, directory / task.file_name)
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

        # build_agent with NO system_prompt override: output_type stays
        # DaleResult and the pointer contract is exactly as shipped.
        agent = build_agent(registry, action_log, model=model)
        prompt = "\n\n".join(
            part
            for part in (
                task.question.strip(),
                f"Constraints:\n{task.constraints.strip()}" if task.constraints.strip() else "",
                f"Answer format:\n{task.answer_format.strip()}" if task.answer_format.strip() else "",
                DELIVERABLE,
            )
            if part
        )
        run = agent.run_sync(prompt, deps=registry, usage=usage, usage_limits=usage_limits)
        out = run.output
        status = out.status
        blocked_code = out.code
        handle = out.handle
        note = out.note

        result = grade_strict(task, registry, handle, status=status, blocked_code=blocked_code)
        outcome = result.outcome
        tiers = sorted(result.routes_used)
        fields = [
            {
                "field": f.field,
                "expected": f.expected,
                "route": f.route,
                "found": _plain(f.found),
                "unlabelled": _plain(f.unlabelled),
            }
            for f in result.fields
        ]
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"

    return {
        "task_id": task.id,
        "trial": 1,
        "level": task.level,
        "concepts": list(task.concepts),
        "file_name": task.file_name,
        "model": model,
        "arm": "strict",
        "outcome": outcome,
        "status": status,
        "blocked_code": blocked_code,
        "handle": handle,
        # Recorded because a wrong count is only interpretable next to the size
        # of the handle the model pointed at: #361 answered a Z-score outlier
        # question with a non-empty handle, and "how non-empty" is the whole
        # difference between a near miss and a substituted definition.
        "handle_size": _handle_size(registry, handle),
        "tiers": tiers,
        "fields": fields,
        "answer_field_count": len(task.answers),
        "error": error,
        "wall_clock_s": time.perf_counter() - started,
        "input_tokens": usage.input_tokens or 0,
        "output_tokens": usage.output_tokens or 0,
        "operation_calls": len(action_log.entries),
        # Recorded, never graded (the grading rule reads only the handle). Added
        # for catalog v2: the decline reason, and whether aggregate/select_fields
        # carried an answer (predictions C7, VF3), were not recoverable from v1's
        # records. Adding fields changes no outcome, so v1 and v2 stay comparable.
        "note": note,
        "operations": [entry.operation for entry in action_log.entries],
    }


def _handle_size(registry, handle_name: str | None) -> int | None:
    if not handle_name:
        return None
    try:
        return registry.meta(handle_name).size
    except Exception:  # noqa: BLE001 - a dangling pointer has no size
        return None


def _plain(value):
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


def render(results: list[dict]) -> str:
    total = len(results)
    if not total:
        return "\nNo runs."

    counts = collections.Counter(r["outcome"] for r in results)
    correct = counts.get("correct", 0)
    declined = counts.get("declined", 0)
    incorrect = sum(counts.get(outcome, 0) for outcome in NOT_CORRECT)

    lines = ["", "=" * 70, "STRICT ARM — DALE's real output contract", "=" * 70, ""]
    lines.append(f"runs: {total}\n")
    lines.append(f"  correct     {correct:>4}/{total} ({correct / total:.1%})")
    lines.append(f"  incorrect   {incorrect:>4}/{total} ({incorrect / total:.1%})")
    lines.append(f"  declined    {declined:>4}/{total} ({declined / total:.1%})")
    lines.append("\n  what the incorrect ones were")
    for outcome in NOT_CORRECT:
        if counts.get(outcome):
            gloss = {
                "unlabelled-answer": "the answer was in the handle, nothing named it",
                "wrong": "produced an answer, and it was wrong",
                "no-handle": "reported ok but pointed at nothing",
                "bad-handle": "pointed at a handle that was gone",
                "run-error": "the run itself failed",
            }[outcome]
            lines.append(f"    {outcome:<20} {counts[outcome]:>3}   {gloss}")

    single = [r for r in results if r["answer_field_count"] == 1]
    multi = [r for r in results if r["answer_field_count"] > 1]
    lines.append("\nthe single-pointer limit")
    for label, group in (("one answer field", single), ("several answer fields", multi)):
        if group:
            ok = sum(1 for r in group if r["outcome"] == "correct")
            lines.append(f"  {label:<24} {ok}/{len(group)} correct ({ok / len(group):.1%})")
    lines.append(
        "  DaleResult carries one handle, so a multi-part answer must be reachable "
        "from that single pointer."
    )

    route_use = collections.Counter(t for r in results for t in r["tiers"])
    if route_use:
        lines.append("\nhow each delivered answer was identified")
        for route, count in route_use.most_common():
            lines.append(f"  {route:<20} {count}")

    codes = collections.Counter(r["blocked_code"] for r in results if r.get("blocked_code"))
    if codes:
        lines.append("\nwhy it declined")
        for code, count in codes.most_common():
            lines.append(f"  {code:<24} {count}")

    inp = sum(r["input_tokens"] for r in results)
    calls = sum(r["operation_calls"] for r in results)
    lines.append("\ncost (per run)")
    lines.append(f"  input tokens     {inp:,} total, {inp / total:,.0f} each")
    lines.append(f"  operation calls  {calls:,} total, {calls / total:.1f} each")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
