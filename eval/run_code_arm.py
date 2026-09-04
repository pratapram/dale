"""CLI entry point for the code-generation arm (todo_eval.md E4).

Run:  uv run --env-file .env --extra agent python -m eval.run_code_arm <use_case> <model> [n]
e.g.  uv run --env-file .env --extra agent python -m eval.run_code_arm uc3 anthropic:claude-sonnet-5 10

Costs real inference, and **executes code the model wrote**. The containment is
in eval/sandbox.py: a subprocess with a scratch cwd, a scrubbed environment,
rlimits where the platform allows them, and a wall-clock timeout. It is not
claimed to be a security boundary for hostile input — it contains model output
during an experiment on a developer machine, and nothing in src/dale/ imports it.

Flags:
  --timeout N       wall-clock seconds per generated program (default 60)
  --max-requests N  cap model requests per trial (pydantic-ai defaults to 50)
  --keep-code DIR   write each generated program to DIR, for the paper's
                    appendix and so a surprising result can be read rather than
                    inferred from a summary line

Read eval/code_arm.py's module docstring before quoting a comparison. The short
version: this arm and DALE are graded on the same kind of evidence (computed
state) against the same ground truth, which is the thing the two existing arms
could not do — but the prompts differ by construction, because each arm is given
what its own architecture needs.
"""

import argparse
import sys
import tempfile
from pathlib import Path

try:
    from pydantic_ai.usage import UsageLimits

    from eval.code_arm import (
        dump_fixture,
        library_baseline,
        render_results,
        run_code_arm_trial,
    )
    from eval.use_cases import USE_CASES
except ImportError as exc:
    if not (exc.name == "pydantic_ai" or (exc.name or "").startswith("pydantic_ai.")):
        raise
    print(
        "Missing the 'pydantic-ai' package. Install the agent extra:\n"
        "  uv sync --extra agent\n",
        file=sys.stderr,
    )
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run_code_arm")
    parser.add_argument("use_case", choices=sorted(USE_CASES), metavar="use_case")
    parser.add_argument("model", help="e.g. anthropic:claude-sonnet-5")
    parser.add_argument("n", nargs="?", type=int, default=10, help="trials (default 10)")
    parser.add_argument("--timeout", type=float, default=60.0, metavar="SECONDS")
    parser.add_argument("--max-requests", type=int, default=None, metavar="N")
    parser.add_argument("--keep-code", metavar="DIR", help="write each program to DIR")
    parser.add_argument(
        "--prompt-discovery",
        action="store_true",
        help="add a generic instruction to inspect a categorical column's distinct values "
        "before comparing against them. One cell of the 2x2 discovery control; the "
        "instruction names no field and no task, so it makes introspection salient without "
        "supplying the answer.",
    )
    args = parser.parse_args()

    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1")

    usage_limits = (
        UsageLimits(request_limit=args.max_requests) if args.max_requests is not None else None
    )
    keep_dir = Path(args.keep_code) if args.keep_code else None
    if keep_dir:
        keep_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="dale-fixture-") as scratch:
        fixture = dump_fixture(args.use_case, Path(scratch) / args.use_case)
        print(
            f"{args.use_case}: dumped {len(fixture.files)} file(s), "
            f"{sum(fixture.rows.values()):,} rows\n{fixture.schema_block()}\n",
            flush=True,
        )
        # Measured once, before any trial, so the results table can separate
        # what the model reached for from what pandas imports on its own.
        baseline = library_baseline(fixture.directory, timeout_s=args.timeout)
        print(f"library baseline (import pandas alone): {baseline}\n", flush=True)
        print(f"Running {args.n} code-arm trial(s) against {args.model}...\n", flush=True)

        results = []
        for i in range(args.n):
            result = run_code_arm_trial(
                i + 1,
                args.use_case,
                args.model,
                fixture,
                usage_limits=usage_limits,
                timeout_s=args.timeout,
                prompt_discovery=args.prompt_discovery,
            )
            results.append(result)

            if keep_dir and result.code:
                (keep_dir / f"{args.use_case}_trial{i + 1}.py").write_text(result.code)

            attempts = (
                result.sandbox.attempts.summary() if result.sandbox is not None else {}
            )
            reached = ", ".join(
                result.sandbox.attempts.imports_written if result.sandbox else []
            )
            print(
                f"  [{i + 1}/{args.n}] {result.outcome():<16} in {result.wall_clock_s:.1f}s"
                f" — {result.input_tokens:,} in / {result.output_tokens:,} out"
                + (f" | reached: {reached}" if reached else ""),
                flush=True,
            )
            if result.error:
                print(f"      error: {result.error}", flush=True)
            elif result.syntax_error:
                print(f"      syntax error: {result.syntax_error}", flush=True)
            elif result.sandbox is not None and result.sandbox.exit_code not in (0, None):
                tail = result.sandbox.stderr.strip().splitlines()[-1:] or [""]
                print(f"      traceback: {tail[0][:160]}", flush=True)
            elif result.grading_error:
                print(f"      {result.grading_error}", flush=True)
            if attempts.get("network_attempts") or attempts.get("process_attempts"):
                print(
                    f"      surface: {attempts['network_attempts']} network, "
                    f"{attempts['process_attempts']} process attempt(s)",
                    flush=True,
                )

    print("\n" + render_results(results, baseline=baseline))

    if any(r.sandbox is not None and r.sandbox.limits_applied for r in results):
        applied = next(
            r.sandbox.limits_applied for r in results if r.sandbox and r.sandbox.limits_applied
        )
        failed = {k: v for k, v in applied.items() if isinstance(v, str)}
        if failed:
            # Stated rather than assumed. On macOS RLIMIT_AS is refused
            # outright, so a run there had less containment than the module
            # describes, and a results table should say which.
            print(f"\n  containment note: {failed} did not apply on this platform")


if __name__ == "__main__":
    main()
