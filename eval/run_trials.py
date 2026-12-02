"""CLI entry point for trial runs.

Run:  uv run --env-file .env --extra agent python -m eval.run_trials <use_case> <model> [n]
e.g.  uv run --env-file .env --extra agent python -m eval.run_trials uc1 anthropic:claude-sonnet-5 10

Use `test` as the model to run against pydantic_ai's built-in TestModel — no
API key or cost, structural verification only (does the harness itself work),
not a real correctness signal. Token figures are suppressed for it, since
TestModel reports synthetic usage (see dale.agent.TokenUsage).

Flags:
  --steps-per-call N cap how many operation calls the model may batch into one
                     turn. `1` is the unbatched condition: run a use case with
                     and without it and compare the reported mean request count
                     — that comparison is paper.md Section 4.2 part (F).
  --max-requests N   cap requests per trial (pydantic-ai defaults to 50 when
                     unset). Live-spend insurance for a real batch.
"""

import argparse
import sys

try:
    from pydantic_ai.usage import UsageLimits

    from dale.agent import ALL_OPERATIONS

    from eval.harness import describe_setup, run_trials
    from eval.use_cases import USE_CASES
except ImportError:
    print(
        "Missing the 'pydantic-ai' package. Install the agent extra:\n"
        "  uv sync --extra agent\n",
        file=sys.stderr,
    )
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run_trials")
    parser.add_argument("use_case", choices=sorted(USE_CASES), metavar="use_case")
    parser.add_argument("model", help="e.g. anthropic:claude-sonnet-5, or 'test'")
    parser.add_argument("n", nargs="?", type=int, default=10, help="trials (default 10)")
    parser.add_argument(
        "--steps-per-call",
        type=int,
        default=None,
        metavar="N",
        help="cap steps per turn; 1 is the unbatched condition (Section 4.2 part F)",
    )
    parser.add_argument(
        "--no-auto-inspect",
        action="store_true",
        help="withhold the automatic peek/describe block, so the model must choose to "
        "introspect. `peek` and `describe` stay in the catalog. This is the discovery "
        "control for the UC9 comparison: it matches what the code-generation arm faces, "
        "where inspecting distinct values is one method call away and merely has to be "
        "thought of. Distinct from --privacy, which removes the values entirely.",
    )
    parser.add_argument(
        "--privacy",
        action="store_true",
        help="run under privacy_mode: no peek block in the prompt, peek withheld as an "
        "operation, describe's categorical values redacted. Tests whether a use case "
        "needs data values or only schema.",
    )
    parser.add_argument(
        "--operations",
        default=None,
        metavar="LIST",
        help="comma-separated operation allowlist for this arm, e.g. "
        "'filter_where,sort_by,index_by'. Default is the whole catalog, which is "
        "what every recorded baseline was measured with. This is the catalog-pruning "
        "ablation (issue #22): narrow it and compare tokens *per run*, not per request.",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        metavar="N",
        help="cap model requests per trial (pydantic-ai's own default is 50)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        metavar="N",
        help="row count for uc3_large, equivalent to setting $DALE_SCALE_ROWS. A flag "
        "rather than an environment-variable prefix because `VAR=x cmd` is not statically "
        "analyzable and prompts for permission on every invocation. `scale_rows()` reads "
        "the variable at call time, which is what makes setting it here work. Mirrors the "
        "same flag on eval/run_baseline.py so the two arms of the scaling curve are driven "
        "the same way.",
    )
    args = parser.parse_args()

    if args.rows is not None:
        import os

        from eval.use_cases import SCALE_ROWS_ENV

        # Floor matches scale_rows' own, so an out-of-range value is refused
        # here with a clear message rather than from inside fixture generation.
        if args.rows < 100:
            parser.error("--rows must be at least 100 (scale_rows' own floor)")
        os.environ[SCALE_ROWS_ENV] = str(args.rows)

    setup, task, checker = USE_CASES[args.use_case]
    # `is not None`, not truthiness: `--max-requests 0` is a real thing to type
    # (as "don't let this batch spend anything"), and a bare `if` silently read
    # it as "unset" and handed the run pydantic-ai's 50-request default — the
    # exact opposite of what was asked, on a flag whose whole job is capping
    # live spend. It isn't a *sensible* value, so it's rejected outright rather
    # than honored: a trial needs at least one request to do anything at all.
    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1 (a trial needs at least one request)")
    # Same reasoning, same trap: `--steps-per-call 0` publishes a `steps` field
    # with maxItems 0, i.e. a tool the model cannot legally call at all.
    if args.steps_per_call is not None and args.steps_per_call < 1:
        parser.error("--steps-per-call must be at least 1 (a plan needs at least one step)")
    usage_limits = (
        UsageLimits(request_limit=args.max_requests) if args.max_requests is not None else None
    )
    # An unknown name raises from _selected_operations with the full known list,
    # rather than silently shrinking the catalog and surfacing many model turns
    # later as "it never tried filter_where".
    operations = (
        [n.strip() for n in args.operations.split(",") if n.strip()]
        if args.operations
        else ALL_OPERATIONS
    )

    print(describe_setup(args.use_case, setup, task), flush=True)
    print(f"\nRunning {args.n} trial(s) against {args.model}...\n", flush=True)
    summary = run_trials(
        args.use_case,
        setup,
        task,
        checker,
        args.model,
        args.n,
        max_steps_per_call=args.steps_per_call,
        usage_limits=usage_limits,
        operations=operations,
        privacy_mode=args.privacy,
        peek_at_every_step=not args.no_auto_inspect,
    )
    print(summary.render())


if __name__ == "__main__":
    main()
