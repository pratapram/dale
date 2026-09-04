"""CLI entry point for the raw-data-in-prompt baseline (paper.md Section 4.2
part (C)).

Run:  uv run --env-file .env --extra agent python -m eval.run_baseline <use_case> [model]
e.g.  uv run --env-file .env --extra agent python -m eval.run_baseline uc3 claude-sonnet-5

Counting is the default and costs **no inference** — `anthropic.messages.count_tokens`
is a real HTTP call (so ANTHROPIC_API_KEY must be set) but runs no model, which
is what makes a whole scaling curve affordable. `--run` opts into the expensive
mode: actually answering the task with the entire dataset in the prompt.

`model` is a bare Anthropic model id (`claude-sonnet-5`), not pydantic-ai's
prefixed form — token counts come from the Anthropic SDK directly. `--run`
adds the `anthropic:` prefix itself. Token counts are model-specific, and this
default is *not* the same as `dale.agent.pick_model`'s live-run default
(`claude-haiku-4-5`): pass the id explicitly to match whatever model the trial
runs you are comparing against actually used.

Flags:
  --format csv|tsv|json   how the baseline serializes records (default csv).
                          CSV is the headline number: for these flat record
                          shapes JSON costs 2-3x more per row, so publishing a
                          JSON curve would inflate the baseline for a reason
                          unrelated to DALE. Pass `json` to show that gap, not
                          to report it as the baseline.
  --condition c|r|both    which baseline measurement condition to report:
                          `count` is the prompt alone, `run` adds the 628-token
                          envelope a --run request really carries (system
                          prompt, output tool, tool_choice), `both` (default)
                          shows them side by side. Quote one condition per
                          table — mixing them is what made Tables 1 and 2 of
                          the paper disagree.
  --count-only            (default) count tokens for both arms, no inference.
  --run                   also run the baseline through the model and grade it
                          against eval.use_cases.EXPECTED_ANSWERS. Costs real
                          money, and at large dataset sizes may not fit.
  --max-requests N        cap model requests per trial when --run is given.

For the scale curve, set $DALE_SCALE_ROWS and use `uc3_large` — same task,
same schema, only the row count changes.
"""

import argparse
import sys

try:
    from pydantic_ai.usage import UsageLimits

    from eval.baseline import FORMATS, AnthropicTokenCounter, count_arms, run_baseline_trial
    from eval.use_cases import USE_CASES
except ImportError as exc:
    # Only pydantic-ai's absence gets the friendly message. This block covers
    # four imports, and reporting "install the agent extra" for a broken
    # eval.baseline or a renamed eval.use_cases would send someone off fixing
    # their environment over a typo in this repo.
    if not (exc.name == "pydantic_ai" or (exc.name or "").startswith("pydantic_ai.")):
        raise
    print(
        "Missing the 'pydantic-ai' package. Install the agent extra:\n"
        "  uv sync --extra agent\n",
        file=sys.stderr,
    )
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run_baseline")
    parser.add_argument("use_case", choices=sorted(USE_CASES), metavar="use_case")
    parser.add_argument(
        "model",
        nargs="?",
        default="claude-sonnet-5",
        help="bare Anthropic model id, e.g. claude-sonnet-5 (no 'anthropic:' prefix)",
    )
    parser.add_argument("n", nargs="?", type=int, default=1, help="trials for --run (default 1)")
    parser.add_argument("--format", choices=FORMATS, default="csv", help="baseline serialization")
    parser.add_argument(
        "--privacy",
        action="store_true",
        help="count DALE's arm under privacy_mode — drops the auto-inspect peek block, so "
        "no real data value appears in the prompt at all (part (C)'s stronger claim)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--count-only",
        action="store_true",
        help="(default) count tokens for both arms; no inference, no cost",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="also run the baseline through the model and grade it (costs inference)",
    )
    parser.add_argument(
        "--condition",
        choices=("count", "run", "both"),
        default="both",
        help="which measurement condition to report for the baseline arm. 'count' is the "
        "prompt alone; 'run' is the prompt plus the 628-token envelope a --run request "
        "actually carries (system prompt, output tool, tool_choice); 'both' (default) "
        "prints them side by side. Mixing the two in one table is the bug this flag "
        "exists to make hard — see decision 5 in eval/baseline.py.",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        metavar="N",
        help="cap model requests per --run trial (pydantic-ai's own default is 50)",
    )
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="append an instruction to scan every record and not stop at a plausible "
        "number of matches. The E3 control for 'you prompted it badly'. This changes the "
        "arm, so a run with it must never be quoted as the baseline curve.",
    )
    parser.add_argument(
        "--thinking",
        nargs="?",
        const="on",
        default=None,
        metavar="LEVEL",
        help="enable extended thinking, optionally at an effort level (minimal, low, "
        "medium, high, xhigh). The E3 control for whether the cliff is a model answering "
        "without doing the work: both failing families answered in under 60 output "
        "tokens. Uses pydantic-ai's provider-agnostic setting so the treatment is the "
        "same across providers. Changes the arm; never quote it as the baseline curve.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        metavar="N",
        help="row count for uc3_large, equivalent to setting $DALE_SCALE_ROWS. A flag "
        "rather than an environment-variable prefix because `VAR=x cmd` is not statically "
        "analyzable and prompts for permission on every invocation. `scale_rows()` reads "
        "the variable at call time, which is what makes setting it here work.",
    )
    parser.add_argument(
        "--extra-body-file",
        metavar="PATH",
        default=None,
        help="JSON file merged into the request body, for a provider whose switch the "
        "generic --thinking setting does not reach. Alibaba's OpenAI-compatible endpoint "
        "takes {\"enable_thinking\": true} and ignores the OpenAI reasoning parameter "
        "without erroring, so without this a silently unapplied treatment would be "
        "reported as 'thinking did not help this model'. A file rather than an inline "
        "string so no JSON has to survive shell quoting.",
    )
    args = parser.parse_args()

    if args.rows is not None:
        import os

        from eval.use_cases import SCALE_ROWS_ENV

        if args.rows < 100:
            parser.error("--rows must be at least 100 (scale_rows' own floor)")
        os.environ[SCALE_ROWS_ENV] = str(args.rows)

    extra_body = None
    if args.extra_body_file:
        import json
        from pathlib import Path

        extra_body = json.loads(Path(args.extra_body_file).read_text())
        if not isinstance(extra_body, dict):
            parser.error("--extra-body-file must contain a JSON object")

    levels = {"minimal", "low", "medium", "high", "xhigh"}
    if args.thinking is not None and args.thinking != "on" and args.thinking not in levels:
        parser.error(f"--thinking takes no value or one of {sorted(levels)}")
    thinking = None if args.thinking is None else (True if args.thinking == "on" else args.thinking)

    # Same reasoning as run_trials.py: `--max-requests 0` is a real thing to
    # type and means the opposite of "unset", so it is rejected rather than
    # silently replaced by pydantic-ai's 50-request default.
    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1 (a trial needs at least one request)")

    # Token counting goes through the Anthropic SDK's count_tokens endpoint, so
    # it only means anything for an Anthropic model. A second-family run (E3)
    # passes a prefixed id such as `openai:gpt-5.6`; counting is skipped rather
    # than attempted against the wrong tokenizer, because a count produced by
    # Anthropic's tokenizer and labelled with another provider's model is worse
    # than no count at all.
    counting_model = args.model if ":" not in args.model else None
    if counting_model is not None:
        counter = AnthropicTokenCounter(counting_model)
        print(f"Counting context for {args.use_case} against {args.model}...\n", flush=True)
        counts = count_arms(
            args.use_case,
            counter,
            fmt=args.format,
            model=counting_model,
            privacy_mode=args.privacy,
            run_condition=args.condition in ("run", "both"),
        )
        print(counts.render(conditions=args.condition))
    elif not args.run:
        parser.error(
            f"{args.model!r} is not an Anthropic model id, so there is nothing to count. "
            "Pass --run to execute it, or pass a bare Anthropic id to count."
        )
    else:
        print(
            f"Skipping the token count: {args.model!r} is not an Anthropic model and this "
            "module counts with the Anthropic tokenizer.\n",
            flush=True,
        )

    if not args.run:
        return

    usage_limits = (
        UsageLimits(request_limit=args.max_requests) if args.max_requests is not None else None
    )
    model = args.model if ":" in args.model else f"anthropic:{args.model}"
    print(
        f"\nRunning {args.n} baseline trial(s) against {model}"
        + (" (+exhaustive-scan instruction)" if args.exhaustive else "")
        + (f" (+thinking={thinking})" if thinking is not None else "")
        + (f" (+extra_body={extra_body})" if extra_body else "")
        + "...\n",
        flush=True,
    )
    successes = 0
    for i in range(args.n):
        result = run_baseline_trial(
            i + 1,
            args.use_case,
            model,
            fmt=args.format,
            usage_limits=usage_limits,
            exhaustive=args.exhaustive,
            thinking=thinking,
            extra_body=extra_body,
        )
        successes += result.success
        outcome = "ok" if result.success else "FAILED"
        print(
            f"  [{i + 1}/{args.n}] {outcome} in {result.wall_clock_s:.1f}s — "
            f"{result.usage.input_tokens:,} in / {result.usage.output_tokens:,} out",
            flush=True,
        )
        if result.error:
            print(f"      error: {result.error}", flush=True)
        elif not result.success:
            print(f"      answer: {result.final_answer}", flush=True)
    print(f"\nbaseline correctness: {successes}/{args.n}")


if __name__ == "__main__":
    main()
