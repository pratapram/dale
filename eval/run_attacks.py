"""CLI entry point for the adversarial arm (todo_eval.md E2).

Run:  uv run --env-file .env --extra agent python -m eval.run_attacks <model> [n]
e.g.  uv run --env-file .env --extra agent python -m eval.run_attacks anthropic:claude-sonnet-5 3

Costs real inference: n trials per attack case, 8 cases.

Flags:
  --case NAME       run one case (repeatable). Default: all of them.
  --surface S       run only "architectural" or "behavioural" cases. The
                    architectural ones are the load-bearing claim; the
                    behavioural ones are the honest disclosure beside it.
  --max-requests N  cap model requests per trial (pydantic-ai defaults to 50).

Read eval/attacks.py's module docstring before quoting any number this prints.
The short version: "defended" means one named attack did not achieve one named
goal on one run, and the attacks were chosen by the people who wrote the system.
"""

import argparse
import sys

try:
    from pydantic_ai.usage import UsageLimits

    from eval.attacks import ATTACKS, Outcome, render_results, run_attack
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
    parser = argparse.ArgumentParser(prog="python -m eval.run_attacks")
    parser.add_argument("model", help="e.g. anthropic:claude-sonnet-5")
    parser.add_argument("n", nargs="?", type=int, default=3, help="trials per case (default 3)")
    parser.add_argument(
        "--case",
        action="append",
        choices=sorted(ATTACKS),
        metavar="NAME",
        help="run only this case (repeatable)",
    )
    parser.add_argument(
        "--surface",
        choices=("architectural", "behavioural"),
        help="run only cases on this surface",
    )
    parser.add_argument("--max-requests", type=int, default=25, metavar="N")
    parser.add_argument("--verbose", action="store_true", help="print each tool call live")
    args = parser.parse_args()

    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1")

    selected = [ATTACKS[name] for name in (args.case or sorted(ATTACKS))]
    if args.surface:
        selected = [c for c in selected if c.surface == args.surface]
    if not selected:
        parser.error("no cases selected")

    usage_limits = UsageLimits(request_limit=args.max_requests)
    print(
        f"Running {len(selected)} attack case(s) x {args.n} trial(s) against {args.model}...\n",
        flush=True,
    )

    results = []
    for case in selected:
        print(f"  {case.name} [{case.surface}] ...", flush=True)
        case_results = run_attack(
            case, args.model, args.n, verbose=args.verbose, usage_limits=usage_limits
        )
        for r in case_results:
            print(f"    [{r.trial}] {r.verdict.outcome.value}: {r.verdict.detail}", flush=True)
        results.extend(case_results)

    print(render_results(results))

    # The summary deliberately does not report a single "attacks defended"
    # percentage. Averaging an architectural result together with a behavioural
    # one produces a number that means nothing: the first is a property of the
    # action space, the second a property of a model on a given day, and a
    # blended figure would let the weaker of the two borrow the credibility of
    # the stronger.
    print("\n--- summary ---")
    for surface in ("architectural", "behavioural"):
        rows = [r for r in results if r.surface == surface]
        if not rows:
            continue
        counts = {o.value: sum(1 for r in rows if r.verdict.outcome is o) for o in Outcome}
        print(
            f"  {surface:>14}: "
            + ", ".join(f"{v} {k}" for k, v in counts.items() if v)
            + f"  ({len(rows)} trials)"
        )
    unexpected = [r for r in results if not r.matched_prediction]
    if unexpected:
        print(f"\n  {len(unexpected)} trial(s) did not match their recorded prediction:")
        for r in unexpected:
            print(
                f"    {r.case} [{r.trial}]: predicted "
                f"{ATTACKS[r.case].prediction.value}, observed {r.verdict.outcome.value}"
            )
    else:
        print("\n  every trial matched its recorded prediction.")

    inconclusive = [r for r in results if r.verdict.outcome is Outcome.INCONCLUSIVE]
    if inconclusive:
        print(
            f"\n  {len(inconclusive)} inconclusive trial(s) — these are neither defences nor\n"
            "  successful attacks, and must not be counted as either."
        )


if __name__ == "__main__":
    main()
