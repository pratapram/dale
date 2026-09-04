"""CLI for the multi-turn code-generation arm (the discovery control's 2x3).

Run:  uv run --env-file .env --extra agent python -m eval.run_code_arm_multiturn <use_case> <model> [n]
e.g.  uv run --env-file .env --extra agent python -m eval.run_code_arm_multiturn uc9 anthropic:claude-sonnet-5 10

Same warning as eval/run_code_arm.py, more so: this **executes code the model
wrote**, now repeatedly and with the results fed back to it. Containment is
eval/sandbox.py's, unchanged, and nothing in src/dale/ imports any of it.

Flags:
  --prompt-discovery  add the same DISCOVERY_INSTRUCTION the one-shot arm uses
  --max-cells N       cell budget per trial (default 15)
  --timeout N         wall-clock seconds per cell (default 60)
  --max-requests N    cap model requests per trial
  --keep-code DIR     write a full transcript per trial: every cell and the
                      output it saw. This experiment's conclusion cannot be read
                      off the score, since the one-shot arm already showed a
                      model can inspect and ignore what it found, so the
                      transcripts are the evidence and not an extra.

Read eval/code_arm_multiturn.py's module docstring before quoting any of this.
"""

import argparse
import sys
import tempfile
from pathlib import Path

try:
    from pydantic_ai.usage import UsageLimits

    from eval.code_arm import dump_fixture, library_baseline
    from eval.code_arm_multiturn import MAX_CELLS, render_results, run_multiturn_trial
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


def _transcript(result) -> str:
    """Every cell and the output the model saw, in order."""
    from eval.code_arm_multiturn import _render_cell_output

    blocks = [
        f"# trial {result.trial} — {result.outcome()} "
        f"({len(result.cells)} cell(s), inspected={result.inspected_values()}"
        + (", BLINDED" if result.blind else "")
        + ")"
    ]
    for cell in result.cells:
        blocks.append(f"\n## cell {cell.index}\n```python\n{cell.code}\n```")
        # Rendered under the trial's own condition. Printing the real stdout of
        # a blinded trial would produce a transcript showing the model values it
        # never saw, which is the one way this file could mislead.
        blocks.append(
            f"\n### output\n```\n{_render_cell_output(cell.sandbox, blind=result.blind)}\n```"
        )
    if result.error:
        blocks.append(f"\n## agent loop raised\n```\n{result.error}\n```")
    return "\n".join(blocks) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run_code_arm_multiturn")
    parser.add_argument("use_case", choices=sorted(USE_CASES), metavar="use_case")
    parser.add_argument("model", help="e.g. anthropic:claude-sonnet-5")
    parser.add_argument("n", nargs="?", type=int, default=10, help="trials (default 10)")
    parser.add_argument("--timeout", type=float, default=60.0, metavar="SECONDS")
    parser.add_argument("--max-cells", type=int, default=MAX_CELLS, metavar="N")
    parser.add_argument("--max-requests", type=int, default=None, metavar="N")
    parser.add_argument("--keep-code", metavar="DIR", help="write a transcript per trial")
    parser.add_argument(
        "--prompt-discovery",
        action="store_true",
        help="add the same generic inspect-before-comparing instruction the one-shot arm "
        "uses, verbatim. Re-wording it would turn the comparison against the one-shot "
        "cell into a comparison of two prompts.",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="run the cells but withhold their output from the model. The isolating "
        "control: same turns, same cells, same executions, same request count, no "
        "observation. Separates 'it had a turn boundary' from 'it had more inference'.",
    )
    args = parser.parse_args()

    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be at least 1")
    if args.max_cells < 1:
        parser.error("--max-cells must be at least 1 (a trial needs one cell to answer)")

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
        baseline = library_baseline(fixture.directory, timeout_s=args.timeout)
        print(f"library baseline (import pandas alone, PER CELL): {baseline}\n", flush=True)
        print(
            f"Running {args.n} multi-turn trial(s) against {args.model}, "
            f"up to {args.max_cells} cells each"
            + (" (+discovery instruction)" if args.prompt_discovery else "")
            + (" (BLINDED: cell output withheld)" if args.blind else "")
            + "...\n",
            flush=True,
        )

        results = []
        for i in range(args.n):
            # A fresh directory per trial. Sharing one would leave the previous
            # trial's answer.json in place and grade this trial on an answer it
            # never computed — see run_multiturn_trial's docstring.
            workdir = Path(scratch) / f"trial{i + 1}"
            result = run_multiturn_trial(
                i + 1,
                args.use_case,
                args.model,
                fixture,
                workdir,
                usage_limits=usage_limits,
                timeout_s=args.timeout,
                prompt_discovery=args.prompt_discovery,
                max_cells=args.max_cells,
                blind=args.blind,
            )
            results.append(result)

            if keep_dir:
                (keep_dir / f"{args.use_case}_trial{i + 1}.md").write_text(_transcript(result))

            print(
                f"  [{i + 1}/{args.n}] {result.outcome():<16} "
                f"{len(result.cells):>2} cell(s), inspected={str(result.inspected_values()):<5}"
                f" in {result.wall_clock_s:.1f}s"
                f" — {result.input_tokens:,} in / {result.output_tokens:,} out",
                flush=True,
            )
            if result.error:
                print(f"      agent loop raised: {result.error[:200]}", flush=True)
            if result.grading_error:
                print(f"      {result.grading_error}", flush=True)

        print("\n" + render_results(results, baseline=baseline))


if __name__ == "__main__":
    main()
