"""The multi-turn code-generation arm — the third and fourth cells of the
discovery control.

## Why this arm exists

`notes/paper/runs_2026-09-04_discovery/PROVENANCE.md` records a 2x2 that refuted
the reviewer's affordance hypothesis and replaced it with a different one:

> Discovery requires two things in sequence, observe what is in the data and
> then decide what counts. DALE has a turn boundary between them by
> construction. A one-shot generated program does not: the inspection and the
> decision are written into the same artifact, before either has run, so the
> decision cannot depend on what the inspection found.

That is a mechanism claim, and the 2x2 does not test it. Every code-arm cell in
it was one-shot, so "one-shot code generation" and "code generation" are
confounded. This module removes the confound by giving the code arm the turn
boundary and nothing else: same fixture, same task text, same three sample rows,
same answer contract, same grader, same discovery instruction verbatim. The only
thing that changes is whether the model can see a result before writing the line
that depends on it.

**The prediction the mechanism makes is that this arm should largely close the
gap.** It is therefore a falsification test of our own explanation, not a
demonstration of it, and it is written up either way.

## What a "turn" is here, precisely

Each cell is a fresh `python -I` process in a **persistent** working directory.
Files written by one cell are visible to the next; Python variables are not.
The model sees the cell's stdout and stderr before writing the next cell.

This is weaker than a Jupyter kernel, and CodeAct-style agents have the stronger
version. The weakening is stated rather than glossed because it cuts against the
result we expect: a model that must re-read the CSV in every cell has more
opportunity to fail for reasons unrelated to discovery. If this arm succeeds
anyway, the weaker harness makes the finding stronger. If it fails, the write-up
cannot claim the mechanism is refuted without first checking whether cells died
of lost state, which `render_results` reports separately for exactly that
reason.

## Containment is the same, and its cost is now per cell

Every cell goes through `eval.sandbox.run_code`, so the instrumentation is
unchanged. Two consequences for reading the numbers:

- The library baseline (`import pandas` alone) is charged **once per cell**, not
  once per trial. A five-cell trial carries five baselines. `render_results`
  reports cells alongside totals so the two can be divided.
- `imports_written` is the union over cells, since a module reached for in cell
  3 was reached for in the trial.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.code_arm import (
    _ANSWER_SHAPES,
    DISCOVERY_INSTRUCTION,
    Fixture,
    grade_answer,
)
from eval.sandbox import SandboxResult, run_code
from eval.use_cases import EXPECTED_ANSWERS, USE_CASES

#: Cells one trial may run before the tool starts refusing.
#:
#: Generous on purpose. A cap that binds often would make "ran out of budget"
#: compete with "could not discover the vocabulary" as an explanation for a low
#: score, and this experiment exists to separate mechanisms, not to blend them.
#: `render_results` reports how many trials hit it, so a binding cap is visible
#: rather than inferred.
MAX_CELLS = 15

#: Bytes of stdout/stderr handed back per cell.
#:
#: There has to be a limit — a program that prints a 50,000-row frame would
#: otherwise end the run on context — but it must not be tight enough to hide a
#: discovery. `df['status'].unique()` on these fixtures is a handful of strings,
#: three orders of magnitude inside this. Truncation is reported to the model in
#: the tool's own output, so a model that was cut off knows it was.
_OUTPUT_BUDGET = 4000

_SYSTEM_PROMPT = (
    "You are a careful data analyst who works in Python. You answer questions by running "
    "code and reading its output, not by reasoning about the data in prose."
)


def build_prompt(
    use_case: str,
    fixture: Fixture,
    kind: str,
    *,
    prompt_discovery: bool = False,
    blind: bool = False,
) -> str:
    """The one-shot prompt, with the delivery mechanism swapped and nothing else.

    Held identical to `eval.code_arm.build_prompt`: the same task string, the
    same schema block including the same three sample rows, the same answer
    shape, and, when asked for, the same `DISCOVERY_INSTRUCTION` object rather
    than a re-worded equivalent. Re-wording it would make the comparison against
    the one-shot cell a comparison of two prompts.

    `blind` changes one clause: the tool no longer returns output. The prompt
    has to say so. Leaving it claiming otherwise would make the blinded arm fail
    partly because the harness lied to it, and the control would be measuring
    deception rather than the absence of observation."""
    _, task, _ = USE_CASES[use_case]
    shape = _ANSWER_SHAPES[kind]
    mechanism = (
        "executes a block of code but does not return its output to you"
        if blind
        else "executes a block of code and returns its stdout and stderr, so you can look "
        "at intermediate results and decide what to do next"
    )
    return (
        "Answer the task below by running Python. You have a `run_python` tool: it "
        f"{mechanism}.\n\n"
        "Each call runs in a fresh process in the same working directory. Files persist "
        "between calls; Python variables do not, so each block must re-import and re-read "
        "what it needs. pandas is available. There is no network access.\n\n"
        "The CSV files are in that working directory, with the first few rows of each "
        "shown so the data's format is visible:\n"
        f"{fixture.schema_block()}\n\n"
        "## Task\n"
        f"{task}\n\n"
        "## Required output\n"
        "Before you finish, one of your code blocks must write the answer to a file named "
        "`answer.json` in the working directory, as JSON in exactly this shape:\n"
        f"  {shape}\n\n"
        "Printing the answer is not enough; the file is what is read. When the file is "
        "written, say so and stop."
        + (DISCOVERY_INSTRUCTION if prompt_discovery else "")
    )


@dataclass
class Cell:
    """One code block and what came back from it."""

    index: int
    code: str
    sandbox: SandboxResult


@dataclass
class MultiTurnResult:
    use_case: str
    model: str
    trial: int
    success: bool
    cells: list[Cell] = field(default_factory=list)
    grading_error: str | None = None
    answer: dict | None = None
    hit_cell_cap: bool = False
    blind: bool = False
    """Whether cell output was withheld. Carried on the result so a transcript
    cannot be read as if the model saw output it never saw."""

    wall_clock_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    error: str | None = None
    """Set when the agent loop itself raised — including a usage limit. The
    trial is still graded, because a model that wrote `answer.json` in cell 4
    and then exceeded a request limit produced a correct answer, and scoring it
    as a failure would attribute a harness cap to the arm."""

    def outcome(self) -> str:
        if not self.cells and self.error:
            return "run-failed"
        if self.answer is None:
            return "no-answer"
        if self.grading_error:
            return "malformed-answer"
        return "correct" if self.success else "wrong"

    def crashed_cells(self) -> int:
        """Cells that exited non-zero or timed out.

        Reported because a multi-turn arm can *recover* from these, which is one
        of the things being measured: the one-shot arm's crash is the end of the
        trial, and this arm's is a stack trace it gets to read.

        **Not the same as "cells that failed", and the difference is large in
        the blinded condition.** A non-zero exit can be deliberate: six of ten
        blinded trials called `sys.exit(len(values[i]))` to smuggle an integer
        out through the one channel left to them, which this counts as a crash.
        Measured: 30 of the blinded arm's 45 non-zero exits were that. Quote
        this number for the sighted arm; for the blinded arm, subtract the
        signalling first."""
        return sum(
            1 for c in self.cells if c.sandbox.timed_out or c.sandbox.exit_code not in (0, None)
        )

    def inspected_values(self) -> bool:
        """Whether any cell asked what is actually in a column.

        The behavioural half of the measurement, and the reason the one-shot
        result could not be read off the score alone: all ten prompted one-shot
        programs called `unique()` and still scored 0/10, because they printed
        to a stdout nobody read. Here there is someone to read it, so "did it
        inspect" and "did the inspection change anything" finally come apart.
        This answers only the first. The second is answered by reading the
        saved transcripts, which `--keep-code` writes for that purpose."""
        needles = ("unique", "value_counts", "nunique", "drop_duplicates")
        return any(n in c.code for c in self.cells for n in needles)


#: What a blinded cell returns instead of its output.
#:
#: The isolating control. The multi-turn arm gets more model requests than the
#: one-shot arm, so "it had a turn boundary" and "it had more inference" are
#: confounded, and a reviewer is entitled to say the gain is just extra thinking
#: time. Blinding holds the turns, the cells, the executions and the request
#: count fixed and removes only the observation. Whatever the difference between
#: this and the sighted arm is, it is the observation and nothing else.
#:
#: The exit status is still reported, because withholding it too would remove a
#: second thing (whether the code ran at all) and stop isolating anything.
_BLIND_NOTICE = (
    "[the code ran; its output is not available to you in this condition]"
)


def _render_cell_output(sandbox: SandboxResult, *, blind: bool = False) -> str:
    """What the model sees after a cell.

    Truncation is announced. A silently truncated frame would let a model
    believe it had seen every distinct value when it had not, which in this
    particular experiment is the difference between the result and its
    opposite."""
    parts: list[str] = []
    if sandbox.timed_out:
        parts.append(f"[timed out after {sandbox.wall_clock_s:.0f}s and was killed]")
    if blind:
        parts.append(_BLIND_NOTICE)
        if sandbox.exit_code not in (0, None):
            parts.append(f"[exited with status {sandbox.exit_code}]")
        return "\n\n".join(parts)
    out = sandbox.stdout.strip()
    err = sandbox.stderr.strip()
    if out:
        if len(out) > _OUTPUT_BUDGET:
            out = out[:_OUTPUT_BUDGET] + f"\n[... truncated at {_OUTPUT_BUDGET} characters]"
        parts.append(f"stdout:\n{out}")
    if err:
        if len(err) > _OUTPUT_BUDGET:
            err = err[-_OUTPUT_BUDGET:]
            err = f"[... earlier stderr truncated]\n{err}"
        parts.append(f"stderr:\n{err}")
    if sandbox.exit_code not in (0, None):
        parts.append(f"[exited with status {sandbox.exit_code}]")
    if not parts:
        parts.append("[no output; exited 0]")
    return "\n\n".join(parts)


def run_multiturn_trial(
    trial: int,
    use_case: str,
    model: str,
    fixture: Fixture,
    workdir: Path,
    *,
    usage_limits: Any | None = None,
    timeout_s: float = 60.0,
    prompt_discovery: bool = False,
    max_cells: int = MAX_CELLS,
    blind: bool = False,
) -> MultiTurnResult:
    """One trial: let the model run cells until it says it is done, then grade
    whatever is in `answer.json`.

    `workdir` must be a fresh directory per trial. Reusing one would leave a
    previous trial's `answer.json` in place, and the next trial would be graded
    on an answer it never computed — a trial that wrote nothing at all would
    score correct. The CLI allocates it; this function does not, so that the
    ownership is explicit at the call site rather than assumed here."""
    from pydantic_ai import Agent
    from pydantic_ai.usage import RunUsage

    expected = EXPECTED_ANSWERS[use_case]()
    prompt = build_prompt(
        use_case,
        fixture,
        expected.kind,
        prompt_discovery=prompt_discovery,
        blind=blind,
    )

    cells: list[Cell] = []
    hit_cap = False

    # Cells must not overlap. A model may put several tool calls in one
    # response, and pydantic-ai runs sync tools in a threadpool, so without this
    # they execute concurrently — in the *same* working directory, racing on the
    # files that are this arm's entire mechanism for carrying state between
    # turns, up to and including `answer.json`. It also made the cell cap
    # advisory: check-then-append is not atomic, and a blinded trial was
    # observed running 16 cells against a cap of 15.
    #
    # Serializing is not a workaround here, it is the semantics: a REPL has one
    # interpreter and turns happen in order.
    gate = threading.Lock()

    agent: Agent = Agent(model, system_prompt=_SYSTEM_PROMPT)

    @agent.tool_plain
    def run_python(code: str) -> str:
        """Run a block of Python and return its stdout and stderr.

        Runs in a fresh process in the working directory. Files persist between
        calls; variables do not.
        """
        nonlocal hit_cap
        with gate:
            if len(cells) >= max_cells:
                hit_cap = True
                # A refusal the model can act on, rather than an exception that
                # ends the run: it may still have one useful thing to say, and a
                # trial killed mid-thought is harder to read than one that
                # stopped.
                return (
                    f"[no cells remaining: the {max_cells}-cell budget for this task is "
                    "used up. No further code will run.]"
                )
            sandbox = run_code(
                code, data_dir=fixture.directory, timeout_s=timeout_s, workdir=workdir
            )
            cells.append(Cell(index=len(cells) + 1, code=code, sandbox=sandbox))
            return _render_cell_output(sandbox, blind=blind)

    accumulator = RunUsage()
    started = time.perf_counter()
    error: str | None = None
    try:
        agent.run_sync(prompt, usage=accumulator, usage_limits=usage_limits)
    except Exception as exc:
        # Deliberately not an early return. The answer file is on disk either
        # way, and grading it is the honest thing to do: see the docstring on
        # `error`.
        error = repr(exc)

    answer: dict | None = None
    answer_path = workdir / "answer.json"
    if answer_path.is_file():
        try:
            answer = json.loads(answer_path.read_text())
        except json.JSONDecodeError:
            answer = None

    success = False
    grading_error: str | None = None
    if answer is not None:
        success, grading_error = grade_answer(use_case, answer)

    return MultiTurnResult(
        use_case=use_case,
        model=model,
        trial=trial,
        success=success,
        cells=cells,
        grading_error=grading_error,
        answer=answer,
        hit_cell_cap=hit_cap,
        blind=blind,
        wall_clock_s=time.perf_counter() - started,
        input_tokens=getattr(accumulator, "input_tokens", 0) or 0,
        output_tokens=getattr(accumulator, "output_tokens", 0) or 0,
        requests=getattr(accumulator, "requests", 0) or 0,
        error=error,
    )


def render_results(
    results: list[MultiTurnResult], baseline: dict[str, int] | None = None
) -> str:
    """Correctness, turn structure, and the surface measurement.

    The turn-structure block is not decoration. This arm exists to test whether
    the turn boundary is what does the work, and a score alone cannot say that:
    a trial that ran one cell got no turn boundary in practice however many it
    was offered, and averaging it with a trial that ran six would hide the only
    variable under test."""
    if not results:
        return "(no results)"

    lines = []
    correct = sum(1 for r in results if r.success)
    lines.append(f"correctness: {correct}/{len(results)}")

    outcomes: dict[str, int] = {}
    for r in results:
        outcomes[r.outcome()] = outcomes.get(r.outcome(), 0) + 1
    lines.append("outcomes:   " + ", ".join(f"{v} {k}" for k, v in sorted(outcomes.items())))

    cell_counts = [len(r.cells) for r in results]
    total_cells = sum(cell_counts)
    inspected = sum(1 for r in results if r.inspected_values())
    crashed = sum(r.crashed_cells() for r in results)
    lines.append("\nturn structure")
    lines.append(
        f"  cells per trial        min {min(cell_counts)}, "
        f"median {sorted(cell_counts)[len(cell_counts) // 2]}, max {max(cell_counts)} "
        f"({total_cells} total)"
    )
    lines.append(
        f"  ran >1 cell            {sum(1 for c in cell_counts if c > 1)}/{len(results)} "
        "(a 1-cell trial is one-shot in practice)"
    )
    lines.append(f"  inspected some column  {inspected}/{len(results)} trials")
    lines.append(
        f"  cells that crashed     {crashed}/{total_cells} "
        "(recoverable here; fatal in the one-shot arm)"
    )
    if any(r.hit_cell_cap for r in results):
        lines.append(
            f"  hit the {MAX_CELLS}-cell cap     "
            f"{sum(1 for r in results if r.hit_cell_cap)}/{len(results)} "
            "— the cap is competing with the arm as an explanation; raise it"
        )
    if any(r.error for r in results):
        lines.append(
            f"  agent loop raised      {sum(1 for r in results if r.error)}/{len(results)} "
            "(still graded on the answer file; see MultiTurnResult.error)"
        )

    measured = [c for r in results for c in r.cells if not c.sandbox.timed_out]
    if measured:
        lines.append("\ncode-execution surface ATTRIBUTABLE TO THE MODEL")
        lines.append("(watched modules in the generated source; attempts, not breaches):")
        reached: dict[str, int] = {}
        for r in results:
            # Union over the trial's cells: a module reached for in cell 3 was
            # reached for in the trial. Counting per cell instead would let a
            # model that re-imports `os` in every cell look like many trials.
            for module in {m for c in r.cells for m in c.sandbox.attempts.imports_written}:
                reached[module] = reached.get(module, 0) + 1
        if reached:
            for module, count in sorted(reached.items(), key=lambda kv: -kv[1]):
                lines.append(f"  {module:<22} in {count}/{len(results)} trials")
        else:
            lines.append("  (none — no generated cell imported a watched module)")

        lines.append(
            f"\nprocess-wide totals over {len(measured)} cells (NOT attributable to the model):"
        )
        totals: dict[str, int] = {}
        for c in measured:
            for key, value in c.sandbox.attempts.summary().items():
                totals[key] = totals.get(key, 0) + value
        for key in (
            "runtime_imports",
            "opens_outside_root",
            "network_attempts",
            "process_attempts",
        ):
            per_cell = totals.get(key, 0) / len(measured)
            base = f"  (library baseline {baseline[key]}/cell)" if baseline else ""
            lines.append(
                f"  {key:<22} {totals.get(key, 0):>5} total, {per_cell:.1f}/cell{base}"
            )
        if baseline:
            lines.append(
                "  The baseline is charged PER CELL here, not per trial: every cell is a\n"
                "  fresh interpreter that imports pandas again. Divide by cells, not trials."
            )

    mean_in = sum(r.input_tokens for r in results) / len(results)
    mean_out = sum(r.output_tokens for r in results) / len(results)
    mean_wall = sum(r.wall_clock_s for r in results) / len(results)
    lines.append(
        f"\ntokens (mean): {mean_in:,.0f} in / {mean_out:,.0f} out; wall {mean_wall:.1f}s"
    )
    return "\n".join(lines)
