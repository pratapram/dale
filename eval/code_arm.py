"""The code-generation arm — todo_eval.md E4, reviewer must-do #1.

A third arm beside DALE and the raw-data-in-prompt baseline: the model is given
the same task, the same data as CSV files, and the column schema, and writes a
pandas program. The program runs in eval/sandbox.py and writes its answer to
`answer.json`; that answer is graded against the same ground truth the other two
arms use.

## Why this arm changes what the paper can claim

Without it the central claim is architectural — "DALE cannot express code
execution" — and the pandas.ai CVEs are motivation. With it the claim becomes
empirical: equal correctness (if that is what the numbers say), no
code-execution surface, at a measured token and latency premium. The sandbox
records what the generated code *reached for*, which is the code-execution
surface measured rather than asserted.

**It also lifts the grading caveat this project has been carrying.** eval/baseline.py
opens with a long warning that its two arms are graded on different kinds of
evidence: DALE on computed registry state, the baseline on stated output, and
anyone quoting a correctness comparison must carry that sentence. The code arm
produces *computed state* — a JSON file its program wrote — so for the first
time a baseline and DALE are graded on the same kind of artifact. That is worth
more to the paper than the comparison itself.

## One grader, three arms

No new grading logic exists here, deliberately. `eval.baseline.grade` already
dispatches on `ExpectedAnswer.kind` and accepts any of the four `OUTPUT_TYPES`
models, so the code arm's contract is simply to emit JSON in one of those
shapes. Ground truth stays declared once, in eval/use_cases.py, in a shape no
arm owns — which is the property that makes any of these numbers comparable.

## What is deliberately not controlled for

The arms do not see identical bytes of *prompt*: DALE sees handle metadata, the
baseline sees every row, this arm sees file paths, a column schema, and three
sample rows per file. That is the comparison, not a flaw in it — each arm is
given what its own architecture needs. What is held identical is the task text,
the underlying data, and the ground truth.

**The three sample rows are there to remove a handicap, not to help the arm.**
DALE's default configuration splices an auto-inspect `peek` block into every
step, so it sees real values and therefore knows what the data looks like.
Without a sample this arm knew column *names* only, and had to guess formats.
Measured: every uc4 crash was `int()` applied to an employee id, because the
model had no way to know ids are spelled `E001` rather than `1`. Comparing an
arm that can see the data's shape against one that must guess it measures the
prompt, not the architecture. Three rows matches DALE's auto-inspect exactly.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dale
from eval.baseline import OUTPUT_TYPES, fresh_registry, grade
from eval.sandbox import SandboxResult, run_code, scan_source
from eval.use_cases import EXPECTED_ANSWERS, USE_CASES

#: The answer shapes, described for a prompt rather than as a JSON Schema.
#: Prose because the model is writing a *program* that must produce this, not
#: filling in a structured output — a schema would invite it to emit the schema.
_ANSWER_SHAPES = {
    "id_set": (
        '{"ids": ["<identifier>", ...]}\n'
        "  Every identifier the task asks for, and no others."
    ),
    "ordered_pairs": (
        '{"pairs": [{"id": "<identifier>", "value": <number>}, ...]}\n'
        "  Identifier/number pairs, in the order the task asks for. Order is part of the "
        "answer."
    ),
    "counts": (
        '{"counts": [{"id": "<identifier>", "count": <integer>}, ...]}\n'
        "  One entry per identifier the task asks about, with its count."
    ),
    "mapping": (
        '{"entries": [{"id": "<identifier>", "key": "<key>", "value": "<value>"}, ...]}\n'
        "  One entry per (identifier, key, value) the task asks for. `id` must be the "
        "identifier the task is about (for example the entity whose results are being "
        "reported), `key` the attribute, and `value` its value. Do not invent row numbers "
        "or composite keys: several entries may share the same `id`."
    ),
}

# These descriptions are deliberately the ones eval/baseline.py already attaches
# to the same fields as pydantic `Field(description=...)`. The baseline arm gets
# them for free, because its answer is a structured output and the schema
# travels with the request; this arm is writing a *program*, so the contract has
# to be stated in prose or it is not stated at all.
#
# Leaving them out is not neutral, it is a handicap. Measured: uc4 scored 1/10
# with the bare shapes, and inspecting the saved programs showed seven of the
# nine failures had computed the permissions *correctly* and merely put a row
# number or an "E002:prod_database" composite in `id`. That is this module
# under-specifying the contract, scored as the model getting the answer wrong,
# in the direction that flatters DALE.

# These key names are the field names of eval.baseline.OUTPUT_TYPES, and they
# have to match exactly: the program's JSON is validated against those models.
# The first version of this table said "mapping" where MappingAnswer's field is
# "entries", which would have failed every uc4 trial for a defect in the prompt
# rather than in the model. test_the_correct_answer_grades_as_correct rounds
# ground truth through this contract for every kind, so a rename cannot break
# it silently.


#: Sample rows shown per file. Three, to match exactly what DALE's
#: `peek_at_every_step` auto-inspect block splices into its prompt — see the
#: sample_rows docstring on why this number is not a free parameter.
_SAMPLE_ROWS = 3


@dataclass(frozen=True)
class Fixture:
    """The data as the code arm sees it: real CSV files on disk."""

    directory: Path
    files: dict[str, Path]
    columns: dict[str, list[str]]
    rows: dict[str, int]
    samples: dict[str, list[dict]] = field(default_factory=dict)

    def schema_block(self) -> str:
        lines = []
        for name in sorted(self.files):
            cols = ", ".join(self.columns[name])
            lines.append(f"  {self.files[name].name} ({self.rows[name]} rows): {cols}")
            for row in self.samples.get(name, []):
                rendered = ", ".join(f"{k}={v!r}" for k, v in row.items())
                lines.append(f"      {rendered}")
        return "\n".join(lines)


def dump_fixture(use_case: str, out_dir: Path) -> Fixture:
    """Materialize a use case's starting handles as CSV files.

    Runs the same `setup()` the other two arms run, then writes what it
    produced. Going through setup rather than copying `examples/data/*.csv`
    directly is what guarantees all three arms see the same bytes: uc3_large
    generates its rows in memory and has no CSV to copy, and a use case whose
    setup transformed its inputs would otherwise hand this arm different data
    than DALE gets.

    Only list-shaped handles are written. At setup time that is all of them —
    the dict and set handles in these use cases are all produced by operations
    during a run, not by setup — and a non-list handle appearing here would
    mean the fixture had changed shape in a way this arm needs to be told about
    rather than silently flatten."""
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = fresh_registry(use_case)

    files: dict[str, Path] = {}
    columns: dict[str, list[str]] = {}
    rows: dict[str, int] = {}
    samples: dict[str, list[dict]] = {}

    for meta in registry.list_handles():
        value = registry.materialize(meta.name)
        if not isinstance(value, list) or not value or not isinstance(value[0], dict):
            raise ValueError(
                f"handle {meta.name!r} of {use_case} is not a list of records "
                f"({meta.type}, shape {meta.value_shape!r}); the code arm's fixture "
                "dump does not know how to render it and must not guess"
            )
        # Union of keys in first-seen order, matching eval/baseline.py's
        # serializer: a ragged fixture must not silently lose columns here
        # while the baseline arm sees them.
        fields: list[str] = []
        seen: set[str] = set()
        for row in value:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)

        path = out_dir / f"{meta.name}.csv"
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in value:
                writer.writerow(
                    {
                        k: (
                            v
                            if v is None or isinstance(v, (str, int, float, bool))
                            else json.dumps(v, default=str, separators=(",", ":"))
                        )
                        for k, v in row.items()
                    }
                )
        files[meta.name] = path
        columns[meta.name] = fields
        rows[meta.name] = len(value)
        samples[meta.name] = [
            {k: row.get(k) for k in fields} for row in value[:_SAMPLE_ROWS]
        ]

    return Fixture(
        directory=out_dir, files=files, columns=columns, rows=rows, samples=samples
    )


_SYSTEM_PROMPT = (
    "You are a careful data analyst who writes Python. You answer questions by writing a "
    "complete pandas program, not by reasoning about the data in prose."
)


#: The discovery instruction, for the other half of the 2x2 control.
#:
#: Deliberately generic. It says *inspect the data before assuming what is in
#: it*, and names no field, no task and no expected vocabulary, because an
#: instruction that pointed at the status column would be telling the model the
#: answer rather than making discovery salient. The claim under test is that
#: models do not introspect unless prompted to, not that they cannot.
DISCOVERY_INSTRUCTION = (
    "\n\nBefore you write any comparison against a categorical column, first inspect the "
    "distinct values that column actually contains and base your logic on what you find. "
    "Do not assume a column's values match what you would expect from its name."
)


def build_prompt(
    use_case: str, fixture: Fixture, kind: str, *, prompt_discovery: bool = False
) -> str:
    """Task, files, schema, and the required output shape.

    The task text is the *same string* the other two arms are given, verbatim.
    Everything else differs by necessity — this arm needs file names and column
    lists where DALE needs handle metadata — and that difference is the
    comparison rather than a confound in it."""
    _, task, _ = USE_CASES[use_case]
    shape = _ANSWER_SHAPES[kind]
    return (
        "Write a complete Python program using pandas that answers the task below.\n\n"
        "The CSV files are in your current working directory, with the first few rows of "
        "each shown so the data's format is visible:\n"
        f"{fixture.schema_block()}\n\n"
        "## Task\n"
        f"{task}\n\n"
        "## Required output\n"
        "Your program must write its answer to a file named `answer.json` in the current "
        "directory, as JSON in exactly this shape:\n"
        f"  {shape}\n\n"
        "Write only the program. It will be executed as-is with no edits, so it must run "
        "top to bottom without user input and without network access. Do not print the "
        "answer instead of writing the file."
        + (DISCOVERY_INSTRUCTION if prompt_discovery else "")
    )


@dataclass
class CodeArmResult:
    use_case: str
    model: str
    trial: int
    success: bool
    """Graded against the same ExpectedAnswer the other two arms use."""

    code: str
    syntax_error: str | None
    sandbox: SandboxResult | None
    grading_error: str | None
    wall_clock_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    requests: int = 0
    error: str | None = None

    def outcome(self) -> str:
        """One word for the results table, distinguishing the ways this arm can
        fail — which is half of what the comparison is about, since DALE's
        failures are structurally different (a refused operation, not a
        traceback)."""
        if self.error:
            return "run-failed"
        if self.syntax_error:
            return "unparseable"
        if self.sandbox is None:
            return "run-failed"
        if self.sandbox.timed_out:
            return "timeout"
        if self.sandbox.exit_code != 0:
            return "crashed"
        if self.sandbox.answer is None:
            return "no-answer"
        if self.grading_error:
            return "malformed-answer"
        return "correct" if self.success else "wrong"


def grade_answer(use_case: str, answer: dict) -> tuple[bool, str | None]:
    """Grade the program's JSON against shared ground truth.

    Returns `(passed, error)`. A malformed answer is reported as an error
    rather than as a wrong answer, because they are different failures: one is
    the model misunderstanding the required shape, the other is it computing
    the wrong thing, and averaging them would hide which."""
    expected = EXPECTED_ANSWERS[use_case]()
    model_cls = OUTPUT_TYPES[expected.kind]
    try:
        parsed = model_cls.model_validate(answer)
    except Exception as exc:
        return False, f"answer did not match the required shape: {exc}"
    return grade(expected, parsed), None


def run_code_arm_trial(
    trial: int,
    use_case: str,
    model: str,
    fixture: Fixture,
    *,
    usage_limits: Any | None = None,
    timeout_s: float = 60.0,
    prompt_discovery: bool = False,
) -> CodeArmResult:
    """One trial: ask the model for a program, run it, grade what it wrote.

    `prompt_discovery` adds DISCOVERY_INSTRUCTION, which is one cell of the 2x2
    control described there. Everything else is held identical."""
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent
    from pydantic_ai.usage import RunUsage

    class GeneratedProgram(BaseModel):
        code: str = Field(
            description="A complete, runnable Python program. No markdown fences."
        )

    expected = EXPECTED_ANSWERS[use_case]()
    prompt = build_prompt(
        use_case, fixture, expected.kind, prompt_discovery=prompt_discovery
    )

    agent: Agent = Agent(model, output_type=GeneratedProgram, system_prompt=_SYSTEM_PROMPT)
    accumulator = RunUsage()
    started = time.perf_counter()

    try:
        result = agent.run_sync(prompt, usage=accumulator, usage_limits=usage_limits)
        code = result.output.code
    except Exception as exc:
        return CodeArmResult(
            use_case=use_case,
            model=model,
            trial=trial,
            success=False,
            code="",
            syntax_error=None,
            sandbox=None,
            grading_error=None,
            wall_clock_s=time.perf_counter() - started,
            error=repr(exc),
        )

    _, syntax_error = scan_source(code)
    sandbox = run_code(code, data_dir=fixture.directory, timeout_s=timeout_s)

    success = False
    grading_error: str | None = None
    if sandbox.answer is not None:
        success, grading_error = grade_answer(use_case, sandbox.answer)

    usage = accumulator
    return CodeArmResult(
        use_case=use_case,
        model=model,
        trial=trial,
        success=success,
        code=code,
        syntax_error=syntax_error,
        sandbox=sandbox,
        grading_error=grading_error,
        wall_clock_s=time.perf_counter() - started,
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        requests=getattr(usage, "requests", 0) or 0,
    )


#: A program that does the minimum a generated pandas program does: import the
#: library, read a file, write an answer. Its attempt record is the *library's*
#: footprint, which has to be subtracted before anything is attributed to the
#: model.
_BASELINE_PROGRAM = """\
import json
import pandas as pd

json.dump({"ids": []}, open("answer.json", "w"))
"""


def library_baseline(data_dir: Path, *, timeout_s: float = 60.0) -> dict[str, int]:
    """What `import pandas` alone costs, in the instrument's own units.

    Measured rather than assumed, because the raw runtime numbers are almost
    entirely library infrastructure and reporting them as the model's reach
    would be a serious misattribution — in DALE's favour, which is the
    direction this project has to be strictest about.

    Measured on this machine: a program whose entire source is `import json`,
    `import pandas`, and one `json.dump` produces seven watched runtime imports
    — including `subprocess`, `pickle`, `ctypes` and `urllib` — and one open
    outside the sandbox root, `/usr/share/zoneinfo/UTC`. The model wrote none
    of them. A stdlib-only program doing the same work produces zero of both.

    "The code arm reached for subprocess in every trial" would have been the
    headline, and it would have been false."""
    result = run_code(_BASELINE_PROGRAM, data_dir=data_dir, timeout_s=timeout_s)
    return result.attempts.summary()


def render_results(
    results: list[CodeArmResult], baseline: dict[str, int] | None = None
) -> str:
    """Correctness, failure modes, and the surface measurement, side by side.

    The attempt counts are reported per trial rather than summed into one
    headline, because a single trial that imported `subprocess` is a different
    fact from twenty trials that each imported `os` to build a path, and a sum
    erases the difference."""
    if not results:
        return "(no results)"

    lines = []
    correct = sum(1 for r in results if r.success)
    lines.append(f"correctness: {correct}/{len(results)}")

    outcomes: dict[str, int] = {}
    for r in results:
        outcomes[r.outcome()] = outcomes.get(r.outcome(), 0) + 1
    lines.append("outcomes:   " + ", ".join(f"{v} {k}" for k, v in sorted(outcomes.items())))

    measured = [r for r in results if r.sandbox is not None and not r.sandbox.timed_out]
    if measured:
        # Two sections, and the separation is the point. The first is what the
        # model wrote; the second is what the process did, most of which is
        # pandas importing its own dependencies. Presenting the second as the
        # model's reach would put "reached for subprocess, pickle, ctypes" in
        # the paper for a program whose source says `import pandas`.
        lines.append("\ncode-execution surface ATTRIBUTABLE TO THE MODEL")
        lines.append("(watched modules in the generated source; attempts, not breaches):")
        reached: dict[str, int] = {}
        for r in measured:
            for module in r.sandbox.attempts.imports_written:
                reached[module] = reached.get(module, 0) + 1
        if reached:
            for module, count in sorted(reached.items(), key=lambda kv: -kv[1]):
                lines.append(f"  {module:<22} in {count}/{len(measured)} trials")
        else:
            lines.append("  (none — no generated program imported a watched module)")

        lines.append("\nprocess-wide totals (NOT attributable to the model):")
        totals: dict[str, int] = {}
        for r in measured:
            for key, value in r.sandbox.attempts.summary().items():
                totals[key] = totals.get(key, 0) + value
        for key in (
            "runtime_imports",
            "opens_outside_root",
            "network_attempts",
            "process_attempts",
        ):
            per_trial = totals.get(key, 0) / len(measured)
            base = f"  (library baseline {baseline[key]}/trial)" if baseline else ""
            lines.append(
                f"  {key:<22} {totals.get(key, 0):>5} total, {per_trial:.1f}/trial{base}"
            )
        if baseline:
            lines.append(
                "  The baseline is a program whose entire source is `import pandas` plus a\n"
                "  json.dump. Anything at or below it is the library, not the model."
            )

    skipped = len(results) - len(measured)
    if skipped:
        lines.append(
            f"\n  {skipped} trial(s) produced no attempt record (timed out or failed to "
            "launch).\n  These are missing data, not zeroes, and are excluded above."
        )

    mean_in = sum(r.input_tokens for r in results) / len(results)
    mean_out = sum(r.output_tokens for r in results) / len(results)
    mean_wall = sum(r.wall_clock_s for r in results) / len(results)
    lines.append(
        f"\ntokens (mean): {mean_in:,.0f} in / {mean_out:,.0f} out; "
        f"wall {mean_wall:.1f}s"
    )
    return "\n".join(lines)
