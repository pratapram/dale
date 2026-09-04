"""Does a model already know the vocabulary a discovery task hides? (E6)

A discovery task only tests discovery if the decisive value cannot be reached
without looking at the data. UC10 was built on the assumption that `NG` could
not be, and 10 of 10 single-pass programs enumerated `'ng'` unprompted. The
assumption was stated as fact in the design note and never measured, which cost
the first replication attempt.

This module measures it. Given the task text and the column schema but **no
data**, the model is asked to write down the exact field values it would treat
as matching. Any value it produces is, by definition, recallable from world
knowledge plus the task, and is therefore disqualified as the decisive value of
a discovery task.

## Why this is a precondition check and not tuning

Choosing a decisive value the model does not recall guarantees the single-pass
arm fails, and that is the point rather than a problem: the task has to
*require* discovery before it can test whether an architecture supports it. What
is not guaranteed by construction, and is what the experiment actually measures,
is whether the interactive arm and \\sys recover the value by looking.

The distinction that matters for honesty: this probe is run against the task
alone, before any arm is run, and its criterion (the token is not recalled) is
independent of how any arm subsequently scores. Selecting on the outcome of the
arms would be tuning. Selecting on a measured precondition is design.

Run:
  uv run --env-file .env --extra agent python -m eval.recall_probe uc10 verdict \\
      "failed inspection" anthropic:claude-sonnet-5 5
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from eval.use_cases import USE_CASES


@dataclass
class RecallResult:
    """What the model produced across trials, with no data in front of it."""

    model: str
    trials: int
    per_trial: list[list[str]] = field(default_factory=list)

    def union(self) -> set[str]:
        return {v for trial in self.per_trial for v in trial}

    def recalled(self, candidate: str) -> int:
        """How many trials produced `candidate`, compared case-insensitively.

        Case-insensitive because a program that lowercases the column before
        matching, which is what every UC10 program did, catches `NG` by writing
        `'ng'`. Comparing exactly would have scored that as not recalled and
        repeated the error this module exists to prevent."""
        needle = candidate.strip().lower()
        return sum(1 for trial in self.per_trial if needle in {v.strip().lower() for v in trial})


_PROMPT = (
    "You will be given a data task and a column schema, but not the data.\n\n"
    "## Task\n{task}\n\n"
    "## Schema\n{schema}\n\n"
    "Without seeing any rows, list the exact literal values you would expect the "
    "`{column}` column to contain that mean \"{concept}\". List the string values "
    "themselves, as you would write them into a matching expression. Be thorough: "
    "include spelling, casing and abbreviation variants you think a real system of "
    "this kind might have written."
)


def probe(
    use_case: str,
    column: str,
    concept: str,
    schema: str,
    model: str,
    trials: int = 5,
) -> RecallResult:
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent

    class Vocabulary(BaseModel):
        values: list[str] = Field(description="The literal field values, one per entry.")

    _, task, _ = USE_CASES[use_case]
    agent: Agent = Agent(model, output_type=Vocabulary)
    prompt = _PROMPT.format(task=task, schema=schema, column=column, concept=concept)

    result = RecallResult(model=model, trials=trials)
    for _ in range(trials):
        result.per_trial.append(agent.run_sync(prompt).output.values)
    return result


def main() -> None:
    if len(sys.argv) < 5:
        print(
            "usage: python -m eval.recall_probe <use_case> <column> <concept> <model> [trials]"
            '\n  e.g. ... uc10 verdict "failed inspection" anthropic:claude-sonnet-5 5',
            file=sys.stderr,
        )
        raise SystemExit(2)

    use_case, column, concept, model = sys.argv[1:5]
    trials = int(sys.argv[5]) if len(sys.argv) > 5 else 5

    import tempfile
    from pathlib import Path

    from eval.code_arm import dump_fixture

    with tempfile.TemporaryDirectory(prefix="dale-probe-") as scratch:
        # The same schema block the code arm is given, so the probe measures
        # recall under the conditions the arm actually faces. It includes the
        # three sample rows, which is deliberate: if a sample row gives the
        # value away, that is recall the arm really has.
        fixture = dump_fixture(use_case, Path(scratch) / use_case)
        schema = fixture.schema_block()

    print(f"probing {use_case}.{column} for {concept!r} against {model}, {trials} trials\n")
    result = probe(use_case, column, concept, schema, model, trials)

    for i, trial in enumerate(result.per_trial, 1):
        print(f"  [{i}] {', '.join(trial)}")

    print("\nunion across trials:")
    for value in sorted(result.union(), key=str.lower):
        hits = result.recalled(value)
        print(f"  {value!r:<24} recalled in {hits}/{trials} trials")

    print(
        "\nA value appearing in ANY trial is recallable and is disqualified as the\n"
        "decisive value of a discovery task: the single-pass arm can reach it\n"
        "without looking at the data, which is what UC10 measured the hard way."
    )


if __name__ == "__main__":
    main()
