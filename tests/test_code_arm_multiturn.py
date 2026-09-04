"""The multi-turn code-generation arm (eval/code_arm_multiturn.py).

This arm exists to falsify our own explanation of the UC9 result. The 2x2 in
`notes/paper/runs_2026-09-04_discovery/` concluded that the mechanism is the
turn boundary rather than the affordance, but every code-arm cell in it was
one-shot, so "one-shot code generation" and "code generation" were confounded.
Giving the code arm a turn boundary and nothing else is the control.

Which means the tests that matter here are the ones guarding against
accidentally *not* running that experiment:

1. **Cells must actually share state**, or the arm is one-shot repeated and the
   result is meaningless.
2. **Trials must not share state**, or a trial is graded on an answer file a
   previous trial wrote — and a trial that did nothing at all would score
   correct.
3. **The prompt must differ from the one-shot arm's in exactly one respect**,
   the delivery mechanism. Same task, same samples, same discovery instruction
   string.

Everything runs offline: the agent loop is driven by pydantic-ai's FunctionModel
so the full tool-calling path is exercised without an API key.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from eval.code_arm import DISCOVERY_INSTRUCTION, build_prompt as build_oneshot_prompt
from eval.code_arm import dump_fixture
from eval.code_arm_multiturn import (
    MultiTurnResult,
    _OUTPUT_BUDGET,
    _render_cell_output,
    build_prompt,
    render_results,
    run_multiturn_trial,
)
from eval.sandbox import run_code
from eval.use_cases import EXPECTED_ANSWERS, USE_CASES


def _scripted(*programs: str, final: str = "done"):
    """A model that runs each program in turn, then stops.

    Drives the real agent loop — tool schema, tool call, tool return, next
    request — so the thing under test is the arm and not a stub of it."""

    def model_func(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls = sum(
            1
            for m in messages
            for p in m.parts
            if isinstance(p, ToolCallPart) and p.tool_name == "run_python"
        )
        if calls < len(programs):
            return ModelResponse(
                parts=[ToolCallPart("run_python", {"code": programs[calls]})]
            )
        return ModelResponse(parts=[TextPart(final)])

    return FunctionModel(model_func)


# --- the property that makes this arm "multi-turn" -------------------------


def test_a_later_cell_sees_what_an_earlier_cell_wrote(tmp_path):
    """The whole experiment. Without shared state this is the one-shot arm run
    several times, and the control tests nothing."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "t.csv").write_text("a\n1\n")
    work = tmp_path / "work"

    run_code("open('note.txt','w').write('hello')", data_dir=data, workdir=work)
    second = run_code("print(open('note.txt').read())", data_dir=data, workdir=work)

    assert second.exit_code == 0
    assert "hello" in second.stdout


def test_the_fixture_is_copied_once_and_not_restored_over_the_program(tmp_path):
    """A cell may legitimately rewrite a CSV. Re-copying the fixture on every
    call would silently undo the program's own work between its own turns,
    which is the kind of harness bug that reads as the model being incoherent."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "t.csv").write_text("a\n1\n")
    work = tmp_path / "work"

    run_code("open('t.csv','w').write('a\\n2\\n')", data_dir=data, workdir=work)
    second = run_code("print(open('t.csv').read())", data_dir=data, workdir=work)

    assert "2" in second.stdout
    assert (data / "t.csv").read_text() == "a\n1\n", "the source fixture was mutated"


def test_without_a_workdir_nothing_survives_the_call(tmp_path):
    """The one-shot arm's containment is unchanged: its scratch directory is
    still discarded, so adding `workdir` did not quietly make every code-arm
    run persistent."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "t.csv").write_text("a\n1\n")

    run_code("open('note.txt','w').write('hello')", data_dir=data)
    second = run_code(
        "import os; print('note.txt' in os.listdir('.'))", data_dir=data
    )
    assert "False" in second.stdout


# --- the property that keeps trials independent ----------------------------


def test_a_trial_is_graded_on_the_answer_file_in_its_own_workdir(tmp_path):
    """States the hazard the CLI must avoid: this function grades whatever
    `answer.json` is in the directory it was handed, and does not check who
    wrote it. A shared directory would score a trial that ran no cells."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    work = tmp_path / "work"
    work.mkdir()
    work.joinpath("answer.json").write_text(json.dumps({"ids": ["PLANTED"]}))

    result = run_multiturn_trial(1, "uc3", _scripted(), fixture, work)

    assert result.cells == []
    assert result.answer == {"ids": ["PLANTED"]}, "the planted file was not read"
    assert not result.success


def test_the_cli_gives_every_trial_a_fresh_directory(tmp_path, monkeypatch):
    """The other half of the hazard above, tested where it is actually
    prevented. Two trials sharing a directory would let trial 2 be graded on
    trial 1's answer, which inflates the score of exactly the arm this
    experiment is trying not to flatter."""
    import eval.run_code_arm_multiturn as cli

    seen: list = []

    def fake_trial(trial, use_case, model, fixture, workdir, **kwargs):
        seen.append(workdir)
        return MultiTurnResult(
            use_case=use_case, model=model, trial=trial, success=False
        )

    monkeypatch.setattr(cli, "run_multiturn_trial", fake_trial)
    monkeypatch.setattr(cli, "library_baseline", lambda *a, **k: {})
    monkeypatch.setattr(
        "sys.argv", ["prog", "uc3", "test-model", "3", "--timeout", "5"]
    )
    cli.main()

    assert len(seen) == 3
    assert len({str(p) for p in seen}) == 3, f"trials shared a directory: {seen}"


# --- the prompt differs in exactly one respect -----------------------------


@pytest.mark.parametrize("use_case", ["uc1", "uc3", "uc4", "uc9"])
def test_the_prompt_carries_the_same_task_and_samples_as_the_one_shot_arm(
    use_case, tmp_path
):
    """If the two arms' prompts differed in the data they show, the comparison
    between them would measure the prompt rather than the turn structure."""
    fixture = dump_fixture(use_case, tmp_path / use_case)
    kind = EXPECTED_ANSWERS[use_case]().kind

    multi = build_prompt(use_case, fixture, kind)
    one_shot = build_oneshot_prompt(use_case, fixture, kind)

    assert USE_CASES[use_case][1] in multi
    assert fixture.schema_block() in multi
    assert fixture.schema_block() in one_shot
    for name, path in fixture.files.items():
        assert path.name in multi
        for column in fixture.columns[name]:
            assert column in multi


def test_the_discovery_instruction_is_the_same_string_in_both_arms(tmp_path):
    """Re-wording it would turn a comparison of turn structures into a
    comparison of two prompts, and the 2x3 would not be a 2x3."""
    fixture = dump_fixture("uc9", tmp_path / "uc9")
    kind = EXPECTED_ANSWERS["uc9"]().kind

    assert DISCOVERY_INSTRUCTION in build_prompt(
        "uc9", fixture, kind, prompt_discovery=True
    )
    assert DISCOVERY_INSTRUCTION in build_oneshot_prompt(
        "uc9", fixture, kind, prompt_discovery=True
    )
    assert DISCOVERY_INSTRUCTION not in build_prompt("uc9", fixture, kind)


def test_the_prompt_says_variables_do_not_survive_a_cell(tmp_path):
    """A model that believed its variables persisted would write cell 2 against
    names that no longer exist, and the trial would fail for a harness property
    it was never told about."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    prompt = build_prompt("uc3", fixture, EXPECTED_ANSWERS["uc3"]().kind)
    assert "variables do not" in prompt
    assert "Files persist" in prompt


# --- the loop --------------------------------------------------------------


def test_a_correct_multi_cell_trial_is_graded_correct(tmp_path):
    """End to end through the real agent loop: inspect in one cell, answer in
    the next, graded by the same grader the other arms use."""
    pytest.importorskip("pandas")
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    expected = EXPECTED_ANSWERS["uc3"]()
    ids = json.dumps(sorted(expected.value))
    # Read off the fixture rather than hardcoded: a use case that renamed a
    # handle would otherwise turn this into a test of the filename.
    first_csv = fixture.files[sorted(fixture.files)[0]].name

    result = run_multiturn_trial(
        1,
        "uc3",
        _scripted(
            f"import pandas as pd; print(pd.read_csv({first_csv!r}).columns.tolist())",
            f"import json; json.dump({{'ids': {ids}}}, open('answer.json','w'))",
        ),
        fixture,
        tmp_path / "work",
    )

    assert len(result.cells) == 2
    assert result.cells[0].sandbox.exit_code == 0, result.cells[0].sandbox.stderr
    assert result.success, result.grading_error
    assert result.outcome() == "correct"


def test_a_trial_that_writes_no_answer_file_is_no_answer_not_wrong(tmp_path):
    """Different failures. A model that printed the right answer and never
    wrote the file has failed the contract, not the task, and the write-up must
    be able to tell those apart."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    result = run_multiturn_trial(
        1, "uc3", _scripted("print('the answer is 42')"), fixture, tmp_path / "work"
    )
    assert result.answer is None
    assert result.outcome() == "no-answer"


def test_a_crashed_cell_does_not_end_the_trial(tmp_path):
    """The structural difference from the one-shot arm, and part of what is
    being measured: there a traceback is the end of the trial, here it is text
    the model gets to read and respond to."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    expected = EXPECTED_ANSWERS["uc3"]()
    ids = json.dumps(sorted(expected.value))

    result = run_multiturn_trial(
        1,
        "uc3",
        _scripted(
            "raise ValueError('boom')",
            f"import json; json.dump({{'ids': {ids}}}, open('answer.json','w'))",
        ),
        fixture,
        tmp_path / "work",
    )

    assert result.crashed_cells() == 1
    assert "boom" in _render_cell_output(result.cells[0].sandbox)
    assert result.success


def test_the_cell_cap_refuses_rather_than_raising(tmp_path):
    """A cap that ended the run by exception would discard whatever the model
    had already written, and would report the cap as an arm failure."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    result = run_multiturn_trial(
        1,
        "uc3",
        _scripted("print(1)", "print(2)", "print(3)"),
        fixture,
        tmp_path / "work",
        max_cells=2,
    )

    assert result.hit_cell_cap
    assert len(result.cells) == 2, "a cell ran after the budget was used up"
    assert result.error is None


def test_an_answer_written_before_the_loop_raised_is_still_graded(tmp_path):
    """A request limit reached after the answer file was written is a harness
    cap, not a wrong answer. Scoring it as a failure would understate this arm,
    which is the direction that would flatter the paper's own claim."""
    from pydantic_ai.usage import UsageLimits

    pytest.importorskip("pandas")
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    expected = EXPECTED_ANSWERS["uc3"]()
    ids = json.dumps(sorted(expected.value))

    result = run_multiturn_trial(
        1,
        "uc3",
        # Writes the answer in cell 1, then keeps going until the cap bites.
        _scripted(
            f"import json; json.dump({{'ids': {ids}}}, open('answer.json','w'))",
            "print('still working')",
            "print('and again')",
            "print('and again')",
        ),
        fixture,
        tmp_path / "work",
        usage_limits=UsageLimits(request_limit=2),
    )

    assert result.error is not None, "the request limit did not bite"
    assert result.success, "an answer on disk was discarded because the loop raised"


def _batched(per_response: int, responses: int, code: str = "print(1)"):
    """A model that puts several tool calls in a single response.

    Not hypothetical: a blinded trial did exactly this and ran 16 cells against
    a cap of 15, because pydantic-ai runs sync tools in a threadpool and
    check-then-append is not atomic."""

    def model_func(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent = sum(
            1
            for m in messages
            for p in m.parts
            if isinstance(p, ToolCallPart) and p.tool_name == "run_python"
        )
        if sent >= per_response * responses:
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(
            parts=[ToolCallPart("run_python", {"code": code}) for _ in range(per_response)]
        )

    return FunctionModel(model_func)


def test_batched_tool_calls_cannot_exceed_the_cell_cap(tmp_path):
    """The cap has to be a limit, not a suggestion. Observed failing: 16 cells
    ran under a cap of 15."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    result = run_multiturn_trial(
        1, "uc3", _batched(4, 4), fixture, tmp_path / "work", max_cells=5
    )
    assert len(result.cells) <= 5, f"the cap leaked: {len(result.cells)} cells ran"
    assert result.hit_cell_cap


def test_batched_cells_do_not_run_concurrently_in_one_directory(tmp_path):
    """Cells share a working directory, which is the whole mechanism for
    carrying state between turns. Two running at once would race on those files
    — `answer.json` included — and the arm would be graded on the result."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    # Each cell appends its own start marker, sleeps, then appends its end
    # marker. If any two overlapped, a start would land between another cell's
    # start and end, and the file would not be a sequence of matched pairs.
    code = (
        "import time\n"
        "open('log.txt','a').write('S')\n"
        "time.sleep(0.2)\n"
        "open('log.txt','a').write('E')\n"
    )
    work = tmp_path / "work"
    run_multiturn_trial(
        1, "uc3", _batched(3, 2, code=code), fixture, work, max_cells=6
    )
    assert (work / "log.txt").read_text() == "SE" * 6


# --- the isolating control -------------------------------------------------


def test_a_blinded_cell_returns_no_data_values(tmp_path):
    """The control's only job. If one stdout line leaked through, the blinded
    arm would be the sighted arm and the experiment would report that
    observation does not matter."""
    fixture = dump_fixture("uc9", tmp_path / "uc9")
    result = run_multiturn_trial(
        1,
        "uc9",
        _scripted("print('SECRET-STATUS-VALUE')"),
        fixture,
        tmp_path / "work",
        blind=True,
    )
    rendered = _render_cell_output(result.cells[0].sandbox, blind=True)
    assert "SECRET-STATUS-VALUE" not in rendered
    assert result.cells[0].sandbox.stdout.strip() == "SECRET-STATUS-VALUE", (
        "the cell did not actually run; blinding must remove the report, not the work"
    )


def test_a_blinded_cell_still_reports_that_it_failed(tmp_path):
    """Withholding the exit status too would remove a second thing, and the
    control would no longer isolate observation. A model that cannot tell
    whether its code ran at all is being tested on something else."""
    fixture = dump_fixture("uc9", tmp_path / "uc9")
    result = run_multiturn_trial(
        1, "uc9", _scripted("raise ValueError('boom')"), fixture, tmp_path / "work", blind=True
    )
    rendered = _render_cell_output(result.cells[0].sandbox, blind=True)
    assert "boom" not in rendered, "stderr leaked into a blinded cell"
    assert "exited with status" in rendered


def test_the_blinded_prompt_does_not_promise_output(tmp_path):
    """Otherwise the arm fails partly because the harness lied to it, and the
    control measures deception rather than the absence of observation."""
    fixture = dump_fixture("uc9", tmp_path / "uc9")
    kind = EXPECTED_ANSWERS["uc9"]().kind
    blind = build_prompt("uc9", fixture, kind, blind=True)
    sighted = build_prompt("uc9", fixture, kind)

    assert "does not return its output" in blind
    assert "returns its stdout" not in blind
    assert "returns its stdout" in sighted
    # And nothing else moved: same task, same samples, same contract.
    assert USE_CASES["uc9"][1] in blind
    assert fixture.schema_block() in blind


def test_a_blinded_transcript_does_not_show_output_the_model_never_saw(tmp_path):
    """The saved transcripts are the evidence for this experiment. One that
    rendered a blinded trial's real stdout would be a document showing the model
    values it was never given."""
    import eval.run_code_arm_multiturn as cli

    pytest.importorskip("pandas")
    fixture = dump_fixture("uc9", tmp_path / "uc9")
    # `cxl` is the value this whole experiment turns on: it is in the data, it
    # is not in the three sample rows, and it is not in the source below. So it
    # can only reach the transcript by way of the output the model never saw.
    # A sentinel spelled out in the cell source would not test that, since the
    # transcript must show the source.
    program = "import pandas as pd; print(sorted(pd.read_csv('accounts.csv')['status'].unique()))"
    assert "cxl" not in program

    result = run_multiturn_trial(
        1, "uc9", _scripted(program), fixture, tmp_path / "work", blind=True
    )
    assert "cxl" in result.cells[0].sandbox.stdout, "the cell did not actually run"

    text = cli._transcript(result)
    assert "cxl" not in text
    assert "BLINDED" in text


# --- reading the result ----------------------------------------------------


def test_inspection_is_detected_from_the_code_the_model_wrote(tmp_path):
    """The one-shot arm showed a model can inspect and then ignore what it
    found, so "did it inspect" has to be measured separately from the score or
    the two get conflated again."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    looked = run_multiturn_trial(
        1,
        "uc3",
        _scripted("import pandas as pd; print(pd.read_csv('accounts.csv').nunique())"),
        fixture,
        tmp_path / "a",
    )
    did_not = run_multiturn_trial(
        1, "uc3", _scripted("print('hello')"), fixture, tmp_path / "b"
    )
    assert looked.inspected_values()
    assert not did_not.inspected_values()


def test_truncated_output_says_so(tmp_path):
    """A silently truncated frame would let a model believe it had seen every
    distinct value when it had not, which in this experiment is the difference
    between the result and its opposite."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    result = run_multiturn_trial(
        1,
        "uc3",
        _scripted(f"print('x' * {_OUTPUT_BUDGET * 2})"),
        fixture,
        tmp_path / "work",
    )
    rendered = _render_cell_output(result.cells[0].sandbox)
    assert "truncated" in rendered


def test_a_one_cell_trial_is_reported_as_one_cell(tmp_path):
    """A trial that ran a single cell got no turn boundary in practice however
    many it was offered. Averaging it in with a six-cell trial would hide the
    only variable under test."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    results = [
        run_multiturn_trial(1, "uc3", _scripted("print(1)"), fixture, tmp_path / "a"),
        run_multiturn_trial(
            2, "uc3", _scripted("print(1)", "print(2)"), fixture, tmp_path / "b"
        ),
    ]
    rendered = render_results(results)
    assert "ran >1 cell            1/2" in rendered


def test_watched_imports_are_counted_once_per_trial_not_once_per_cell(tmp_path):
    """A model that re-imports `os` in every cell must not look like many
    trials that each reached for it. Cells are not independent samples."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    result = run_multiturn_trial(
        1,
        "uc3",
        _scripted("import os; print(1)", "import os; print(2)", "import os; print(3)"),
        fixture,
        tmp_path / "work",
    )
    rendered = render_results([result])
    assert "in 1/1 trials" in rendered
    assert "os" in rendered
