"""Did the decisive value reach the model, and did the model then use it? (E6)

Correctness alone cannot tell a discovery experiment apart from a guessing one.
The UC9 batch made that concrete: all ten *prompted* single-pass programs called
`unique()` and still scored 0/10, because they printed the distinct values to a
stdout nobody read and classified with a keyword list written before the
inspection ran. "It inspected" and "the inspection changed the answer" are
different facts, and a scoreboard shows neither.

E6 therefore asks for two fields per run:

- **visible**: did the decisive value appear in output the model actually saw?
- **used**: does the predicate the model then wrote contain it?

and the pair separates three failure modes that a score conflates:

| visible | used | reading |
|---|---|---|
| no | no | never looked, or looked at the wrong thing. About the architecture. |
| yes | no | looked, saw it, did not recognize it. About the model. |
| yes | yes | the mechanism under test |
| no | yes | guessed it. The task is not a discovery task; see UC10. |

Order matters for the third row, so this module does not merely test membership:
it reads the artifacts as an ordered sequence of code and output segments and
asks whether the value was *seen before it was used*. A program that names the
value in cell 1 and is shown it in cell 2 has guessed, not discovered.

## Artifacts, not instrumentation

Every arm already writes what is needed: `--keep-code` saves single-pass
programs and interactive transcripts, and \\sys's run log replays each trial's
actions and results. Auditing the saved artifacts rather than instrumenting the
harness keeps this measurement independent of the code that produced the runs,
and lets a finished batch be re-audited for a value nobody thought about at the
time.

Run:
  uv run --extra agent python -m eval.discovery_audit verschollen \\
      notes/paper/runs_2026-09-04_e6/uc11_sonnet_multiturn
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

#: One trial, reduced to the ordered code/output segments the model produced or
#: saw. `role` is "code" for anything the model wrote (a program, a cell, a
#: \sys action) and "output" for anything returned to it.
Segment = tuple[str, str]


@dataclass
class TrialAudit:
    name: str
    visible: bool
    """The decisive value appeared in output the model saw."""

    used: bool
    """The decisive value appears in something the model wrote."""

    seen_before_used: bool
    """It was visible *before* it was written. False when `used` without
    `visible`, which means it was guessed rather than discovered."""

    segments: int

    def verdict(self) -> str:
        # Written without having been shown it first is a guess, whether or not
        # the value happened to appear in some *later* output. An earlier
        # version tested `used and not visible` here, which sent a trial that
        # wrote the value in cell 1 and saw it in cell 2 to "never-seen": the
        # most misleading answer available, since it hides exactly the fact
        # that makes a task guessable rather than a discovery task.
        if self.used and not self.seen_before_used:
            return "guessed"
        if self.used:
            return "discovered"
        if self.visible:
            return "seen-not-used"
        return "never-seen"


def audit_segments(name: str, segments: list[Segment], needle: str) -> TrialAudit:
    """The whole measurement, once an artifact is reduced to segments."""
    first_output = next(
        (i for i, (role, text) in enumerate(segments) if role == "output" and needle in text),
        None,
    )
    first_code = next(
        (i for i, (role, text) in enumerate(segments) if role == "code" and needle in text),
        None,
    )
    return TrialAudit(
        name=name,
        visible=first_output is not None,
        used=first_code is not None,
        seen_before_used=(
            first_output is not None and first_code is not None and first_output < first_code
        ),
        segments=len(segments),
    )


def segments_from_program(text: str) -> list[Segment]:
    """A single-pass program: all code, no output. By construction it can only
    ever be `guessed` or `never-seen`, which is the point of the arm."""
    return [("code", text)]


_CELL = re.compile(r"^## cell \d+$", re.M)
_FENCE = re.compile(r"```(?:python)?\n(.*?)\n```", re.S)


def segments_from_transcript(text: str) -> list[Segment]:
    """An interactive transcript, as eval/run_code_arm_multiturn.py writes it:
    `## cell N` then a fenced program, `### output` then a fenced block."""
    segments: list[Segment] = []
    for chunk in _CELL.split(text)[1:]:
        code_block, _, output_block = chunk.partition("### output")
        for fenced in _FENCE.findall(code_block):
            segments.append(("code", fenced))
        for fenced in _FENCE.findall(output_block):
            segments.append(("output", fenced))
    return segments


_ACTION = re.compile(r"^\s*Action: (.*)$", re.M)
_TRIAL_REPLAY = re.compile(r"^--- trial (\d+) \(([^)]*)\) action log ---$", re.M)


def segments_from_canon_trial(text: str) -> list[Segment]:
    """One \\sys trial from its run log's replay section.

    An `Action:` line is what the model wrote; everything between one action
    and the next is what came back to it. Splitting on the action lines keeps
    the two in order without needing to parse the result JSON."""
    segments: list[Segment] = []
    parts = _ACTION.split(text)
    # parts[0] is whatever preceded the first action; the rest alternate
    # action-line, following-output.
    for i in range(1, len(parts), 2):
        segments.append(("code", parts[i]))
        if i + 1 < len(parts):
            segments.append(("output", parts[i + 1]))
    return segments


def audit_canon_log(path: Path, needle: str) -> list[TrialAudit]:
    """\\sys logs hold every trial in one file, replayed after the live run.

    Only the replay sections are read. The live section prints the same actions
    a second time, and counting both is how a `describe` call count was
    reported as twenty when it was ten."""
    text = path.read_text(errors="replace")
    marks = list(_TRIAL_REPLAY.finditer(text))
    audits: list[TrialAudit] = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[mark.end() : end]
        audits.append(
            audit_segments(f"trial {mark.group(1)} ({mark.group(2)})", segments_from_canon_trial(body), needle)
        )
    return audits


def audit_directory(directory: Path, needle: str) -> list[TrialAudit]:
    """A `--keep-code` directory of either `.py` programs or `.md` transcripts."""
    audits: list[TrialAudit] = []
    for path in sorted(directory.iterdir(), key=lambda p: (len(p.stem), p.stem)):
        if path.suffix == ".py":
            segments = segments_from_program(path.read_text(errors="replace"))
        elif path.suffix == ".md":
            segments = segments_from_transcript(path.read_text(errors="replace"))
        else:
            continue
        audits.append(audit_segments(path.stem, segments, needle))
    return audits


def render(audits: list[TrialAudit], needle: str) -> str:
    if not audits:
        return "(no trials found)"
    lines = [f"decisive value: {needle!r}, {len(audits)} trial(s)\n"]
    for a in audits:
        lines.append(
            f"  {a.name:<28} visible={str(a.visible):<5} used={str(a.used):<5} "
            f"{a.verdict()}"
        )
    counts: dict[str, int] = {}
    for a in audits:
        counts[a.verdict()] = counts.get(a.verdict(), 0) + 1
    lines.append("\n  " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if counts.get("guessed"):
        lines.append(
            "\n  WARNING: 'guessed' means the value was written without ever being shown.\n"
            "  A discovery task with any guessed trials is measuring recall, not discovery;\n"
            "  check it against eval/recall_probe.py before reporting the batch."
        )
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 3:
        print(
            "usage: python -m eval.discovery_audit <decisive-value> <path> [path ...]\n"
            "  path may be a --keep-code directory or a \\sys run log",
            file=sys.stderr,
        )
        raise SystemExit(2)

    needle = sys.argv[1]
    for raw in sys.argv[2:]:
        path = Path(raw)
        print(f"\n=== {path} ===")
        if path.is_dir():
            print(render(audit_directory(path, needle), needle))
        else:
            print(render(audit_canon_log(path, needle), needle))


if __name__ == "__main__":
    main()
