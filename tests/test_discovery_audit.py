"""The discovery audit (eval/discovery_audit.py, E6).

The distinction this module exists to draw is an ordering one, and ordering is
what a membership test gets wrong. A trial that writes the decisive value in
cell 1 and is shown it in cell 2 has **guessed**; a trial shown it in cell 1
that writes it in cell 2 has **discovered**. Both contain the value in both
roles, so anything that merely asks "does it appear" scores them identically
and reports a guessing experiment as a discovery one.

That is not hypothetical. UC10 was voided precisely because its decisive value
was written without ever being observed, and the single-pass UC9 arm contains
one trial of exactly that shape.
"""

from __future__ import annotations

from eval.discovery_audit import (
    audit_segments,
    segments_from_canon_trial,
    segments_from_program,
    segments_from_transcript,
)


def test_seen_then_used_is_discovery():
    audit = audit_segments(
        "t",
        [("code", "print(df.status.unique())"), ("output", "['lost' 'verschollen']"),
         ("code", "df.status.isin(['lost','verschollen'])")],
        "verschollen",
    )
    assert audit.visible and audit.used and audit.seen_before_used
    assert audit.verdict() == "discovered"


def test_used_before_seen_is_a_guess_not_a_discovery():
    """The ordering case. A membership test would call this discovery."""
    audit = audit_segments(
        "t",
        [("code", "df.status.isin(['lost','verschollen'])"),
         ("output", "['lost' 'verschollen']")],
        "verschollen",
    )
    assert audit.visible and audit.used
    assert not audit.seen_before_used
    assert audit.verdict() == "guessed"


def test_seen_and_ignored_is_distinguished_from_never_seen():
    """The UC9 prompted single-pass failure: it inspected, the value reached
    nobody, and the predicate was written blind. That is a claim about the
    model; never-seen is a claim about the architecture."""
    seen = audit_segments(
        "t", [("code", "print(u)"), ("output", "['lost' 'verschollen']")], "verschollen"
    )
    assert seen.verdict() == "seen-not-used"

    never = audit_segments("t", [("code", "df.status == 'lost'")], "verschollen")
    assert never.verdict() == "never-seen"


def test_a_single_pass_program_can_only_guess_or_miss():
    """By construction it has no output segments, which is the arm's whole
    definition."""
    segments = segments_from_program("df.status.isin(['lost','verschollen'])")
    assert all(role == "code" for role, _ in segments)
    assert audit_segments("t", segments, "verschollen").verdict() == "guessed"
    assert audit_segments("t", segments, "absent").verdict() == "never-seen"


def test_a_transcript_parses_into_alternating_code_and_output():
    transcript = (
        "# trial 1\n\n"
        "## cell 1\n```python\nprint(df.status.unique())\n```\n\n"
        "### output\n```\nstdout:\n['lost' 'verschollen']\n```\n\n"
        "## cell 2\n```python\nkeep = ['lost','verschollen']\n```\n\n"
        "### output\n```\n[no output; exited 0]\n```\n"
    )
    segments = segments_from_transcript(transcript)
    assert [role for role, _ in segments] == ["code", "output", "code", "output"]
    assert audit_segments("t", segments, "verschollen").verdict() == "discovered"


def test_a_transcript_that_names_the_value_first_is_a_guess():
    transcript = (
        "## cell 1\n```python\nkeep = ['lost','verschollen']\n```\n\n"
        "### output\n```\n[no output; exited 0]\n```\n\n"
        "## cell 2\n```python\nprint(df.status.unique())\n```\n\n"
        "### output\n```\n['lost' 'verschollen']\n```\n"
    )
    assert audit_segments("t", segments_from_transcript(transcript), "verschollen").verdict() == (
        "guessed"
    )


def test_a_canon_trial_splits_actions_from_what_came_back():
    """An `Action:` line is what the model wrote; what follows until the next
    action is what it saw."""
    body = (
        "[1] Intent: look\n"
        "    Action: shipments.describe(field='status')\n"
        "    Result: ok\n"
        '      {"top_k": [{"value": "verschollen"}]}\n'
        "[2] Intent: filter\n"
        "    Action: lost = shipments.filter_where(predicate=\"status == 'verschollen'\")\n"
        "    Result: ok\n"
    )
    segments = segments_from_canon_trial(body)
    assert [role for role, _ in segments] == ["code", "output", "code", "output"]
    assert audit_segments("t", segments, "verschollen").verdict() == "discovered"
