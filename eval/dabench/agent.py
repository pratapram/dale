"""A DALE agent whose final output is named answer fields instead of a handle.

Built locally rather than by calling `dale.agent.build_agent`, because that
function hardcodes `output_type=DaleResult` (`src/dale/agent/__init__.py:275`)
and this evaluation may not modify `src/dale/`. Everything else is reused
verbatim: `build_tools` produces the same single `run_plan` tool with the same
generated schema, and the system prompt is the real one with exactly one
paragraph swapped.

The two `model_settings` defaults `build_agent` applies are copied deliberately
and pinned by a test. `parallel_tool_calls=False` in particular is the premise
the whole one-call-per-response design rests on; an agent built here without it
would be a different system from every other number in the paper, and nothing
in the output would say so.
"""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel
from pydantic_ai import Agent

import dale
from dale.agent.log import ActionLog
from dale.agent.prompt import default_system_prompt
from dale.agent.tools import ALL_OPERATIONS, build_tools

#: First words of the paragraph telling the model to answer with a pointer.
#: That instruction is wrong for this arm and has to go, but finding it by
#: substring means a rewrite of `prompt.py` could silently leave both the old
#: and new contracts in the prompt at once. So its absence is a hard error.
_POINTER_ANCHOR = "When you finish, your final output must point at the real result"

_ANSWER_CONTRACT = (
    "When you finish, report the answer in the named fields of your final output, "
    "one per quantity the question asks for, and set `status` to \"ok\". Give each "
    "value exactly as the question specifies it, at the precision it states, as a "
    "string. There is no handle to point at: the numbers these questions ask for "
    "come from describe(), which returns them to you directly rather than creating "
    "a handle. Use `note` for one sentence on how you got there."
)


def dabench_system_prompt(registry: dale.DataRegistry) -> str:
    """The real system prompt, with the pointer contract replaced.

    Everything else is left alone on purpose: the handle-naming guidance, the
    missing-field warning, the registry state block, the initial peek/describe
    splice, and — importantly — the paragraph telling the model it may return
    `status="blocked"`. That paragraph is what makes the run able to report its
    own reach, which is half of what this evaluation measures.
    """
    prompt = default_system_prompt(registry)
    start = prompt.find(_POINTER_ANCHOR)
    if start == -1:
        raise RuntimeError(
            "the pointer-contract paragraph is no longer in default_system_prompt; "
            "eval/dabench/agent.py must be updated to match src/dale/agent/prompt.py"
        )
    end = prompt.find("\n\n", start)
    if end == -1:
        raise RuntimeError("could not find the end of the pointer-contract paragraph")
    return prompt[:start] + _ANSWER_CONTRACT + prompt[end:]


def model_settings_for(model: str) -> dict[str, Any]:
    """`build_agent`'s defaults, reproduced (`src/dale/agent/__init__.py:265-270`)."""
    settings: dict[str, Any] = {"parallel_tool_calls": False}
    if model.startswith("anthropic:"):
        settings["anthropic_cache_tool_definitions"] = True
    return settings


def build_dabench_agent(
    registry: dale.DataRegistry,
    action_log: ActionLog,
    answer_type: type[BaseModel],
    *,
    model: str,
    verbosity: str = "quiet",
    operations: Sequence[str] | str = ALL_OPERATIONS,
    max_steps_per_call: int | None = None,
    model_settings: dict[str, Any] | None = None,
) -> Agent:
    tools = build_tools(
        action_log,
        verbosity=verbosity,
        peek_at_every_step=True,
        privacy_mode=registry.privacy_mode,
        max_steps_per_call=max_steps_per_call,
        operations=operations,
    )
    return Agent(
        model,
        deps_type=dale.DataRegistry,
        output_type=answer_type,
        tools=tools,
        system_prompt=dabench_system_prompt(registry),
        model_settings={**model_settings_for(model), **(model_settings or {})},
    )


def build_task_prompt(question: str, constraints: str, answer_format: str) -> str:
    """The task text, assembled from the benchmark's own three fields.

    Nothing is added, reworded, or hinted at. The design document forbids a
    task-specific operation or prompt hint, and the whole value of an external
    benchmark is that its wording was not chosen by us.
    """
    parts = [question.strip()]
    if constraints.strip():
        parts.append(f"Constraints:\n{constraints.strip()}")
    if answer_format.strip():
        parts.append(f"Answer format:\n{answer_format.strip()}")
    return "\n\n".join(parts)
