"""Measure the size of the `run_plan` schema a request carries, per action space.

Run:  uv run --extra agent python -m scripts.measure_run_plan_schema

The schema is most of every request body, so its size is the main token cost an
action-space choice controls. Measured off `tool_def.parameters_json_schema`,
the schema pydantic-ai actually sends (see tests/test_agent.py `_published`),
serialized with `json.dumps` defaults.
"""

from __future__ import annotations

import json

import dale
from dale.agent.log import ActionLog
from dale.agent.tools import ALL_OPERATIONS, CORE_OPERATIONS, build_tools

#: The core set without aggregate and select_fields. Not the exact pre-#35
#: schema: #35 also added `round` to compute_field, which is in this set, so
#: this row runs about 130 chars above the 11,300 measured before any #35 change.
CORE_WITHOUT_NEW_OPS = tuple(
    n for n in CORE_OPERATIONS if n not in {"aggregate", "select_fields"}
)


def schema_chars(operations) -> int:
    (tool,) = build_tools(ActionLog(), operations=operations)
    return len(json.dumps(tool.tool_def.parameters_json_schema))


def main() -> None:
    rows = [
        (f"core minus new ops ({len(CORE_WITHOUT_NEW_OPS)} ops)", CORE_WITHOUT_NEW_OPS),
        (f"core now ({len(CORE_OPERATIONS)} ops)", CORE_OPERATIONS),
        (f"all ({len(dale.list_operations())} ops)", ALL_OPERATIONS),
    ]
    for label, ops in rows:
        print(f"{label:28} {schema_chars(ops):>7,} chars")


if __name__ == "__main__":
    main()
