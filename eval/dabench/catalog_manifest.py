"""A fingerprint of the live operation catalog.

Every classification and every run records this fingerprint. A mismatch aborts
rather than silently evaluating a changed language: a coverage number is a
statement about one specific grammar, and a coverage number carried forward
across an operation added mid-evaluation would be a statement about nothing.

The manifest is also the classifier's *only* description of the catalog. Handing
an LLM a prose summary invites it to assume a `median` or a `groupby` exists
because those are what data tools normally have; handing it the generated
parameter schemas does not. `describe`'s exact five statistics are spelled out
here for the same reason — that operation is the single largest source of
"surely it can compute that" errors, because it looks like `DataFrame.describe`
and is not.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import dale
from dale.catalog import get_operation, list_operations

#: What `describe(handle, field)` actually returns, per
#: `src/dale/operations/inspect.py`. Stated explicitly because the classifier
#: cannot read source, and because the absence of median/stddev/quantile here is
#: the single most consequential fact about this catalog's reach.
DESCRIBE_CONTRACT = {
    "no field argument": "field name -> Python type name, for every field. A schema listing.",
    "numeric field": "count, min, max, mean, null_rate. There is NO sum, median, "
    "mode, stddev, variance, quantile, percentile, skew, or kurtosis.",
    "non-numeric field": "distinct_count, null_rate, top_k (10 most frequent values "
    "with counts). No other statistic.",
    "scope": "Always the whole handle. There is no per-group form: to describe a "
    "subset you must first filter_where it into its own handle.",
    "output": "A tool return, not a handle. Its numbers cannot be fed into any "
    "further operation; compute_field reads record fields, not scalars.",
}

#: Facts about the grammar that no single operation's schema states, but that
#: decide many classifications on their own.
GRAMMAR_NOTES = {
    "arithmetic": "compute_field is the only arithmetic. One binary op per call, "
    "chosen from add/subtract/multiply/divide/round/floor/ceil, over exactly two "
    "operands, each either a field of the record or a literal constant (for "
    "round/floor/ceil, the second is the number of decimal places). No parentheses, no other unary functions (abs, "
    "log, sqrt), no aggregate inside an expression, no "
    "conditional/CASE/if-else, no coalesce.",
    "predicates": "filter_where comparisons are ==, !=, <, <=, >, >=, in, not_in, "
    "starts_with, ends_with, contains, is_null, is_not_null, combined with and/or/not. "
    "No regular expressions, and no substring extraction: starts_with and contains "
    "filter records, they never produce a new value.",
    "aggregation": "There is no numeric aggregation operation. group_by builds "
    "buckets and reduce_by picks one winning record per key, but nothing sums, "
    "averages, or counts within a group. A count of matching records is available "
    "only as the size of a handle after filter_where.",
    "top_k": "sort_by has no limit or n parameter, so there is no operation that "
    "yields the first k rows as a handle. Ranked output can only be sampled with "
    "peek, which is capped at 50 items and 4 KB.",
    "types": "load_csv infers types once, at load time (int, then float, then str), "
    "and maps an empty cell to null. There is no cast operation afterwards, and no "
    "date or datetime type: dates stay strings. No operation extracts a year, month, "
    "or weekday.",
    "missing values": "Nulls can be detected with is_null/is_not_null and counted via "
    "null_rate. Nothing fills, imputes, or drops them as an operation, and "
    "compute_field raises on a null operand.",
    "row order": "No operation reads a neighbouring row's value. There is no shift, "
    "lag, lead, cumulative sum, or difference-from-previous-row.",
    "output": "The agent's final answer is typed. It reports values by reading them "
    "off tool returns.",
}

#: Capability codes for `unsupported` tasks, verbatim from the design document.
#: Fixed: a classifier that may invent a code produces a taxonomy whose bars
#: cannot be compared to each other.
CAPABILITY_CODES = (
    "aggregation_sum",
    "aggregation_median",
    "aggregation_stddev",
    "grouped_aggregation",
    "type_conversion",
    "missing_value_imputation",
    "quantile",
    "statistical_test",
    "correlation",
    "row_shift",
    "date_time_transform",
    "string_extract",
    "conditional_derive",
    "general_math",
    "machine_learning",
    "plotting",
    "unstructured_output",
    "other",
)


def operation_names() -> tuple[str, ...]:
    return tuple(sorted(list_operations()))


def build_manifest() -> dict[str, Any]:
    """Generate the catalog manifest from the live registry.

    Schemas come from each operation's own pydantic model, so the manifest
    cannot drift from the code the way a hand-maintained list would.
    """
    operations = {}
    for name in operation_names():
        spec = get_operation(name)
        operations[name] = {
            "creates_handle": spec.creates_handle,
            "parameters": spec.param_schema.model_json_schema(),
        }

    body = {
        "dale_version": getattr(dale, "__version__", "unknown"),
        "operation_count": len(operations),
        "operations": operations,
        "describe_contract": DESCRIBE_CONTRACT,
        "grammar_notes": GRAMMAR_NOTES,
        "capability_codes": list(CAPABILITY_CODES),
    }
    body["fingerprint"] = _fingerprint(body)
    return body


def _fingerprint(body: dict[str, Any]) -> str:
    """SHA-256 over the operation names and their parameter schemas.

    Deliberately covers only the parts that define the language. The prose in
    `describe_contract` and `grammar_notes` explains the catalog to a reader and
    to the classifier, but editing a sentence there does not make it a different
    grammar, and a fingerprint that changed when it did would cry wolf.
    """
    payload = json.dumps(body["operations"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def catalog_prompt_block() -> str:
    """The catalog, rendered for the classifier's prompt."""
    lines = ["THE COMPLETE OPERATION CATALOG", ""]
    lines.append(
        f"There are exactly {len(operation_names())} operations. Nothing outside this "
        "list exists. There is no escape hatch, no expression language, and no way to "
        "run code."
    )
    lines.append("")
    lines.append(dale.render_catalog(format="compact"))
    lines.append("")
    lines.append("WHAT describe() RETURNS")
    for key, value in DESCRIBE_CONTRACT.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("LIMITS OF THE GRAMMAR")
    for key, value in GRAMMAR_NOTES.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)
