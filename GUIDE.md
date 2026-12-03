# DALE Guide

This guide covers DALE's design tradeoffs, agent interaction, operation catalog, examples,
extension mechanism, and development workflow. For installation and the shortest runnable paths,
start with the [README](README.md).

## Why DALE

Data stays in host memory — a `DataRegistry` holding native Python `list`/`dict`/`set` — and the
LLM addresses it only through opaque handles, never as rows in its own context. It selects from a
small, closed set of declarative operations and supplies structured parameters (predicates,
computed fields, priority orders), never expressions or logic.

This is what gives DALE two properties code-generation-based alternatives (agents that write and
execute Python against your data) can't offer:

- **No code-execution attack surface.** There's nothing to sandbox because there's nothing being
  executed — the LLM's entire output is validated data, not instructions. That removes the sandbox
  problem, not every knob: `max_tool_calls` defaults to unlimited, there's no OS-level backstop, and
  process isolation is the invoker's job — see [`docs/environment.md`](docs/environment.md).
- **Pre-execution cost estimation.** Because the operation set is closed and known in advance, the
  cost of an operation — a join's output size, for example — can be computed *before* it runs, not
  discovered by running it and hoping it doesn't blow up.

**How large is "large"?** Raw row content does not grow in the model's context with your data. The
model sees handle metadata (`type`, `size`, `description`) plus a hard-capped sample, so increasing
the row count changes the reported `size`, not the amount of sampled row data; only host memory
scales with the collection itself. An
operation whose estimated output exceeds the default ceiling — **1,000,000 rows or 500 MB** — is
refused before it runs unless you pass `confirm=True` on that call or raise the ceiling with
`DataRegistry(limits=RegistryLimits(...))`. The largest run measured so far is **10,005 rows**,
where all host compute totalled 17.9 ms — 0.07% of wall clock (the breakdown is in
[`docs/agent.md`](docs/agent.md#where-the-time-goes)). **No upper bound has been established.** The
planned multi-size evaluation (100 / 1,000 / 10,000+ rows, N=10–20 trials) has not been run.

### Why not just let the agent write pandas?

You can, and for open-ended exploration you probably should. DALE takes the other side of a trade
text-to-SQL already made at scale: rather than let a model write arbitrary code against your data,
constrain it to a bounded query language and let a separate, trusted engine execute it. DALE
generalizes that from a relational database to in-memory Python collections, with a grammar aimed
at the graph-walk, sliding-window, and priority-conflict operations SQL doesn't express naturally.

**The cost is real, and there is no escape hatch.** If your task doesn't decompose into the
operations below, you cannot drop into Python to finish it — the catalog grows only when a
developer writes and reviews a new operation at build time. Don't use DALE for **long-horizon,
turn-by-turn state mutation** (a ledger accumulating transactions, a controller tracking relative
commands — stateful code-execution runtimes are right for that; see `DESIGN.md`'s "Non-Goal / Scope
Boundary"), for **open-ended analysis needing pandas' full surface**, or against **live data
sources** — there are no database or API connectors, deliberately, so something upstream has to
materialize the data first. And note that evaluation so far is a **preliminary pilot** (N=5, four
of eight patterns, one dataset size), not a validated success rate.

**Status:** alpha (`0.2.0`). Core engine and a foundational operation set, with tests, plus a
PydanticAI-based agent-integration module (`src/dale/agent/`) verified end-to-end against a live
Anthropic account. Interfaces may still change. Issues: https://github.com/pratapram/dale/issues

## Installation and model setup

```bash
pip install "dale-engine[agent]"
```

Requires Python 3.10+. The distribution is `dale-engine`; the import is `dale`.

To run the examples and tests, clone instead — they aren't shipped in the wheel:

```bash
git clone https://github.com/pratapram/dale
cd dale
uv sync --extra dev --extra agent    # or: pip install -e ".[dev,agent]"
```

[`uv`](https://docs.astral.sh/uv/) is the project's package manager; pip works everywhere uv is shown.

## How the agent interaction works

You have an employee roster in memory, and you want to know how many people are in Engineering. You
say that in plain English. The agent picks the operations, runs them against the roster, and hands
back a handle to the answer — it never sees the rows themselves.

```python
import dale
from dale.agent import ActionLog, build_agent, pick_model, run_agent

# Your data, as ordinary Python.
people = [
    {"name": "Alice", "department": "Engineering", "age": 34},
    {"name": "Bob", "department": "Sales", "age": 29},
    {"name": "Carol", "department": "Engineering", "age": 41},
]

# Hand it to DALE. From here on the model sees only the handle's name, type,
# size, and description — never the rows.
registry = dale.DataRegistry()
registry.create(
    "list",
    people,
    name="people",
    description="employee roster with name, department, and age",
    created_by="quickstart",
)

# The action log records every call the model makes — its stated reason,
# the operation, the parameters, the result. It is how you audit the run.
action_log = ActionLog()
action_log.seed_from_registry(registry)
agent = build_agent(registry, action_log, model=pick_model())

# Ask for what you want, in plain English.
outcome = run_agent(
    agent,
    "How many people are in Engineering, and what are their names?",
    deps=registry,
    action_log=action_log,
)
if not outcome.success:
    raise SystemExit(f"run failed: {outcome.error}")

# Store the result of the computation.
engineering = registry.materialize(outcome.result.output.handle)
print(engineering)

# Get a note about the computation.
print(outcome.result.output.note)
```

```
[{'name': 'Alice', 'department': 'Engineering', 'age': 34}, {'name': 'Carol', 'department': 'Engineering', 'age': 41}]
There are 2 people in Engineering: Alice and Carol.
```

**What DALE actually did.** The model never wrote code. Its entire output for this task was one
JSON tool call — an operation name and its parameters, validated against that operation's schema
before anything ran:

```json
{
  "steps": [
    {
      "operation": "filter_where",
      "handle": "people",
      "predicate": {"field": "department", "op": "==", "value": "Engineering"},
      "name": "engineering_people",
      "description": "people in Engineering",
      "intent": "keep only Engineering staff"
    }
  ]
}
```

There is no expression anywhere in that payload — `predicate` is three labelled values, not a
condition to be evaluated. `intent` is required on every step: the model must say why it is making
the call. `steps` is a list because the model may batch several already-decided operations into one
round trip.

`action_log` keeps that trace, and renders it as a readable summary of what was computed:

```
[1] Intent: keep only Engineering staff
    Action: engineering_people = people.filter_where(predicate="department == 'Engineering'")
    Result: ok (<0.1 ms)
    Registry State:
      Handle                Type  Size  Memory  Description
      --------------------  ----  ----  ------  -----------
      people                list  3     162 B   employee roster with name, department, and age
      engineering_people *  list  2     114 B   people in Engineering
```

The `Action` line is a human-readable representation of the JSON above — a rendering for review, not
source code, and nothing like it is ever executed. The registry state under it is the whole of what
the model knows about your data after the call: names, types, sizes, and the descriptions you wrote.
Not one row of `people` appears there, and none was ever in the model's context — `*` just marks the
handle this step created.

A different model might reach the same answer another way (`group_by` on `department`, then read the
bucket), but whatever it picks comes from the seventeen operations below and nothing else.

Needs the agent extra — either `pip install "dale-engine[agent]"` or, in a clone,
`uv sync --extra agent` — and one of `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` /
`MOONSHOTAI_API_KEY` / `DEEPSEEK_API_KEY` / `ALIBABA_API_KEY`; `pick_model()` takes the first it
finds, or `DALE_MODEL` if you set one. Gemini is not currently supported because its tool schema
rejects DALE's recursive predicate type.

**`engineering` is the answer; the note is not.** The model returns a `DaleResult` — a handle plus a
one-sentence summary. The rows in `engineering` came out of DALE's own operations; the note is LLM
prose about them, and its wording varies from run to run.

Operations can also be called directly, with no model involved — `dale.call_operation(registry,
name, params)`, same validation and same cost gates. See `examples/05`–`07`.

### Reconcile service data with in-memory business data

A more typical application starts with data from more than one place. Suppose your application
already holds its orders and product-discount table in memory, then receives status updates from an
order microservice. Your HTTP client has already parsed the response body — the dictionary below is
the kind of value you would get from `response.json()`. DALE does not make the network request.

```python
import dale
from dale.agent import ActionLog, build_agent, pick_model, run_agent

orders = [
    {
        "order_id": "ORD-1001",
        "product_id": "PROD-A",
        "quantity": 2,
        "unit_price": 50.0,
        "status": "processing",
    },
    {
        "order_id": "ORD-1002",
        "product_id": "PROD-B",
        "quantity": 1,
        "unit_price": 80.0,
        "status": "processing",
    },
]

# An already-parsed JSON response from the order service.
order_service_response = {
    "updates": [
        {"order_id": "ORD-1001", "status": "shipped"},
        {"order_id": "ORD-1002", "status": "cancelled"},
        # Not in our order list, so the reconciliation must not create it.
        {"order_id": "ORD-9999", "status": "shipped"},
    ]
}

product_discounts = [
    {"product_id": "PROD-A", "discount_rate": 0.10},
    {"product_id": "PROD-B", "discount_rate": 0.25},
]

registry = dale.DataRegistry()
registry.create(
    "list",
    orders,
    name="orders",
    description="orders currently held by this application",
    created_by="host",
)
registry.create(
    "list",
    order_service_response["updates"],
    name="order_updates",
    description="parsed status updates returned by the order service",
    created_by="host",
)
registry.create(
    "list",
    product_discounts,
    name="product_discounts",
    description="discount rate for each product",
    created_by="host",
)

action_log = ActionLog()
action_log.seed_from_registry(registry)
agent = build_agent(registry, action_log, model=pick_model())

outcome = run_agent(
    agent,
    """
    Reconcile the existing orders with the order-service updates and product discounts.
    Existing orders are authoritative: update their status by order_id, but do not create
    orders that appear only in order_updates. Match discounts by product_id. For every order,
    add discount_amount (unit_price * discount_rate), discounted_unit_price
    (unit_price - discount_amount), and line_total (discounted_unit_price * quantity).
    Return the reconciled orders.
    """,
    deps=registry,
    action_log=action_log,
)
if not outcome.success:
    raise SystemExit(f"run failed: {outcome.error}")

reconciled_orders = registry.materialize(outcome.result.output.handle)
print(reconciled_orders)
```

A successful run produces data equivalent to:

```python
[
    {
        "order_id": "ORD-1001",
        "product_id": "PROD-A",
        "quantity": 2,
        "unit_price": 50.0,
        "status": "shipped",
        "discount_rate": 0.1,
        "discount_amount": 5.0,
        "discounted_unit_price": 45.0,
        "line_total": 90.0,
    },
    {
        "order_id": "ORD-1002",
        "product_id": "PROD-B",
        "quantity": 1,
        "unit_price": 80.0,
        "status": "cancelled",
        "discount_rate": 0.25,
        "discount_amount": 20.0,
        "discounted_unit_price": 60.0,
        "line_total": 60.0,
    },
]
```

The original `orders` list is unchanged. DALE creates a new result by indexing the updates and
discounts, joining them onto the existing orders, and applying declarative arithmetic. The model may
choose the exact sequence, but it can only use DALE's validated operations; it never writes or runs
code against these records.

## Operation catalog

Every operation is called through `dale.call_operation(registry, name, params)`, which validates
`params` against the operation's schema, runs its cost estimator if it has one, and executes it —
the same path the agent loop uses, not a shortcut test-only path. Every operation that **creates a
handle** takes two extra required params, `name` and `description` (as does `registry.create()`).
`name` *becomes* the handle: it must be a valid Python identifier, and colliding with a live handle
is an error, not a silent rename. `description` is mandatory too — and an honest "unknown,
uninspected data" is a complete, encouraged answer when true.

`dale.call_operation()` returns an `OperationOutput` (`.status`, `.handle`, `.result`, `.estimate`)
whose `.handle` is a `DataHandle` (`.name`, `.type`, `.size`, `.description`) — so the string id of
a newly created handle is `out.handle.name`. Operations that create a handle set `.handle` and
leave `.result` empty; inspection operations (`peek`, `describe`) do the reverse; a refused operation
returns `status="cost_gate_exceeded"` with its `.estimate` and no handle at all.

<!-- BEGIN GENERATED: operations. Regenerate with scripts/sync_guide_operations.py -->
| Operation | In → Out | Purpose |
|---|---|---|
| `load_csv` | file → list | Load a local CSV into a `list` handle, with deterministic type inference. Takes a `file` — a virtual name registered on a `FileRegistry` ahead of time, never a raw path (see [`docs/environment.md`](docs/environment.md)) |
| `load_json` | file → list \| dict | Load a local JSON file into a `list` handle (top-level array) or `dict` handle (top-level object) — JSON is a loading path, not a new handle type. Same `file`-via-`FileRegistry` contract as `load_csv`. Optional `remove_envelope=True` unwraps a single-list-key envelope (e.g. Salesforce's `{"records": [...]}`) straight to a `list` handle — only when the model explicitly asserts it recognizes the shape; DALE never guesses this on its own. Nested structure is otherwise preserved as-is |
| `filter_where` | list → list | Keep records matching a predicate (comparisons, `and`/`or`/`not`) |
| `compute_field` | list → list | Add a derived field (`add`/`subtract`/`multiply`/`divide` over fields or constants, or `round`/`floor`/`ceil` a value to `right` decimal places, negative for tens and hundreds; `round` sends ties to even as in Python and pandas). With `as` set to an existing field, replaces it |
| `select_fields` | list → list | Keep only the named fields of every record, optionally renaming them (SQL's `SELECT a, b AS c`). Use it to label an answer with the name the task asks for |
| `sort_by` | list → list | Stable multi-key sort, nulls sorted last |
| `index_by` | list → dict | Build a unique-keyed `dict` (composite key → single record); errors on duplicates |
| `group_by` | list → dict | Build a bucketed `dict` (composite key → list of records) |
| `reduce_by` | list → dict | `index_by`, but for duplicate keys instead of erroring: keeps one record per key — the first under `order_by`. Order by a field (`{field, order}`: highest score, latest timestamp) or by an explicit `ranking` of values (`["gold","silver","bronze"]`); unranked and missing values sort last. Returns whole records, or just one field's value with `value_field`. The "group + argmax" pattern (SQL's `ROW_NUMBER() … = 1`) |
| `aggregate` | list → list | Compute statistics (count/null_rate/min/max/mean/sum/std/var/median/quantile, as pandas defines them: sample std and var, linear quantile) into a new list handle under field names you choose: one record for the whole list, or one per group with `group_by`. Unlike `describe`, the result is a handle, so it can be returned as an answer |
| `dict_diff` | dict + dict → list | Compare two `dict` handles keyed the same way; returns one row per key across their union, each tagged `new`/`removed`/`changed`/`unchanged` |
| `join_lookup` | list + dict → list | Merge a `list` against an `index_by`/`group_by`-built `dict`, or ask which base records do (`semi`) or do not (`anti`) have a match; real fan-out risk on the merging modes, and a real cost estimator |
| `window_flag` | list → list | Sliding-window occurrence counting/flagging over a group key + orderable field (numeric or ISO 8601) — the "Sliding Window / Two-Pointer" pattern (log-stream sessionization) |
| `graph_walk_resolve` | dict + list → list | Walk each node's single-parent ancestor chain in an `index_by`-built `dict`, collect applicable rules per group field, resolve conflicts via `resolve_priority` — the "Adjacency Graph Traversal" pattern (org-chart permission inheritance) |
| `flatten_json` | list → list | Explode a nested array field into one row per element, carrying selected parent fields down onto each row (e.g. a GitHub issue's `labels` array → one row per label, with the issue number/title attached). A record whose target field is absent, `null`, or an empty array contributes zero rows — not an error. `path` supports one level of nesting today, not arbitrary depth |
| `peek` | any → sample | A small sample of a handle — a sanity check, not a data-dump channel. Hard-capped at 50 items **and 4 KB serialized**, whatever the handle holds and however deeply it nests, so a `peek` of a 10-million-row handle costs the same as one of a 10-row handle. Anything cut to fit says so in place: a shortened list ends with `"+N more items"`, a shortened dict gains a `"..."` entry counting the keys not shown, a shortened string ends with `"...(+N more chars)"`, and `"truncated": true` sits alongside the sample — a sample never understates what is there |
| `describe` | any → stats | Aggregate statistics for a field (numeric min/max/mean/null-rate, or categorical distinct-count/top-k) — never individual values dumped in bulk. `top_k`'s *values* are subject to the same byte cap and the same in-place markers as `peek`; its counts never are |
| `release_handle` | any → — | Explicit cleanup of a handle no longer needed |
| `export_handle` | list \| dict → file | Write a handle's real content straight to a registered output destination (CSV or JSON) — the LLM gets back only a confirmation (row/byte count), never the content itself |
<!-- END GENERATED: operations -->

**That table is generated from the catalog**, by `scripts/sync_guide_operations.py`, from the
`io_signature` and `summary` fields each operation is registered with — so adding an operation
without documenting it fails the test suite rather than going unnoticed. Don't hand-edit the rows;
change the registration and re-run the script.

The same catalog prints three ways from the command line, no code to write:

```bash
python -m dale operations                     # every operation, in full, with its parameters
python -m dale operations --format compact    # the whole catalog at a glance
python -m dale operations --format markdown   # the table above
python -m dale operations reduce_by           # just one
```

`dale.render_catalog(names=None, *, format=..., width=...)` is the same thing as a string. Both read
the live catalog, so an operation you registered yourself with `@operation` lists alongside the
built-ins. `dale.agent` prints the `compact` form at `verbosity="raw"`, narrowed to the operations
that agent was actually offered — see [`docs/agent.md`](docs/agent.md).

**The table gives purpose; the library gives parameters.** There is no hand-written parameter table
anywhere — it would drift. Ask the catalog instead; this is the same schema the LLM is handed, so
it can't be out of date:

```python
import inspect
import dale

print(dale.list_operations())

spec = dale.get_operation("window_flag")
print(inspect.getdoc(spec.fn))

schema = spec.param_schema.model_json_schema()
required = set(schema["required"])
for field in schema["properties"]:
    print(f"  {field:<13} {'required' if field in required else 'optional'}")
```

```
['compute_field', 'describe', 'dict_diff', 'export_handle', 'filter_where', 'flatten_json', 'graph_walk_resolve', 'group_by', 'index_by', 'join_lookup', 'load_csv', 'load_json', 'peek', 'reduce_by', 'release_handle', 'sort_by', 'window_flag']
Flag records with >= threshold qualifying occurrences (matching an
optional predicate) within a trailing window over an orderable field,
grouped by one or more key fields. Returns a new list handle with two
fields added per record: `as` (bool) and `{as}_count` (int). Output order
is grouped, not guaranteed to match input order — sort_by afterward if a
specific order matters.
  handle        required
  group_by      required
  window_field  required
  window_size   required
  threshold     required
  predicate     optional
  as            optional
  name          required
  description   required
```

Read `model_json_schema()` itself (not just its keys) for types, enums, defaults, and the nested
predicate grammar. It reports the **wire names** you actually pass — `window_flag`'s field is `as_`
on the Python class but `as` in a call, and reading the schema rather than `model_fields` is what
gets that right. On the spec: `cost_estimator` is `None` for operations with no pre-execution
estimate, and `bounded_by_input` marks the ones whose output provably can't exceed their input.

Composite keys: `index_by`/`group_by` accept `key_fields: list[str]`. A single field produces a
scalar key; more than one produces a tuple — not a fourth handle type.

Deliberately not built yet: general graph traversal
(`graph_bfs`/`graph_dfs`/`graph_topological_sort`/`graph_connected_components` —
`graph_walk_resolve`'s bounded single-parent walk covered its use case without needing these),
entity resolution, `top_k`, `dict_frequency`/`set_difference`, shape metadata and nested `peek()`
for JSON, `flatten_json`'s multi-level `path` support, `load_jsonl`/`load_parquet`.

## Examples

| Script | Scenario | Demonstrates |
|---|---|---|
| `01_hello_world_memory.py` | An employee roster in memory. How many people are in Engineering, and who are they? | Shortest possible `dale.agent` setup — in-memory data, a one-line task. Start here before `04` |
| `02_hello_world_file.py` | The same roster arrives as `people.csv`, and the answer has to land in another file. | The model calls `load_csv` and `export_handle` itself, against virtual names — it never sees or builds a real path on either end. Prints each step live |
| `03_export_to_file.py` | Roster in memory, but the task asks for the result on disk rather than in the answer. | `export_handle` as the final action: DALE writes the rows straight to the file, and the result reports `exported_to` instead of a handle — the content never returns through the model's context |
| `04_llm_orchestrated.py` | The same catalogue as `05`, but the pipeline is described in plain language instead of written out. | An LLM picks the operations and parameters, never seeing the data and never writing code; each step is watched through the action log |
| `05_filter_sort_compute.py` | A product catalogue with price, cost, and stock status. You want the in-stock items ranked by profit margin. | No LLM required. `filter_where`, `compute_field`, `sort_by`, `peek`, `describe`, `release_handle` |
| `06_composite_key_join.py` | Two suppliers list overlapping SKUs, so a product is only identified by supplier *and* SKU together. Orders have to be priced against that pair. | No LLM required. `index_by`/`group_by` with multi-field (composite/tuple) keys, then `join_lookup` |
| `07_cost_estimation_guardrail.py` | 10 records join against 10 tags that all share one key — 100 rows out, against a ceiling of 20. | No LLM required. **Start here for the safety story.** The join is refused *before* it runs, with an exact estimate (`estimated_rows: 100 (threshold: 20)`) and no handle created — then succeeds under an explicit `confirm=True` |
| `08_json_flatten.py` | A real GitHub issues response where each issue carries a nested `labels` array. You want one row per label. | No LLM required. `load_json` + `flatten_json`; issues with no labels contribute zero rows rather than erroring |
| `09_license_reconciliation.py` | Three per-tier eligibility lists are regenerated hourly. A user can appear on several and must resolve to their highest tier, and you need to know who joined, left, or changed tier since the last run. | `reduce_by` to collapse each user to one tier (`ranking: ["gold","silver","bronze"]`), then `dict_diff` against the previous hour |
| `10_named_handle_referencing.py` | Three datasets registered as `people_list`, `org_list`, and `place_list`, referred to by exactly those names in the task text — no ID for the model to resolve first. | A handle's name *is* its identity; the model chains `index_by` + `join_lookup` twice to attach each Engineering employee's office, then that office's city and capacity |

```bash
# start here — needs the agent extra + a real API key:
uv sync --extra dev --extra agent
cp .env.example .env   # then fill in your real key(s) — .env is gitignored, .env.example isn't
uv run --env-file .env --extra agent python examples/01_hello_world_memory.py
uv run --env-file .env --extra agent python examples/04_llm_orchestrated.py

# these need no LLM at all:
uv run python examples/05_filter_sort_compute.py
uv run python examples/06_composite_key_join.py
uv run python examples/07_cost_estimation_guardrail.py
uv run python examples/08_json_flatten.py

# DALE_MODEL forces a provider/model; DALE_VERBOSITY is quiet | normal | debug | raw
DALE_MODEL="openai:gpt-5.6" DALE_VERBOSITY=debug \
  uv run --env-file .env --extra agent python examples/02_hello_world_file.py
```

## Extending the operation catalog

New operations are registered **at build time by a developer**, never chosen or imported by the LLM
at runtime — that boundary is the whole safety argument, so it is deliberate, not a gap.
Built-in operations use the exact same mechanism:

```python
from pydantic import BaseModel
from dale.catalog import operation
from dale.catalog import OperationOutput

class MyParams(BaseModel):
    handle: str

@operation("my_operation", MyParams)
def my_operation(registry, params: MyParams) -> OperationOutput:
    ...
```

If your operation creates a handle, declare `creates_handle=True` and put `name: str` and
`description: str` on its param schema — that is how the agent layer knows to ask the model for
them, without hardcoding an operation-name list (`src/dale/catalog.py`). Pass a `cost_estimator=` to
keep pre-execution cost estimation intact, or `bounded_by_input=True` if the output is provably no
larger than the input.

`io_signature=` and `summary=` are documentation, read only by `dale.render_catalog` and the
GUIDE.md generator — nothing dispatches on them. Both are optional, and an operation without them
falls back to its docstring, so a third-party registration prints fine as-is. Built-ins are
required to declare both (`tests/test_describe.py`), which is what keeps the table above honest:

```python
@operation(
    "my_operation",
    MyParams,
    io_signature="list → dict",
    summary="What it does, in one line, for a human reading the catalog",
    creates_handle=True,
)
```

`summary` exists separately from the docstring because the docstring is not free: it ships to the
model as the operation's tool description on **every request**. Prose aimed at a human reader —
links, emphasis, the caveat that only matters when you are choosing between two operations —
belongs in `summary`, which the agent path never reads.

## Development

```bash
uv sync --extra dev --extra agent && uv run pytest -q   # 462 passed, 1 deselected
uv sync --extra dev && uv run pytest -q                 # core only — 297 passed, 12 skipped
```

Both lines start with `uv sync`, deliberately: `uv sync` *replaces* the environment's extras, so it
is the only way to reach a genuinely
`pydantic_ai`-free env — `uv run --extra dev` alone will not remove a `pydantic_ai` an earlier sync
installed, and reports the green 389 instead. That also means the second line uninstalls the agent
extra; re-run the first to get it back. Name both extras when you want both: `uv sync --extra agent`
on its own drops `pytest`.

Live tests that hit a real provider are deselected two ways — `addopts = "-m 'not live'"` in
`pyproject.toml`, plus a `DALE_LIVE_TESTS` gate inside the test file — so a bare `pytest` never
spends money. `DALE_LIVE_TESTS=1 uv run --extra dev --extra agent pytest -m live` is the one
deliberate way to run them; it needs `ANTHROPIC_API_KEY`.

Tests are per module (`test_registry`, `test_grammar`, `test_errors`, `test_operations_core`,
`test_operations_phase2`, `test_cost_estimation`, `test_baseline`, `test_dict_diff`, `test_files`,
`test_flatten_json`, `test_reduce_by`, `test_harness_usage`, `test_agent`, `test_agent_live`)
with small isolated fixtures. `test_use_case_pipelines.py` is the deliberate exception: it runs the
`DESIGN.md` §3 use cases end to end against `examples/data/`, asserting independently-computed
ground truth. Three of its tests reach `dale.agent` through the eval harness and skip themselves
without the `agent` extra; the rest are core-only and always run. `test_agent.py` skips itself the
same way, and drives the full tool-call loop against PydanticAI's offline models — no key needed for
structural verification.

A paper covering the related work, mechanism, evaluation, and limitations in full is in
preparation; it will be linked here when it is ready.
