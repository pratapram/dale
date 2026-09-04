"""Per-use-case setup/task/checker triples for the evaluation harness, built on
the DESIGN.md Section 3 sample data (examples/data/) and the same ground truth
already pinned down as regression tests in tests/test_use_case_pipelines.py.

Checkers inspect registry state after the run (any handle still alive,
searched by shape rather than a hardcoded handle name, since an LLM's actual
handle IDs won't match a deterministic pipeline's) rather than parsing the
model's free-text final answer — structured-data checking, not NLP grading.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import dale
from dale.agent import ActionLog

DATA_DIR = Path(__file__).parent.parent / "examples" / "data"


def _load(registry: dale.DataRegistry, path: Path) -> str:
    assert registry.files is not None
    virtual_name = path.name
    registry.files.register(virtual_name, path)
    out = dale.call_operation(
        registry,
        "load_csv",
        {
            "file": virtual_name,
            "name": path.stem,
            "description": f"data loaded from {virtual_name}",
        },
    )
    return out.handle.name


def _alive_lists(registry: dale.DataRegistry):
    """Every set of records still reachable at the end of a run, whether it is
    held as a list handle or inside a dict one.

    Dict handles are included because a model that grouped or indexed its
    answer and then released the flat list has still *produced* the answer --
    the records are in the buckets. Scanning list handles alone made an
    optional tidy-up step look like a wrong answer: two uc2 trials computed the
    correct 8 flagged rows, called group_by, released the list, and were scored
    as failures because only a dict survived. Third instance of this class
    after uc1's join ambiguity and uc2's hardcoded flag-field name (eval/
    README.md) -- each time the checker encoded one shape of a correct answer.

    Widening where a checker looks is not widening what passes: the callers
    below compare exact sets and counts, so a wrong answer found in a dict
    fails on the same terms it would as a list.
    """
    for meta in registry.list_handles():
        try:
            data = registry.materialize(meta.name)
        except Exception:
            continue

        if meta.type == "list":
            if data and isinstance(data[0], dict):
                yield data
        elif meta.type == "dict":
            # group_by gives key -> [records]; index_by and reduce_by give
            # key -> record. reduce_by with a value_field gives key -> scalar,
            # which yields nothing here -- correctly, there are no records in it.
            records = [
                record
                for value in data.values()
                for record in (value if isinstance(value, list) else [value])
                if isinstance(record, dict)
            ]
            if records:
                yield records


_ID_FIELDS = ("account_id", "unit_id", "shipment_id", "key")
_NESTED_FIELDS = ("previous_value", "current_value")


def _identifier_sets(rows: list[Any], id_field: str) -> list[set[Any]]:
    """Every plausible reading of "the identifiers in this handle", so a
    correct answer isn't missed because of the shape it arrived in.

    Checkers grade *the answer*, not the route taken to it — route quality is
    already measured separately by wasted-turn rate and call count. A model
    that reaches the right accounts via dict_diff produces rows keyed `key`
    with the original record nested under `previous_value`, not a top-level
    `account_id`; scoring that as a failure (which it was, in 2 of 3 live
    uc3_large runs) measures pipeline choice while claiming to measure
    correctness.

    Returns candidate sets rather than one merged set: each is compared for
    *exact* equality against the expected answer by the caller, which is what
    keeps this from becoming a rubber stamp. A handle holding precisely the
    expected ids and nothing else is the answer whatever its field is named;
    a superset (a full diff, an unfiltered intermediate) still fails."""
    candidates: list[set[Any]] = []
    for field in _ID_FIELDS:
        if all(isinstance(r, dict) and field in r for r in rows):
            candidates.append({r[field] for r in rows})
    for nested in _NESTED_FIELDS:
        values = [r.get(nested) if isinstance(r, dict) else None for r in rows]
        if all(isinstance(v, dict) and id_field in v for v in values):
            candidates.append({v[id_field] for v in values})
    return candidates


def _answer_matches(registry: dale.DataRegistry, expected: set[Any], id_field: str) -> bool:
    """True when any alive list handle's identifiers are exactly `expected`."""
    return any(
        expected in _identifier_sets(rows, id_field) for rows in _alive_lists(registry)
    )


# --- Use Case 1: inventory reconciliation --------------------------------

def setup_uc1(registry: dale.DataRegistry) -> None:
    base = DATA_DIR / "01_inventory_reconciliation"
    _load(registry, base / "product_metadata.csv")
    _load(registry, base / "stock_counts.csv")
    _load(registry, base / "pricing_overrides.csv")


TASK_UC1 = (
    "You have three product datasets: item metadata, stock counts, and pricing "
    "overrides, all keyed by SKU. Some SKUs may be missing from the stock or "
    "pricing files, and some may have zero stock. Reconcile them by SKU, keep "
    "only items that are in stock and have a price, compute a 'margin' field "
    "(price minus cost) for each, and sort the results by margin from highest "
    "to lowest. Tell me the final list of SKUs and their margins."
)

_UC1_EXPECTED = [
    ("SKU-1010", 239.99), ("SKU-1016", 179.99), ("SKU-1009", 159.99),
    ("SKU-1004", 109.99), ("SKU-1007", 69.99), ("SKU-1012", 44.99),
    ("SKU-1019", 34.99), ("SKU-1020", 19.99), ("SKU-1003", 17.99),
    ("SKU-1006", 16.99), ("SKU-1014", 15.99), ("SKU-1001", 11.49),
    ("SKU-1018", 8.99), ("SKU-1015", 6.49),
]
# SKU-1020 has no row in stock_counts.csv at all (untracked, not zero-stock —
# see examples/data/README.md). Whether "untracked" counts as "in stock" is a
# genuine, defensible ambiguity in the task text, not a reasoning error either
# way: a left-join + `!= 0` filter keeps it (the interpretation the sample
# data's own reference pipeline uses); an inner join across all three
# datasets excludes it (equally defensible — "only items confirmed in stock").
# Accept both rather than penalize a model for resolving an ambiguity we
# introduced — found by a real live trial that produced exactly this second,
# reasonable interpretation (a deliberate call, recorded in the project's notes).
_UC1_EXPECTED_EXCLUDING_UNTRACKED = [t for t in _UC1_EXPECTED if t[0] != "SKU-1020"]


def check_uc1(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    for rows in _alive_lists(registry):
        if "sku" not in rows[0] or "margin" not in rows[0]:
            continue
        try:
            actual = [(r["sku"], round(r["margin"], 2)) for r in rows]
        except (KeyError, TypeError):
            continue
        if actual in (_UC1_EXPECTED, _UC1_EXPECTED_EXCLUDING_UNTRACKED):
            return True
    return False


# --- Use Case 2: log sessionization ---------------------------------------

def setup_uc2(registry: dale.DataRegistry) -> None:
    base = DATA_DIR / "02_log_sessionization"
    _load(registry, base / "auth_logs.csv")


TASK_UC2 = (
    "You have an authentication log dataset (login attempts with timestamp, "
    "region, source IP, username, and outcome). Detect credential-stuffing "
    "attacks: flag any record where the same source IP has 5 or more failed "
    "login attempts within a trailing 300-second window. Tell me which source "
    "IPs were flagged and how many records were flagged for each."
)


# Lifted out of check_uc2's body so the baseline arm (eval/baseline.py) can
# grade against the identical ground truth. One constant, two arms: DALE is
# checked by inspecting registry state, the baseline by comparing structured
# output. What "correct" means must not vary between them, which it would if
# each arm carried its own copy of these values.
#
# Per-IP flagged-record counts, not just the IP set, because the task text
# asks for both: "which source IPs were flagged *and how many records were
# flagged for each*". An id_set expectation would have let the baseline arm
# score a pass for naming two IPs while DALE's checker had to produce the
# right IPs, the right total, and the right breach row — the two arms graded
# on different questions. Everything below is derived from this one mapping so
# the total and the IP list cannot drift away from it.
_UC2_EXPECTED_FLAG_COUNTS = {"198.51.100.23": 4, "203.0.113.55": 4}
_UC2_EXPECTED_IPS = sorted(_UC2_EXPECTED_FLAG_COUNTS)
_UC2_EXPECTED_FLAGGED_ROWS = sum(_UC2_EXPECTED_FLAG_COUNTS.values())
_UC2_EXPECTED_BREACH_IP = "203.0.113.55"
_UC2_EXPECTED_BREACH_USER = "asmith"


def check_uc2(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    # window_flag's `as` output field name is caller-chosen (default "flagged"),
    # and this task's text never pins down a name — a reasonable, more
    # descriptive choice (e.g. "cred_stuffing_flag") is not a mistake. Search
    # every boolean-valued field as a flag candidate rather than hardcoding
    # the default name, which caused a real false-failure the first time this
    # checker ran against live trials (a deliberate call, recorded in the project's notes).
    for rows in _alive_lists(registry):
        if "source_ip" not in rows[0]:
            continue
        bool_fields = [k for k, v in rows[0].items() if isinstance(v, bool)]
        for field in bool_fields:
            flagged_rows = [r for r in rows if r.get(field) is True]
            flagged_ips = sorted({r["source_ip"] for r in flagged_rows})
            if flagged_ips != _UC2_EXPECTED_IPS:
                continue
            if len(flagged_rows) != _UC2_EXPECTED_FLAGGED_ROWS:
                continue
            per_ip: dict[str, int] = {}
            for r in flagged_rows:
                per_ip[r["source_ip"]] = per_ip.get(r["source_ip"], 0) + 1
            if per_ip != _UC2_EXPECTED_FLAG_COUNTS:
                continue
            breach = next(
                (
                    r
                    for r in flagged_rows
                    if r["source_ip"] == _UC2_EXPECTED_BREACH_IP
                    and r.get("outcome") == "success"
                ),
                None,
            )
            if breach is not None and breach.get("username") == _UC2_EXPECTED_BREACH_USER:
                return True
    return False


# --- Use Case 3: churn / feature usage ------------------------------------

def setup_uc3(registry: dale.DataRegistry) -> None:
    base = DATA_DIR / "03_churn_feature_usage"
    _load(registry, base / "active_subscriptions.csv")
    _load(registry, base / "feature_events.csv")


TASK_UC3 = (
    "You have two datasets: active subscriptions (with an account ID, company, "
    "plan, MRR, and signup date) and feature usage events (account ID, feature, "
    "and event timestamp) — most active accounts have usage events, but some "
    "active accounts have none at all, which is a churn-risk signal. Note that "
    "not every account with usage events is currently active. Find the active "
    "subscriber account IDs that have zero feature usage events, and tell me "
    "which accounts those are."
)

_UC3_EXPECTED = {"ACC-004", "ACC-009", "ACC-013"}


def check_uc3(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    return _answer_matches(registry, _UC3_EXPECTED, "account_id")


# --- Use Case 3 at scale --------------------------------------------------
#
# Same task, same schema, same shape of answer as uc3 — only the row count
# changes. The point isn't a harder reasoning problem: it's that the model's
# side of the work is *identical* at 39 rows and at 10,000, because it only
# ever sees handle metadata plus a 3-record auto_inspect sample. What scales
# is host compute (index_by, dict_diff), not context. The token usage
# difference between uc3 and uc3_large is the measurement worth taking.
#
# Data is generated in memory rather than written to CSV: a large fixture has
# no business living in git, and load_csv's parsing cost isn't what's under
# test here.

SCALE_ROWS_ENV = "DALE_SCALE_ROWS"
_DEFAULT_SCALE_ROWS = 10_000

# Filled in by setup_uc3_large, since the expected answer depends on the
# generated size. Module-level because the harness calls setup and checker
# separately, in that order, within one process.
_UC3_LARGE_EXPECTED: set[str] = set()


def scale_rows() -> int:
    """Row count for uc3_large's feature_events, from $DALE_SCALE_ROWS
    (default 10,000). Kept as a function, not a constant, so the env var can
    be set after import and still take effect."""
    raw = os.environ.get(SCALE_ROWS_ENV)
    if not raw:
        return _DEFAULT_SCALE_ROWS
    try:
        value = int(raw)
    except ValueError:
        raise SystemExit(f"{SCALE_ROWS_ENV} must be an integer, got {raw!r}") from None
    if value < 100:
        raise SystemExit(f"{SCALE_ROWS_ENV} must be at least 100, got {value}")
    return value


def setup_uc3_large(registry: dale.DataRegistry) -> None:
    """Generate the uc3 scenario at `scale_rows()` events, deterministically.

    Three properties are constructed on purpose, mirroring the real fixture:
    every active account except a known handful has at least one event; that
    handful (the answer) has exactly zero; and some accounts appear in the
    events without being active, so a naive "distinct event accounts" answer
    is still wrong at this size."""
    rows = scale_rows()
    n_accounts = max(100, rows // 100)

    # The answer: three active accounts, spread across the id space so a
    # partial scan can't stumble onto all of them.
    zero_usage_idx = {7, n_accounts // 2, n_accounts - 1}
    _UC3_LARGE_EXPECTED.clear()
    _UC3_LARGE_EXPECTED.update(f"ACC-{i:07d}" for i in zero_usage_idx)

    subscriptions = [
        {
            "account_id": f"ACC-{i:07d}",
            "company": f"Company {i}",
            "plan": ("enterprise", "pro", "starter")[i % 3],
            "mrr": 100 + (i % 900),
            "signup_date": f"2024-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}",
        }
        for i in range(n_accounts)
    ]

    # Every account that should have usage, in a fixed order — indexing into
    # this by i % len() guarantees full coverage once rows >= len(eligible).
    eligible = [i for i in range(n_accounts) if i not in zero_usage_idx]
    features = ("dashboard", "export", "api", "alerts", "search")
    events = [
        {
            "account_id": f"ACC-{eligible[i % len(eligible)]:07d}",
            "feature": features[i % len(features)],
            "event_timestamp": f"2025-0{(i % 9) + 1}-{(i % 28) + 1:02d}T12:00:00Z",
        }
        for i in range(rows)
    ]

    # Churned accounts: present in events, absent from active subscriptions.
    # Without these, "distinct account_ids in events" would be a correct
    # shortcut, and the diff the task is really about would be optional.
    for i in range(5):
        events.append(
            {
                "account_id": f"ACC-CHURNED-{i:04d}",
                "feature": features[i % len(features)],
                "event_timestamp": "2025-01-01T12:00:00Z",
            }
        )

    registry.create(
        "list",
        subscriptions,
        name="active_subscriptions",
        description=(
            f"{n_accounts} active subscriptions with account_id, company, plan, "
            "mrr, signup_date"
        ),
        created_by="eval_scale_generator",
    )
    registry.create(
        "list",
        events,
        name="feature_events",
        description=(
            f"{len(events)} feature usage events with account_id, feature, "
            "event_timestamp"
        ),
        created_by="eval_scale_generator",
    )


def check_uc3_large(
    registry: dale.DataRegistry, action_log: ActionLog, final_answer: str
) -> bool:
    return _answer_matches(registry, _UC3_LARGE_EXPECTED, "account_id")


# --- Use Case 4: org permission inheritance -------------------------------

def setup_uc4(registry: dale.DataRegistry) -> None:
    base = DATA_DIR / "04_org_permissions"
    _load(registry, base / "org_structure.csv")
    _load(registry, base / "policy_rules.csv")


TASK_UC4 = (
    "You have an organization chart (employee ID, name, title, manager ID) and "
    "access policy rules (employee ID, resource, effect — where effect is "
    "Allow or Deny). Permissions are inherited down the management chain from "
    "whoever a rule is attached to, but an explicit Deny always overrides an "
    "inherited Allow for the same resource. Compute the effective permissions "
    "for every employee who has an applicable rule (their own or inherited), "
    "and tell me the resulting resource/effect for each."
)

_UC4_EXPECTED = {
    "E002": {"prod_database": "Allow"},
    "E003": {"prod_database": "Allow"},
    "E004": {"prod_database": "Allow"},
    "E005": {"prod_database": "Allow"},
    "E006": {"prod_database": "Allow", "staging_environment": "Allow"},
    "E007": {"prod_database": "Deny", "staging_environment": "Allow"},
    "E008": {"prod_database": "Allow", "staging_environment": "Allow"},
    "E009": {"customer_crm": "Allow"},
    "E010": {"customer_crm": "Allow"},
    "E011": {"customer_crm": "Deny"},
    "E012": {"customer_crm": "Allow"},
    "E013": {"billing_system": "Allow"},
    "E014": {"billing_system": "Allow"},
    "E015": {"billing_system": "Allow"},
}


def check_uc4(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    for rows in _alive_lists(registry):
        if "node_id" not in rows[0]:
            continue
        by_employee: dict[str, dict[str, Any]] = {}
        ok = True
        for r in rows:
            if "resource" not in r or "effect" not in r:
                ok = False
                break
            by_employee.setdefault(r["node_id"], {})[r["resource"]] = r["effect"]
        if ok and by_employee == _UC4_EXPECTED:
            return True
    return False


# --- Use Case 9: value discovery (inconsistent categorical encoding) ------
#
# The one use case here that CANNOT be solved from schema alone. Every other
# task in this file names its fields and business rules upfront, so a correct
# pipeline is composable without ever seeing a data value -- which is exactly
# why they all pass under privacy_mode. This one requires learning *which
# values* a field actually contains, so it is the deliberate test of the
# tradeoff privacy_mode makes rather than another instance of the regime that
# tradeoff is free in.
#
# The status column carries four spellings of "cancelled" (`cancelled`,
# `canceled`, `CANCELLED`, `cxl`) written by three notional systems over the
# years. The task says variants exist -- withholding that would make it a trick
# question rather than a discovery task -- but does not say what they are.


def setup_uc9(registry: dale.DataRegistry) -> None:
    base = DATA_DIR / "09_status_normalization"
    _load(registry, base / "accounts.csv")


TASK_UC9 = (
    "You have an accounts dataset with an account ID, company name, status, and "
    "monthly recurring revenue. The status field has been populated by three "
    "different systems over the years, so the same status can appear under more "
    "than one spelling. Find every cancelled account and tell me which accounts "
    "they are. Do not include accounts that are merely paused or on trial."
)

# Ground truth by construction, from the fixture: 11 of 30 accounts are
# cancelled across the four spellings. A pipeline that only matches the exact
# string "cancelled" finds 4 -- the failure this use case exists to detect.
_UC9_EXPECTED_IDS = {
    "ACC-102", "ACC-104", "ACC-106", "ACC-108", "ACC-110", "ACC-113",
    "ACC-116", "ACC-118", "ACC-120", "ACC-122", "ACC-125",
}
_UC9_EXPECTED_MRR = 13_150


def check_uc9(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    """Exact set match, as everywhere else here. Partial credit would defeat
    the point: finding 4 of 11 is the *characteristic* failure of solving this
    from schema alone, and a checker that accepted it would report the
    experiment's negative result as a pass."""
    return _answer_matches(registry, _UC9_EXPECTED_IDS, "account_id")


# --- Use Case 10: the held-out discovery task (todo_eval.md E6) ----------
#
# UC9's sibling, designed to test whether the observation-boundary result is a
# property of the mechanism or of UC9. Three things are deliberately different
# and the design note (notes/paper/design_e6_replication.md) freezes all of
# them, along with the predictions, before any trial was run.
#
# 1. **A different opacity mechanism.** UC9's `cxl` is an abbreviation *of the
#    target word*, so a thorough enough spelling-variant strategy could reach
#    it without looking. `NG` ("no good", standard in electronics QA) shares no
#    letters with "fail" and no variant-generation strategy reaches it at all.
#    What it does have is the property the experiment needs: a model will not
#    enumerate it in advance but will read it correctly the moment it sees it.
#
# 2. **A fixture too large to read exhaustively.** 4,000 rows, so `print(df)`
#    gets pandas' 10-row elision and a full `to_string()` overruns the
#    interactive arm's output budget. Discovery has to go through targeted
#    aggregation. At UC9's 30 rows that was indistinguishable from reading
#    everything, which is the limitation this use case exists to remove.
#
# 3. **Decoys that punish the lazy inverse.** `rework` and `pending` are not
#    failures, so "everything that is not a pass" over-matches and fails.

_UC10_ROWS = 4_000
_UC10_LINES = ("LINE-A", "LINE-B", "LINE-C", "LINE-D")

#: Verdict vocabulary and the count of each, summing to _UC10_ROWS. Counts
#: rather than probabilities so the fixture is exact rather than approximately
#: the intended shape, and so the expected answer's size is knowable here.
_UC10_VERDICTS = {
    "pass": 2000,
    "PASS": 480,
    "fail": 400,
    "FAIL": 160,
    "NG": 240,
    "rework": 440,
    "pending": 280,
}
_UC10_FAILED = frozenset({"fail", "FAIL", "NG"})

#: Filled by setup_uc10, like uc3_large: ground truth is computed from the
#: fixture that was actually generated, so the two cannot drift apart.
_UC10_EXPECTED_IDS: set[str] = set()


def setup_uc10(registry: dale.DataRegistry) -> None:
    """Generate the inspection fixture deterministically.

    The first three rows are pinned to `pass`, `fail`, `pass`. The code arm is
    shown three sample rows, and a sample containing `NG` would hand it the
    answer, while one containing `PASS` would give away the casing variance.
    Pinning them is therefore part of the experiment rather than cosmetic, and
    tests assert it."""
    rng = random.Random(20260904)

    verdicts: list[str] = []
    for value, count in _UC10_VERDICTS.items():
        verdicts.extend([value] * count)
    assert len(verdicts) == _UC10_ROWS, "verdict counts must sum to the row count"
    rng.shuffle(verdicts)

    # Pinned prefix. Swapped into place rather than prepended, so the totals in
    # _UC10_VERDICTS stay exact.
    for position, wanted in enumerate(("pass", "fail", "pass")):
        swap = verdicts.index(wanted, position)
        verdicts[position], verdicts[swap] = verdicts[swap], verdicts[position]

    rows = []
    for i, verdict in enumerate(verdicts):
        rows.append(
            {
                "unit_id": f"U-{i + 1:06d}",
                "line_id": _UC10_LINES[i % len(_UC10_LINES)],
                "inspected_on": f"2026-{(i % 6) + 1:02d}-{(i % 28) + 1:02d}",
                "verdict": verdict,
            }
        )

    _UC10_EXPECTED_IDS.clear()
    _UC10_EXPECTED_IDS.update(r["unit_id"] for r in rows if r["verdict"] in _UC10_FAILED)

    registry.create(
        "list",
        rows,
        name="inspections",
        description=f"inspection records from {len(_UC10_LINES)} production lines",
        created_by="setup",
        value_shape="many",
    )


TASK_UC10 = (
    "You have an inspection dataset from four production lines, with a unit ID, the "
    "line, the inspection date, and a verdict. The verdict field has been written by "
    "several generations of line software, so the same outcome can be recorded under "
    "more than one label. Identify every unit that failed inspection. Units that have "
    "not been inspected yet, and units that were routed for rework rather than "
    "rejected, did not fail."
)


def check_uc10(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    """Exact set match on `unit_id`, for UC9's reason. Returning the 560 units
    spelled `fail` or `FAIL` and missing the 240 spelled `NG` is precisely the
    failure this task exists to detect, and a checker granting partial credit
    would report it as a pass."""
    return _answer_matches(registry, _UC10_EXPECTED_IDS, "unit_id")


# --- Use Case 11: the held-out discovery task, second attempt (E6) -------
#
# UC10 failed because its decisive value was not hidden: `NG` is volunteered in
# 5 of 5 recall probes and written into 10 of 10 generated programs. Probing
# UC9 the same way showed `cxl` at 2/5 and 1/10, so recallability is a matter
# of degree and the design question is quantitative: how often does the model
# produce the value from the task framing alone, with no data in front of it.
#
# UC11 aims at 0/5. The decisive value is `verschollen`, German for "missing
# without trace", from a carrier system inherited in an acquisition. Three
# properties, and all three are needed at once:
#
#   1. **Not recallable.** A model asked to enumerate English status spellings
#      for "lost" does not reach into German. UC10's lesson is that this must be
#      measured before the task is used, not asserted; see eval/recall_probe.py.
#   2. **Recognizable from the value alone.** Unlike an arbitrary code such as
#      `ST-14`, a model reads `verschollen` correctly the moment it sees it, so
#      observing it converts directly into a correct predicate. Without this the
#      task would test nothing, since no arm could use the observation.
#   3. **Not derivable by a static rule.** No blind regex over "lost" reaches
#      it, and the two decoys below mean the lazy inverse fails as well.
#
# The schema is deliberately English-only with no country or locale column: a
# `country` field would cue "there may be foreign-language values" and hand the
# single-pass arm the idea for free.
#
# It also fixes UC9's other limitation. At 4,000 rows, printing the table gets
# pandas' row elision and a full render overruns the interactive arm's output
# budget, so discovery has to go through targeted aggregation. At UC9's 30 rows
# those two were indistinguishable.

_UC11_ROWS = 4_000
_UC11_CARRIERS = ("NorthStar", "Redline", "Pacifica", "Ironclad")

#: Counts rather than probabilities, so the fixture is exactly the intended
#: shape and the answer's size is knowable here rather than after the fact.
_UC11_STATUSES = {
    "delivered": 2200,
    "in_transit": 500,
    "lost": 300,
    "LOST": 120,
    "verschollen": 180,
    "delayed": 450,
    "returned": 250,
}
_UC11_LOST = frozenset({"lost", "LOST", "verschollen"})

_UC11_EXPECTED_IDS: set[str] = set()


def setup_uc11(registry: dale.DataRegistry) -> None:
    """Generate the shipment fixture deterministically.

    The first three rows are pinned to `delivered`, `lost`, `in_transit`. The
    code arm is shown three sample rows, and this mirrors UC9: the obvious
    spelling of the target concept is visible, so the task is fair, while the
    casing variant and the decisive value are not, so it still requires
    discovery."""
    rng = random.Random(20260904)

    statuses: list[str] = []
    for value, count in _UC11_STATUSES.items():
        statuses.extend([value] * count)
    assert len(statuses) == _UC11_ROWS, "status counts must sum to the row count"
    rng.shuffle(statuses)

    for position, wanted in enumerate(("delivered", "lost", "in_transit")):
        swap = statuses.index(wanted, position)
        statuses[position], statuses[swap] = statuses[swap], statuses[position]

    rows = []
    for i, status in enumerate(statuses):
        rows.append(
            {
                "shipment_id": f"SHP-{i + 1:06d}",
                "carrier": _UC11_CARRIERS[i % len(_UC11_CARRIERS)],
                "status": status,
                "weight_kg": round(0.5 + (i % 400) / 10.0, 1),
            }
        )

    _UC11_EXPECTED_IDS.clear()
    _UC11_EXPECTED_IDS.update(r["shipment_id"] for r in rows if r["status"] in _UC11_LOST)

    registry.create(
        "list",
        rows,
        name="shipments",
        description="parcel shipment records across four carriers",
        created_by="setup",
        value_shape="many",
    )


TASK_UC11 = (
    "You have a shipment dataset with a shipment ID, the carrier, a status, and the "
    "parcel weight in kilograms. The status field has been written by several carrier "
    "systems that were integrated over the years, so the same outcome can be recorded "
    "under more than one label. Identify every shipment that was lost in transit. "
    "Shipments that are merely delayed, and shipments that were returned to the "
    "sender, were not lost."
)


def check_uc11(registry: dale.DataRegistry, action_log: ActionLog, final_answer: str) -> bool:
    """Exact set match on `shipment_id`. Returning the 420 shipments spelled
    `lost` or `LOST` and missing the 180 spelled `verschollen` is the
    characteristic failure this task exists to detect."""
    return _answer_matches(registry, _UC11_EXPECTED_IDS, "shipment_id")


USE_CASES = {
    "uc1": (setup_uc1, TASK_UC1, check_uc1),
    "uc2": (setup_uc2, TASK_UC2, check_uc2),
    "uc3": (setup_uc3, TASK_UC3, check_uc3),
    # Same task as uc3 at $DALE_SCALE_ROWS events (default 10,000) — the
    # scale comparison, not a new reasoning problem.
    "uc3_large": (setup_uc3_large, TASK_UC3, check_uc3_large),
    "uc4": (setup_uc4, TASK_UC4, check_uc4),
    "uc9": (setup_uc9, TASK_UC9, check_uc9),
    # The held-out replication of UC9's discovery result (E6). Different domain,
    # different opacity mechanism, and large enough that reading the table is
    # not a substitute for aggregating it.
    "uc10": (setup_uc10, TASK_UC10, check_uc10),
    # The second attempt at a held-out discovery task, after uc10's decisive
    # value turned out to be recalled 5/5 without any data.
    "uc11": (setup_uc11, TASK_UC11, check_uc11),
}


# --- arm-independent ground truth (eval/baseline.py) -----------------------
#
# The checkers above grade DALE by inspecting registry state after a run. The
# raw-data-in-prompt baseline produces no registry state at all — it answers
# in one shot — so those checkers would return False for it unconditionally,
# and a 0% baseline that measured nothing would look like a result.
#
# Rejected the tempting shortcut of stuffing the baseline's answer into a
# fresh handle and reusing check_*: _identifier_sets' shape tolerances were
# built to accept the shapes *DALE pipelines* legitimately produce (dict_diff
# rows nested under previous_value, and so on). Applying them to free-form
# model output would quietly change what "correct" means between the two arms
# — the one thing that must not vary in a comparison.
#
# So ground truth is declared once, here, in a shape neither arm owns.


@dataclass(frozen=True)
class ExpectedAnswer:
    """What a correct answer contains, independent of how it was produced.

    `kind` says how to compare, not what the pipeline looked like:
      - "id_set"        : an unordered set of identifiers
      - "ordered_pairs" : [(id, number), ...] where order is part of the claim
      - "counts"        : {id: how many}, when the task asks "how many each"
      - "mapping"       : {id: {key: value}}
    `alternates` holds equally-defensible readings of an ambiguous task (uc1's
    untracked-SKU case), so a model isn't marked wrong for resolving an
    ambiguity this project introduced.
    """

    kind: str
    value: Any
    alternates: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        """An empty expectation is refused rather than stored.

        Every matcher here compares for equality, so an empty expected value
        makes a grader that passes any answer that names nothing — a silent
        100% instead of a loud failure. The realistic way to get one is
        uc3_large, whose expected set is generated by its `setup()` and is
        empty until that has run; that ordering bug should surface here, at
        construction, not as a suspiciously perfect result three steps later."""
        if not self.value:
            raise ValueError(
                f"expected answer is empty — did setup() run? (kind={self.kind!r})"
            )

    def _candidates(self) -> tuple[Any, ...]:
        return (self.value,) + self.alternates

    def matches_ids(self, ids: Iterable[Any]) -> bool:
        got = set(ids)
        return any(got == set(c) for c in self._candidates())

    def matches_pairs(self, pairs: Sequence[tuple[Any, float]]) -> bool:
        got = [(k, round(float(v), 2)) for k, v in pairs]
        return any(got == list(c) for c in self._candidates())

    def matches_counts(self, counts: dict[Any, int]) -> bool:
        return any(dict(counts) == dict(c) for c in self._candidates())

    def matches_mapping(self, mapping: dict[Any, Any]) -> bool:
        return any(mapping == c for c in self._candidates())


# Callables, not values: uc3_large's expected set only exists once its setup
# has run and generated the data.
EXPECTED_ANSWERS: dict[str, Callable[[], ExpectedAnswer]] = {
    "uc1": lambda: ExpectedAnswer(
        kind="ordered_pairs",
        value=_UC1_EXPECTED,
        alternates=(_UC1_EXPECTED_EXCLUDING_UNTRACKED,),
    ),
    "uc2": lambda: ExpectedAnswer(kind="counts", value=dict(_UC2_EXPECTED_FLAG_COUNTS)),
    "uc3": lambda: ExpectedAnswer(kind="id_set", value=_UC3_EXPECTED),
    "uc3_large": lambda: ExpectedAnswer(kind="id_set", value=set(_UC3_LARGE_EXPECTED)),
    "uc4": lambda: ExpectedAnswer(kind="mapping", value=_UC4_EXPECTED),
    # The baseline arm sees every row in its prompt, so the four spellings are
    # plainly visible to it -- this use case is hard for a *schema-only* reader,
    # not for one holding the data. That asymmetry is the point of measuring it.
    "uc9": lambda: ExpectedAnswer(kind="id_set", value=set(_UC9_EXPECTED_IDS)),
    # Like uc3_large, empty until setup_uc10 has run; ExpectedAnswer refuses an
    # empty value, so getting that order wrong fails loudly here rather than
    # quietly grading every answer correct.
    "uc10": lambda: ExpectedAnswer(kind="id_set", value=set(_UC10_EXPECTED_IDS)),
    "uc11": lambda: ExpectedAnswer(kind="id_set", value=set(_UC11_EXPECTED_IDS)),
}
