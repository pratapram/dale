# Authoring a DALE operation

For developers adding to the catalog, via `@operation` or `register_operation`
(DESIGN.md §2, *Build-Time Extensibility*).

SQL's grammar was designed. DALE's is being discovered — by writing operations, watching models use
them, and finding out where they break. This document is what that has taught us so far. Most rules
below have an incident behind them, and the incident is included, because the rule alone is easy to
nod at and hard to apply.

---

## The one idea everything follows from

The action space is closed and validated. That is DALE's safety argument.

And one empirical fact shapes every rule here:

> **The worst outcome is not an error. It is `status: ok` with a wrong answer.**

An error costs a turn. The model reads it and recovers. A wrong answer with `ok` on every step is
undetectable — by the model, by the checker, and by the user acting on it. Every decision below
trades toward *visible failure* and away from *plausible success*.

---

## Part 1 — The mechanics

### 1. Define the parameter model

```python
class MyOpParams(ConfirmableParams):     # ConfirmableParams if it can fan out; BaseModel otherwise
    handle: str
    key_fields: list[str] = Field(..., min_length=1)
    name: str                            # the handle this creates
    description: str                     # mandatory; "unknown, uninspected" is a valid answer
```

Only declarative data. No expressions, no callables, no module or function names — those are the
things `Zero-Sandbox Security` exists to exclude. If you find yourself wanting a string the model
fills in freely, stop and re-read Rule 3.

Constrain every field you can: `min_length`, `Literal`, ranges. Anything you leave open is something
the model will eventually fill in wrongly, and the schema is the only place you get to say so for
free.

### 2. Write the function

```python
@operation(
    "my_op",
    MyOpParams,
    io_signature="list → dict",
    summary="one line, shown to the model in the tool schema",
    cost_estimator=my_cost_estimator,   # required if output can exceed input
    bounded_by_input=True,              # if it structurally cannot grow
    creates_handle=True,
)
def my_op(registry: DataRegistry, params: MyOpParams) -> OperationOutput:
    """Shipped to the model on every request. See Rule 6."""
```

### 3. Validate everything you did not create

The decorator's own docstring states the obligation, and it is the one most often missed:

> Validate every assumption you make about a handle you did not create — element type, field
> presence, value shape — and raise a typed `DaleError` naming what was violated.

Anything you dereference unchecked becomes a bare Python exception, which `dispatch` sanitizes into a
content-free `INTERNAL_ERROR`. Reuse `dale/keys.py` rather than hand-rolling key logic.

### 4. Tests, and one that bites

Ordinary tests prove the happy path. To prove a *guard* works, revert it and confirm a test fails.
A test that passes both with and without your fix is documentation, not coverage.

### 5. Regenerate the docs

```
uv run python scripts/sync_guide_operations.py
```

GUIDE.md's table is generated. A test fails if you forget.

---

## Part 2 — The rules, and where they came from

### Rule 1. Model the question, not a composition of steps

**Ask what the user wants to know, not what sequence of primitives could get there.**

`join_lookup` had `left` and `inner` but no `anti`. "Which accounts have no usage events?" was
therefore expressible only as a three-step composition: build an index, left-join a sentinel field,
filter for null. The model wrote exactly that, bound the sentinel to the join key — a field present
on every base record by definition — and got an empty answer with `ok` at every step.

**A missing operation does not announce itself.** The model cannot tell "this grammar can't say
that" from "I haven't found the right phrasing yet". It will keep composing until something
validates, and *validating is not the same as being right*.

This is the cost of a closed catalog, and it is the inverse of the usual worry. The risk is not that
the model does something you didn't allow. It is that it does something you *did* allow, which
happens to be meaningless.

Practical test: **write the task in one English sentence. If it takes three operations to say, ask
whether one operation is missing.**

### Rule 2. Deny, don't guess

When an input is ambiguous, reject it. Do not pick a reasonable-looking interpretation.

The codebase already leans this way — `DuplicateHandleError` refuses to auto-suffix a colliding
handle name; `FieldCollisionError` refuses to silently pick a winner. Follow it.

Rejecting costs one turn, and the model recovers. Guessing produces an answer nobody can audit.

### Rule 3. Anything the model names, it can name badly

`join_lookup(fields=[...])` against a `reduce_by` value-index takes **an arbitrary label** — there is
no record to copy from, just a value, and `fields` says where to put it. Nothing constrained the
choice.

The model chose `account_id`. The join key. The one name guaranteed to break the thing it was
building.

If your parameter accepts a free-chosen name, enumerate what happens when the model picks:
- a name already on the record
- the join or group key
- a name that collides with another parameter's

Then reject the ones that cannot work. `fields ∩ on` is now rejected outright, because binding a
looked-up value onto the field being matched on can never carry information.

### Rule 4. Membership is not `is None`

```python
matched = index.get(key)
if matched is None:        # WRONG: cannot tell "absent" from "present, value is None"
```

`reduce_by(value_field=...)` stores the column verbatim. A NULL column produces `index[key] = None`,
and this test reports a key that *is* present as missing. Under `anti`, an account **with** events
was reported as having none — the exact failure class the operation was written to remove.

```python
_MISSING = object()
matched = index.get(key, _MISSING)
hit = matched is not _MISSING
```

Generalize the lesson: **`None` is a legitimate value in the data, so it can never also be your
control signal.** This bug had been latent in `left` and `inner` since they were written.

### Rule 5. The estimator and the body are two loops that must agree

If your operation has a `cost_estimator`, you now maintain **two implementations of the same
semantics**. The estimator runs first and gates execution. When they drift, the gate does not fail
loudly — it quietly authorizes the wrong thing.

Factor the shared decision into one function both call:

```python
def _keeps_record(how: str, hit: bool) -> bool:
    return hit == (how == "semi")
```

Then test that the estimate equals the realized row count, for every combination of parameters and
handle shapes.

### Rule 6. Your docstring is code

`catalog.py` promotes `fn.__doc__` into the tool schema. It is sent to the model on **every request**.

Two consequences:

**Wrong is worse than absent.** After adding null-fill, the docstring still said unmatched records
"pass through untouched, so the merged field is absent" — the pre-change behaviour. For a while, the
system was actively teaching the model the wrong semantics, on every call.

**It has a running token cost.** Prose you add is paid by every user on every request forever. Write
the shortest text that is *complete and true*. Catalog pruning exists because this cost is real.

Same for `summary` and `io_signature`.

### Rule 7. Error messages are runtime prompts

When an operation rejects a call, the model reads the message and re-plans. The message is a
just-in-time instruction delivered exactly when it is relevant — and unlike system-prompt text, it
costs nothing until it fires.

So write it as an instruction, not a diagnosis. Name what was wrong **and what to do instead**:

> `fields` may not name a join key … To test for a match use `how='anti'` (records with no match)
> or `how='semi'` (records with one); to merge a value across, bind it to a name not in `on`.

A message that only says "invalid" wastes the turn it costs.

### Rule 8. Bound the cost before running, and accept the restrictions that make it possible

DALE has no `JOIN ... ON <expression>`. `on` is a list of field names, equality only, and the right
side must already be a hash index.

That restriction is not a limitation to apologize for — **it is what makes the cost gate possible.**
Because the index exists before the join, DALE can sum bucket sizes and know the exact output row
count *before executing*. With an arbitrary predicate you cannot know the size without running it,
and there is nothing to gate on.

When you are tempted to add expressive power, ask what it costs in predictability. Usually the
restricted version is the feature.

### Rule 9. Would it be a verb in a query language?

`priority_reduce` was replaced by `reduce_by` because it encoded one scenario, not one idea.

Ask: is this a general operation, or a use case wearing an operation's clothes? Every operation you
add is paid for by every user in schema tokens on every request. A catalog of 20 general verbs beats
80 specific ones — and each addition makes the schema harder for weaker models to emit at all.

### Rule 10. Enumerate the handle shapes

A `dict` handle can hold: one record per key (`index_by`), a list of records (`group_by`), or a bare
value (`reduce_by` with `value_field`). They behave differently and your operation meets all three.

Write the 3-row table before you write the function. Most of the bugs in this codebase's history
live in the cell someone did not think about.

Also cover: empty handles, single-element handles, heterogeneous records, and `None` values *inside*
records.

### Rule 11. Keep the schema flat enough to emit

Two models cannot use DALE at all. Gemini cannot represent `filter_where`'s recursive predicate
schema. `claude-haiku-4-5` serializes `run_plan`'s `steps` as a JSON string instead of an array and
scores 0/10 with zero successful calls.

Neither *degrades*. Both fail completely.

Schema complexity is a compatibility surface. Deeply nested or recursive parameter models can cost
you an entire model family. Prefer flat parameters and `Literal` enums over nested unions.

### Rule 12. Ask how it will be misused, before shipping

`anti` reads as "is this key in that collection?" — which sounds like a question you ask of a *list*.
So the model passed the raw list as `index_handle` and skipped the index build. Every single
`TYPE_MISMATCH` in the post-change runs was this: 3 of 3 in one arm, 9 of 9 in the other.

Not a correctness bug — the error is immediate and actionable, and both arms still scored 10/10. But
it costs turns, and it was predictable from the name.

Before shipping, write the two or three calls a model is most likely to get wrong. If a wrong call
is *inviting*, either the name is wrong or the operation should accept the thing the model wants to
pass.

### Rule 13. `INTERNAL_ERROR` is always your bug

By project rule, never the model's. It means an unvalidated precondition — see Part 1, step 3.

---

## Part 3 — Pre-merge checklist

- [ ] Every parameter constrained as tightly as the type allows (`min_length`, `Literal`, ranges)
- [ ] Every assumption about a handle you did not create is validated, with a typed `DaleError`
- [ ] All three dict shapes handled: record, list-of-records, bare value
- [ ] Empty handle, single element, `None` values inside records
- [ ] `None` is never used as a control signal where it is also a legal value
- [ ] Cost estimator agrees exactly with realized output, tested across shapes
- [ ] Shared predicate between estimator and body, if both make the same decision
- [ ] Docstring and `summary` describe what the code *now* does, in the fewest words that are true
- [ ] Every error message names the remedy, not just the problem
- [ ] Free-chosen names: enumerated the bad choices, rejected the impossible ones
- [ ] Tests that fail when the guard is reverted
- [ ] `sync_guide_operations.py` run
- [ ] Wrote down the two or three most likely misuses, and checked each fails loudly

---

## Part 4 — Worked example: `semi` / `anti`

The change that produced most of this document, as a trace of the rules.

**Symptom.** Two eval trials at 10,105 records returned an empty answer, `status: ok` throughout.

**First diagnosis — wrong.** "`join_lookup` doesn't null-fill on a left-join miss." Disproved in
minutes: `filter_where`'s `is_null` already matches an *absent* field, so the idiom works for any
name not already on the record.

**Second diagnosis — right, but too small.** "The model bound its sentinel to the join key." True,
and it suggested a validation rule: reject `fields ∩ on`. But that rule refuses the model's intent
without offering any way to express it, and it sits incoherently beside null-filling the
overlapping-non-key case. Repairing one form of the idiom and refusing the other is not a statable
rule.

**Third diagnosis — the actual one.** Asking *what was the model trying to do, and can the grammar
say it?* — it could not. DALE had `left` and `inner`, no `anti`. **Rule 1.**

**What shipped.** `how="semi"` and `how="anti"`. Adding `semi` too, because working out the set
relationships showed the gap was a *pair* — existence questions in both polarities — not the single
half this bug exposed.

**What the review then found**, none of it in the original diagnosis:
- the `is None` membership bug, latent in `left`/`inner` all along — **Rule 4**
- a docstring that now contradicted the code — **Rule 6**
- `on=[]` accepted, making `anti` return the entire base list as a confident "nothing matches" —
  **Rule 3**
- byte estimates charging for a merge these modes never perform — **Rule 5**

**Result.** pass@1 at 10,105 records 7/10 → 10/10; requests 8.6 → 3.8; input tokens −65%. The
control error class (`DUPLICATE_KEY`) held at exactly 10 before and after, which is what makes the
improvement credible rather than an artifact of a loosened checker.

**The lesson worth keeping:** the first two diagnoses were both about parameters, and both would
have shipped something defensible and insufficient. The question that found the real answer was not
*"what is wrong with this call?"* but *"what was the model trying to say, and can this grammar say
it?"*
