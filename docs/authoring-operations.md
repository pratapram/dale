# Authoring a DALE operation

For developers extending the catalog via `@operation` / `register_operation`
(DESIGN.md §2, *Build-Time Extensibility*).

SQL's grammar was designed once. DALE's is being discovered — by adding operations, watching models
use them, and finding where they break. This is what that has taught us so far.

Every rule below carries the incident that produced it. The rule alone is easy to agree with and
hard to apply; the incident is what makes it stick.

**The rules are in three groups, because they answer three different questions:**

| Part | Question | Read it when |
|---|---|---|
| **A. Grammar** | *What operation should exist, and what may it accept?* | designing |
| **B. Implementation** | *How do I write the function without introducing silent bugs?* | coding |
| **C. Model-facing text** | *What do I tell the model, and how?* | before merging |

---

## The one idea underneath all of them

> **The worst outcome is not an error. It is `status: ok` with a wrong answer.**

An error costs one turn. The model reads it and recovers. A wrong answer with `ok` on every step is
invisible — to the model, to the checker, and to whoever acts on it.

Every rule here trades toward *visible failure* and away from *plausible success*.

---

# Part A — Designing the grammar

## A1. Model the question, not the pipeline

**One-liner:** If a user's question needs three operations to express, you may be missing one.

**Context.** `join_lookup` had `how="left"` and `how="inner"`. A user asks: *"which active accounts
have no usage events?"*

**Explanation.** There was no way to say that in one step. So the model built it from parts:

```
reduce_by(feature_events, key_fields=['account_id'], value_field='account_id')
join_lookup(active_subscriptions, <that>, on=['account_id'],
            fields=['account_id'], how='left')
filter_where(account_id is_null)
```

It bound the null sentinel to `account_id` — the join key, which is present on every base record by
definition. It can never be null. The filter matched nothing. Every step returned `ok`. The answer
was empty and wrong.

**Intuition.** A missing operation cannot announce itself. The model has no way to tell *"this
grammar can't say that"* apart from *"I haven't found the phrasing yet."* So it keeps composing until
something validates — and **validating is not the same as being right**.

This inverts the usual worry about closed action spaces. The danger is not that the model does
something you forbade. It is that it does something you permitted, which happens to be meaningless.

**Example — the fix was one new value, not a validation rule:**

```python
how: Literal["left", "inner", "semi", "anti"]      # anti: base records with NO match
```

```
join_lookup(active_subscriptions, events_idx, on=['account_id'], how='anti')
```

Three operations became one. pass@1 at 10,105 records went 7/10 → 10/10, requests 8.6 → 3.8.

**Test to apply:** write the task as one English sentence. If it takes three operations to say, ask
whether one operation is missing.

---

## A2. One idea per operation, not one scenario

**One-liner:** An operation should be a verb a query language would have, not a use case wearing an
operation's clothes.

**Context.** The catalog once contained `priority_reduce`: collapse records per key, preferring
certain values of a status field in a given order.

**Explanation.** That is a scenario, not an idea. It answered one question well and nothing else.
Replaced by `reduce_by`, which expresses the general form — collapse per key, ordered by any fields,
with an optional explicit ranking:

```python
class ReduceByParams(BaseModel):
    handle: str
    key_fields: list[str]      = Field(..., min_length=1)
    order_by:   list[OrderKey] = Field(..., min_length=1)   # each may carry a `ranking`
    value_field: str | None = None
```

`priority_reduce`'s entire behaviour is `reduce_by` with a `ranking` on one order key.

**Intuition.** Every operation you add is billed to every user on every request, in schema tokens,
forever. Twenty general verbs beat eighty specific ones. And each addition makes the total schema
harder for weaker models to emit at all (see A6).

**Example of the test in use:** "find accounts with no events" is *not* an operation — it is `anti`
applied to a use case. "Keep base records with no match" *is* an operation. Same fix, different
altitude; the second one also answers "which customers never ordered", "which files are unreferenced",
"which employees have no manager".

---

## A3. Every name the model chooses is a name it can choose badly

**One-liner:** If a parameter lets the model invent an identifier, enumerate the bad choices and
reject the impossible ones.

**Context.** `join_lookup(fields=[...])` normally lists which columns to copy off a matched record.
But against a `reduce_by` value-index there is no record — just one value per key. So `fields` takes
**one arbitrary label**: a name the model invents, saying where to put that value.

**Explanation.** Nothing constrained the choice. The model picked `account_id` — the join key:

```
join_lookup(..., on=['account_id'], fields=['account_id'], how='left')
```

On a match this rewrites `account_id` with the value already matched on. On a miss it leaves it
untouched. Either way the field is never null, so the `is_null` test that followed was vacuous
before it ran.

**Intuition.** Freedom you hand the model is freedom to pick the one value that breaks the operation.
Assume it eventually will. The parameter schema is the only place you can say "not that" for free —
it costs no tokens and no round trip.

**Example — the guard, and what it says:**

```python
overlap = sorted(set(params.fields or ()) & set(params.on))
if overlap:
    raise InvalidParamsError(
        f"join_lookup: `fields` may not name a join key (got {overlap!r}...). "
        "To test for a match use how='anti' ... to merge a value across, bind "
        "it to a name not in `on`."
    )
```

**Checklist for any free-chosen name.** What happens if the model picks:
- a name already on the record?
- the join or group key?
- a name another parameter also uses?

---

## A4. Reject the ambiguous; never guess

**One-liner:** When an input has two reasonable readings, raise — do not pick one.

**Context.** The codebase already leans this way, and it is worth following deliberately.
`DuplicateHandleError` refuses a colliding handle name outright rather than appending a suffix.
`FieldCollisionError` refuses to silently choose a winner when a carried field collides.

**Explanation.** Guessing produces an answer that looks fine and cannot be audited. Rejecting costs
one turn, and the model recovers from a good message (see C2).

**Intuition.** Ask: *if I guess wrong here, will anyone find out?* If the answer is no, you must not
guess.

**Example — why `fields ∩ on` is rejected rather than repaired.** The tempting fix is to null-fill
the field on a miss, so `is_null` works. That is exactly what we do for *other* colliding fields. But
null-filling the **join key** would find the unmatched records and erase the identifiers naming them:

```
[{'account_id': None}, {'account_id': None}]     # three accounts are at risk. which three?
```

No good behaviour exists, so the call is refused instead.

---

## A5. Restrict what you cannot bound

**One-liner:** Expressive power you can't cost is power you can't gate.

**Context.** DALE has no `JOIN ... ON <expression>`. `on` is a list of field names, equality only,
and the right side must already be a `dict` index.

**Explanation.** That restriction is not an apology. It is what makes pre-execution cost estimation
possible. Because the index exists *before* the join runs, DALE can sum bucket sizes and know the
exact output row count in advance:

```python
for record in base:
    matched = index.get(make_key(record, params.on, ...), _MISSING)
    if matched is not _MISSING:
        total += _bucket_size(index_meta.value_shape, matched)
```

With an arbitrary `ON` predicate you cannot know the output size without running the join — and then
there is nothing left to gate.

**Intuition.** Every expressive feature has a predictability price. Ask what you lose the ability to
*guarantee*. Usually the restricted version is the feature, not the compromise.

**Example.** `how="anti"` output is bounded by the base list, structurally — it cannot fan out. That
makes it the cheapest mode to bound, and the estimator for it is exact by construction. Compare
`how="inner"` against a `group_by` index, where one base row matching a 50-record bucket produces 50
rows and the gate genuinely earns its keep.

---

## A6. Keep parameters flat enough that models can emit them

**One-liner:** Schema complexity is a compatibility surface — it can cost you an entire model family.

**Context.** Two models cannot use DALE at all.

**Explanation.**
- **Gemini** cannot represent `filter_where`'s recursive predicate schema (`And`/`Or`/`Not` nesting
  themselves). Issue #1.
- **`claude-haiku-4-5`** serializes `run_plan`'s `steps` as a JSON *string* instead of an array. It
  writes a correct pipeline and then cannot deliver it — 0/10 with zero successful calls. Issue #31.

Neither *degrades*. Both fail completely.

**Intuition.** A parameter schema is not just a validation contract — it is something a language
model has to physically emit as JSON. Deeply nested unions and recursive types are where that breaks,
and it breaks all at once.

**Example.** Prefer a flat parameter with a `Literal` enum:

```python
how: Literal["left", "inner", "semi", "anti"] = "left"     # emitted correctly by every model tested
```

over a nested discriminated union expressing the same four cases. When you need nesting, ask whether
a second operation would be simpler than a deeper schema.

---

## A7. Ask how it will be misused, before shipping

**One-liner:** Write down the two or three calls a model is most likely to get wrong, and check each
fails loudly.

**Context.** `how="anti"` shipped and worked. But a new error appeared immediately.

**Explanation.** `anti` reads as *"is this key in that collection?"* — which sounds like a question
you ask of a **list**. So the model passed the raw list as `index_handle` and skipped the index build:

```
Action: active_subscriptions.join_lookup(index_handle='feature_events',
                                         on=['account_id'], how='anti')
Result: error — "join_lookup index_handle must be a dict
                 (built via index_by/group_by), got 'list'"
```

Every `TYPE_MISMATCH` in the post-change runs was this — 3 of 3 in one arm, 9 of 9 in the other.

**Intuition.** The name you choose creates an expectation about the arguments. If a wrong call is
*inviting*, the name is doing that. This was predictable from the word "anti" before a single run.

**Example of the tradeoff.** Not a correctness bug: the error is immediate and actionable, the model
retries, both arms still scored 10/10. It costs turns, not answers. But the open question it raises
is a design one — should `semi`/`anti` accept a list and build the index internally? That would erase
the error class, at the cost of hiding an O(N) build inside an operation whose cost model assumes the
index already exists.

---

# Part B — Implementing it safely

These are not grammar decisions. They are the ways a correct design still ships a silent bug.

## B1. Validate every assumption about data you did not create

**One-liner:** An `INTERNAL_ERROR` is always your bug, never the model's.

**Context.** The `@operation` decorator's own docstring states this obligation, and it is the one
most often missed.

**Explanation.** Anything you dereference without checking becomes a bare Python exception, which
`dispatch` sanitizes into a content-free `INTERNAL_ERROR`. The model gets no information and cannot
act. Check element type, field presence, and value shape, and raise a typed `DaleError` naming what
was violated.

**Intuition.** Handles arrive from other operations and from the invoker. You own none of their
invariants. Treat every field access as a claim you must have already proved.

**Example.** Do not write `record[field]`. Use the shared helper, which raises `FieldNotFoundError`
naming the field and handle:

```python
key = make_key(record, params.on, handle=params.base_handle)   # dale/keys.py
```

---

## B2. `None` is a value in the data, so it can never be your control signal

**One-liner:** `dict.get()` returning `None` cannot tell you whether the key was there.

**Context.** This is the bug the reviewer found in the `semi`/`anti` change itself — while fixing
silent wrong answers, it introduced one.

**Explanation.**

```python
matched = index.get(key)
if matched is None:          # WRONG: "absent" and "present, value is None" are indistinguishable
```

`reduce_by(value_field=...)` stores the column verbatim. A NULL column produces `index[key] = None`.
So a key that **is** present reads as missing:

```
events   = [{A, last_seen:'2026-01-01'}, {B, last_seen:None}]
reduce_by(..., value_field='last_seen')   ->  {'A': '2026-01-01', 'B': None}

how='anti'  gave [B, C]    # B HAS an event. Silently wrong.
how='semi'  gave [A]       # B dropped.
```

**Intuition.** If `None` is legal *inside* the data, it cannot also mean "not found". You need a
value the data cannot produce.

**Example — the fix:**

```python
_MISSING = object()
matched = index.get(key, _MISSING)
hit = matched is not _MISSING
```

This bug had been latent in `left` and `inner` since they were written. Nobody had joined against a
null-valued index.

---

## B3. A cost estimator means two implementations of one rule

**One-liner:** The estimator and the operation body are separate loops that must agree, and drift
does not fail loudly.

**Context.** `_estimate_join_rows` runs first and gates execution. `join_lookup` then does the work.
Both must decide, per record, whether it lands in the output.

**Explanation.** If they disagree, nothing raises. The gate simply authorizes the wrong size — it
under-reports, and the protection silently stops protecting.

**Intuition.** Two copies of one rule in two places is a rule that will drift. Put it in one place
and call it from both.

**Example.**

```python
def _keeps_record(how: str, hit: bool) -> bool:
    """semi keeps hits, anti keeps misses -- exact complements."""
    return hit == (how == "semi")
```

Called from the estimator loop *and* the body loop. Then test that the estimate equals the realized
row count, across every parameter combination and handle shape.

---

## B4. Meet all three `dict` shapes

**One-liner:** A `dict` handle holds one of three things, and your operation will be handed all three.

**Context.** Three operations build `dict` handles, and they do not build the same thing.

**Explanation.**

| Built by | Each key maps to | `value_shape` |
|---|---|---|
| `index_by` | one record | `"one"` |
| `group_by` | a list of records | `"many"` |
| `reduce_by` with `value_field` | a bare value | `"one"` (element_type `"value"`) |

**Intuition.** Write that three-row table before you write the function. Most historical bugs in this
codebase live in the cell nobody thought about.

**Example.** `join_lookup` needs a distinct branch for the value shape, because there is no record to
read fields from:

```python
if isinstance(matched_record, dict):
    for f in fields:
        merged[f] = matched_record.get(f)
else:
    merged[params.fields[0]] = matched_record     # bind the bare value to the caller's label
```

Also cover: empty handles, single-element handles, records with differing key sets, and `None` values
*inside* records.

---

# Part C — The text you ship to the model

The docstring and the error messages are not commentary. They are interface, and they are billed.

## C1. The docstring is executable interface

**One-liner:** It ships in the tool schema on every request, so a stale one actively teaches the wrong
thing.

**Context.** `catalog.py` promotes `fn.__doc__` into the tool schema the model receives.

**Explanation.** Two consequences, and the first is worse than a missing docstring.

*Wrong is worse than absent.* After the null-fill change, the docstring still said unmatched records
"pass through untouched, so the merged field is **absent** on them." That was the pre-change
behaviour. For a while the system was teaching the model semantics the code no longer had — on every
single call.

*It has a running cost.* Prose you add is paid by every user on every request, forever. Catalog
pruning exists because this cost is measurable (25–57% of input tokens in the pruning experiments).

**Intuition.** Treat the docstring like a public API signature. Changing behaviour without changing
it is shipping a lie. Write the shortest text that is complete and true.

**Example — the corrected version, shorter than the wrong one it replaced:**

```
how="left"   every base record. Names given in `fields` are sourced from
             the index, so they read null wherever nothing was merged.
how="anti"   base records that have NO match, unchanged.
```

The same applies to `summary` and `io_signature`.

---

## C2. An error message is a just-in-time prompt

**One-liner:** Write it as an instruction that names the remedy, not a diagnosis that names the
problem.

**Context.** When an operation rejects a call, the model reads the message and re-plans. The
wasted-turn statistics show models recover from good messages routinely.

**Explanation.** This is a system-prompt rule delivered at exactly the moment it is relevant — and
unlike system-prompt text, it costs **nothing** until it fires. That makes it the cheapest teaching
surface in the system. A message that only says "invalid" wastes the turn it just cost.

**Intuition.** The reader is an agent about to write its next call. Tell it what to write.

**Example.**

```
BAD   "join_lookup: invalid `fields`."

GOOD  "`fields` may not name a join key (got ['account_id'], which is also in
       `on`). To test for a match use how='anti' (records with no match) or
       how='semi' (records with one); to merge a value across, bind it to a
       name not in `on`."
```

---

# Part D — Mechanics

### 1. Define the parameter model

```python
class MyOpParams(ConfirmableParams):     # ConfirmableParams if it can fan out; BaseModel otherwise
    handle: str
    key_fields: list[str] = Field(..., min_length=1)
    name: str                            # becomes the handle this creates
    description: str                     # mandatory; "unknown, uninspected" is a valid answer
```

Declarative data only. No expressions, no callables, no module or function names — that is what
Zero-Sandbox Security excludes. Constrain every field the type system lets you (A3, A6).

### 2. Register it

```python
@operation(
    "my_op",
    MyOpParams,
    io_signature="list → dict",
    summary="one line, shipped in the tool schema",
    cost_estimator=my_cost_estimator,   # required if output can exceed input (A5, B3)
    bounded_by_input=True,              # if it structurally cannot grow
    creates_handle=True,
)
def my_op(registry: DataRegistry, params: MyOpParams) -> OperationOutput:
    """Shipped to the model on every request. See C1."""
```

### 3. Write tests that bite

Ordinary tests prove the happy path. To prove a *guard* works, revert the guard and confirm a test
fails. A test that passes with and without your fix is documentation, not coverage.

### 4. Regenerate the docs

```
uv run python scripts/sync_guide_operations.py
```

GUIDE.md's operation table is generated; a test fails if you skip this.

---

# Pre-merge checklist

**Grammar (Part A)**
- [ ] The user's question fits in one operation, or you have decided it should not
- [ ] It is a general verb, not one scenario
- [ ] Every free-chosen name: bad choices enumerated, impossible ones rejected
- [ ] Ambiguous inputs raise rather than resolve
- [ ] Output size is boundable before execution
- [ ] Parameters are flat enough for weaker models to emit
- [ ] Two or three likely misuses written down, each verified to fail loudly

**Implementation (Part B)**
- [ ] Every assumption about a handle you did not create is validated, typed `DaleError`
- [ ] `None` is never a control signal where it is also legal data
- [ ] Estimator and body share one predicate; estimate tested against realized output
- [ ] All three `dict` shapes covered, plus empty, single-element, heterogeneous, inner-`None`

**Text (Part C)**
- [ ] Docstring and `summary` describe what the code does *now*, in the fewest true words
- [ ] Every error message names the remedy

**Mechanics (Part D)**
- [ ] Tests fail when the guard is reverted
- [ ] `sync_guide_operations.py` run

---

# Worked example: how `semi` / `anti` was actually found

Included because the first two diagnoses were wrong, and the way they were wrong is the transferable
part.

**Symptom.** Two eval trials at 10,105 records returned an empty answer, `status: ok` throughout.

**Diagnosis 1 — wrong.** *"`join_lookup` fails to null-fill on a left-join miss."* Disproved in
minutes: `filter_where`'s `is_null` already matches an **absent** field, so the anti-join idiom works
for any name not already on the record.

**Diagnosis 2 — true, but too small.** *"The model bound its sentinel to the join key."* Correct, and
it suggested a validation rule: reject `fields ∩ on`. But that refuses the model's intent while
offering no way to express it — and it sits incoherently beside null-filling the
overlapping-non-key case. Repairing one form of the idiom and refusing the other is not a rule anyone
could state.

**Diagnosis 3 — the real one.** Asking A1's question — *what was the model trying to say, and can
this grammar say it?* — the answer was no. `left` and `inner` existed; `anti` did not.

**Scope.** Working out the set relationships showed the gap was a **pair**, not one mode:
`LEFT OUTER = INNER ∪ ANTI`, and `anti`'s true complement is `semi`. Both shipped.

**What review then caught**, none of it in any of the three diagnoses:

| Finding | Rule |
|---|---|
| `is None` membership bug, latent in `left`/`inner` all along | B2 |
| Docstring now contradicted the code | C1 |
| `on=[]` accepted, making `anti` return the whole base list | A3 |
| Byte estimate charged for a merge these modes never perform | B3 |

**Result.** pass@1 7/10 → 10/10, requests 8.6 → 3.8, input tokens −65%. The control error class
(`DUPLICATE_KEY`) stayed at exactly 10 before and after — which is what makes the improvement
credible rather than a loosened checker.

**The lesson.** Diagnoses 1 and 2 were both about *parameters*, and both would have shipped something
defensible and insufficient. The question that found the real answer was not *"what is wrong with
this call?"* but ***"what was the model trying to say, and can this grammar say it?"***
