# DABench output-contract arms

Amends `2026-09-04-dabench-full-evaluation-design.md`, which remains authoritative for everything
it covers. This document defines an experiment that design did not anticipate, and it exists
because executing that design surfaced a defect in its own adapter.

## Why this exists

The parent design says the model "returns the benchmark's named answer fields in a structured
final-answer object". Implementing that turned out to require breaking DALE's central guarantee,
and the break was not visible in the accuracy numbers it produced.

DALE ships with a pointer contract. `build_agent` hardcodes `output_type=DaleResult`
(`src/dale/agent/__init__.py:275`); an `ok` result must carry `handle` or `exported_to`, enforced by
a validator (`src/dale/agent/usage.py:82`); and the system prompt states it plainly: *"your final
output must point at the real result, never restate it."* Under that contract the model cannot emit
a value it computed, because there is nowhere to put one.

DABench asks for named scalars. A mean from `describe` is a tool-return payload and lands in no
handle (`src/dale/operations/inspect.py:436-441`). So `eval/dabench/agent.py` replaces that prompt
paragraph and swaps `DaleResult` for a per-task model built with `create_model`, one `str | None`
field per answer name. The model can then type any value into any field.

That adapter answers the benchmark. It also stops measuring the thing DALE claims.

## The two arms

Identical in every respect except the output contract. Same catalog, same tools, same task text,
same model, same grader inputs.

| | loose arm | strict arm |
|---|---|---|
| entry point | `eval/dabench/run_dabench.py` | `eval/dabench/run_strict.py` |
| agent built by | `eval/dabench/agent.py`, local `Agent` | `dale.agent.build_agent`, **no overrides** |
| `output_type` | per-task `create_model`, string fields | `DaleResult`, unchanged |
| prompt | pointer paragraph replaced | shipped prompt, verbatim |
| answer read from | the model's typed fields | the registry, host-side |
| measures | DALE **plus permission to state values** | DALE |

`src/dale/` is not modified by either arm. The strict arm calls `build_agent` with no
`system_prompt` argument precisely so that the prompt, the tool schema and the result type are the
shipped ones.

**The quantity of interest is the gap.** It is the share of DALE's benchmark performance that
depends on the model being allowed to state a value rather than point at one.

## The strict arm's grading rule, frozen

The answer must be recovered from a handle, and a rule invented after seeing results is not a rule.
An answer counts as delivered by exactly two routes, implemented in `eval/dabench/strict.py`:

- **named-field.** A field of the handle's records is named (after normalization) like the
  benchmark's answer field, and its value matches. The records must agree on it, so a large handle
  cannot supply an answer by accident.
- **row-count.** The expected answer is a non-negative integer and the handle's row count equals it.
  This is how a "how many X" question is answered with no arithmetic at all.

Both are the model saying where the answer is.

A third case is recorded and counted **incorrect**: the handle holds a single record, one of whose
fields matches, but nothing names it as the answer. Outcome `unlabelled-answer`.

> **Amended after the first run.** That third case was originally a scoring tier (T1/T2/T3) and
> `unlabelled-answer` was scored correct under it. It was dropped for two reasons. First, accepting
> it means the *grader* identifies the answer by searching a record's fields, which is the practice
> this arm exists to avoid. Second, the numbered tiers were unreadable to anyone but their author.
> Three tasks were affected; existing results were relabelled, not re-run, because the rules for the
> two surviving routes are unchanged (`scripts/relabel_strict_outcomes.py` records the mapping).
>
> `unlabelled-answer` is itself a finding rather than a technicality. #114 computes the right answer
> (Switzerland, via `describe` max then `filter_where`) and fails only because the record's field is
> `Country` while the answer field is `country_with_highest_score`. The catalog has no rename or
> projection operation, so the model cannot label its answer even when it wants to.

Nothing reads `note`: it is free text, and grading free text is the practice this evaluation exists
to avoid.

One fixed instruction (`strict.DELIVERABLE`) is appended to every task, identical for all 257,
telling the model to leave the answer in a handle. It says nothing about how to compute anything, so
it is a deliverable statement of the kind every use case in `eval/use_cases.py` already carries, not
a task-specific hint.

## What was already observed before predictions were fixed

Stated plainly because the project's method depends on it, and pretending otherwise would be worse
than the loss of blindness.

A 30-task stratified sample (`runs/strict_sample30.json`, seed 20260904) was run **before** these
predictions were written. It gave strict 1/30 versus loose 7/30 on the identical tasks, with all six
crossover tasks carrying `model_computed_fields=0` in the loose arm. The predictions below are
therefore calibrated on that sample, not blind to it, and only concern quantities the sample does
not determine.

That sample also produced the finding that motivates this document: **the loose arm's leak detector
under-counts.** It asks whether the operations *computed* a value, not whether DALE could *emit* it.
Those differ exactly because `describe` returns a payload rather than a handle, so the earlier
"35/257, 13.6% answered entirely inside the closed action space" is superseded and marked as such in
the run provenance.

## Predictions for the full 257-task strict run

| id | prediction | threshold |
|---|---|---|
| S1 | Strict correctness is far below loose | strict ≤ 40% of the loose arm's 52 |
| S2 | Counts dominate what survives | ≥ half of strict-correct answers carried by T2 |
| S3 | Multi-field answers are near-impossible | multi-field strict accuracy ≤ 2% |
| S4 | T3 adds little | T3-only correct ≤ 10 tasks |
| S5 | Declining is common and often late | ≥ 20 declines occur after ≥ 2 operation calls |

## Falsifiers

- **SF1** If strict correctness approaches loose correctness, the loose arm was not meaningfully
  weaker and this whole document is unnecessary; say so and withdraw the framing.
- **SF2** If T3 carries a large share, the tiering is doing the work rather than the system, and no
  strict headline may be quoted at all until a tighter rule is designed.
- **SF3** If the strict arm declines tasks the reachability search proved reachable *and* whose answer is a plain
  handle size, that is an agent failure rather than a contract limit, and must be reported as such
  rather than folded into the contract story.

## Known limits

- The strict arm cannot express a multi-part answer whose parts are computed scalars, because
  `DaleResult` carries one handle and no operation puts a computed scalar into a record. This is a
  property of the system, reported as a finding, not worked around.
- A decline is graded as neither correct nor incorrect in both arms. Scoring an honest refusal as a
  wrong answer would hide the signal the evaluation is reading.
- Everything at N=1 is a single sample. The loose arm has already shown a task declining on two runs
  and answering correctly on a third, so boundary tasks are known to be unstable.

## Running it

```
uv run --env-file .env --extra agent python -m eval.dabench.run_strict \
  --model openai:gpt-5.6-terra --trials 1 --resume \
  --json notes/paper/benchmarks/infiagent_dabench/runs/strict_full_terra.json

uv run --extra agent python -m eval.dabench.run_compare \
  --strict .../strict_full_terra.json --loose .../dale_full_terra.json
```

Runs checkpoint after every task and `--resume` reuses what is on disk, because an earlier batch was
interrupted at 76% and lost 391 finished runs whose leak verdicts and operation traces could not be
reconstructed from the progress log.

## Reporting rules

- Never quote a strict accuracy without the coverage denominator beside it.
- Never quote loose accuracy without saying it is the arm that permits stated values.
- Quote T3 separately, always.
- The gap between arms is the headline of this experiment, not either arm alone.
