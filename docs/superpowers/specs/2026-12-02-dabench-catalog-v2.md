# DABench catalog v2: predictions, frozen before any run

Amends `2026-09-04-dabench-output-contract-arms.md`, which stays authoritative for the strict arm's
grading rule. This document fixes what the catalog v2 run is expected to show, before any model
call is made with the new operations.

## What changed

Catalog v2 adds two operations (issue #35, commit `3653078`):

- `aggregate`: count/min/max/mean/null_rate into a new list handle, under field names the model
  chooses, for the whole list or one record per group.
- `select_fields`: keep named fields of each record, optionally renamed.

Both are in `CORE_OPERATIONS`, so the strict arm, which calls `build_agent` with no overrides, now
offers 11 operations instead of 9. **Nothing else changes**: same model id
(`openai:gpt-5.6-terra`), same strict grading rule (`eval/dabench/strict.py`), same task text and
`DELIVERABLE` instruction, same N=3. The statistics are deliberately only those `describe` already
computes, so this run measures the effect of being able to return a value, not of new statistics.

> **Amended after the smoke test: `compute_field` gains `round`.** The smoke test (tasks 0, 6 and
> 114, two runs each, `runs/strict_v2_smoke.json` and `runs/strict_v2_smoke2.json`) showed the
> model computing task 0's mean with `aggregate` and then declining, both times, with the note
> "the available operations have no rounding or formatting capability to produce the required
> two-decimal value in a result handle". Task 6 gave the same reason. The grader already compares
> at the stated precision, so an unrounded value would have passed, but the model cannot know
> that, and rounding is a real capability a user asking for two decimals expects.
>
> So the change is made to the catalog, not to the task text, and recorded here because it was
> made after observing results. Consequences:
>
> - The predictions below are **unchanged**. They were set for "the model can return a value",
>   and rounding is part of what returning a value turned out to require.
> - Tasks 0, 6 and 114 are no longer evidence for anything. Their outcomes are reported but do
>   not count toward confirming C1 to C7 or the named-task predictions.
> - Any other rounding-related decline in the full run is a finding about this fix, not about
>   `aggregate`.
>
> Smoke results before the fix: task 0 declined 2/2, task 6 declined 2/2, task 114 correct 1/2
> (the other run renamed the handle instead of the field: `unlabelled-answer`).
>
> Smoke result after the fix (`runs/strict_v2_smoke3_round.json`, one run each): task 0 correct
> in 3 calls (`aggregate`, `compute_field` round, `select_fields`); task 114 `unlabelled-answer`
> again; **task 6 correct**, which shows the task-6 rationale below is wrong. "One handle cannot
> hold four separately filtered results" is false: the model filtered each age band, gave each
> one-record aggregate a constant key with `compute_field`, and merged the four with
> `index_by` + `join_lookup`. All host-side, so legitimate, but 27 operation calls. The
> prediction is left as written, since tasks 0, 6 and 114 no longer count.

## Baseline: catalog v1, strict arm, N=3

From `runs/strict_n3_terra.json` (PROVENANCE Part 4).

| quantity | v1 |
|---|---:|
| tasks correct on all 3 trials | 6 |
| tasks correct on at least 1 trial | 19 |
| runs correct | 34/771 |
| runs incorrect (wrong or unlabelled-answer) | 22/771 |
| runs declined after 2 or more operation calls | 239 |

## The target set

The 29 tasks the loose arm solved with every answer field produced by an operation
(`model_computed_fields=0`) but the strict arm did not, from `run_compare` on the first strict trial:

`0, 6, 9, 24, 56, 114, 175, 217, 243, 247, 308, 320, 324, 349, 354, 414, 446, 472, 490, 506, 514,
527, 551, 578, 590, 688, 723, 732, 755`

These are the tasks where the value was computed and could not be returned. Not all of them are
expected to be rescued: some need a statistic in a form `aggregate` cannot produce (a percentage of
a null rate, a mode), or several values from differently filtered handles in one record.

## Predictions

| id | prediction | threshold |
|---|---|---|
| C1 | More tasks are solved at least once | ≥ 35 (from 19) |
| C2 | More tasks are solved reliably | ≥ 15 correct on all 3 trials (from 6) |
| C3 | The target set is where the gain comes from | ≥ 15 of the 29 correct at least once |
| C4 | The gain stays below what new statistics would add | tasks correct at least once ≤ 60 |
| C5 | Errors do not grow faster than successes | incorrect runs ≤ 44, and the rise in incorrect runs is smaller than the rise in correct runs |
| C6 | Less work is thrown away | late-decline runs ≤ 160 (from 239) |
| C7 | The new operations are what deliver | `aggregate` or `select_fields` appears in ≥ 75% of correct runs on tasks never correct in v1 |

Named tasks:

| task | why it is named | prediction |
|---|---|---|
| 0 | mean fare, one `describe` call, declined 3/3 in v1 | correct 3/3 |
| 114 | right row found, field named `Country` not `country_with_highest_score` | correct at least 2/3 |
| 6 | four age-band means; no operation can derive a band field to group by, and one handle cannot hold four separately filtered results | **still not correct**: correct at most 1/3 |

## Falsifiers

- **VF1.** If tasks correct at least once is below 25, the output contract was not the main cause
  of the v1 result, and issue #35's diagnosis is wrong. Say so and do not proceed to the
  statistics step on that diagnosis.
- **VF2.** If incorrect runs rise by more than correct runs do, the operations mainly let the model
  return wrong answers with confidence. Report that before any accuracy figure.
- **VF3.** If the new operations appear in fewer than half of the newly correct runs, the gain
  comes from something else (sampling, the schema change, provider drift) and must not be
  attributed to them.

## Known limits

- **Provider drift.** The model id is the same as in September, but a hosted model can change
  behind a fixed id. This run has no control for that. A cheap control is to rerun v1's operation
  set (`operations=` the 9 v1 core operations) on a fixed sample of the target set; if that moves
  too, the v2 gain is not all the operations' doing.
- **The arms still differ.** The loose arm offers all 19 operations; the strict arm offers 11. See
  the 2026-12-02 correction in PROVENANCE.
- **Smoke test first.** Tasks 0, 6 and 114 are run once each before the full run, to check that
  the operations are used and graded. Their named predictions above were written before that.

## Running it

```
uv run --env-file .env --extra agent python -m eval.dabench.run_strict \
  --trials 3 --resume \
  --json notes/paper/benchmarks/infiagent_dabench/runs/strict_v2_n3_terra.json
```

A new output file: the v1 results are not overwritten.
