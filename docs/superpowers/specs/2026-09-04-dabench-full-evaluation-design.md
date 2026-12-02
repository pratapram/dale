# Full DABench Evaluation Design

## Objective

Evaluate the frozen 17-operation CANON catalog against all 257 InfiAgent-DABench questions without
selecting tasks for favorable outcomes. Report catalog coverage, accuracy conditional on
expressibility, and end-to-end accuracy over the full benchmark.

## Immutable inputs

The benchmark consumes the official `da-dev-questions.jsonl`, `da-dev-labels.jsonl`, and all files
under `da-dev-tables/`. Their byte hashes are recorded in a source manifest. Source records are never
rewritten. A normalized internal task record may reference a source record but must preserve the
original question, constraints, answer format, task ID, and filename.

The evaluation also records a catalog manifest generated from the live CANON registry. It contains
the 17 operation names, parameter JSON Schemas, I/O signatures, and a SHA-256 fingerprint. Every
classification and model run names this fingerprint. A mismatch aborts rather than silently
evaluating a changed language.

## Expressibility annotation

Every one of the 257 tasks receives exactly one status:

- `expressible`: the frozen catalog can compute every requested answer from the registered input;
- `unsupported`: at least one required computation has no representation in the frozen grammar;
- `ambiguous`: the benchmark question, ground truth, input, or output contract does not determine a
  single evaluation despite the available operations.

Annotations include a sequence of operation names for expressible tasks, or one or more missing
capability codes for unsupported tasks. Initial capability codes are `aggregation_sum`,
`aggregation_median`, `aggregation_stddev`, `grouped_aggregation`, `type_conversion`,
`missing_value_imputation`, `quantile`, `statistical_test`, `correlation`, `row_shift`,
`date_time_transform`, `string_extract`, `conditional_derive`, `general_math`, `machine_learning`,
`plotting`, `unstructured_output`, and `other`. Codes may describe the benchmark but cannot change
the catalog.

The annotation file stores an `annotator_1` decision and an independent `annotator_2` decision.
Agreement is reported on a deterministic 20% stratified audit sample covering difficulty and
benchmark concept. Disagreements are retained alongside an adjudicated decision and rationale. If
only one human annotator is available, the second pass is performed from shuffled task records with
the first labels hidden; it is reported as intra-annotator agreement, not inter-annotator agreement.

## Adapter and grading

Each expressible task is executed with its original question and constraints. The adapter registers
the named CSV as a virtual input and supplies its schema. CANON receives the full frozen operation
catalog. No task-specific operation or system-prompt hint is added.

The model returns the benchmark's named answer fields in a structured final-answer object. Numeric
answers are compared to the official normalized string after decimal parsing, using the precision
specified by the question. Strings are normalized only for surrounding whitespace and documented
case-insensitive fields. Lists preserve the benchmark's stated ordering or are compared as sets only
when the question declares order irrelevant. Missing or extra answer fields fail. The raw model
answer, parsed answer, operation trace, usage, latency, and grading explanation are retained per run.

The generated-code comparator receives the same original question, constraints, CSV, and answer
schema. It may use pandas but has no network access. Comparison is restricted to the same tasks
classified expressible for CANON. The complete 257-task denominator remains visible in coverage and
end-to-end metrics.

## Execution protocol

Before live execution, every expressible task runs through an offline structural check that verifies
its registered CSV exists, expected answer labels exist, declared operations belong to the frozen
catalog, and grading can parse the official answer. Live runs use a fixed model identifier, decoding
configuration, request cap, dependency lock, and catalog fingerprint. Failures are not repaired by
changing the catalog, task, grader, or prompt after results are observed. Harness defects may be
fixed only with a recorded before/after account and a complete rerun of affected cells.

The minimum paper run is one independent trial per expressible task for CANON and the generated-code
comparator. Repeated trials may be added uniformly to every expressible task if budget permits; no
task-specific repetition is allowed in the headline metric.

## Metrics and reports

The report contains:

- `catalog_coverage = expressible / 257`;
- `conditional_accuracy = correct_CANON / expressible`;
- `end_to_end_accuracy = correct_CANON / 257`;
- the corresponding generated-code accuracy on the identical expressible subset;
- counts for `unsupported` and `ambiguous`;
- missing-capability frequencies, including co-occurrence;
- accuracy by difficulty and benchmark concept;
- request, token, latency, and operation-count distributions;
- every task-level classification and outcome.

The primary paper claim is descriptive: how much of this benchmark the frozen catalog represents
and how reliably the agent solves that represented subset. Unsupported tasks are a measured boundary,
not failures to hide or invitations to extend the grammar during evaluation.

## Repository layout

- `notes/paper/benchmarks/infiagent_dabench/source/`: immutable official files and hashes.
- `notes/paper/benchmarks/infiagent_dabench/catalog.json`: frozen catalog schema and fingerprint.
- `notes/paper/benchmarks/infiagent_dabench/annotations.jsonl`: two passes and adjudication.
- `notes/paper/benchmarks/infiagent_dabench/runs/`: one directory per model arm and trial.
- `notes/paper/benchmarks/infiagent_dabench/reports/`: machine-readable and Markdown summaries.
- `eval/dabench/`: source loading, classification validation, adapters, grading, execution, and
  reporting code.
- `tests/eval/dabench/`: offline tests for every benchmark component.

## Non-goals

This evaluation does not modify the operation catalog, claim that unsupported tasks are impossible
for all closed languages, compare against the full published DABench leaderboard, or reinterpret a
smoke test as task accuracy. It does not discard malformed or unsupported questions from the full
denominator.
