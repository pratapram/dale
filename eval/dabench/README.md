# InfiAgent-DABench evaluation

Runs DALE against the 257 dev questions of
[InfiAgent-DABench](https://github.com/InfiAgent/InfiAgent/tree/main/examples/DA-Agent) and grades
the answers against the official labels. This is the code behind the DABench numbers in the paper.

The design is in `docs/superpowers/specs/2026-09-04-dabench-full-evaluation-design.md` and
`docs/superpowers/specs/2026-09-04-dabench-output-contract-arms.md`.

## Get the data

The benchmark files are third-party data and are not committed here. Download them from the
benchmark's own repository:

```
git clone https://github.com/InfiAgent/InfiAgent.git
mkdir -p notes/paper/benchmarks/infiagent_dabench
cp -r InfiAgent/examples/DA-Agent/data/* notes/paper/benchmarks/infiagent_dabench/
```

The harness looks for `da-dev-questions.jsonl`, `da-dev-labels.jsonl` and the `da-dev-tables/`
folder in `notes/paper/benchmarks/infiagent_dabench/` or its `source/` subfolder. `notes/` is
gitignored. Every run records the SHA-256 of each source file it read (`source.source_manifest`),
so you can check that you graded against the same files we did.

## The two arms

Both arms use the same catalog, tools, task text and model. They differ only in how the answer
comes back.

| | loose arm | strict arm |
|---|---|---|
| command | `run_dabench` | `run_strict` |
| agent | DALE's tools, but the model types each answer field as a string | `dale.agent.build_agent` with no changes |
| answer read from | the model's output | the result handle, read by the host |
| measures | DALE plus permission to state values | DALE as shipped |

The strict arm is the one that measures DALE. The loose arm is an upper bound.

## Run it

Model runs need an API key in `.env`. The default model is `openai:gpt-5.6-terra`.

```
# Strict arm, all 257 tasks, 3 trials each. Checkpoints after every task; --resume continues.
uv run --env-file .env --extra agent python -m eval.dabench.run_strict \
  --trials 3 --resume --json runs/strict.json

# Loose arm.
uv run --env-file .env --extra agent python -m eval.dabench.run_dabench \
  --trials 1 --resume --json runs/loose.json

# A few tasks only, for a quick check.
uv run --env-file .env --extra agent python -m eval.dabench.run_strict --tasks 0,114,427
```

Useful flags on both runners: `--model`, `--tasks IDS` (comma-separated), `--limit N`,
`--max-requests N` (cap model requests per task). `run_strict` also takes `--sample N` with
`--seed` for a stratified sample.

## Reachability search (no model)

Searches for operation sequences that produce each official answer, then re-runs every match to
confirm it. This measures which tasks the catalog can reach at all, without any model in the loop.

```
uv run python -m eval.dabench.run_reachability --json reports/reachability.json
uv run python -m eval.dabench.run_reachability --null --json reports/reachability_null.json
```

`--null` grades each task against a different table's data, where no real route can exist. Its hit
rate is the search's false-positive rate. `--no-gate` drops the rule that every column a route
reads must be named in the question.

## Reports

```
# Strict vs loose on the same tasks.
uv run python -m eval.dabench.run_compare --strict runs/strict.json --loose runs/loose.json

# Agent outcomes vs what the reachability search proved.
uv run python -m eval.dabench.run_crosscheck --reachability reports/reachability.json --run runs/loose.json

# Summary tables for one or more runs.
uv run python -m eval.dabench.run_report --run runs/strict.json --reachability reports/reachability.json
```

## Files

| file | what it does |
|---|---|
| `source.py` | loads the official questions, labels and tables; hashes them |
| `tables.py` | loads each table through DALE's own `load_csv` |
| `catalog_manifest.py` | records the operation catalog and its fingerprint, so a run names the catalog it used |
| `agent.py` | the loose arm's agent |
| `strict.py` | the strict arm's grading rule: an answer counts only if a handle field is named like the answer field, or the handle's row count equals an integer answer |
| `answer.py`, `grading.py` | parse the benchmark's `@field[value]` answers and compare them at the stated precision |
| `leak.py` | checks whether a value the model reported came from an operation's output or from its own arithmetic |
| `reachability.py` | the model-free search |
| `run_*.py` | the command-line entry points above |
