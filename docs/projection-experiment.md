# Projection repair experiment — 2026-11-17

Status: official validation passed at 90/120 (75%); runtime compliance is not satisfied on this machine.
The default controller retains v1 behavior for baseline preservation. Enable the improved variant with:

```bash
python scripts/evaluate.py --variant projection --workers 1
```

Outputs are separate from the saved v1 results in `outputs/projection/`.

## Design

After original/hint checks and existing local repairs fail to match the example, use spare calls
to check permutations/subsets of existing SELECT expressions. Public example column count bounds
the output width; column labels prioritize alternatives. No example row values, new identifiers,
task IDs or grading references enter candidate generation. Each candidate requires real tool checking.

Bounded to at most four existing expressions and twelve generated alternatives per source, with
the unchanged eight-call episode limit. Do not alter filters, joins, grouping or limit clauses.
Skip stars, positional GROUP/ORDER BY and removal of the only aggregate. Missing expressions,
complex nested/set queries and general semantic correction remain unsupported.

Existing example-passing paths are unchanged. Failed paths can still regress by accepting an
accidental example match, so validation gains and losses must be measured before enabling by default.

## Verification

- Eleven tests passed, including projection order, subsets, ordinal safeguards, aggregate safeguard,
  and end-to-end synthetic tool feedback/replay with the new feature enabled versus disabled.
- With projection disabled, every decision matched the saved v1 validation trace:
  120 tasks, 515 actions. This is controller decision compatibility, not fresh database replay.
- Initial four-worker official validation prediction was attempted but stopped because the machine still exhibited
  slow child-process startup (a base Python no-op startup measured 3.25 seconds, above the official
  worker's three-second limit).
- The prior turn independently confirmed that this startup problem causes official worker timeouts
  and observation replay failures. The root cause is not established. WSL is not installed here.
- No official execution limits, traces or scorer code were changed. Test split was not rerun.

## Completed single-worker official evaluation

The supported `--workers 1` retry completed and the official scorer replayed all trajectories:

- Correct: 90/120 (75%), versus v1 83/120 (69.1667%): +7 tasks, +5.8333 percentage points.
- Seven gains, zero losses. Exactly seven final SQL queries changed.
- Mean tool calls: 3.3583 versus 3.2917, an increase of eight total calls across 120 tasks.
- Six gains involve projection reordering; one selects the restaurant-name field from existing expressions.
  These are benchmark execution results, not proof of semantic correctness on every possible database.
- No Timeout feedback appeared in the completed prediction trace; other observed errors were
  OperationalError (43 checks) and InvalidSQL (2 checks), representing candidates the agent tested.
- Prediction: 374.13 seconds; scoring: 816.54 seconds; whole run: 1193.62 seconds.
  This fails the 180-second CPU-route time requirement even on the smaller validation split.
- Both versions used the same eight-call budget. Historical v1 used four workers; projection used
  one, so runtime comparisons are confounded. The feature switch is the algorithmic ablation;
  a matched-runtime repeat remains necessary for performance conclusions.
- Complete official artifacts: `outputs/projection/validation.json`, `validation-score.json`,
  `validation-run.json`. Per-task changes are in `outputs/projection/comparison.json`.

The new variant is retained as the accuracy-improving candidate, with v1 unchanged as baseline.
Next priority is stable CPU execution: investigate local process startup and validate on Linux or
the other computer. No official limits may be weakened. GPU is not needed for this experiment.
