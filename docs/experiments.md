# Initial CPU experiments — 2026-11-17

Environment: Windows, Python 3.12.10, sqlglot 27.29.0, four official runner workers.
No live model, no GPU, no training. All runs use the unchanged official scorer,
which replays the trace and requires passing all three database instances per task.

## Validation (120 tasks)

- Unchanged starter: 46 correct, 38.3333%, 0 mean tool calls; 27.05 seconds end-to-end.
- Full QueryMend: 83 correct, 69.1667%, 3.2917 mean tool calls; 26.83 seconds end-to-end.
- No cached hints: 49 correct, 40.8333%, 1.2833 mean tool calls; 15.22 seconds end-to-end.
- No local AST repairs: 82 correct, 68.3333%, 3.05 mean tool calls; 21.37 seconds end-to-end.

Removing hints loses 34 correct tasks relative to full; removing local repairs loses one net task.
These are single-run controlled comparisons, not statistical significance or evidence that a component
is universally necessary. Wall-clock measurements include subprocess startup; filesystem cache effects
mean the faster full run versus starter is not evidence of a faster algorithm.

## Test (240 tasks)

The unchanged full implementation was evaluated once after the validation comparisons:
162 correct, **67.5%**, 3.2042 mean tool calls. Prediction: 17.93 seconds; scoring: 29.92 seconds;
end-to-end: 48.33 seconds. No changes were made based on test outcomes.
Full score and prediction artifacts are local at `outputs/full/test-score.json` and `outputs/full/test.json`.
These generated files are intentionally not Git-tracked; rerun the documented command to reproduce them.

This is a Windows result, not a Linux resource-compliance measurement. CPU process time, peak/virtual
memory, offline Linux verification and a complete submission report are still pending.

## Integrity and checks

- Official archive SHA-256 matched the published checksum; all 498 extracted files matched the archive.
- `mp3_sql.check_data` verified all splits, hashes and schema separation.
- Six unit/protocol tests passed, including replay, budget exhaustion, candidate deduplication,
  feedback-driven repair and malicious/multiple-statement hint rejection.
- Grading references were used only by official check_data/scoring, never by the agent.
- Development assistance: OpenAI Codex. Shared cached hints are supplied by the official tools.

## Reproduce

After environment setup in README:

```bash
python scripts/evaluate.py --variant baseline
python scripts/evaluate.py --variant full
python scripts/evaluate.py --variant no-hints
python scripts/evaluate.py --variant no-local-repairs
python scripts/evaluate.py --variant full --split test
```

Keep future design choices on validation; retain this initial result as the baseline for later work.

## Combined controller experiments (18 November)

All three variants scored 93/120 on official Linux validation. Compared with grouped (419 calls), combined used 400, memo used 400 and count used 401. Combined adds ranked early stopping, memo also caches SQL identities per episode, and count additionally checks a count/distinct rewrite. Memo was selected on validation for full evaluation.

On the full test split, memo scored 173/240 with 795 calls in 35.81 seconds. Grouped scored 173/240 with 822 calls in 43.81 seconds on a separate runner. A local controller-only comparison over 539 saved observations produced identical actions for combined and memo. Median times over three passes each were 4.71 and 1.30 seconds respectively. Reproduce the official run with python scripts/evaluate.py --variant memo --split test --workers 4.

## Five semantic repair variants

All five extend memo independently. On validation, memo scored 93/120 with 400 calls. Casefold scored 93 with 404 calls, jointrim 95 with 403 calls, and groupkey, aggregate and boundary each 93 with 400 calls. Only jointrim changed correctness (two gains, zero losses). Selected on validation, jointrim scored 174/240 on test with 1 gains and 0 losses against memo, in 29.85 seconds. Removing a join can change filtering and multiplicity even when its columns are unused. Every proposed edit requires a fresh public check. Official test run: https://github.com/CaspianW/QueryMend/actions/runs/44259978355

## Join preference and text matching

Against jointrim (95/120, 403 calls), toplimit, unlimit and sortwords matched all outcomes and costs. Keepjoin gained one task without extra calls. Textmatch gained a different task with four extra calls. The combined jointext configuration was selected on validation before testing.

validation: 97/120, 2 gains, 0 losses, 407 calls.

test: 176/240, 2 gains, 0 losses, 808 calls.

Linux test prediction and scoring took 47.26 seconds. https://github.com/CaspianW/QueryMend/actions/runs/44260833059

## Frequency and exclusion experiments

Relative to jointext (97/120, 407 calls), frequency and setdiff each gained one different validation task with no losses (408 and 409 calls). Rowcount and groupdrop matched baseline outcomes and costs. Groupunique used one extra call without a gain. The validation-selected combination was evaluated on test.

validation: 99/120, 2 gains and 0 losses, 410 calls, 15.96 seconds.

test: 176/240, 0 gains and 0 losses, 808 calls, 43.90 seconds.

Official test run: https://github.com/CaspianW/QueryMend/actions/runs/44264472439
