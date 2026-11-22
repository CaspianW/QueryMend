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

## Phase 2 & Phase 3 CPU controller upgrades (`v2` → `v3`, 22 November)

Environment: Windows, Python 3.12.10, sqlglot 27.29.0, offline CPU-only (zero live LLM, zero heavy ML / `pickle` runtime imports). All design and ablation decisions were driven by `train` (480 tasks, 118 DBs) first and confirmed on `validation` (120 tasks) before a single locked official `test` (240 tasks) evaluation of `configs/v3.json`. All earlier baselines (`submission/config.json` / `full`, `configs/freqdiff.json`) remain unmodified.

### Controlled ablation ladder (locked `v3` codebase)

`train` (480) and `validation` (120) metrics were measured with `scripts/fast_eval.py --split both` (verified **0/120 diffs** against official `validation-score.json` for `full`, `freqdiff`, `v2`, and `v3`). Official `test` (240) rows use unchanged `mp3_sql.predict` + `mp3_sql.score`.

| Variant | Incremental change | Train (480) | Train calls | Val (120) | Val calls | Val `pub_FP` / `pub_FAIL` / `b8` | Official Test (240) |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` (v1) | Initial CPU baseline (`submission/config.json`) | 357/480 (74.38%) | 3.285 | 83/120 (69.17%) | 3.292 | 13 / 24 / 0 | 162/240 (67.50%) |
| `freqdiff` | Prior best CPU baseline (Nov 18) | 376/480 (78.33%) | 3.388 | 99/120 (82.50%) | 3.417 | 13 / 8 / 2 | 176/240 (73.33%) |
| `v2_core` | Canonical AST dedup/voting + feedback-diff budget scheduler + v2 AST ops (`casefold`, `order_align`, `left_to_inner`, `numeral_boundary`, `count_repair`, FK/schema) | 397/480 (82.71%) | 3.229 | 101/120 (84.17%) | 3.167 | 13 / 6 / 2 | — |
| `v2_probes` | + live `execute` DB value probes + 2-hop composed repairs + empty-public column-order alignment | 405/480 (84.38%) | 3.290 | 104/120 (86.67%) | 3.167 | 13 / 3 / 1 | — |
| `v2_lean` | + `empty_fp_defense` + `train`-fitted Bradley-Terry reranker (without `schema_fp_check`) | 405/480 (84.38%) | 3.325 | 104/120 (86.67%) | 3.200 | 13 / 3 / 1 | — |
| `v2` | + `schema_fp_check` (hard schema defect demotion on empty-public matches) | 405/480 (84.38%) | 3.538 | 105/120 (87.50%) | 3.450 | 12 / 3 / 1 | — |
| `v3_p0` | + P0 `repair_suspicious_joins` (1-hop FK key rewrites & 2-hop junction-table insertions) | 406/480 (84.58%) | 3.544 | 106/120 (88.33%) | 3.467 | 11 / 3 / 1 | — |
| `v3_p01` | + P1 `probe_priority` (skip `DISTINCT` on 0-row outputs; prioritize schema-fetched `execute` value probes before `jointrim`/`setdiff`) | 406/480 (84.58%) | 3.538 | 107/120 (89.17%) | 3.467 | 11 / 2 / 0 | — |
| `v3_p012` | + P2 `schema_on_col_mismatch` (fetch `schema` before blind column permutations when example headers indicate missing columns) | 408/480 (85.00%) | 3.531 | 107/120 (89.17%) | 3.467 | 11 / 2 / 0 | — |
| **`v3`** | **+ P3 `empty_casefold_refine` (1-call `LOWER()` refinement on empty-public alphabetic predicates)** | **409/480 (85.21%)** | **3.656** | **108/120 (90.00%)** | **3.558** | **10 / 2 / 0** | **186/240 (77.50%)** |

Net gains of `v3` over `freqdiff`: **+33 (+6.88pp)** on `train`, **+9 (+7.50pp)** on `validation` (cutting `pub_FAIL` from 8 to 2 and `budget8` from 2 to 0), and **+10 (+4.17pp)** on locked official `test`.

### Learned reranker 5-fold DB-disjoint cross-validation (`train`-only)

`submission/reranker_model.json` (4,752 bytes, 48 finite linear weights, pure JSON without `pickle`) was fit strictly on live `v3` traces harvested from `train` (480 tasks across 118 DBs; 0 overlap with `validation` or `test` task IDs and schemas; 1,127 checked candidates; 274 mixed-outcome tasks; 40 mixed public-example tie tasks) via `scripts/train_reranker.py --from-v2-traces --v2-config configs/v3.json`:

- `freqdiff-rule` baseline: 404/480 (84.17%), `pub_tie` 32/40 (80.00%).
- `default-heuristic` baseline: 405/480 (84.38%), `pub_tie` 33/40 (82.50%).
- **Bradley-Terry linear reranker (`l2=10.0, pub_tie_boost=1.0`, stable across `l2=2..10`)**: **406/480 (84.58%)** OOF CV, **`pub_tie` 34/40 (85.00%, +5.00pp)**, `no_schema` OOF 406/480 (0 degradation). Top learned weights remain monotonic (`matches_example +0.80`, `matches_informative +0.65`, `row_overlap_jaccard +0.65`, `is_original -0.52`, `row_count_match +0.43`, `is_repaired +0.33`, `width_match +0.28`, `excol_order_aligned +0.28`, `extra_joins_over_min -0.20`, `q_table_lexical_overlap +0.18`, `excol_order_reversed -0.13`).

### Official locked `v3` runs & compliance checks

- **Official Validation (`--workers 1`)**: `scripts/evaluate.py --variant v3 --split validation --workers 1` → **108/120 (90.00%)**, `mean_tool_calls = 3.5583`, prediction 26.07s, scoring 53.59s, total **80.15s**; `scripts/fast_eval.py --variant v3 --split validation --verify-official outputs/v3/validation-score.json` confirmed **0/120 diffs**.
- **Official Locked Test (`--workers 1`, aggregate-only)**: `scripts/evaluate.py --variant v3 --split test --workers 1` → **186/240 (77.50%)** (**+10 / +4.17pp** vs `freqdiff` 176/240), `mean_tool_calls = 3.7292`, prediction 57.84s, scoring 110.71s, total **169.06s** (under the 180s CPU-route budget even with 1 worker on Windows); `predictions_sha256`: `6166c9319c6706bb83a080c88424d34073b1bea9eff0fb26b9c3f9201da8b1ac`.
- **Unit tests & packaging**: `unittest discover -s tests -v` **71/71 OK** (1.05s); `scripts/train_lora.py --dry-run` OK (853 train / 101 `sft_val` DB-disjoint `train`-only samples, LoRA A/B-only verified); `scripts/package_submission.py --check-only --predictions outputs/v3/test.json --score outputs/v3/test-score.json` → `ok: true` (69 files, 1,848,459 bytes = 1.76 MiB / 16 MiB cap, 0 errors; pending only `report.pdf`). Linux 4-worker reproduction (`variant=v3, split=test` via `.github/workflows/linux.yml`) remains the recommended final pre-submission check.
- **Development assistance**: OpenAI Codex (initial CPU v1 through `freqdiff`) and Google Antigravity (CPU `v2`/`v3`, Bradley-Terry reranker, GPU LoRA scaffolding, packaging compliance). No external LLM is called during evaluation.
