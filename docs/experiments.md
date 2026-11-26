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

---

## Phase 4–6: CPU `v4` → `v5`, Train-Only SFT, LoRA Ablations & Winning `hybrid_lora` (24 November)

### 1. Deterministic CPU Controller Upgrades (`v3` → `v4` → `v5`)

All CPU upgrades were developed and verified on `train` (480) + `validation` (120) before locked `test` (240) measurements under `CUDA_VISIBLE_DEVICES=""`.

| Variant | Incremental change | Train (480) | Train calls | Val (120) | Val calls | Official Test (240) | Test calls / Time |
|---|---|---:|---:|---:|---:|---:|---|
| `v3` | Prior CPU baseline (`configs/v3.json`) | 409/480 (85.21%) | 3.656 | 108/120 (90.00%) | 3.5583 | 186/240 (77.50%) | 3.7292 / 169.06s (`w=1`) |
| `v3 + all_any_rewrite` | Rewrite SQLite-invalid `> ALL / < ANY` subqueries | 411/480 (+2/-0) | — | 108/120 (+0/-0) | — | — | — |
| `v3 + pub_fail_ast_v4` | Unwrap spurious agg, `both...IN->INTERSECT`, `HAVING=MIN/MAX`, dup-key `GROUP BY->PK`, bogus-join `UNION`, same-col table swap, missing `GROUP BY` | 415/480 (+6/-0) | — | 108/120 (+0/-0) | — | — | — |
| `v3 + pass_numeral_boundary` | Refine `>= N` → `= N` on passing queries without range cues | 409/480 (+0/-0) | — | 109/120 (+1/-0) | — | — | — |
| `v3 + unblock_empty_zero_repair` | Unblock Stage 3 schema/LEFT→INNER repairs when 0-vote pass is empty/[[0]] | 411/480 (+2/-0) | — | 108/120 (+0/-0) | — | — | — |
| `v3 + fix_casefold_probes_v4` | Fix zero-scalar `[[0]]` casefold & binary `'1'/'0'` probe mapping (`max_probes=4`) | 411/480 (+2/-0) | — | 108/120 (+0/-0) | — | — | — |
| `v3 + spurious_distinct_guard_v4` *(rejected)* | Strip spurious `DISTINCT` vs `issue_sql` (**kept `false`** in `v4.json`) | 408/480 (+1/-2) | — | 109/120 (+1/-0) | — | — | — |
| **`v4`** (`configs/v4.json`) | Combined Stage B1 CPU controller | **421/480 (87.71%)** | 3.675 | **109/120 (90.83%)** | 3.5750 | 185/240 (77.0833%) | 3.7625 / 32.78s (`w=4`), 91.78s (`w=1`) |
| `v4 + lexical_col_sub_v5` | Lexical column substitution on `pub_FAIL` (`validation-6ff42b00b3afd128`) | 421/480 (+0/-0) | — | 110/120 (+1/-0) | — | — | — |
| `v4 + alpha_order_fk_v5` | Alphabetical `ORDER BY *_id` → referenced text col (`validation-3d91e3eb70e7a1ee`) | 421/480 (+0/-0) | — | 110/120 (+1/-0) | — | — | — |
| `v4 + hallucinated_filter_v5` *(rejected)* | Strip hallucinated string filters on empty pub (**kept `false`** in `v5.json`) | 421/480 (+0/-0) | — | 109/120 (+0/-0) | — | — | — |
| `v4 + early_unanimous_only_v5` *(rejected)* | Require unanimous hint votes to early-stop (**kept `false`** in `v5.json`) | 421/480 (+0/-0) | — | 109/120 (+0/-0) | — | — | — |
| **`v5`** (`configs/v5.json`) | **Best pure-CPU validation controller** (`+2/-0` val vs `v4`, `+12/-0` train vs `v3`) | **421/480 (87.71%)** | 3.690 | **111/120 (92.50%)** | 3.6000 | 185/240 (77.0833%) | **3.7792 / 33.25s (`w=4`, 114.68 MB RSS)**, 92.62s (`w=1`, 77.52 MB RSS) |

- **`v4` official SHA-256 & resource checks**: Val `predictions_sha256 = eb7f453f361fd27f104fe1df414cbc7a38e1325b56af8062624d6487b603cdb0` (`46.86s`); Test `--workers 1` `predictions_sha256 = 1ce9f819cb58d2243b4233a46f0bd411764f9b0f5795d69e95fc8fa0d335d6e9` (`77.09 MB` RSS, `47.84 MB` VMS); Test `--workers 4` `predictions_sha256 = 7eb2ee35b2701adeac96d421631d5ed48b8fd4d5844d65b32c904c331d0a1c75` (`112.78 MB` RSS, `65.32 MB` VMS).
- **`v5` official SHA-256 & resource checks**: Val `predictions_sha256 = bd0be4536e2c1ecc8a4df45d98d3b7a1a560bf600c33793d84f083c59e583ed8` (`47.36s`); Test `--workers 1` `predictions_sha256 = f90ab0544ad2740b92808958dee851a97b1d3d5599a159cb9affe3222ec6da10` (`77.52 MB` RSS, `47.83 MB` VMS); Test `--workers 4` `predictions_sha256 = 4bd29d6ee1ae0935ea30b3125492663ab54e094c3e3aaa241de81e7ca52b0d5a` (`114.68 MB` RSS, `151.03 MB` wset, `66.04 MB` VMS).
- **Reranker 5-fold DB-disjoint CV audit on `v5` train pools**: Tested `q_col_lexical_overlap` and `has_unmentioned_str_literal` across `l2` ∈ {2, 5, 10, 15, 20} (`l2=20` OOF `417/480`, `pub_tie=38/45 = 84.44%`, `logloss=0.1254`). Because `HEAD` (`l2=10, pub_tie_boost=1.0`, `submission/reranker_model.json`) achieved lower logloss (`0.0997` OOF on `v3`, `0.0931` on `v5` train pools with identical `417/480` & `38/45` and identical end-to-end `v3`/`v4`/`v5` scores), `HEAD`'s `reranker_model.json` (`l2=10`) was preserved unchanged.

### 2. Retrieval Audit (`train_memory.jsonl` & `retrieve()`)

- Across all 480 `train` tasks, `mp3_sql.environment.Tools.retrieve` (which filters only `item["id"] == row["id"]`) leaks **same-DB** training examples on **389/480 (81.0%)** of `train` tasks, versus **0/120 (0.0%)** on `validation` (disjoint DBs).
- On cross-DB `v3` failures (`leave-one-DB-out` on `train`, native on `validation`), top-3 retrieved examples share even one `pred → gold` SQL keyword diff tag on only **21/71 (29.6%)** of `train` failures and **2/12 (16.7%)** of `validation` failures, while adding 1 tool call and ~250–350 prompt tokens. Accordingly, `build_sft_data.py` enforces `max_retrieved=0` (`leave_one_db_out_retrieval=true`) and `configs/hybrid_lora.json` locks `llm_use_retrieve=false`.

### 3. Strictly `train`-Only SFT Construction & LoRA A/B Runs (RTX 5060 Ti 8GB)

- **Base model**: `Qwen/Qwen3-0.6B`, immutable revision `c1899de289a04d12100db370d81485cdf75e47ca`. Parameter count: `596,049,920` tied (`config.json` `tie_word_embeddings=true`) / `751,632,384` untied (`model.safetensors` stores both `embed_tokens` and `lm_head`, `155,582,464` params each) + `10,092,544` LoRA A/B (`r=16`, 392 tensors, `1.665%`) = `606,142,464` (tied) / `761,724,928` (untied), well below the `1,000,000,000` cap.
- **SFT v1 (`outputs/lora_data/`)**: `480/480` gold verified across all 3 `train` DB instances; DB-disjoint split of **106 `sft_train` DBs (2,167 samples, 431 tasks)** and **12 `sft_val` DBs (256 samples, 49 tasks)** = **2,423 samples** (`no_hint_repair` 480, `hint_feedback_repair` 480, `hard_no_gold_hint_repair` 142, `ast_mutated_repair` 1,321 across 25 mutation families); `100.0% <= 1536` tokens (`max 1,499` est / `1,526` exact Qwen3). Zero `train`/`validation`/`test` ID or DB overlap.
- **SFT v1 Full-118-DB (`outputs/lora_data_full/`)**: All 480 tasks / 118 DBs (`2,423` samples), 1-epoch baseline (`qwen3_06b_r16_full`).
- **SFT v2 Inference-Matched (`outputs/lora_data_v2/`)**: `1,606` `sft_train` (106 DBs) + `183` `sft_val` (12 DBs) = **1,789 samples** (`real_v4_trajectory` 480, `hard_wrong_candidates` 418, `iter_failed_attempt_repair` 411, `no_hint_repair` 480); `99.78% <= 1536` tokens (`max 1,675`).

| Training Run (`outputs/lora_runs/`) | SFT Data / Epochs | LoRA Config | Trainable Params | Adapter Bytes (`adapter_model.safetensors` SHA-256) | Best Val Loss / PPL | Peak VRAM | Train Time |
|---|---|---|---:|---|---:|---:|---:|
| **`qwen3_06b_r16_v1`** *(winner)* | `lora_data` / 3 ep (`lr=2e-4`) | `r=16, a=32, do=0.05` | 10,092,544 (1.665%) | 40,423,138 B (`15241f68e8a0099f5a1401faacc68d6fed81db65ef24189604fa2346d2c2aea0`) | **Ep 1: 0.123756 / 1.1317** | 4,493.58 MB | 1,623.08s |
| `qwen3_06b_r32_v1` | `lora_data` / 3 ep (`lr=1.5e-4`) | `r=32, a=64, do=0.05` | 20,185,088 (3.276%) | 80,793,426 B (`13cdc837631885c908f71cc128601a98a02b3930e9038889564ea9af904005ef`) | Ep 1: 0.148078 / 1.1596 | 1,739.75 MB | 1,705.69s |
| `qwen3_06b_r16_full` | `lora_data_full` / 1 ep (`lr=2e-4`) | `r=16, a=32, do=0.05` | 10,092,544 (1.665%) | 40,423,138 B (`9973443cddf31cfd6b6a1443562d0be7996aa35c5ec59d5177c34da1f567689c`) | `train_loss=0.18767` | 1,580.57 MB | 680.61s |
| `qwen3_06b_v2_r16_lr6e5` | `lora_data_v2` / 2 ep (`lr=6e-5`) | `r=16, a=32, do=0.10` | 10,092,544 (1.665%) | 40,423,137 B (`4adff331426bf17101f0e97d5a27599f396400f9b3915415fe90c5a0d6e8daf7`) | Ep 2 s202: 0.137567 / 1.1475 | 1,601.00 MB | 962.40s |
| `qwen3_06b_v2_r8_lr8e5` | `lora_data_v2` / 2 ep (`lr=8e-5`) | `r=8, a=16, do=0.10` | 5,046,272 (0.8395%) | 20,237,440 B (`22c67d915ea4b2a3e7d099e4d9908832703876fe63934c9ee5168618b6af9270`) | Ep 2 s180: 0.144077 / 1.1550 | 1,523.42 MB | 953.00s |

- **Wheel note**: RTX 5060 Ti (Blackwell `sm_120`) training used `torch==2.7.1+cu128` alongside the exact `requirements-model.txt` versions (`transformers==4.53.2`, `peft==0.17.1`, `accelerate==1.10.1`, `safetensors==0.8.0`, `huggingface-hub==0.36.2`), while offline Linux CPU evaluation uses the pinned root `requirements-model.txt` with `CUDA_VISIBLE_DEVICES=""` and `float32` (`cpu_threads=4`).

### 4. Stage B2 / C1 / D2 Hybrid LoRA Controlled Ablations (`validation` & Unseen `sft_val` DBs)

| Stage / Variant | Base + Adapter | Trigger / Retrieve / Max Gen | Val (120) | Val Calls | Val Delta vs CPU Base | `sft_val` 12 Unseen DBs (49) |
|---|---|---|---:|---:|---|---:|
| Stage B2 `zero_shot` | `v4` + base `Qwen3-0.6B` (no LoRA) | `fail_uninformative_ties`, ret=off, g=2 | 109/120 (90.83%) | 3.9083 | +0/-0 (`80` LLM calls, `151.63s`) | — |
| Stage B2 `r16_fail_only` | `v4` + `r16_v1` | `fail_only`, ret=off, g=2 | 109/120 (90.83%) | 3.5917 | +0/-0 (`4` LLM calls, `56.27s`) | — |
| Stage B2 `r16_uninf` | `v4` + `r16_v1` | `fail_uninformative`, ret=off, g=2 | 110/120 (91.67%) | 3.9333 | +1/-0 (`+de306200`, `56` calls, `153.45s`) | 43/49 (87.76%) |
| Stage B2 `r16_ties` | `v4` + `r16_v1` | `fail_uninformative_ties`, ret=off, g=2 | 110/120 (91.67%) | 4.2083 | +1/-0 (`83` calls, `200.55s`) | 43/49 (87.76%) |
| Stage B2 `r16_ties_ret` | `v4` + `r16_v1` | `fail_uninformative_ties`, **ret=on**, g=2 | 110/120 (91.67%) | 4.6917 | +1/-0 (`84` calls, `228.61s`; +0.483 calls) | — |
| Stage B2 `r16_risky` | `v4` + `r16_v1` | `fail_uninformative_risky`, ret=off, g=2 | 110/120 (91.67%) | 4.4833 | +1/-0 (`114` calls, `255.41s`) | — |
| Stage B2 `r32_uninf` / `r32_ties` / `r32_risky` / `r32_ties_gen3` | `v4` + `r32_v1` | `uninf` / `ties` / `risky` / `ties g=3` | 109/120 (90.83%) | 3.93–4.48 | +1/-1 (`+de306200, -fc40627f`) | 43/49 (87.76%) |
| Stage C1 `c1_r16_v1_uninf` | `v4` + Bug A/B/C + `r16_v1` | `fail_uninformative`, ret=off, g=3 | 111/120 (92.50%) | 3.9250 | +2/-0 (`+a75b7764, +de306200`, `183.64s`) | 43/49 (87.76%) |
| Stage C1 `c1_r16_full_uninf` | `v4` + Bug A/B/C + `r16_full` | `fail_uninformative`, ret=off, g=3 | 110/120 (91.67%) | 3.9167 | +1/-0 (`+de306200`, `181.77s`) | 43/49 (87.76%) |
| **`d2_r16_v1_uninf` (`hybrid_lora` winner)** | **`v5` + `r16_v1` + `autofix=true`** | **`fail_uninformative`, ret=off, g=5 (`uninf=2`)** | **113/120 (94.17%)** | **3.9083** | **+2/-0 vs `v5` (`+a75b7764, +de306200`, `48` calls / `38` tasks, `0` nulls, `143.85s`)** | **43/49 (87.76%)** (`+0/-0`) |
| Stage D2 `d2_v2_r16_uninf` | `v5` + `v2_r16_lr6e5` + `autofix` | `fail_uninformative`, ret=off, g=5 (`uninf=2`) | 112/120 (93.33%) | 3.8917 | +1/-0 vs `v5` (`48` calls, `0` nulls, `131.37s`) | **44/49 (89.80%)** (`+train-b84fb522b942b8cf`) |
| Stage D2 `d2_v2_r16_ties` | `v5` + `v2_r16_lr6e5` + `autofix` | `fail_uninformative_ties`, ret=off, g=5 (`uninf=2`) | 112/120 (93.33%) | 4.1583 | +1/-0 vs `v5` (`165.38s`) | 44/49 (89.80%) |
| Stage D2 `d2_v2_r8_uninf` / `d2_v2_r8_ties` | `v5` + `v2_r8_lr8e5` + `autofix` | `fail_uninformative` / `ties`, g=5 (`uninf=2`) | 111/120 (92.50%) | 3.87 / 4.13 | +1/-1 vs `v5` (`2` nulls) | 43/49 (87.76%) |

### 5. Locked Official CPU Test Evaluation (`hybrid_lora`, Genuine Offline 4-Thread CPU `float32`, `--workers 1`)

- **Command**:
  ```bash
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  MP3_BASE_MODEL="$PWD/models/Qwen3-0.6B" \
  MP3_ADAPTER_DIR="$PWD/outputs/lora_runs/qwen3_06b_r16_v1/adapter" \
  PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" \
  python -m mp3_sql.predict --split test --workers 1 \
    --method submission/submission.py --checkpoint configs/hybrid_lora.json \
    --output outputs/hybrid_lora/test.json
  ```
- **Stage C2 checkpoint (`v4 + r16_v1`, `max_gen=3`)**: **189/240 (78.7500%)**, `mean_tool_calls = 3.9750`, `pred = 980.969s + score = 60.223s = 1042.092s (17.37 min)`, `peak_rss = 4892.80 MB`, `peak_vms = 6681.47 MB`, `predictions_sha256 = 89b3f30f7f7723563bb2728e9cbd2613c70cd293315e3ad56e1d598a573caa4a` (`129` LLM calls across `77` tasks).
- **Final Stage D2 winner (`configs/hybrid_lora.json`: `v5 + r16_v1 + llm_schema_autofix + max_gen=5, uninf_max_gen=2`)**:
  - **Official Score**: **191/240 (79.5833%)** (**+6 tasks / +2.50 pp over `v5`**, **+5 tasks over `v3`**, **+15 tasks over `freqdiff`**, **+29 tasks over `full` v1**, **+103 tasks over `baseline`**).
  - **Tool Calls & Trace**: `mean_tool_calls = 3.9708`; `125` LLM calls across `78` tasks (rounds `{1: 78, 2: 18, 3: 11, 4: 9, 5: 9}`, `33` sampled draws, `2` nulls, `prompt_tokens` `{min: 358, p50: 676, max: 1699}`, `completion_tokens` `{min: 11, p50: 39, max: 115}`, `sum_generation_seconds = 932.907s`, `backend_mode=["live_hf"]`, `adapter_sha256=["15241f68e8a0099f5a1401faacc68d6fed81db65ef24189604fa2346d2c2aea0"]`).
  - **CPU Runtime & Memory (`outputs/diagnostics/stage_d2_cpu_report.json`)**: `prediction_seconds = 969.828s` (`16.16 min`, monitor wall `970.628s`), `scoring_seconds = 60.356s` (`monitor wall 60.512s`), **`total_seconds = 1031.140s` (`17.19 min` ≤ 120 min + 180s budget)**; **`peak_rss = 4862.93 MB (4.75 GiB)` ≤ 16 GiB**, `peak_wset = 4925.98 MB`, `peak_vms = 6684.81 MB`; `predictions_sha256 = 0f1ad6a482ee058ebb06c82a6776c9bba014729b0e4f3ba6091b0aca4b6e49e0`.
- **Unit & compliance tests**: **112/112 passing** (`unittest discover -s tests -q`, post Phase-3 pruning).

---

## Phase 7–9: `v6` → `v7` Controller, Negative LoRA/Algorithm Ablations, Code Pruning & Final 4-Thread CPU Evaluation (25–26 November)

### 1. Deterministic CPU Controller Upgrades (`v5` → `v6_cpu_all` → `v7`)

All `v6` and `v7` rules were developed on `train` (480) and validated on `validation` (120) before locked `test` (240) runs:

- **`v6_cpu_all` + 52-feature `submission/reranker_v6.json`** (`l2=2.0, pub_tie_boost=4.0`; 5-fold DB-disjoint OOF `426/480 = 88.75%`, `pub_tie=45/54 = 83.33%`, `logloss=0.0686`):
  - Added 10 deterministic operators/guards (`groupby_name_to_pk_v6`, `hallucinated_filter_v6`, `proj_on_high_vote_hint_v6`, `avg_sum_unused_join_to_in_v6`, `not_exists_outer_pred_fix_v6`, `most_groupby_sum_pub_fail_v6`, `single_tbl_swap_pub_fail_v6`, `stage6_count_star_lex_v6`, `drop_unment_leaf_count_join_v6`, `both_exists_to_intersect_v6`).
  - Pure-CPU 600-task `fast_eval`: Train **`434/480 (90.42%)`**, Validation **`113/120 (94.17%)`**; Test (`--workers 4`): **`189/240 (78.75%)`** (`+4` vs `v5` `185/240`).
- **`v7` (`configs/v7.json`)**:
  - Added 8 verified `+N/-0` rules across `repairs_v2.py`, `schema_validator.py`, and `submission.py`: `or_and_precedence_v7` (`UNION`-first rewrite before `OR` fallback, preventing Stage 5 `spur_distinct` collapse), `in_subq_fk_col_fix_v7`, `groupby_to_in_subq_v7`, `in_scope_lit_swap_v7` (+ `forbid_self_join_on`), `stage6_is_not_null_nocue_v7`, `stage6_both_intersect_v7`, `stage6_uninf_or_union_v7`, and `skip_misaligned_parent_v7`.
  - Pure-CPU 600-task `fast_eval`: Train **`438/480 (91.25%, +17/-0 vs v5)`**, Validation **`113/120 (94.17%, +2/-0 vs v5)`**.
  - Pure-CPU `test (240)` (`--workers 4`): **`v7_HEAD`** (default `reranker_model.json`) = **`188/240 (78.33%)`**; **`configs/v7.json`** (`reranker_v6.json`) = **`189/240 (78.75%)`** (`3.85` calls, `15.88s` pred + `17.14s` score = **`33.02s`**, `112.26 MB` RSS, `65.46 MB` VMS, `predictions_sha256 = f52c8cbc8362c5e90910806b7f606ae1decd4a4c08de12b0742589b9024c8d89`).

### 2. Hybrid `v6` → `v7` & Negative LoRA / Algorithm Ablations

| Variant / Ablation | Setup | `sft_val` (49) | Val (120) | Combined (169) | Official Test (240) / Outcome |
|---|---|---:|---:|---:|---|
| `v6_head_post86` | `v6` + `risky_v6` + `uninf_verify_override_v6` + `r16_v1` + `reranker_model.json` | 46 (93.88%) | 116 (96.67%) | 162 (95.86%) | GPU `float32`: **194/240 (80.83%)** |
| `r16_dpo_v1` / `r16_dpo_v2` *(negative)* | Preference tuning on `r16_v1` | 43 / 43 | 111 / 113 | 154 / 156 | Rejected & pruned (regressed vs SFT) |
| `step5_best_of_k` *(negative)* | Best-of-K scoring over sampled pool | 44 (89.80%) | 114 (95.00%) | 158 (93.49%) | Rejected & pruned |
| LoRA soups (`v1+v4`, `full_ep1`) *(negative)* | Weight averaging across LoRA checkpoints | 45 / — | 115 / 116 | — | GPU Test `190/240 (79.17%)`, pruned |
| `L1B (r8_v1)` (`r=8, alpha=16, 3 ep`) *(negative)* | `v7_HEAD` + rank-8 adapter (`val_loss=0.125447`) | 44 (89.80%) | 114 (95.00%) | 158 (93.49%) | Rejected (`< 162/169`) |
| `L2 (r16_v1_ep1_lr28)` *(negative)* | `v7_HEAD` + 1-ep full cosine (`val_loss=0.123446`) | 45 (91.84%) | 115 (95.83%) | 160 (94.67%) | Rejected (`< 162/169`) |
| `div_g5` / `div_g6` (`T=0.35`) *(negative)* | Diverse retry on greedy loops (`0/4` greedy fixed) | 46 / 46 | 116 / 116 | 162 / 162 | Pruned (`0` gain) |
| `llm_post_repair_v7` *(negative)* | Non-destructive Stage 5 post-repair queue | 46 (93.88%) | 116 (96.67%) | 162 (95.86%) | Pruned (`+0/-0`) |
| **`v7` `hybrid_lora` (GPU parity)** | **`configs/hybrid_lora.json` (`v7_HEAD` + `r16_v1`)** | **46 (93.88%)** | **116 (96.67%)** | **162 (95.86%)** | **GPU `float32`: 196/240 (81.6667%)** (`4.1458` calls, `120` LLM calls) |

### 3. Code Pruning & Final Official Offline 4-Thread CPU `float32` Evaluation

- **Phase 3 pruning**: Locked `configs/hybrid_lora.json` (`v7_HEAD` + `reranker_model.json`) and `configs/v7.json` (`reranker_v6.json`); removed obsolete intermediate `l10` reranker and abandoned DPO/soup scripts plus 11 dead sprint flags and unused helpers (`-1,231` LOC across `submission/` and `tests/`). Post-pruning checks: **112/112** unit tests OK; `fast_eval` parity `v3=108/120`, `v5=111/120`, `v7=438/480 train & 113/120 val`.
- **Final Official Offline 4-Thread CPU `float32` (`outputs/diagnostics/final_cpu_report.json`)**:
  - Env: `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `MP3_BASE_MODEL=models/Qwen3-0.6B`, `MP3_ADAPTER_DIR=outputs/lora_runs/qwen3_06b_r16_v1/adapter`, `--workers 1`, resolved `cpu|torch.float32|4` (`live_hf`).
  - **Validation (`120`)**: **`116/120 (96.6667%)`** (100% parity w/ GPU `float32`), `mean_tool_calls = 4.1083`, `predict = 365.49s` (`6.09m`), `score = 8.64s`, **`peak_rss = 4,599.91 MB`**, `peak_vms = 6,682.80 MB`, `55` LLM calls across `45` tasks (`max_gen=2`, `nulls=0`), `predictions_sha256 = 0d7ebf9fd4f8696c7284738c3afad8acc6e998e22194edd2fc189dcfd7dda9eb`.
  - **Official Locked Test (`240`)**: **`196/240 (81.6667%)`** (100% parity w/ GPU `float32`), `mean_tool_calls = 4.1292`, **`predict = 844.71s` (`14.08 min` ≪ `7,200s`)**, **`score = 17.29s` (≪ `180s`)** (`862.00s` total = `14.37 min`), **`peak_rss = 4,685.66 MB` (`4.58 GiB` ≪ `16 GiB`)**, `peak_vms = 6,684.76 MB`, `122` LLM calls across `83` tasks (`rounds={1: 83, 2: 15, 3: 8, 4: 8, 5: 8}`, `28` sampled, `2` nulls, `prompt_tokens` `358–1699` [p50 `632`], `completion_tokens` `11–110` [p50 `39`], `sum_generation_seconds = 804.65s`), `predictions_sha256 = d169bbbdf5e3624c908b926d1d6cc1d0d85c1200802ca923ad7bb9ffb74ec620`.


