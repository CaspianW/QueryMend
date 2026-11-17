# Validation diagnosis — 2026-11-17

## Evidence and scope

Analyzed the saved v1 validation predictions and official score files for full, baseline, no-hints
and no-local-repairs. Each score's prediction SHA-256 was verified. No test artifacts were read.
The submitted agent and its configuration remain unchanged. This is a diagnostic, not a new score.

Run `python scripts/diagnose.py`. Detailed SQL, feedback and per-case outcomes go to
`outputs/diagnostics/validation.json` (ignored by Git).

## Confirmed findings

- 83/120 correct; 37 failures.
- 96 selected queries matched the public example; 13 of those failed the full evaluation.
  Thus public matching alone left 13/96 false positives in this run.
- All 37 failures had tool budget left. Across all tasks, call counts were:
  2 calls: 18 tasks; 3: 70; 4: 16; 5: 13; 6: 1; 7: 2; 8: 0.
  This indicates exhausted candidate generation/early stopping, not exhausted call allowance.
- Only 3 selected failing queries had execution errors. The other 34 executed but returned
  incorrect results on at least one grading instance. Syntax repair alone will not address most failures.
- 2 failures definitely had a correct already-checked candidate, demonstrated by another existing
  official run selecting that exact SQL. The controller instead preferred an incorrect cached hint.
- 15 failures had all checked candidates covered by existing official scores and none correct.
- 20 failures still have unscored checked candidates; selection error versus coverage remains unresolved.
- The coverage of already-checked candidates is therefore bounded by 85–105 of 120 tasks.
  This is a retrospective bound, not achievable accuracy or a promise of improvement.

## Two confirmed selection failures

1. Editors on journals with sales above 3000 (`validation-ab68d815813fb4b7`):
   the original JOIN query passes all instances. The selected hint adds DISTINCT and fails one instance.
   Both match the public example. Hint votes incorrectly override the correct original.
2. Council taxes for rent arrears (`validation-e53b4e10a90eb2c7`):
   the original count passes all instances. The selected hint adds a JOIN and fails two instances.
   Both yield zero on the public example, making this example particularly uninformative.

Do not hard-code either task. A general conservative preference for fewer unsupported edits is a
candidate design to validate; always choosing the original can also regress other tasks.

## Next implementation priorities (hypotheses, not measured gains)

1. Projection order/shape: several questions request max then min, first then last name, or average
   then dorm name, while the selected SQL orders outputs differently. Generate bounded AST projection
   alternatives and check them with the public tool. Extra projected counts also appear. Do not copy
   example values into SQL; preserve query semantics and treat shape alignment as a hypothesis.
2. Conservative selection: penalize unsupported DISTINCT/additional JOIN changes when candidates
   are indistinguishable on the public example. Compare against v1 and count regressions.
3. Schema-assisted repair: use spare calls for missing columns/tables and suspicious join keys.
   There are also aggregation/filter/anti-join failures; schema alone will not solve all of them.
4. Reserve calls for ambiguous public matches (especially empty/zero results). Additional execution
   must test a specific hypothesis, not merely repeat the same query.

## Replay limitation discovered during diagnosis

Two attempts at exhaustive candidate replay failed official observation equality checks.
A focused replay confirmed previously successful simple SELECTs now returned the official
`Timeout: SQL worker exceeded 3 seconds`. Even empty Python child startup took roughly 2–3 seconds
in separate probes. The reason for the machine's slow startup was not established.
No official timeout, trace, database or score was modified to work around this.

Consequently exhaustive candidate coverage is not claimed. `--replay-candidates` remains an opt-in
diagnostic for a stable environment; it fails rather than accepting mismatched observations.
Linux reproduction/runtime stability should be checked before trusting future timing comparisons.
