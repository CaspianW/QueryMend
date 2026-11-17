# CPU controller v1

## Protocol and data boundaries

- First action checks the exact original SQL; hints are requested only afterward.
- All database interactions use official tools. The agent imports no evaluator or dataset reader.
- Task IDs are ignored. No per-task answers, fingerprint lookup, file/network tools or example-value synthesis.
- Context is the current episode history only; no cross-task memory or learned retrieval component yet.
- Candidates must parse as one SQLGlot query. Official read-only execution remains the final safety boundary.
- Identical/canonical duplicate checks are skipped; a free submit happens before exceeding eight calls.
- Public-example matching is only a proxy. Hint vote counts are a weak tie-breaker, not proof of correctness.

## Injection considerations

Questions and hints are untrusted data. This CPU version does not interpret natural language as commands,
run shell/code from tool results, follow URLs, or load files named by questions. Hints are parsed as SQL
queries and passed only to the supplied read-only executor. There is no live prompt/model in this version.
The future model route needs separate prompt isolation and generated-action validation.

## Experiments

Baseline is the unmodified zero-tool starter and is not a sufficient final submission.
Full, no-hints and no-local-repairs use the same tools and eight-call ceiling.
No-hints removes the cached suggestions; no-local-repairs removes the AST edit stage.
Validation selects designs; test is reserved for reporting the frozen implementation.
No models or retrieval indexes have been fitted. No grading fingerprint is input to the agent.

## Known limitations

No general join/column/aggregation repair beyond supplied candidates. No schema inspection or retrieval yet.
The agent stops local editing when any candidate matches the example, so accidental public matches remain.
Candidate consensus can repeat the same model error. DISTINCT edits can improve one example while changing
the intended semantics. Test accuracy and Linux resource compliance require separate verification.

## Next experiments

1. Inspect validation failures and separate missing candidates from incorrect final selection.
2. Add schema-aware repairs only where evidence supports them; preserve the tool budget.
3. Compare a live unmodified Qwen3-0.6B with LoRA trained on train only, on the other computer later.
4. Measure Linux CPU runtime and memory, write the full report, freeze test output and export artifacts.
