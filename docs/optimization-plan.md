# QueryMend optimization plan

1. Diagnose validation failures. Measure checked-candidate coverage versus selection errors,
   public-example false positives, execution errors and unused calls. Preserve the v1 agent.
2. Expand candidates based on recurring failures: schema-guided identifiers/joins/aggregation.
   Only use official tools and general rules; never add task-specific answers or constants.
3. Improve selection among example-passing candidates using question/schema semantics.
   Hint consensus alone is weak evidence. Evaluate regressions as well as gains.
4. Allocate the eight calls adaptively. Schema/retrieval should justify their opportunity cost;
   stop early only when validation supports doing so.
5. Verify offline Linux CPU time and memory, then compare the CPU controller with the optional
   Qwen3-0.6B/LoRA route on the separate GPU machine. GPU work is deferred by the user.

For each implementation change: run protocol tests, official validation scoring and a controlled
ablation; record gained/lost tasks and runtime. Do not rerun test during routine design iteration.

Step 1 uses an offline diagnostic script, separate from submission. By default it reuses hash-matched
official validation scores from the four existing experiments and reports unscored candidates as unknown.
With `--replay-candidates`, the official scorer assesses
each already-checked candidate by replaying the recorded actions and substituting only the final
submit action. The resulting candidate ceiling is retrospective privileged analysis, not a valid
agent performance claim. Its results must never be loaded by the agent or fitted as training labels.

Initial findings are recorded in validation-diagnosis.md. Next implementation priority is projection
order/shape repair, followed by conservative selection and schema-assisted repairs. This supersedes
the tentative order in item 2; all are still untested proposals.

Projection repair is now implemented as the `projection` variant: official validation 90/120,
seven gains and no losses versus v1. See projection-experiment.md. Candidate selection/schema repair
remain pending. Runtime investigation now takes priority: the completed single-worker run exceeded
the CPU time budget, so the accuracy gain alone does not establish submission eligibility.
