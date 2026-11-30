# Independent review and disposition

Reviewer: fresh-context `gpt-6.2-astra`, read-only, no subagents or native runs.
Reviewed range: `0ca24b1..ff75e87`. No Critical findings. Verdict: retain immutable
qualification evidence; no clearance for benchmark/model runs.

## Important findings

1. The v1 suite could abandon later registered cases on a malformed result,
   missing hash input, or process-launch exception; a nonzero launcher exit did
   not independently prevent qualification.
   Fix: a post-review launcher revision records these infrastructure failures,
   continues later cases, and requires launch exit zero. Four adversarial tests
   first failed on the missing helper and then passed. **This revision is not
   deployed over the running v1 registration.** Future use needs a new registration.
   The current run will additionally be audited for all 20 launch results,
   exit status, input identity and unique episode generations.

2. Preserved observations/history/lag/RNG do not constitute a restorable
   simulator/contact/solver state. Three later models' physically identical
   takeovers have not been established.
   Ruling: no claim of paired physical equivalence or model comparison. This
   remains a blocking design/validation requirement before freezing a prefix.
   Cost of leaving it unresolved: the comparison cannot be launched fairly.

3. The original causal-input auditor did not independently check completed
   secure hold and final robot staging targets.
   Fix: `supplemental_audit.py` checks the recorded three-arm 200-step accepted
   hold and actual gate-observation EE against independently reconstructed
   staging positions (fixed task constants plus red's recorded RGB-D center).
   Five adversarial fixtures reject missing/short/refused hold, missing arms,
   wrong staging and nonfinite feedback. RED-to-GREEN observed. A separate
   post-run report strengthens v1 adjudication without changing its inputs,
   original results or qualification criteria. The future auditor incorporates
   the same checks. Development 2203 passes this supplemental audit.

## Minor deferred

- Some phase labels are sampled after the state machine advances; e.g. secure
  hold is logged as `lift`. Classify recorded operations from actual payloads,
  not these labels. Preserve the frozen logs; correct labels in a future prefix
  revision. This does not change executed commands.

## Behaviors the reviewer declined to judge

- Final matrix outcome while running: executor must inspect all 20 terminal
  records; no inference from developmental success or partial results.
- Correctness/reproducibility of the native microscopic cube/table contact
  boundary: evidence is retained; do not change protocol or declare a false
  collision solely from the read-only review.
- Three-model performance: outside this turn's authorized experiment; no
  autonomous R26/R33A/R33B comparison is run.

No existing environment/executor code or thresholds were changed for these
review dispositions. Nine post-review harness tests pass. The 1141-test core
regression applies to the unchanged native candidate files.
