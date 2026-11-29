# Protocol calibration evidence, started 2026-11-30

Round designation: **specified_corrected**. Do not mix superseded-round results with the corrected specified round.

Read [REPORT.md](REPORT.md) for the comparison and [REVIEW.md](REVIEW.md) for review findings.
`analysis/` has all autonomous-event scores and audit-only physical geometry. Prefix failures are separately marked; candidate-model scores are not applicable before autonomous handoff. `final-verification.json` separates evidence integrity from strict full-prefix fairness. Its overall `passed` may be false: partial-prefix matches do not turn failed full comparisons into passed ones. Read the report before interpreting any denominator.

`archives/` contains all twelve raw runs, including every recorded request, model-facing RGB/state NPZ, prediction/head scores, physical trace, and native terminal result. It also contains the frozen runtime source. External asset/model symlinks are preserved, not followed. Checkpoints are identified by their frozen hashes and Git provenance; checkpoints and external assets are not bundled here.

Check each archive/part against its manifest before extraction. If an archive is split, concatenate its `.part-001`, `.part-002`, ... files in that order to recreate the named `.tar.gz`, then verify its aggregate SHA-256. Extract only in a new directory. Manifest member hashes were checked against both archived bytes and original completed files before publication.

Original server experiment: `/root/robotwin-triarm/experiments/protocol-calibration-spec-20261130-5dmb19b1`.
Shared evidence: `/mnt/yy2607004_hs/robotwin-triarm/protocol-calibration-spec-20261130-5dmb19b1`.
Code commit: `604dbe7ee348225b0b03b5862d27dfca504622ce`.
Python audit scripts use the original server layout and its installed runtimes; they are not a self-contained simulator installation.
