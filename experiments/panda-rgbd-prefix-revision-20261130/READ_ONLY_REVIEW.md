# Independent review and disposition

Reviewer: fresh-context gpt-6.2-astra, read-only, no native tests or edits.

1. Important: overwide credible views were filtered before fusion. Reproduced with a 52 mm view plus a valid view: the original candidate incorrectly passed. Fixed by rejecting an overwide individual view before incomplete-view filtering; excluded incomplete views are now disclosed.
2. Important: intrinsic ray checks alone do not certify extrinsics; shifted partial views can yield a misleading narrow union. Reproduced with 48.5 mm partial views and a 1 mm extrinsic displacement. Fixed by requiring the independently supplied native renderer camera-to-world matrix for fusion and checking its agreement with the CV extrinsic. The center interval includes measured matrix discrepancy and the bounded 0.001-pixel ray reconstruction error. The claim is conditional on native simulator camera calibration and known axis-aligned 50 mm faces; this does NOT certify arbitrary external cameras or jointly corrupted calibration channels. No actor positions are used.
3. Important: reset acceptance did not enforce recorded generations and FREE/no-pending. Reproduced stale-generation and held/pending failures; fixed explicit acceptance predicate, tested against preserved actual reset rows.
4. Minor: report residual about the measured pixel offset, not just distance from integer/half-pixel coordinates. Added this statistic to the diagnostic probe.

All three behavioral review findings were reproduced RED and the revised focused tests passed 28/28. The revised runtime is separate from the earlier native small-scale runs; those results are not silently relabeled as tests of the revised camera guard. Physical thresholds, environment/executor and XPolicyLab were not edited.
