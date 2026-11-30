# RGB-D prefix revision: small-scale gates before qualification v2

Authority: user approval on 2026-11-30 and four additional checks. Baseline dbd21f9; previous qualification remains 17/20, immutable.

## Constraints
No XPolicyLab changes, GT inputs, physical threshold changes, success changes, collision exemptions, data overwrite or backup deletion. turn_rad remains 0.05. The prefix ends before placement, all three HELD/no pending. Preserve 223 autonomous requests, actual histories, feedback and evolved RNG. Environment/executor time-alignment changes require a separate proposal and approval.

## Tasks and acceptance
1. Vision: verify pixel convention from native sensor coordinates/calibration; diagnose head/wrist individual centers and bounds, robustly fuse only consistent evidence. Record raw and accepted union spans, explicitly reject unaccounted width above 50 mm. Initially retain 0.4 mm confidence gate. Small viewpoint fallback bounded to at most two translations per arm, each 1 mm from the original view, total path <=4 mm, no rotation; implement only if validated and needed. Until then fallback count is zero. Tests must reject extrinsic-induced inflated width and contradictions.
2. Lift: decompose the failing corner displacement into center translation and rotation; record measured joints versus applied drive targets, lateral drift, rotation and contact/FCL observation phase. Test prefix control changes only if justified. If phase mismatch cannot be ruled out/controlled, report a timestamp-alignment proposal without modifying safety authority; block new qualification.
3. Isolation: inspect actual reset lifecycle and verify fresh physical scenes/controllers and contacts under interleaved resets. Contrast unpack with complete scene destruction/recreation. A fresh process per trial is mandatory for B; do not equate same observable state to hidden solver equality. Record limits of in-process reset evidence.
4. Run targeted tests and native small-scale probes; preserve every failure. Only if all gates pass preregister a new immutable 4 layouts x 5 reset matrix, then execute all 20. Require 20/20 plus user freeze confirmation before any 60-run comparison. One independent read-only review at completion.

## Dependencies / rulings
Vision feeds closure/lift; calibration corrections must be tested before interpreting new lift trials. Isolation qualifies the process lifecycle of later trials, not snapshot recovery. No experimental evidence may be fed back to controller as actor geometry or seed lookup. If the environment boundary requires approval, finish independent diagnostics and report the blocking proposal instead of launching qualification.
