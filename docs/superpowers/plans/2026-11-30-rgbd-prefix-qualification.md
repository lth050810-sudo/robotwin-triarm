# RGB-D preparation prefix qualification

Approved scope: common RGB-D preparation followed by policy takeover comparison.
No model comparison is authorized until the user accepts the qualification and freezes the prefix.

## Boundary

The controller receives only actual RGB-D frames, intrinsic/extrinsic calibration,
measured robot state/EE, public contact state and semantic execution feedback.
Known cube dimensions/colors and static robot pad/EE calibration are declared task
constants, not per-layout positions. No actor poses, segmentation IDs, seed,
layout manifest, expert replay or rejection geometry may enter the controller.
The harness alone loads layouts and writes physical audit evidence.
Original contact/motion executors, all safety thresholds (including turn_rad=0.05),
success criteria and XPolicyLab remain unchanged.

## Implementation and evidence

1. Add isolated perception and prefix state machine. Test calibrated projection,
   missing/ambiguous visual evidence, held-grip preservation, refusal handling,
   pending-operation completion and handoff gate before native execution.
2. Add a native runner using DecisionSession + RecordedPhysics. Every physical
   step must have a recorded public request. No expert methods after setup.
   Keep initial development probes distinct from qualification; keep all failures.
3. Warm the existing common base model/selector on genuine observations during
   preparation; return the actual prefix command to its history. At the gate,
   save three-frame inputs, eight completed requests, lag-feedback buffer,
   opening view and RNG without an autonomous prediction or action.
   Autonomous budget remains 223, with autonomous index separate from sequence.
4. Before qualification, save immutable source/input hashes and the full matrix:
   layouts 2026112201..2026112204, repetitions 1..5, each a new process/reset.
   No hidden retries/substitution; failures remain failures of that version.
   A repaired version requires a new registration and a full new matrix.
5. Gate: all three HELD, pending=None, release_adjustment=None; all original
   requests accepted; no safety abort; secure hold completed; registered staging
   robot targets reached; no release request; complete decision/physical journal;
   original timing checks pass. Full task success is not claimed at this gate.
6. Core regression and independent read-only review. Report all 20 outcomes,
   failures, source versions, sensor-only audit and handoff artifacts. Wait for
   user approval before freezing or executing R26/R33A/R33B.

## Pairing contract for the later comparison

One frozen preparation implementation and warmup checkpoint/selector/seed for
all models. Never reset observation/history/feedback/RNG at handoff. Require
matched preparation and handoff fingerprints for each same-layout model pair;
any mismatch invalidates paired fairness. Qualifications alone do not establish
model performance or prove a later three-model pair matches.
