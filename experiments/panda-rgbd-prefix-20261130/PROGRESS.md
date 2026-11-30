# RGB-D prefix development and qualification

Scope: user-approved common RGB-D preparation, then policy takeover comparison.
No autonomous model comparison or physical-threshold change is part of this work.

Native experiment: `/root/robotwin-triarm/experiments/rgbd-prefix-qualification-20261130-miaet6tx`
Evidence: `/mnt/yy2607004_hs/robotwin-triarm/rgbd-prefix-qualification-20261130-miaet6tx`

## Development record (not qualification cases)

- `development/vision-2201`: initial camera-only probe stopped on missing blue
  evidence. Head-camera blue/red occluded by home-position grippers. No physical
  requests. Test source changed while probe ran; source-unchanged=false is retained.
- `development/view-motion-2201`: three robot-feedback viewing moves accepted;
  original timing passed. Color-only green extent included table reflections;
  perception correctly refused the oversized extent. No close request issued.
- `development/coarse-fine-2201`: three viewing plus three high approach moves
  accepted; original timing passed. Wrist-camera crop excluded part of the blue
  top face; precise localization refused. No close request issued.
- `development/centered-camera-2201`: calibrated optical-axis centering supplied
  complete close views. All three passed original closure and a 15 mm prelift.
  Secure hold stopped at its tick 54: arm_1 relative rotation 0.05044315 rad,
  slip 1.98285 mm. At the start of secure hold its rotation was already
  0.02528080 rad and slip 1.76816 mm under the original 1 N closure force.
  All 18 request records retained (17 accepted), source unchanged. Not qualified.
- Ruling: perform the original secure-hold operation after a 5 mm clearance lift,
  before the longer transport lift. This shortens unsupported motion under the
  initial 1 N closure force; no contact, force, rotation, collision or success
  threshold changes. If inadequate, the original executor must refuse/stop it.
- `development/early-secure-warmup-2201`: testing the shorter prelift together
  with genuine common-base inference warmup/history/RNG recording. Warmup bridge
  worked, but preparation stopped before closure after four failed measured-EE
  alignment checks. Sixteen requests accepted; no safety stop. This attempt did
  not reach the new 5 mm lift and does not validate it.
- Robot-only FK audit (static URDF + recorded joint feedback/targets) matched
  recorded EE within 0.30 micrometers. After correction, planned endpoint error
  was below 0.01 mm; remaining actual third-arm error was 0.2–0.5 mm. Therefore
  repeatedly requesting the same IK endpoint was not a settling strategy.
- Ruling: alternate original qpos moves holding applied joint targets with
  bounded corrections from measured EE residual. Keep the 0.2 mm feedback goal,
  the overall preparation limit and all environment limits. Allow eight such
  alignment requests within that preparation budget; no autonomous requests used.
- `development/settled-early-secure-2201`: five alignment requests converged;
  closure passed, but the 5 mm global EE lift stopped at tick 42 for left-arm
  slip 3.0028847 mm. Static robot FK reconstruction of the requested trajectory
  found up to 12.08 mm lateral excursion, 18.24 mm upward excursion and 0.05173
  rad rotation despite the requested pure 5 mm lift. Evidence:
  `prelift-robot-path-diagnostic.json` in the native experiment directory.
- Ruling: for HELD motions only, use local robot-only Panda IK to produce qpos
  commands, then send them through the original public executor and all its
  guards. No collision replacement or threshold change. Static URDF/base poses
  and measured joints are the only kinematic inputs; held orientation is latched
  from robot feedback. Joint limits and bounded local movement are enforced.
- `development/local-held-ik-2201`: stopped on the 5 mm prelift at tick 10,
  physical step 4869, WORLD_UNVERIFIED for blue block/table. Original native
  support points had separations 0.158–3.131 micrometers and zero impulse;
  the transformed corner bottom was 0.032 micrometers below table height.
  Pickup support requires actual contact evidence, so speculative proximity did
  not authorize the simultaneously reported geometric collision. This is an
  unresolved contact-boundary failure, not permission to weaken any guard.
- `development/local-held-ik-2203`: reached the gate after 49 real preparation
  requests / 5833 recorded physics steps. Original timing/source/record checks
  passed. Independent handoff audit reconstructed observation tensors, actual
  request history, lag feedback and client buffers exactly; RNG digest matched,
  last 100 physical steps were all HELD, 223 autonomous requests remained.
  Development result stays `qualified=false`, and is not one of the twenty.

All failures remain in their original directories. Native development attempts
are not substituted for any of the preregistered twenty qualification cases.
Only the new preparation/harness files are being developed; protected existing
environment sources and physics thresholds have not been modified.

## Tests so far

First red: missing new perception/controller module.
Second red: two failures exposed ambiguous-color selection and ignored companion
arm tracking at the gate; both were implemented and then passed.
Latest focused run: 21 tests passed, including RED-to-GREEN tests for actual
joint-target settling, measured-EE correction and calibrated local held IK.
Previously 15 tests passed after the prelift change (the prior run failed
on the old 15 mm output, then passed on 5 mm). Coverage: projection, missing/ambiguous images,
reflection rejection, uncertainty gating, visual refinement, robot-only viewing,
camera centering, held-grip preservation, refusal stop, close/lift/hold order,
pending/release-adjustment gate, companion tracking and invalid state.

Full regression on the latest 21-test version: 1141/1141, no skips or failures
(`regression-local-ik-result.json`). The prior 15-test version passed 1135/1135. The first
isolated-runtime regression launch failed during discovery because legacy tests
import the fixed root directory; that log is retained. Running at the real root
passed; no old test or business code was changed to address discovery.

New files deployed at the daily root: scripts/rgbd_prefix.py,
scripts/rgbd_prefix_kinematics.py, scripts/run_rgbd_prefix.py,
tests/test_rgbd_prefix.py and tests/test_rgbd_prefix_kinematics.py (latest version).
Protected preexisting root baseline: 1350 source/config files recorded before
deployment. Final identity/sync verification pending.

Qualification-v1 registered and started with the native candidate at `ff75e87`.
The contact-boundary failure was known before registration: the fixed matrix must retain it if reproduced, not replace
it with later successes. No 20/20 or model-performance claim is made.

Later three-model identical takeover is still a required acceptance gate, not a
result of these prefix tests: live global EE preparation has shown differing
physical step counts between resets. Saved inputs/RNG are auditable but are not
by themselves a complete restorable physics/contact/solver state.

## Terminal qualification outcome

All twenty registered fresh resets completed: 17/20. Layouts 2201=5/5,
2202=4/5,2203=5/5,2204=3/5. No hidden retries or substitutions.
2204 r1/r3 stopped on green visual uncertainty0.413522mm>0.400mm;
2202 r4 reproduced the cube/table support-evidence boundary at step4869.
Twenty distinct episode generations and all layout bindings independently match.
All17 gates pass the supplemental hold/staging audit. Frozen input hashes unchanged.
Root and mirror baseline1350 hashes unchanged; five new source files match root,
runtime and mirror. Current sync status and direct hashes archived.
Final report: REPORT.md. Full evidence shared;1.2MB summary bundle downloaded and
SHA-256 verified. Core1141/1141; post-review/archive regression fixtures10/10.
The initial offline summary failed on legitimate FREE-arm None samples; failure
retained and a RED-to-GREEN regression added. No native case rerun or altered.
Qualification FAILED. No freeze or12-model run. Further protocol changes and
verified identical physical takeover require the next confirmed plan.
