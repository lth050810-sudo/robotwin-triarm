# Independent read-only review and disposition

The reviewer inspected the environment diff, frozen inference paths, provenance, leakage boundary, and reporting code while the first run was still in progress. This was not a claim that the twelve model rollouts passed.

1. **Important — FREE versus release completion.** The original audit treated FREE as completion, although historical R33A e39 was FREE at ticket cursor 100/300 and only e41 completed the ticket. Fixed by separately reporting first accepted release, first FREE, release-ticket completion, and continuous physical stability. The historical e39/e41 regression passed 2/2.
2. **Important — incomplete trace and fairness validation.** The streaming scorer could accept an incomplete JSON suffix. Added a separate strict validator requiring full JSON parsing, exact first/last step coverage, contiguous physical steps, request/feedback/head coverage, exact R8 prefix payloads, equal cross-model public prefixes and takeover states, and equal R33A/R33B initial camera-derived XYZ grids. Malformed/truncated trace regressions passed 5/5. A final all-twelve verdict is recorded separately in `final-verification.json`.
3. **Minor — omitted dependencies from the original freeze.** Added 44 upstream/sensor dependency hashes to the original 537-file manifest. The depth-to-XYZ implementation also matched the requested Git version. Final verification checks both manifests.
4. **Minor — exact floating-point endpoints.** A theoretical +2 mm or -1 mm world-coordinate gap can round infinitesimally outside the inclusive comparison. This is retained as a known limitation; the environment was already frozen and was not changed between models. The review proposed a future 1e-12 m comparison tolerance with real-coordinate endpoint tests. This issue does not recreate the previous millimetre-scale rejection window.

The reviewer found no critical issue in model loading, online action selection, or ground-truth separation. R33A/R33B assets matched the specified Git objects. Clean R26 retained its historical selector, checkpoint, and frozen diffusion conditioning. R33B retained its historical activation and logit-insertion order without the R33B2 timing head. Model-facing current/lagged numerical gap inputs are asserted zero at each call. The physical final judge, XY/lower-support checks, and historical continuous-stability criteria were unchanged.

The main agent verified the reporting fixes with the tests above. Production files and frozen model files were not changed to address reporting findings during the rollout queue.

## Main-agent disposition of the follow-up review

The reviewer verified separate evidence/fairness flags, restricted autonomous denominators, and offline prefix geometry. Important reporting feedback was applied: episode termination and last-request feedback are separate, prefix versus autonomous stage is explicit, and terminal physics/home fields come from recorded values.

The reviewer also identified an important unrequested widening of the public release-approach category. The main agent confirmed that public_features consumes that category, restored the original classifier while only deleting the numeric field, added a category-boundary regression, and started a separate complete twelve-attempt corrected round at /root/robotwin-triarm/experiments/protocol-calibration-spec-20261130-5dmb19b1. The initial round is superseded, fully retained, and not mixed with corrected results.
