# Release Candidate Log (v0.9.8, v0.9.9)

v0.9.8 opened the 1.0 release candidate. v0.9.9 is a **candidate break**: it
adds public surface and new schema versions requested by the vehicle studies
(see "Candidate releases"), so the gates were rerun and the two-week clock
restarts at its tag. The public surface (`mbsd.api_surface()`) and emitted
schemas are frozen again from v0.9.9. This file records the candidate period:
who pinned the candidate, every reported incompatibility, and its resolution.

## Candidate period

| | |
|---|---|
| Candidate | mbsd `0.9.9`, mbsd-examples `0.9.9` (0.9.8 before the break) |
| Opened | 2026-11-08 (0.9.8); restarted by the 0.9.9 break |
| Planned close | two weeks after the `v0.9.9` tag, extended by any further candidate break |
| Pinned by | `mbsd-examples` (`mbsd>=0.9.8,<0.10`, CI on core `v0.9.9`), the Blender reference consumer |

The period closes only when every entry below is resolved and no breaking
incompatibility is open. A change to the frozen surface or to an emitted
schema is a **candidate break**: it restarts the affected gates (API surface,
corpus, packaging qualification, reference consumer) and the two-week clock.

## Candidate releases

| Release | Change to the frozen surface or schemas | Effect on the period |
|---|---|---|
| 0.9.8 | the freeze itself | opens the period (2026-11-08) |
| 0.9.9 | adds stable `Tabulated(interpolation=)`, `pair_torque` / `RigidBodyPairTorque`, `simulate(constraint_bias=)`, `prismatic` / `prismatic_drive` / `PrismaticJoint3D` / `SpatialPrismaticDrive`, and experimental stateful force elements; emits constrained-result v4, and planar mechanism v4 / spatial model v5 when a model uses a new feature | candidate break: every gate rerun, clock restarts |

Every 0.9.9 addition is additive: code written for 0.9.8 runs unchanged, and a
model without a 0.9.9 feature is written exactly as before (same schema
version, bytes and `model_id`). The one numerical change is the default
constraint bias (one central difference instead of Richardson), which moves
results within integrator tolerance; `constraint_bias="richardson"` restores
the 0.9.8 numbers. The scope came from measured limits in shorts #12-#39 of
the vehicle studies (`mbsd-freecad-shorts/0-9-9-ideas/`).

0.9.9 also fixes release hygiene: the `v0.9.8` tags predate the test-only
fixes logged as entries #2 and #3, so those commits did not pass CI; `v0.9.9`
is tagged on commits where every gate passes. It is the first release
published to PyPI (through `.github/workflows/workflow.yml`, trusted
publishing). GitHub releases remain the main distribution channel.

## Gates

| Gate | Evidence | Status |
|---|---|---|
| No open correctness issue in a stable capability | issues below | open period |
| No unexplained corpus regression | `tests/test_corpus.py` against `corpus/expected-v1.json` (32 cases; 4 added for 0.9.9) | passing |
| Stable API frozen | `tests/test_api_surface.py`, `schemas/mbsd.api-surface-v1.json` | passing |
| Schemas frozen | `release-compatibility.json`, fixtures `corpus/fixtures/` | passing |
| Python / dependency / packaging matrix | `scripts/qualify_release.sh`, CI `qualify` job | passing |
| Examples against the candidate tag | mbsd-examples CI on core `v0.9.9` | passing |
| Reference consumer | Blender 5.1 headless run on golden fixtures | passing |
| Docs agree with machine-readable claims | `tests/test_api_surface.py`, operation manifest test | passing |
| Feedback period ends without a breaking incompatibility | this log | open until two weeks after the `v0.9.9` tag |

## Reported incompatibilities

| # | Date | Reporter | Surface | Description | Breaking | Resolution |
|---|---|---|---|---|---|---|
| 1 | 2026-11-08 | corpus | `mbsd.spatial.model` v3 | A v3 payload from 0.9.6 `SpatialMechanism.to_dict()` fails validation: that method overwrote the model capabilities with the builder's (fixed in 0.9.7). | no (pre-candidate, documented) | Documented in `STABILITY.md`; 0.9.6's canonical `to_spatial_model().as_dict()` payload is the fixture and reads correctly. |
| 2 | 2026-11-08 | CI (Python 3.11-3.13) | validation corpus | `spatial.tolerance_convergence` recorded truncation-level integration errors as regression values (rtol 1e-6); they differ in the last digits across CPUs / BLAS builds (e.g. 1.7e-10 locally vs 4.4e-10 on CI). | no (test asset only; no API or schema change) | The errors are now bounded (`<= max(10 rtol, 1e-8)`) and must still fall monotonically; only that case was re-recorded. |
| 3 | 2026-11-08 | CI (mbsd-examples, Python 3.11) | golden interop fixture test | A sample at a half turn (w ~ 0) came out as `-q` instead of `q`, the same rotation: the sign there is set by round-off. | no (test only) | The reproducibility test compares quaternions up to sign, as the Blender consumer already does. |
| 4 | 2026-11-17 | vehicle studies (shorts #12-#39) | `simulate()`, spatial joints, `Tabulated` | Five measured limits: Richardson constraint bias was 56% of full-car runtime; no state for force laws (tyre relaxation needed an 11x-costlier patch body); no torque between two bodies; no spatial sliding joint; cubic tables overshoot sparse holds. | yes (additions and new schema versions) | Added in 0.9.9 as a candidate break; gates rerun, clock restarted. |
