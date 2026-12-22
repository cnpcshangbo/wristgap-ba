# PREREGISTRATION, Round 3 (Pieces A, B, C)

Written 2026-12-22, before any G1/G2 window, any alpha_g = 0 ladder solve, any fault on a held-out window, and the Piece C diagnostic. Hash in `PREREG_SHA256.txt`. Later changes go only into a "Deviations" section of SUMMARY.md.
Seed 20261222. All CIs: 95 %, 10,000 paired cluster-bootstrap resamples.

## 0. What is not blind
- Val-24 and the 12 UMI holdout windows were scored many times, with alpha_g = 1, for almost every variant below. The ladder signs are therefore largely known. Rescoring at alpha_g = 0 is a re-analysis, not a confirmation.
- Before this freeze we ran D and full Route K at alpha_g = 1 on Val-24 and the holdout as a parity check (13.449/10.432 and 11.515/9.658 mm, equal to the published values).
- G1 in-gap frames were never scored by Val-24 or the holdout, but were used as flank and calibration frames; an older exploratory experiment overlapped several of these spans. G2 lies inside the holdout intervals and is not blind.
- Healthy (no-fault) errors of all held-out TRUMI, EuRoC, TUM-VI windows are known from Round 2. No fault result on them is known.
- ep0 calibration values (hand-eye norm 299 mm on hand A, 105 mm on hand B; gravity-norm deviation) and its errors were seen in Round 1. The threshold does not use ep0, but the ep0 test is not blind to the author.
- INVENTORY_A.md: **zero** new blind 5 s UMI windows exist.

## 1. Piece A
Solver: Route K shipped settings with alpha_g = 0 (gamma 1.5, weight clip [500, 25000]) for every row, so rows differ only in the front end. Sensitivity: Round 2 canonical (gamma 1, clip inactive). In-gap reference poses are NaN before any calibration or tracking.
All rows use 640 px AV1 video and constant camera clock (no exposure timing) unless named.
- **Ladder**: Arm D -> + finger-tag mask -> + cross-hand t_gc refit -> + cube anchors (= "full"). Leave-one-in from D. Leave-one-out from full.
- The cube-anchor row still uses the cross-hand offset internally to place the anchors, also when the t_gc refit is off.
- **Audit of dropped components**: 640 px clean tracks and exposure timing, each added to D, added to full, and removed from Route K. The published manuscript shipped both, flagged for removal. **We state explicitly that they are dropped from the claimed pipeline**: they return to positive claims only if the pooled-36 CI for adding them to full is entirely below 0 under both cluster definitions.
- **Sets**: Val-24 (n = 24), holdout (n = 12), pooled (n = 36), G1 (1.0 s, n = 20, 10 intervals), G2 (2.5 s, n = 12). Reported separately. The 5.0 s row of the gap-length table is the holdout.
  G1 gaps: ep1 [257,287) [460,490) [857,887) [1070,1100) [1457,1487) [1657,1687) [2057,2087); ep2 [35,65) [285,315) [531,561). G2: [a+37, a+112) for each holdout start a. Only these gaps are masked in G1 and G2.
- **Clusters**: primary hand x window; secondary time block (both hands and overlapping windows together: Val 4, holdout 6, G1 10, G2 6). With 4 to 10 blocks the bootstrap under-covers.
- **Rule**: a component is *supported* on a set only if the CI excludes 0 in the good direction under both cluster definitions. A claim in the paper needs pooled-36 support; G1 is the only previously unscored evidence and is quoted next to it whatever it shows.

## 2. Piece B
Solver: Round 2 canonical exact-Schur VCE (gamma 1, alpha_g = 0, clip [1, 1e7]). UMI front end: Round 1 cached Route K; UMI 2.5 s = G2 with the same front end.
**Fault** = corruption after calibration, before the gap is solved. No re-calibration. Tracks stay frozen; rotation bridge, preintegration, local gravity, flank RMS, PnP init and cube anchors are recomputed. The opposite hand stays healthy.
UMI: T_bc is the gripper-camera transform. TRUMI/EuRoC/TUM-VI: the reference pose is the camera, so T_bc is the IMU-camera transform. These are physically different faults and are not pooled.
**Grid** (one factor at a time): translation 10, 25, 50, 100, 200 mm and rotation 0.5, 1, 2, 5 deg with 3 random directions per window; time offset -20, -10, -5, 5, 10, 20 ms; plus healthy: 34 cases per window. Directions are seeded by (20261222, window, kind, draw) and shared across magnitudes.
**Splits**: selection = UMI Val-24, TRUMI mapping, EuRoC MH_01, TUM-VI room1. Held-out = UMI holdout, TRUMI demo_L/R, EuRoC MH_02-05, TUM-VI room2-6. Gaps 5.0 and 2.5 s.
**Labels**: degraded = error > 20 mm (UMI) or > 2 x the healthy median of the same platform, split and gap length (others). Healthy windows can be degraded.
**Indicators** (flank frames only, no in-gap reference; the flank reference poses that anchor the gap are used):
`vis_rms`, `vis_med`: RMS (30 px cap) and median reprojection error of flank-only triangulated tracks; `g_dev`: | |g_est| - 9.81 |; `tgc_prior_mm`: distance of the deployed t_gc from its prior (UMI only); `innov_rot`, `innov_acc`: pre-gap IMU-vs-pose residual over 1/3 s (rotation, acceleration); `combined`: max over the above of log(x / healthy 95th percentile). Baseline `lmin`: smallest eigenvalue of the pre-gap accelerometer Fisher matrix (low = reject).
By construction the visual indicators cannot see an IMU-camera fault on TRUMI/EuRoC/TUM-VI, and `tgc_prior_mm` sees an injected t_gc fault almost directly.
**Thresholds** (`FROZEN_B.json`): 95th percentile of the indicator over non-degraded selection cases. Primary indicator = highest selection AUC.

| platform | primary indicator | threshold | selection AUC [95 % CI] | selection recall / FPR at threshold |
|---|---|---|---|---|
| umi | `combined` | 1.077 | 0.839 [0.736, 0.930] | 0.63 / 0.04 |
| trumi | `vis_med` | 1.63 | 0.806 [0.498, 1.000] | 0.00 / 0.05 |
| euroc | `vis_med` | 3.13 | 0.927 [0.500, 1.000] | 0.49 / 0.05 |
| tumvi | `combined` | 2.05 | 0.770 [0.707, 0.841] | 0.26 / 0.05 |

Seen on selection: TRUMI and EuRoC errors barely react to any fault (mean moves by less than 1 mm), so "degraded" there mostly marks hard scenes. We expect a weak gate on these two.
**Metrics**: error curves per fault; AUC; TPR at 5 % FPR on the held-out ROC; recall, realised FPR and precision at the frozen threshold; mean error accepted vs rejected; AUC difference to `lmin`. Clusters as in Round 2 (UMI hand x window; others sequence x 10 s block).
**Rule**: the gate is *supported* on a platform if, for the primary indicator on all held-out cases, the AUC CI is above 0.5, the AUC difference to `lmin` has a CI above 0, and realised FPR <= 0.10. A four-dataset gate claim needs all four.
**ep0** (6 windows): flag rate of the frozen UMI threshold, per window, whatever the outcome.

## 3. Piece C
Tables C1-C3 are formatted from Round 2's locked solves; no new estimator search.
**Diagnostic**: up to 12 windows per platform, taken in seeded random order from Round 2 evaluation windows with final r_acc/n_acc in [0.0024, 0.046]. Exact and Liu start from the same stage-1 state; N = 12 weight updates (the first 3 are the shipped schedule). Third run: Liu with its first weight held (feedback cut).
Excess at update k = ln(w_L^2/w_E^2) - ln((r_v/n_v)/(r_a/n_a)), which splits exactly into an accelerometer-SSE part and a visual part.
**Feedback hypothesis verified** if (i) the median Liu weight rises and its accelerometer SSE falls at updates 1 to 3; (ii) at k = 3 the mean excess is above 0 (CI) and at least 80 % of it is the SSE part; (iii) the excess is 0 at k = 1; (iv) with the feedback cut, the median log SSE change at k = 3 is less than half of Liu's. **Falsified** on a platform if (i), (ii) or (iv) fails.
Errors of the N = 12 runs are not used to choose or claim anything.
