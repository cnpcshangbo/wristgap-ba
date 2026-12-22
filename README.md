# wristgap-ba

Code and per-gap results for

> Bo Shang, *Recovering Occluded Wrist Trajectories in Handheld Manipulation Data: Front End, Inertial Weighting and Calibration Limits*, manuscript, 2026.

Wrist trajectories from handheld grippers have gaps where the visual reference is occluded. This repository contains a two-sided visual-inertial smoother that bridges masked gaps offline, and the three studies of the paper:

1. **Front end** (Section 5): finger-tag mask, cross-hand calibration and cube anchors, switched on and off under one solver.
2. **Inertial weight** (Section 6): variance component estimation against tuned and transferred constants, robust kernels, observation counts as redundancy (Liu et al., 2022) and covariance tuning (Li et al., 2022, [doi:10.3390/s22249836](https://doi.org/10.3390/s22249836)) on four datasets.
3. **Calibration faults** (Section 7): injected faults, and a check that tries to notice them.

What the results support: the mask lowers the error on 5 s gaps and shows no benefit on new 1 s gaps. Adaptive weighting avoids the large errors of a badly transferred constant but does not reliably beat a tuned one. Without a stored calibration, the check hardly detects the injected faults on the primary rig (AUC 0.56).

## Install

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tests/smoke_test.py
```

The smoke test needs no dataset. It rebuilds all tables, and all figures except Fig. 3, from `results/` and compares every number with the manuscript.

## Tables and figures from the stored results

```bash
python scripts/make_tables.py        # tables/table1.tex ... table5.tex, text_numbers.json
python scripts/check_manuscript.py   # compares them with tests/manuscript/
python scripts/make_figures.py       # figures/fig1_method.pdf ... fig5_fault_curves.pdf
```

Fig. 3 shows wrist paths of the primary rig. Its positions are not redistributed here, so it has to be computed from the raw data first. Without them, `make_figures.py` skips it:

```bash
python scripts/run_trajectories.py --data-root data   # runs/trajectories.json
python scripts/make_figures.py                        # now includes figures/fig3_trajectory.pdf
```

| Item | Stored result | Full computation from raw data |
|---|---|---|
| Table 1 | gap definitions in `wristgap_ba/umi_pipeline.py` | |
| Table 2, Fig. 2 | `frontend_errors.csv` | `python scripts/run_frontend.py` |
| Fig. 3 | not stored, needs raw data | `python scripts/run_trajectories.py --data-root data` |
| Table 3 | `published_systems.json` | first row: `python scripts/run_frontend.py --units H --front-ends MTEC --settings sealed`; other rows: not included |
| Table 4 | `weighting_errors.csv` | `python scripts/run_weighting.py` |
| Constants of Table 4 | `config/constants.json`, `selection_means.json` | `python scripts/run_weighting.py --split sel` |
| Section 6.4, scarce landmarks | `landmark_limit_errors.csv` | `python scripts/run_weighting.py --landmarks 4 6 8 12 20 40` |
| Fig. 4 | `weight_feedback.json` | `python scripts/run_feedback.py` |
| Table 5, Fig. 5 | `fault_cases_eval.csv` | `python scripts/run_faults.py` |
| Thresholds of Table 5 | `config/thresholds.json`, `fault_cases_sel.csv` | `python scripts/run_faults.py --split sel` |
| Section 3.4, leakage test | | `python scripts/run_leakage_test.py` |

Full computations write to `runs/` in the format of `results/`. To use them, pass the folder to the table and figure scripts with `--results`, after copying the files that were not recomputed. All scripts that need raw data accept `--data-root`, `--cache`, `--workers` and `--limit N` (first N tasks only, as a quick check). `WRISTGAP_DATA` and `WRISTGAP_CACHE` do the same as the first two.

## Data

Datasets are not redistributed here. Each has its own license; please check it before use. Expected layout under the data root:

```
umi/mobile_umi_test_3/{data,videos}
umi/starpilot-mobile-umi-samples/mumi_mobile_umi_test_3_{ep1,ep2}
trumi/demos/*.MP4/
euroc/MH_01_easy.zip ... MH_05_difficult.zip
tumvi/dataset-room1_512_16.tar ... dataset-room6_512_16.tar
```

- **Primary rig** (UMI rig in the paper), two Hugging Face datasets:
  ```bash
  hf download starpilot-ai/mobile_umi_test_3 --repo-type dataset --local-dir data/umi/mobile_umi_test_3
  hf download starpilot-ai/starpilot-mobile-umi-samples --repo-type dataset \
      --include 'mumi_mobile_umi_test_3_ep1/*' 'mumi_mobile_umi_test_3_ep2/*' --local-dir data/umi/starpilot-mobile-umi-samples
  ```
- **TRUMI**, Hugging Face, CC BY 4.0. Only the `demos` folder is needed:
  ```bash
  hf download DecisionFacts/Physical-AI-UMI-bottle-opening-with-right-gripper --repo-type dataset \
      --revision c1422eef1def9807838d93b3e097f32b01f146fc --include 'demos/*' --local-dir data/trumi
  ```
- **EuRoC**: `machine_hall.zip` from the [ETH Research Collection](https://doi.org/10.3929/ethz-b-000690084) (md5 `363f5c2502b469cdd97ef85997714806`). Unpack it once; the five sequence archives stay zipped.
- **TUM-VI**: `https://vision.in.tum.de/tumvi/exported/euroc/512_16/dataset-room{1..6}_512_16.tar`

Decoded frames and front ends are cached and take tens of gigabytes for all datasets. EuRoC alone needs about 5 GB for undistorted frames.

## Layout

```
wristgap_ba/   solver.py (smoother and weight updates), umi_*.py (primary rig), pinhole_frontend.py and *_io.py (other datasets),
               weighting.py, faults.py, gate.py, feedback.py, stats.py (bootstrap), analysis.py (results to numbers)
scripts/       command-line programs, each with --help
config/        initial hand-eye transform, constants from the selection splits, thresholds of the calibration check
results/       errors of every gap and method, no positions
tests/         smoke test and the numbers printed in the manuscript
```

Short names used in `frontend_errors.csv`: `D` baseline, `M` finger-tag mask, `T` cross-hand calibration, `E` exposure timestamps, `C` sharper video; `cube` tells whether cube anchors were used. The pipeline of the paper is `MT` with `cube = 1`. Units are `H` (holdout), `V_*` (development folds), `G1` (new 1 s gaps) and `G2` (2.5 s gaps inside the holdout). The setting `main` belongs to Section 5, `open` to Sections 6 and 7. In `weighting_errors.csv`, `vce_1` is adaptive weighting, `count_1` uses the number of observations as redundancy, `fixed_*` are constants and `li_*` are variants of covariance tuning.

## Statistics

Intervals are 95 % percentile intervals from 10,000 paired bootstrap resamples of whole clusters, with seed 20261222. Clusters are hand and gap on the primary rig, and 10 s blocks elsewhere. The post hoc row of Table 5 (check without the stored calibration) uses 12 clusters in place of 24, because it groups each 2.5 s gap with the 5 s gap that contains it.

## Preregistration

`PREREGISTRATION_ABC.md` fixes the components, gaps, fault grid, thresholds and decision rules of the front-end and fault studies. Its SHA-256 is cited in the paper:

```bash
sha256sum PREREGISTRATION_ABC.md
# eb2d2933ca5bea2c6d282ac8e15835da803f6da3121b6b8b38846fe73a4ee2e9
```

The file is included byte for byte so that its SHA-256 can be checked. It was written during development and uses internal names for the solver configurations. Where it says published manuscript, it refers to an earlier version of this manuscript that did not appear in a journal or at a conference. The published values are holdout errors of two earlier configurations, listed in the public repository [wrist-20mm-mobile-rig](https://github.com/cnpcshangbo/wrist-20mm-mobile-rig). The hash is a local record without an external timestamp. Section 3.5 of the paper states what had been seen before it was written.

## Not covered

- Table 3, except its first row: the other systems were built from their own sources, and their outputs are listed as measured.
- The earlier session `ep0`: its indicators and errors are in `fault_cases_earlier_session.csv`, but its front end is not part of this code.
- Two comparisons in Section 6.2 that use an earlier configuration (the constants 20,000 and 8,000), and the consistency check of the reference poses in Section 3.2.
- Results can differ in the last digits with other versions of OpenCV or NumPy. In some gaps of the primary rig the residual gating amplifies such differences. In partial rebuilds from raw data (6 gaps for the weighting study, 2 for the fault study), a few solves changed by up to 0.5 mm, all of them with very large weights or injected faults. No label of the fault study changed. The compared gaps of the other three datasets were identical.

## License and contact

MIT, see `LICENSE`. The license covers the code, not the datasets. This repository contains no reference positions from the primary-rig dataset. The output of `scripts/run_trajectories.py` does, and the terms of that dataset apply to it. Contact: Bo Shang, bshang@umd.edu.
