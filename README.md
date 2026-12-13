# Code of the semester thesis

**Thesis:** Process-data-informed Predictive Modeling of Weld Bead Geometry in Non-Standard Arc Welding Positions
**Author:** Bora Ulubeyli, iwb, Technical University of Munich

The code is organized in three folders, in the order in which it was used. Run order: `verify_second_half_training_data.py` → `review_all_profile_fits.py` → `run_comparison.py` → `verify_comparison.py` → `sensitivity_centroid_weight.py` → figure scripts. The input data are the 39 profilometer scans. They are not part of this repository because of their size (about 1.7 GB); they are included in the digital appendix of the thesis (folders `02_Surface_Scans_CSV` and `03_Surface_Scans_ZAG`, numbered as in `scan_index.csv`).

## 01_Profile_Preparation (Methodology, Sections 3.4.1 to 3.4.4)

| File | Purpose |
|---|---|
| `weld_profile_single_scenario_v6.py` | Functions for profile preparation: reading the KEYENCE CSV export, selection of the evaluated weld section, filling of missing values, Gaussian smoothing, plate level, bead detection, alignment of the feet, normalization, median profile, and fitting of the four analytical shapes. |
| `weld_profile_multi_scenario_v7.py` | Applies the preparation of `weld_profile_single_scenario_v6.py` to all 39 scans (profile cache and configuration). The network contained in this file is an earlier version and was **not** used for the results of the thesis. |
| `v7_config.json` | Settings of the profile preparation (500 cross-sections, second half of the weld). |
| `verify_second_half_training_data.py` | Exports the median profiles of all 39 scans (`second_half_experimental_profiles.csv`) together with a manifest and checks of the preparation. |
| `audit_cross_sections.py` | Helper functions used by `verify_second_half_training_data.py`. |
| `review_all_profile_fits.py` | Fits parabola, cosine, circular arc and cubic to each median profile, selects the shape with the highest R² and writes `selected_fit_summary.csv`, `all_fit_family_metrics.csv` and `profile_and_fit_coordinates.csv`. |

## 02_Prediction_Model (Methodology, Sections 3.5 to 3.8; Results, Sections 4.2 to 4.5)

| File | Purpose |
|---|---|
| `fitted_geometry.py` | Evaluates the stored analytical fits on the 301-point grid (fitted profiles). |
| `fit_parameter_features.py` | Builds the 22 input values of the network from the fit parameters. |
| `baseline_model.py` | Multilayer perceptron, output construction (Equations 3.6 and 3.7), losses (Equations 3.8 to 3.12) and evaluation. |
| `baseline_config.json` | Architecture and training settings (Table 3.8). The paths at the top (`profile_dir`, `raw_data_dir`, `output_dir`) must be set to the local folders. |
| `run_comparison.py` | Trains the data-only and the centroid-constrained MLP with seeds 42, 123 and 2026 and writes all result tables. |
| `verify_comparison.py` | Reloads the six selected checkpoints and checks the reported metrics (Section 4.2). |
| `sensitivity_centroid_weight.py` | Sensitivity analysis of the centroid weight λ = 0, 1, 10, 100 and 1000 with the same split, seeds and checkpoint rule; reproduces λ = 0 and 1 exactly (Section 4.4.3, Table 4.4). Uses the functions of `run_comparison.py`. |
| `test_fit_parameter_inputs.py`, `test_fitted_geometry.py` | Tests of the input construction and of the fitted geometry. |
| `replot_profiles.py` | Plots the stored predictions. |

Software used: Python 3.12, PyTorch 2.13.0 (CPU), NumPy 2.3.1, pandas, Matplotlib.

## 03_Report_Figures (Figures 3.1 to 3.5, 4.1 to 4.6 and A.1 to A.6; Tables 4.1 to 4.3)

| File | Purpose |
|---|---|
| `fig_methodology.py` | Schematic Figures 3.1, 3.2, 3.4 and 3.5. |
| `fig_results_updated.py` | Figure 4.1 (median and fitted profiles of three example conditions), Figure 4.2 (fitted profiles of WFR 8 / TS 750 at 0°, 45° and 90°), Figure 4.3 (centroid shift against the cross-sectional area), Figures 4.4 and 4.5 (predicted and fitted 45° profiles with the linear interpolation) and Figure A.6 (training curves). |
| `fig_results_profiles_and_training.py` | Figures A.1 to A.5 (median and fitted profiles of all 39 cases). The prediction and training plots in this file are earlier versions; the report uses `fig_results_updated.py`. |
| `fig_4_9_interpolation_comparison.py` | Figure 4.6 (profile RMSE of the interpolation and both MLP versions per held-out condition). |
| `fig_4_6_geometry.py` | Overview of width, height, centroid and peak position of all fitted profiles (earlier version of Figure 4.2; the values are listed in Table A.2). |
| `interpolation_baseline.py` | Errors of the linear interpolation of the 0° and 90° profiles, reported in Tables 4.1 to 4.3. |

These scripts read the outputs of `review_all_profile_fits.py` and `run_comparison.py`. The folders can be set with the environment variables `PROFILE_DIR` and `RESULTS_DIR`.
