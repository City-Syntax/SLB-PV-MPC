# SLB-PV-MPC: Degradation-Aware Optimization for Second-Life Batteries
This repository contains a first-of-its-kind simulation framework for integrating Second-Life Batteries (SLBs) into photovoltaic-integrated buildings. The project optimizes building energy systems by balancing electricity price arbitrage with long-term battery health. The core objective is to minimize building electricity costs under day-ahead pricing while explicitly managing the accelerated degradation of retired electric vehicle (EV) batteries.

## Project Overview
As the volume of retired EV batteries surges, SLBs offer a lower-cost alternative to new lithium-ion batteries for stationary storage. However, their performance is characterized by higher uncertainty and reduced state-of-health (SOH). This project implements a **degradation-aware day-ahead MPC (DA-MPC)** strategy—referred to in code and filenames as **R-DA-MPC** (Rolling Day-Ahead MPC)—that treats battery degradation as a finite "cycling budget". By balancing electricity price arbitrage with an equivalent full-cycle (EFC) allocation mechanism, the framework ensures the battery achieves its 5-year intended service life while maximizing economic returns.

## Naming: DA-MPC vs R-DA-MPC
The proposed controller is called **DA-MPC** (*degradation-aware MPC*) in the accompanying papers. The repository retains the earlier development name **R-DA-MPC** in notebook titles, Python modules, and CSV filenames (e.g. `R-DA-MPC_final_v2.ipynb`, `Operation_Comparison_Result/R-DA-MPC#1.csv`). They refer to the **same strategy**. In [visualization_02_benchmark_comparison.ipynb](visualization_02_benchmark_comparison.ipynb), results loaded from `R-DA-MPC#*.csv` are relabelled to **DA-MPC** for plots and tables so that figure legends match the paper.

## Key Features
1. Physics-Based SLB Modeling
- Equivalent Circuit Model (ECM): Uses an R–2RC structure parameterized with experimental data from retired 18650 cells.
- Degradation-Aware: Captures both SOC and SOH-dependent behavior, specifically modeling how power capability declines as internal resistance grows.
- Dynamic Power Limits: Derives physically realistic charge/discharge constraints to prevent overcharge and excessive stress

2. Degradation-Aware Day-Ahead MPC (DA-MPC / R-DA-MPC)
- Optimization Logic: Solves a daily optimization problem to decide when to charge (low-price/PV surplus) and discharge (high-price/peak demand).
- EFC Budgeting: Features a bisection search for an "ageing weight" ($\lambda$) that ensures daily battery usage aligns with its remaining lifetime.
- Receding Horizon: Continuously adapts to updated forecasts and actual battery states to close the feedback loop.

3. Energy Flow Forecasting
- Transformer Models: Utilizes two independent Transformer-based neural networks to predict building demand and PV generation.
- Rolling Training: Employs a sliding-window strategy (using the most recent 3 weeks of data) to maintain forecast accuracy across seasonal shifts.

## Case Study Performance
The framework was validated using a 5-year dataset from a German industrial facility.
- Economic Viability: Achieved 10.1% lifecycle cost savings, outperforming rule-based strategies which stayed below 2%.
- Payback Potential: Under favorable conditions (SLBs 80% cheaper than new batteries), investment recovery is feasible within a 5-year lifecycle even with 20% market friction.
- Arbitrage Drivers: Results indicate that electricity price spread is the dominant factor for performance, whereas PV surplus has a more limited impact on buildings with high existing self-consumption.

## Research Significance
This framework bridges the gap between theoretical optimization and practical operation. It demonstrates that with degradation-aware control, retired EV batteries can be transformed into a viable, cost-effective energy storage solution for modern sustainable buildings.

## Repository Structure
The repository is organized so that each stage of the simulation pipeline is encapsulated by a notebook (the visualization stage by three), supported by reusable Python modules and folders that hold inputs, intermediate artifacts, and final results.

- Core notebooks (pipeline entry points, run in this order):
  - [data_cleaning.ipynb](data_cleaning.ipynb)
  - [prediction_generation.ipynb](prediction_generation.ipynb)
  - [Cell_Model_Generation.ipynb](Cell_Model_Generation.ipynb)
  - [rule_based_control_run_final.ipynb](rule_based_control_run_final.ipynb)
  - [theoretical_limit_final.ipynb](theoretical_limit_final.ipynb)
  - [R-DA-MPC_final_v2.ipynb](R-DA-MPC_final_v2.ipynb) — simulates **DA-MPC** (paper name), the conventional-MPC benchmark, and the restricted-SOC study
- Analysis notebooks (data-driven figures, split by paper section):
  - [visualization_01_methodology.ipynb](visualization_01_methodology.ipynb) — methodology figures (Fig. 1–4)
  - [visualization_02_benchmark_comparison.ipynb](visualization_02_benchmark_comparison.ipynb) — result figures: benchmark comparison (Fig. 7–13)
  - [visualization_03_sensitivity_analysis.ipynb](visualization_03_sensitivity_analysis.ipynb) — result figures: sensitivity analysis (Fig. 14–16 in `Plots/`)
  - Each of the three runs on its own: the shared setup cells (imports and theme, dataset construction, `calculate_5years_saving_percentage`) are duplicated verbatim at the top of the notebook that needs them.
- Utility: [strip_notebook_outputs.py](strip_notebook_outputs.py) — removes stored notebook outputs before committing; see [Notebook outputs in Git](#notebook-outputs-in-git).
- Supporting Python modules (called from the notebooks): [cell_slb.py](cell_slb.py), [pack_slb.py](pack_slb.py), [battery_system_slb.py](battery_system_slb.py), [control_rule_based_slb.py](control_rule_based_slb.py), [control_rule_based_cost_slb.py](control_rule_based_cost_slb.py), [prediction_main.py](prediction_main.py), [theo_dp_core_v2.py](theo_dp_core_v2.py), [theoratical_limit_calculation.py](theoratical_limit_calculation.py), [run_search_then_apply_rolling_v2.py](run_search_then_apply_rolling_v2.py), [plot_config.py](plot_config.py).
- Data and parameters:
  - `DATASET/` - raw inputs (building electricity load, weather, multi-year day-ahead electricity prices).
  - `Processed_Dataset/` - cleaned and resampled data produced by `data_cleaning.ipynb`.
  - `Prediction_Result/` - day-ahead demand and PV forecasts produced by `prediction_generation.ipynb`.
  - `battery_model_params_20260214/` - precomputed SLB cell-model lookup tables produced by `Cell_Model_Generation.ipynb`.
  - [SLB_para.xlsx](SLB_para.xlsx) - experimentally identified parameters for the retired 18650 cell.
- Simulation outputs:
  - `Operation_Comparison_Result/` - hourly operation logs for RBC (`RBC#*.csv`), RBC/A (`RBC-A#*.csv`), conventional MPC (`MPC#1.csv`), theoretical limit (`TL#*.csv`) and the proposed DA-MPC (`R-DA-MPC#1.csv`), plus per-day calibration logs under `Operation_Comparison_Result/R-DA-MPC_log/`.
  - `Restricted_SOC_Result/` - DA-MPC runs for five SOC operating windows (`DA-MPC#1.csv` … `DA-MPC#5.csv`) together with their calibration logs under `Restricted_SOC_Result/log/`; used for the SOC-range sensitivity figure.
  - `Past_Weeks_Result/`, `Recalibration_Day_Gap_Result/`, `Prediction_Accuracy_Result/` - sensitivity analysis outputs from `R-DA-MPC_final_v2.ipynb`.
  - `Plots/` - exported paper figures (PDF and SVG) and the schematic slides (PPTX); see [Figure numbering](#figure-numbering-repository-vs-paper) below.
- Summary tables exported for the paper: [arbitrage_performance_summary_table.xlsx](arbitrage_performance_summary_table.xlsx), [Table 3 data.xlsx](Table%203%20data.xlsx), [five_year_arbitrage_performance_summary_df.csv](five_year_arbitrage_performance_summary_df.csv).

## Installation
The code is developed and tested with Python **3.11** (all notebooks were executed with the `rl_env2` Conda environment). A CUDA-capable GPU is recommended for the Transformer-based forecasting in `prediction_generation.ipynb`, but the rest of the pipeline runs on CPU.

```bash
git clone <this-repository-url>
cd SLB-PV-MPC
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
pip install -r requirements.txt
```

With Conda, the equivalent is `conda create -n slb python=3.11`, `conda activate slb`, then `pip install -r requirements.txt`.

Notes on PyTorch:
- [requirements.txt](requirements.txt) pins `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118`, and `torchaudio==2.7.1+cu118`, which are CUDA 11.8 wheels.
- If you do not have CUDA 11.8 (for example, you are CPU-only or use a different CUDA version), install a matching PyTorch build from the official PyTorch index first, then run `pip install -r requirements.txt` (the matching torch package will already be satisfied).

Once dependencies are installed, launch Jupyter from the repository root:

```bash
jupyter lab
# or
jupyter notebook
```

## Usage Workflow
The simulation pipeline is split into seven stages. Stages 1–6 each correspond to a single notebook, while stage 7 (analysis and visualization) is split into three notebooks, one per paper section. Running them in this order reproduces every result reported in the paper. The inputs and outputs of every stage are written into the folders listed under "Repository Structure", so each stage can find what the previous stage produced.

**Important note on exporting results**: throughout this repository, the lines that save CSV files and export figures (PDF/SVG) are commented out by default. If you want to write outputs to disk, you must uncomment the corresponding save/export lines in the notebooks you run.

1. Data cleaning - [data_cleaning.ipynb](data_cleaning.ipynb)
   - Purpose: clean and resample the case-study load and weather data, and consolidate the multi-year day-ahead electricity prices into a single time series.
   - Inputs: `DATASET/electricity_P.csv`, `DATASET/weather.csv`, `DATASET/Day_Ahead_Price2020.csv` ... `DATASET/Day_Ahead_Price2025.csv`.
   - Outputs: `Processed_Dataset/3.5year_elec_df_1h_2.csv`, `Processed_Dataset/3.5year_weather_df_1h_2.csv`, `Processed_Dataset/price_df.csv`.

2. Forecast generation - [prediction_generation.ipynb](prediction_generation.ipynb)
   - Purpose: train the two Transformer models (building demand and PV generation) with a 3-week rolling window and emit the day-ahead forecasts that feed the DA-MPC controller.
   - Inputs: cleaned data in `Processed_Dataset/`. Uses [prediction_main.py](prediction_main.py) for model definition and training utilities.
   - Outputs: `Prediction_Result/pred_result_df_2.csv`, `Prediction_Result/pred_performance_demand_df_2.csv`, `Prediction_Result/pred_performance_pv_df_2.csv`.

3. SLB cell-model precomputation - [Cell_Model_Generation.ipynb](Cell_Model_Generation.ipynb)
   - Purpose: precompute the SLB cell ECM and degradation lookup tables for several SOC operating windows so that every operation-time simulation can evaluate cell behavior with table lookups instead of solving the ECM online.
   - Inputs: [SLB_para.xlsx](SLB_para.xlsx). Uses [cell_slb.py](cell_slb.py), [pack_slb.py](pack_slb.py), and [battery_system_slb.py](battery_system_slb.py).
   - Outputs: per-window subfolders under `battery_model_params_20260214/` (e.g., `1_hour_0.0_1.0/`, `1_hour_0.1_0.9/`, ...).

4. Lower benchmarks - [rule_based_control_run_final.ipynb](rule_based_control_run_final.ipynb)
   - Purpose: simulate the rule-based controller (RBC) and the cost-aware variant (RBC/A) used as lower benchmarks.
   - Inputs: `Processed_Dataset/`, `battery_model_params_20260214/`. Uses [control_rule_based_slb.py](control_rule_based_slb.py) and [control_rule_based_cost_slb.py](control_rule_based_cost_slb.py).
   - Outputs: `Operation_Comparison_Result/RBC#*.csv` and `Operation_Comparison_Result/RBC-A#*.csv`.

5. Upper benchmark - [theoretical_limit_final.ipynb](theoretical_limit_final.ipynb)
   - Purpose: compute the theoretical upper bound on lifecycle savings via dynamic programming with perfect foresight.
   - Inputs: `Processed_Dataset/`, `battery_model_params_20260214/`. Uses [theo_dp_core_v2.py](theo_dp_core_v2.py) and [theoratical_limit_calculation.py](theoratical_limit_calculation.py).
   - Outputs: `Operation_Comparison_Result/TL#*.csv` (e.g., `TL#1@46%.csv`, `TL#1@80%.csv`).

6. Proposed strategy, benchmarks and sensitivity runs - [R-DA-MPC_final_v2.ipynb](R-DA-MPC_final_v2.ipynb)
   - Purpose: simulate the proposed **DA-MPC** strategy (R-DA-MPC in filenames), the conventional-MPC benchmark, the restricted-SOC study, and all sensitivity studies (past-weeks window, recalibration day gap, prediction accuracy, market friction).
   - Inputs: `Processed_Dataset/`, `Prediction_Result/`, `battery_model_params_20260214/`. Uses [run_search_then_apply_rolling_v2.py](run_search_then_apply_rolling_v2.py) for the bisection search of the ageing weight and the receding-horizon application.
   - Outputs:
     - Main run: `Operation_Comparison_Result/R-DA-MPC#*.csv` plus per-day calibration logs in `Operation_Comparison_Result/R-DA-MPC_log/`.
     - Conventional-MPC benchmark: `Operation_Comparison_Result/MPC#1.csv`.
     - Restricted SOC study: `Restricted_SOC_Result/DA-MPC#*.csv` and `Restricted_SOC_Result/log/`.
     - Sensitivity studies: `Past_Weeks_Result/`, `Recalibration_Day_Gap_Result/`, `Prediction_Accuracy_Result/`.

7. Analysis and visualization - three notebooks, one per paper section
   - Purpose: aggregate the CSVs written in steps 1–6, compute the headline metrics (lifecycle savings, EFC usage, payback, arbitrage breakdown, sensitivities) and render every **data-driven** figure.
   - Inputs (all three): `Processed_Dataset/`, `Prediction_Result/`, `Operation_Comparison_Result/`, `Past_Weeks_Result/`, `Recalibration_Day_Gap_Result/`, `Prediction_Accuracy_Result/`, `Restricted_SOC_Result/`. They share the styling from [plot_config.py](plot_config.py), and load `R-DA-MPC#*.csv` only in order to display it as **DA-MPC**.
   - 7a. [visualization_01_methodology.ipynb](visualization_01_methodology.ipynb) — methodology panels: 3-year energy flow (Fig. 1a), day-ahead price time series (flowchart inset), German price statistics (Fig. 2), SLB degradation curve (Fig. 3) and dynamic power limits (Fig. 4).
   - 7b. [visualization_02_benchmark_comparison.ipynb](visualization_02_benchmark_comparison.ipynb) — benchmark results: lifecycle saving comparison (Fig. 7), grid and battery power profiles (Fig. 8), SOC and EFC trajectories (Fig. 9), annual savings (Fig. 10), arbitrage detail (Fig. 11), SOC during top/bottom price hours (Fig. 12) and battery power in a high-price period (Fig. 13).
   - 7c. [visualization_03_sensitivity_analysis.ipynb](visualization_03_sensitivity_analysis.ipynb) — sensitivities to the calibration window and recalibration gap (Fig. 14), to prediction accuracy and market friction (Fig. 15) and to the SOC operating range (Fig. 16 in `Plots/`).
   - Outputs: uncomment the `fig.write_image(...)` line of a plotting cell to export that figure into `Plots/`; see [Figures generated by the analysis notebooks](#figures-generated-by-the-analysis-notebooks).

## Reproducing Paper Figures

### Quick path (figures only)
If `Processed_Dataset/`, `Prediction_Result/`, `Operation_Comparison_Result/`, `Restricted_SOC_Result/` and the three sensitivity folders are already populated (for example from a previous full pipeline run, or from the results bundled with this repository), you can reproduce all analysis plots and tables without re-simulating any controller. Run the three analysis notebooks end to end:

1. [visualization_01_methodology.ipynb](visualization_01_methodology.ipynb)
2. [visualization_02_benchmark_comparison.ipynb](visualization_02_benchmark_comparison.ipynb)
3. [visualization_03_sensitivity_analysis.ipynb](visualization_03_sensitivity_analysis.ipynb)

They are independent of one another, so any single one can be run on its own. Uncomment the relevant `write_image` / export lines to save PDF and SVG files into `Plots/`.

### Full path (simulation + figures)
Run the notebooks in the order listed under "Usage Workflow" (steps 1 through 6), then execute the three analysis notebooks as above.

### Figure numbering: repository vs paper
Exported filenames in `Plots/` use the prefix `FIG{n}`, where **n = (paper figure number) − 1**:

| File in `Plots/` | Paper figure |
|------------------|--------------|
| `FIG0-...` | Figure 1 |
| `FIG1-...` | Figure 2 |
| `FIG2-...` | Figure 3 |
| … | … |
| `FIG15-...` | Figure 16 |
| `FIG16-...` | Figure 17 |

Examples: `FIG2-electricity_price_in_Germany.*` → **Figure 3** in the paper; `FIG9-SOC_EFC.*` → **Figure 10**.

**Schematic / layout figures** (not generated by Plotly code in the notebook) are stored as `.pptx` in `Plots/` and follow the same offset, e.g. `FIG1-flowchart_of_the_study.pptx` (paper Figure 2), `FIG5-schematic_of_RBC_RBCA.pptx`, `FIG6-schematic_of_R-DA-MPC.pptx` (DA-MPC schematic; filename still uses R-DA-MPC). Panel layouts for multi-part figures (e.g. Figure 1 in PowerPoint with embedded Fig. 1a plots) are assembled manually in PowerPoint from notebook exports where noted in the notebook comments.

### Figures generated by the analysis notebooks

Each figure below is exported as both `.pdf` and `.svg` when the corresponding `write_image` line is uncommented. The right-hand column repeats the figure label written in the comment above the plotting cell.

| Exported file in `Plots/` | Notebook | Label in the code |
|---|---|---|
| `Flowchart-3-year-energy-flow.svg` | `visualization_01` | Fig. 1a (3-year energy flow) |
| `Flowchart-electricity_price_plot_overall.svg` | `visualization_01` | Fig. 1 (price panel) |
| `FIG2-electricity_price_in_Germany.*` | `visualization_01` | Fig. 2 |
| `FIG3-degradation_curve_of_SLB_cell_1.*` | `visualization_01` | Fig. 3 |
| `FIG4-dynamic_power_limits_of_SLB_energy_storage_system.*` | `visualization_01` | Fig. 4 |
| `FIG7-comparison_of_lifecycle_cost-saving_percentage.*` | `visualization_02` | Fig. 7 |
| `FIG8-grid_and_battery_power_profiles.*` | `visualization_02` | Fig. 8 |
| `FIG9-SOC_EFC.*` | `visualization_02` | Fig. 9 |
| `FIG10-annual_comparison_of_absolute_and_relative_savings.*` | `visualization_02` | Fig. 10 |
| `FIG11-detailed_arbitrage_performance_comparison_benchmark.*` | `visualization_02` | Fig. 11 |
| `FIG12-SOC_distribution_top_bottom_price_hours.*` | `visualization_02` | Fig. 12 |
| `FIG13-Battery_Power_2022_High_Price_Period.*` | `visualization_02` | Fig. 13 |
| `FIG14-Sensitivity_Past_Weeks_and_Recalibration_Day_Gap.*` | `visualization_03` | Fig. 14 |
| `FIG15-Prediction_Accuracy_and_Market_Friction.*` | `visualization_03` | Fig. 15 |
| `FIG16-SOC_Range_Sensitivity.*` | `visualization_03` | Fig. 17 in the cell comment |

`visualization_02` also contains variants of Figs. 8, 9 and 11 that were used while the layouts were being refined; the last version in each group is the one exported to `Plots/`.

## Notebook outputs in Git
To keep the repository small, every notebook is committed **without stored outputs** (a full pipeline run produces on the order of 100 MB of interactive Plotly output, which Git would keep in every future revision). Figures are regenerated by re-running the notebook, and the paper figures are kept as PDF/SVG in `Plots/`.

Before committing changes to a notebook, strip its outputs with [strip_notebook_outputs.py](strip_notebook_outputs.py):

```bash
python strip_notebook_outputs.py --check     # report what would change, modify nothing
python strip_notebook_outputs.py             # strip every *.ipynb below the current directory
python strip_notebook_outputs.py my.ipynb    # strip one specific notebook
python strip_notebook_outputs.py --keep-count my.ipynb   # keep execution_count
```

The script only clears the `outputs` of code cells (and, unless `--keep-count` is given, the `execution_count`). Code, markdown, cell ids and notebook metadata are left untouched, and notebooks that already have no output are left byte-identical, so it is safe to run repeatedly.

## Citation

The core contribution of this repository is a **degradation-aware control strategy for second-life
batteries (SLBs) in building energy systems**: the controller allocates a finite equivalent-full-cycle
(EFC) budget over the battery lifetime while performing day-ahead price arbitrage, and it is
benchmarked against rule-based controllers, a conventional MPC and perfect-foresight limits.

**Conference paper (available now).** A compact version of this work was presented at ASIM2026;
please cite it for the time being:

> DOI: [10.26868/30805880.2026.119](https://doi.org/10.26868/30805880.2026.119)

**Journal paper (in press).** A journal article presenting the full framework is currently in press.
This section will be replaced by the complete reference — authors, title, venue, volume and DOI —
as soon as it is published.

## License
This project is released under the terms of the [LICENSE](LICENSE) file included in the repository.
