# Two-timescale latent model for urban tree risk from citizen reports

Code and results for the paper

> Cabana, E. A two-timescale latent model for urban tree risk assessment using citizen reports: Evidence from New York and Madrid. *Machine Learning with Applications* (under review).

The model decomposes the citizen reports received by each tree into a chronic tree frailty, a persistent reporting propensity of its zone and a transient zone component, and estimates them with a Poisson–gamma empirical Bayes filter. The repository contains the data preparation, the model, its validation with verified failures in New York, the recovery study with simulated data, the application to Madrid and the management simulator.

The Madrid input files keep the Spanish column names and category labels of their publisher (for example `ESPECIE`, `NBRE_DISTRITO` or `Arbol en mal estado`), and district names are written as in the source.

## Structure

```
README.md               this file
LICENSE                 license of the code
requirements.txt        Python packages and the versions used
run_all.sh              runs every step of the analysis (see "Running")
code/
  paths.py              paths to data/, work/ and results/ (environment variables TREES_DATA, TREES_WORK, TREES_RESULTS)
  risk_set.py           trees at risk at the start of each year in New York (variable RISK_SET = act, full or upd)
  bernoulli.py          exact Bernoulli posterior of tree frailty, used by madrid/bernoulli_madrid.py and new_york/bernoulli_ny.py
  bernoulli_threshold.py  threshold that makes the Poisson and Bernoulli lists of chronic trees coincide
  madrid/               Madrid data preparation, model, persistence, district concentration, technical record, pruning plan
  new_york/             New York data preparation, model, failures, inspections, benchmarks and robustness analyses
  cell_size/            cells of 50, 100 and 200 m and the Jaccard index of the lists of chronic trees
  recovery/             recovery study with simulated data
  simulation/           management simulator calibrated on Madrid, its queues of runs and the summary tables
  figures/              figures of the paper
data/                   raw data, not included (data/README.md explains where to download each file)
results/                outputs used in the paper (see "Results")
figures/                figures of the paper (fig1.png to fig7.png, in paper order)
```

## Requirements

Python 3.11 and the packages in `requirements.txt`, installed with

```
pip install -r requirements.txt
```

The results were obtained with the versions listed there. Newer versions of NumPy, pandas or scikit-learn can change the last digit of some results, for example one tree more or less at the posterior threshold of 0.8.

The intermediate files in `work/` take about 2 GB.

## Data

All data are public except the Madrid technical record. `data/README.md` lists every file, where to download it and where to place it. Only `data/madrid/madrid_districts.json`, the district boundaries used to draw a figure, is included.

## Running

Every step is run with `bash run_all.sh STEP`. Intermediate files are written to `work/` and results to `results/`.

| Step | What it does | Results |
|---|---|---|
| `madrid` | Madrid model, persistence, district concentration, inputs of the simulator, pruning plan and, if the file is present, technical record | `results/original/` |
| `madrid_robustness` | Madrid persistence with January to September in every year, exact Bernoulli likelihood, hyperparameters beyond the grid | `results/madrid/` |
| `madrid_full_year` | Check with the whole of 2023 to 2025 instead of January to September, not reported in the paper | `results/madrid_full_year/` |
| `new_york` | New York data preparation, model, failures, inspections, cell size and models by failure type, with the trees at risk defined by activity | `results/act/` |
| `new_york full` | The same with only the trees active when the data were downloaded | `results/full/` |
| `new_york upd` | The same with the broader definition of the trees at risk of Table S6 | `results/upd/` |
| `new_york_robustness` | Further New York analyses (needs `new_york` first) | `results/act/` |
| `cell_size` | Cell size sensitivity for Madrid and New York (needs `madrid` and `new_york full` first) | `results/original/` |
| `recovery` | Recovery study with simulated data (needs `madrid` first) | `results/original/` |
| `simulation` | Management simulator of the main text | `results/original/` |
| `simulation_robustness` | Simulator with transient zone frailty and with reports that depart from risk (needs `madrid` first) | `results/sim_transient_zone/`, `results/sim_report_scenarios/` |
| `figures` | Figures of the paper | `figures/` |

The main simulation takes several days on one machine, and the other steps are much faster. A typical order is `madrid`, `madrid_robustness`, `new_york`, `new_york_robustness`, `new_york full`, `cell_size`, `recovery`, `simulation`, `simulation_robustness` and `figures`.

The simulator runs one replicate after another and appends each result to its output file as soon as it finishes. If a run is interrupted, running the same step again skips the replicates already done. The queues of runs are the text files in `code/simulation/` (`queue_1.txt`, `queue_2.txt` and the folders `queues_transient_zone/` and `queues_report_scenarios/`), with one line per district, configuration, random seed and policy.

The `figures` step writes `fig1.png` to `fig7.png`, numbered as in the paper. The values shown in the figures are written in `figures_paper.py` and `fig7_chronic_program.py`, and each one comes from the result files listed below.

## Results

`results/` keeps the outputs that the paper reports, so that every number can be checked without running the code.

| Folder | Content |
|---|---|
| `original/` | Madrid model and persistence, district concentration, technical record, recovery study, cell size, simulator calibration and the replicates of the main simulation. The New York files in this folder use only the trees active at download (as `full/`) and are superseded by `act/`. |
| `act/` | New York with the trees at risk defined by activity, as in the paper, and the further New York analyses. |
| `full/`, `upd/` | New York with only the trees active at download and with the broader definition of Table S6. |
| `madrid/` | Madrid persistence with January to September in every year, exact Bernoulli likelihood and hyperparameters. |
| `madrid_full_year/` | Madrid check with whole years. |
| `sim_transient_zone/`, `sim_report_scenarios/` | Replicates and summaries of the two additional simulations. |

## Where each result comes from

Section, table and figure numbers refer to the paper and its supplementary material (SM). Scripts are in `code/` and result files in `results/`.

| Paper | Script | Result file |
|---|---|---|
| Trees at risk and trees with a failure, Table 1 (Sections 3 and 5.2) | `new_york/prep.py`, `new_york/prep_matrices.py`, `risk_set.py`, `new_york/failures_by_report_years.py` | printed output of `prep_matrices.py` and `model_ny.py`, `act/failures_by_report_years_ny.json` |
| Figure 1, persistence in Madrid (Section 5.1) | `madrid/persistence_madrid.py jan_sep` | `madrid/persistence_madrid_jan_sep.json` |
| Persistence in New York, adjusted odds ratios (Section 5.1) | `new_york/analysis_ny.py`, `new_york/persistence_adjusted.py` | `act/results_ny.json`, `act/persistence_adjusted_ny.json` |
| Table 3 and Figure 2 (Section 5.2) | `new_york/failures.py`, `new_york/failures_by_report_years.py` | `act/failures_ny.json`, `act/failures_by_report_years_ny.json` |
| Hyperparameters, ablation, Figure 3 and Table S2 (Section 5.3) | `new_york/model_ny.py` | `act/model_ny.json` |
| Table 4, by failure type (Section 5.3) | `new_york/prep_by_type.py`, `new_york/model_ny.py` with `FAILURE_TYPE=branch` and `whole` | `act/model_ny_branch.json`, `act/model_ny_whole.json` |
| Random forest and hierarchical logistic regression in Table 4, Table S12 (Section 5.3, SM S10) | `new_york/benchmarks.py` | `act/benchmarks_branch.json`, `act/benchmarks_whole.json` |
| All failures pooled and broader trees at risk, Table S6 | `new_york/model_ny.py` in modes `act` and `upd` | `act/model_ny.json`, `upd/model_ny.json` |
| Inspector rating and structural defects (Sections 5.3 and 6) | `new_york/analysis_ny.py`, `new_york/inspector_rating.py` | `act/results_ny.json` |
| Origin of failures detected without a report, Tables S10 and S11 (SM S9) | `new_york/origin_failures.py`, `new_york/origin_failures_symmetric.py`, `new_york/inspection_intensity.py` | `act/origin_failures_all.json`, `act/origin_failures_symmetric_all.json`, `act/inspection_intensity_all.json` |
| Recovery study, Figure 4 and Table S3 (Section 5.4) | `recovery/recovery.py`, `recovery/recovery_table.py` | `original/recovery.json`, `original/table_recovery.csv` |
| Cell size, Table S1 (Section 5.5) | `cell_size/*.py` | Madrid in `original/cell_size.jsonl` and `original/jaccard_cells.jsonl`, New York in `act/cell_size.jsonl` and `act/jaccard_ny.jsonl` |
| Madrid model, Table 5 and chronic trees (Section 5.6) | `madrid/prep_madrid.py`, `madrid/model_madrid.py` | `original/model_madrid.json`, `original/madrid_chronic_trees.csv` (identical in `madrid/`) |
| Figure 5, zone frailty by district (Section 5.6) | `madrid/district_concentration.py` | `original/district_concentration.csv` |
| Technical record, Table 6 (Section 5.6) | `madrid/technical_record.py`, `madrid/technical_record_by_report_type.py` | `original/technical_record.json`, `original/technical_record_by_report_type.json` |
| Simulator calibration (Section 5.7) | `simulation/calibrate_utd.py`, `madrid/analysis_madrid.py` | `original/utd_by_*.csv`, `original/reports_by_species.csv` |
| Figures 6 and 7, Table 7, Tables S4 and S5 (Section 5.7) | `simulation/run_replicates.py`, `simulation/tables_simulation.py`, `simulation/tables_paper.py` | `original/sim_replicates_*.jsonl`, `original/table_pruning.csv`, `original/table_chronic_program.csv`, `original/table_sensitivity_moratalaz.csv` |
| Pruning plan and regression to the mean (Section 5.8) | `madrid/pruning_plan.py` | printed output |
| Hyperparameters beyond the grid, Table S7 (Section 4.2, SM S6) | `new_york/hyper_ny.py`, `new_york/hyper_out_of_sample_ny.py`, `madrid/hyper_madrid.py`, `madrid/hyper_out_of_sample_madrid.py`, `new_york/model_ny.py` with `SUFFIX=_extended_grid` and `SUFFIX=_continuous` | `act/hyper_*.json`, `act/model_ny_*_extended_grid.json`, `act/model_ny_*_continuous.json`, `madrid/hyper_*.json` |
| Simulation with transient zone frailty, Table S8 (SM S7) | `simulation/run_replicates.py` with `simulation/queues_transient_zone/`, `simulation/summary_scenarios.py` | `sim_transient_zone/*.jsonl`, `sim_transient_zone/summary.csv` |
| Exact Bernoulli likelihood, footnote 1 and Table S9 (SM S8) | `bernoulli.py`, `madrid/bernoulli_madrid.py`, `new_york/bernoulli_ny.py`, `bernoulli_threshold.py` | `madrid/bernoulli_madrid.json`, `madrid/bernoulli_threshold_madrid.json`, `act/bernoulli_ny_chronic.json`, `act/bernoulli_threshold_ny.json`, `act/model_ny_*_bernoulli.json` |
| Simulation with reports that depart from risk, Table S13 (Section 5.7, SM S11) | `simulation/sim_report_scenarios.py`, `simulation/run_replicates.py ... scenarios` with `simulation/queues_report_scenarios/`, `simulation/summary_scenarios.py` | `sim_report_scenarios/*.jsonl`, `sim_report_scenarios/summary.csv` |
| Triage of 311 requests (Section 6) | `new_york/triage_311.py` | `act/triage_311.json` |
| Data preprocessing (SM S12) | `new_york/prep.py`, `new_york/failure_orders.py`, `new_york/prep_f2.py`, `new_york/prep_matrices.py`, `risk_set.py`, `madrid/prep_madrid.py` | intermediate files in `work/` |

The simulator results are replicates paired by random seed. Each `.jsonl` file has one line per district, configuration, seed and policy, with the exposure-weighted failures per year. The tables report the change of each policy relative to the budget-balanced fixed cycle (`hybrid_0`), as the mean and standard error over seeds. The policies are `fixed_2_years` (fixed cycle of 24 zones), `hybrid_XX` (fixed cycle with XX% of the budget for spot pruning, `hybrid_0` is the budget-balanced fixed cycle), `greedy_reports` (pruning rescheduled by reports), `chronic_XX` (chronic tree program with XX% of the budget), `chronicbase_XX` (its control) and `oracle` (upper bound). `original/simulator_reproducibility_check.json` compares the recomputed replicates with the original summaries in `original/original_summaries/`.

## Notes

- **Trees at risk in New York.** `risk_set.py` defines the trees at risk at the start of each year. The default, `act`, keeps the trees created before that date that are still active or have an inspection or a work order in that year or later. `full` keeps only the trees active when the data were downloaded, and `upd` adds the removed trees whose record was updated in the prediction year or later.
- **January to September.** In Madrid the model uses reports from January to September of every year, because the 2026 file available when the analysis was run covered up to early October.
- **Madrid technical record.** It was provided by the City Council and is not public, so only aggregated results derived from it are included.
- **311 requests.** `new_york/triage_311.py` downloads the 311 requests from NYC Open Data when it runs. The city keeps updating the resolution of past requests, so a later run can give slightly different counts from those in `act/triage_311.json`.

## License

The code is released under the MIT License (see `LICENSE`). The data belong to their publishers and are subject to their own terms of use.

## Citation

If you use this code, please cite the paper above. The archived version of this repository has the DOI given in the Data availability statement of the paper.
