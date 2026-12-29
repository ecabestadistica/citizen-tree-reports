#!/usr/bin/env bash
# Runs the analyses of the paper in order. Usage:
#   bash run_all.sh STEP [MODE]
# Steps (see README.md for what each one produces):
#   madrid               Madrid model, persistence, districts, simulator inputs, pruning plan, technical record   -> results/original
#   madrid_robustness    Madrid persistence with January to September in every year, exact Bernoulli likelihood
#                        and hyperparameters beyond the grid                                                       -> results/madrid
#   madrid_full_year     check with whole years 2023 to 2025 (not reported in the paper)                          -> results/madrid_full_year
#   new_york [MODE]      New York pipeline with the trees at risk of MODE: act (default, the paper), full
#                        (only the trees active at download) or upd (sensitivity of Table S6)                     -> results/MODE
#   new_york_robustness  further New York analyses (needs new_york act)                                           -> results/act
#   cell_size            cell size sensitivity for Madrid and New York (needs madrid and new_york full)           -> results/original
#   recovery             recovery study with simulated data (needs madrid)                                        -> results/original
#   simulation           management simulator of the main text, several days on one machine                       -> results/original
#   simulation_robustness simulator with transient zone frailty and with reports that depart from risk            -> results/sim_transient_zone, results/sim_report_scenarios
#   figures              figures of the paper                                                                      -> figures/
# The Madrid technical record is not public, so the technical record scripts only run if
# data/madrid/ARBOLADO_DETALLE_12_1_26.xlsx is present. new_york/triage_311.py queries the public 311 API of NYC Open Data.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/code"
PY=${PYTHON:-python3}
export TREES_DATA="${TREES_DATA:-$ROOT/data}"
HYPER_NY=8,8,1,0.6          # hyperparameters selected in New York (Section 5.3)
step=${1:?step}; mode=${2:-act}

base()   { export TREES_WORK="$ROOT/work" TREES_RESULTS="$ROOT/results/original"; mkdir -p "$TREES_RESULTS"; }
ny_env() { export RISK_SET=$1 TREES_WORK="$ROOT/work/$1" TREES_RESULTS="$ROOT/results/$1"; mkdir -p "$TREES_RESULTS"; }

madrid() {
  base
  $PY madrid/prep_madrid.py
  $PY cell_size/cells_madrid.py
  $PY madrid/model_madrid.py
  $PY madrid/persistence_madrid.py
  $PY madrid/district_concentration.py
  $PY madrid/analysis_madrid.py
  $PY madrid/pruning_plan.py
  if [ -f "$TREES_DATA/madrid/ARBOLADO_DETALLE_12_1_26.xlsx" ]; then
    $PY madrid/technical_record_pkl.py; $PY madrid/technical_record.py; $PY madrid/technical_record_by_report_type.py
  fi
}
madrid_robustness() {
  export TREES_WORK="$ROOT/work" TREES_RESULTS="$ROOT/results/madrid"; mkdir -p "$TREES_RESULTS"
  $PY madrid/prep_madrid.py
  $PY madrid/model_madrid.py
  $PY madrid/persistence_madrid.py jan_sep           # Figure 1
  $PY madrid/bernoulli_madrid.py                     # exact Bernoulli likelihood (Table S9)
  CITY=madrid $PY bernoulli_threshold.py
  $PY madrid/hyper_madrid.py                         # hyperparameters beyond the grid (Table S7)
  $PY madrid/hyper_out_of_sample_madrid.py
}
madrid_full_year() {
  export TREES_WORK="$ROOT/work/madrid_full_year" TREES_RESULTS="$ROOT/results/madrid_full_year"; mkdir -p "$TREES_RESULTS"
  FULL_YEAR=1 $PY madrid/prep_madrid.py
  $PY madrid/model_madrid.py
}
new_york() {
  ny_env "$mode"
  $PY new_york/prep.py
  $PY new_york/failure_orders.py
  $PY new_york/prep_f2.py
  $PY new_york/prep_matrices.py
  $PY cell_size/cells_ny.py
  $PY new_york/model_ny.py
  $PY new_york/analysis_ny.py
  $PY new_york/persistence_adjusted.py
  $PY new_york/failures.py
  $PY new_york/failures_by_report_years.py
  rm -f "$TREES_RESULTS/cell_size.jsonl"
  for s in 50 100 200; do $PY cell_size/cell_size_ny.py $s; done
  NY_ONLY=1 $PY cell_size/jaccard.py
  $PY new_york/prep_by_type.py
  for T in branch whole; do FAILURE_TYPE=$T $PY new_york/model_ny.py; done   # Table 4 by failure type
}
new_york_robustness() {
  ny_env act
  for T in branch whole; do FAILURE_TYPE=$T HYPER=$HYPER_NY $PY new_york/benchmarks.py; done      # random forest, hierarchical model, intervals
  FAILURE_TYPE=all HYPER=$HYPER_NY $PY new_york/origin_failures.py
  FAILURE_TYPE=all HYPER=$HYPER_NY $PY new_york/origin_failures_symmetric.py
  FAILURE_TYPE=all HYPER=$HYPER_NY $PY new_york/inspection_intensity.py
  $PY new_york/triage_311.py
  for T in branch whole; do FAILURE_TYPE=$T SUFFIX=_bernoulli HYPER=$HYPER_NY $PY new_york/bernoulli_ny.py; done
  CITY=ny $PY bernoulli_threshold.py
  $PY new_york/hyper_ny.py
  $PY new_york/hyper_out_of_sample_ny.py
  for T in branch whole all; do
    FAILURE_TYPE=$T SUFFIX=_extended_grid HYPER=8,32,1,0.9        $PY new_york/model_ny.py
    FAILURE_TYPE=$T SUFFIX=_continuous    HYPER=4.293,1e9,0.889,0 $PY new_york/model_ny.py
  done
  $PY new_york/inspector_rating.py                                                                     # inspector risk rating
}
cell_size() {
  base
  export RISK_SET=full TREES_WORK_NY="$ROOT/work/full/ny"   # New York with the trees active at download, as in results/full
  rm -f "$TREES_RESULTS/cell_size.jsonl"
  for s in 50 100 200; do $PY cell_size/cell_size_madrid.py $s; done
  for s in 50 100 200; do $PY cell_size/cell_size_ny.py $s; done
  $PY cell_size/jaccard.py
}
recovery() {
  base
  $PY recovery/recovery.py
  $PY recovery/recovery_table.py
}
simulation() {
  base
  $PY simulation/calibrate_utd.py
  $PY simulation/run_replicates.py simulation/queue_1.txt "$TREES_RESULTS/sim_replicates_1.jsonl"
  $PY simulation/run_replicates.py simulation/queue_2.txt "$TREES_RESULTS/sim_replicates_2.jsonl"
  $PY simulation/tables_simulation.py
  $PY simulation/tables_paper.py
}
simulation_robustness() {
  base   # the simulator reads reports_by_species.csv from results/original
  mkdir -p "$ROOT/results/sim_transient_zone" "$ROOT/results/sim_report_scenarios"
  for q in simulation/queues_transient_zone/*.txt; do
    $PY simulation/run_replicates.py "$q" "$ROOT/results/sim_transient_zone/$(basename "$q" .txt).jsonl"
  done
  for q in simulation/queues_report_scenarios/*.txt; do
    $PY simulation/run_replicates.py "$q" "$ROOT/results/sim_report_scenarios/$(basename "$q" .txt).jsonl" scenarios
  done
  TREES_RESULTS="$ROOT/results" $PY simulation/summary_scenarios.py
}
figures() {
  base
  mkdir -p "$ROOT/figures"
  $PY figures/figures_paper.py "$ROOT/figures"
  $PY figures/fig7_chronic_program.py "$ROOT/figures/fig7.png"
}

$step
