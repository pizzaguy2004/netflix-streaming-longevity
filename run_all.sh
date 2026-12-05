#!/usr/bin/env bash
# Reproduces every table, figure and number in the report.
# Run from the project root:  bash run_all.sh
set -euo pipefail
export MPLBACKEND=Agg

python build_master_dataset.py              # -> data/master_netflix_analysis.csv
python cox_regression_model.py              # -> cox_regression_summary_v2.csv
python cox_regression_model_no_rating.py    # -> cox_regression_summary_no_rating.csv
python km_analysis.py                       # -> figures/, tables/
python summary_statistics.py                # -> dataset_summary_table.png
python eda_weeks_in_top10_plot.py           # -> duration_hist.png
python plot_cox_regression_combined_v2.py   # -> cox_forest_combined_v2.png
python plot_cox_rating_comparison_keep_censored.py  # -> cox_forest_rating_comparison.png
python plot_cox_predicted_survival_v2.py    # -> cox_predicted_survival_v2.png
python report_numbers.py                    # -> tables/report_numbers.txt
echo "Done."