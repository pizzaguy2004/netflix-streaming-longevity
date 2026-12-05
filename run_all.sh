#!/usr/bin/env bash
# Reproduces every table, figure and number in the report.
# Run from the project root:  bash run_all.sh
set -euo pipefail
export MPLBACKEND=Agg

python3 build_master_dataset.py              
python3 cox_regression_model.py             
python3 cox_regression_model_no_rating.py  
mkdir -p tables
python3 km_analysis.py | tee tables/km_results.txt 
python3 summary_statistics.py               
python3 eda_weeks_in_top10_plot.py          
python3 plot_cox_regression_combined_v2.py 
python3 plot_cox_rating_comparison_keep_censored.py 
python3 plot_cox_predicted_survival_v2.py 
python3 report_numbers.py                    # -> tables/report_numbers.txt
echo "Done."
