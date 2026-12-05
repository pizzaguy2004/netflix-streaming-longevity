# Netflix Top 10 Longevity (STA 160 Final Project)

Which show features (genre, original language, TMDB rating, season-1 episode count,
release timing) are associated with how long a TV show stays in the Netflix Global Top 10?
Methods: Kaplan-Meier curves, log-rank tests, Cox proportional hazards regression.

## Reproduce everything
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run_all.sh
```
`run_all.sh` rebuilds the dataset and regenerates every figure/table in the report.
No API key is needed: TMDB metadata is already saved in `data/`
(`fetch_tmdb_metadata.py` is only for refreshing it).

## Where each report result comes from
| Report item | Script | Output |
|---|---|---|
| Sample accounting, correlations, release-month test, Schoenfeld count, dedup sensitivity | `report_numbers.py` | `tables/report_numbers.txt` |
| Summary table, duration histogram | `summary_statistics.py`, `eda_weeks_in_top10_plot.py` | `dataset_summary_table.png`, `duration_hist.png` |
| English vs. Korean KM + log-rank/Wilcoxon, genre log-rank (Bonferroni), drift check | `km_analysis.py` | `km_*.png`, `tables/km_results.txt` |
| Cox model (with rating) | `cox_regression_model.py` | `cox_regression_summary_v2.csv` |
| Cox model (without rating) | `cox_regression_model_no_rating.py` | `cox_regression_summary_no_rating.csv` |
| Forest plots, predicted survival curves | `plot_cox_*.py` | `cox_forest_*.png`, `cox_predicted_survival_v2.png` |

## Data and definitions
- `data/all-weeks-global.tsv`: Netflix Top 10 weekly global data
- `data/netflix_tmdb_metadata.csv`, `data/netflix_tmdb_season_metadata.csv`: TMDB metadata (genre, language, rating, release date, season-1 episodes).
- `data/master_netflix_analysis.csv`: built by `build_master_dataset.py` (1,220 matched TV titles).
- **Outcome**: elapsed weeks from a show's first Top 10 appearance to the end of its first run.
  A run ends after a gap of at least 3 consecutive weeks off the chart (i.e., consecutive
  appearances at least 4 weeks apart). Shows still charting at the data cutoff (2026-10-18)
  are right-censored.

## Project Overview
This project analyzes the key factors driving the chart longevity of TV shows on Netflix. By combining historical weekly global chart data from Netflix with external metadata from The Movie Database (TMDB) and IMDb, we apply exploratory data analysis, survival analysis, and statistical regression to quantify how content characteristics (such as genre, runtime, episode count, and season count) and audience ratings influence how long a show remains in the Global Top 10.

## Research Questions
* **Question 1:** Which content features (e.g., genre tag, episode count, season count) and audience feedback signals (e.g., rating score, review volume) most significantly influence how many weeks a TV show remains in the Netflix Global Top 10?

## Project Goals
* **Model Retention:** Apply statistical modeling and survival analysis (Kaplan-Meier estimates, Cox Proportional Hazards) to evaluate show decay off weekly charts over time.
* **Identify Key Predictors:** Measure the marginal impact of structural attributes (genre, episode count, season count) and audience feedback (ratings, review volume) on chart duration.
* **Data Integration:** Maintain an automated, reproducible data pipeline merging weekly streaming performance with API and bulk metadata.

---

## File & Directory Reference

### Python Code Scripts
* **`fetch_tmdb_metadata.py`** 
    Downloads the official Netflix TSV dataset (if not present) and queries the TMDB REST API to extract metadata (genres, episode/season counts, ratings, original language) for all unique TV titles.
* **`build_master_dataset.py`** 
    Aggregates weekly records from `all-weeks-global.tsv` to calculate each show's first-run elapsed chart duration (`Y = duration_weeks`), using a four-week absence to define a confirmed exit and censoring runs still in progress at the dataset end. It merges this outcome with TMDB metadata (`X`) and exports `master_netflix_analysis.csv`.
* **`eda_presentation1.py`**  
    Computes summary statistics ($N$, mean, standard deviation, min/max) and exports high-resolution figures into the `plots/` directory for presentation slides.
* **`cox_regression_model.py`**
    Run Cox Regression model on Master data. This will give p-values for significant features and create a cox plot to visualize the significance of variables. This model measures the probability of a show with a specific set of features making it past the first, second, third, ... week after it make it into the top 10.

---

### Data Files (`data/`)
* **`data/all-weeks-global.tsv`**  
  * Official Netflix Top 10 portal (`top10.netflix.com`).  
  * **Description:** Raw tab-separated dataset containing weekly historical performance records (weekly rank, cumulative weeks in Top 10, weekly hours viewed) for all global Netflix titles.
* **`data/netflix_tmdb_metadata.csv`**  
  * Generated by `fetch_tmdb_metadata.py` via TMDB API (`api.themoviedb.org`).  
  * **Description:** Extracted show-level features including vote average, vote count, total episodes, total seasons, primary language, and genre tags.
* **`data/master_netflix_analysis.csv`**  
  * Generated by `build_master_dataset.py`.  
  * **Description:** The finalized master modeling dataset containing 1,220 unique TV shows with matched outcomes ($Y$) and predictor features ($X$).
* **`data/title.basics.tsv`**  
  * **Source:** IMDb Non-Commercial Datasets (`datasets.imdbws.com`).  
  * **Description:** Raw IMDb bulk dataset containing title metadata (genres, start/end year, runtime minutes).
* **`data/title.episode.tsv`**  
  * **Source:** IMDb Non-Commercial Datasets (`datasets.imdbws.com`).  
  * **Description:** Raw IMDb bulk dataset mapping parent series IDs to individual episode season numbers and episode numbers.
* **`data/title.ratings.tsv`**

### Previous Literature
* Patterns and Dynamics of Netflix Show Popularity
    * https://arxiv.org/pdf/2507.01620
    * Focuses on determining if the top-ranked shows in one country can predict the top-ranked shows in other countries. Concludes viewing patterns are based on popularity strength and regional proximity.
* (Un)predictability of Netflix Top 10 Viewership
    * https://www.academia.edu/117612999/_Un_Predictability_of_Netflix_s_Top_10_Viewership 
*https://www.researchgate.net/publication/392270618_Predictive_Analysis_of_Streaming_Content_Demand_Across_Global_Regions_Using_Aggregated_Ranking_Data

*Prediciting success of a show: https://pmc.ncbi.nlm.nih.gov/articles/PMC6874063/

* Deconstructing global streaming audiences using Netflix top 10
    * https://www.tandfonline.com/doi/full/10.1080/10714421.2024.2442207#d1e590
    * This is the most academic and peer reviewed source, but I'm also struggling to understand what it means, so I will have to do that before putting it on the slides and connecting it to our project. 
