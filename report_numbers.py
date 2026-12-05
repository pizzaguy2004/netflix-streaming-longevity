"""This fil reproduces every number quoted in the report that is not printed by the
model/plot scripts (sample accounting, correlations, release-month test, etc.).
"""
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import chi2

import cox_regression_model as full
import cox_regression_model_no_rating as norating

warnings.filterwarnings("ignore")
Path("tables").mkdir(exist_ok=True)
out = []


def log(line=""):
    print(line)
    out.append(str(line))


# Sample accounting
raw = pd.read_csv("data/all-weeks-global.tsv", sep="\t")
tv_titles = raw.loc[raw["category"].str.contains("TV", na=False), "show_title"].nunique()
master = pd.read_csv("data/master_netflix_analysis.csv")
release = pd.to_datetime(master["first_air_date"], errors="coerce")
no_date = int(release.isna().sum())
placeholder = int(((master["vote_average"] == 0) & release.notna()).sum())
df = full.load_model_data()
log("== Sample accounting ==")
log(f"Unique Netflix TV titles: {tv_titles}")
log(f"Matched to TMDB (inner join): {len(master)}  -> unmatched removed: {tv_titles - len(master)}")
log(f"Removed for missing release date: {no_date}; for rating placeholder (0): {placeholder}")
log(f"Cox sample: {len(df)} shows; {int(df['event_observed'].sum())} exits; "
    f"{int((df['event_observed'] == 0).sum())} right-censored")
log(f"Shows with >= 100 season-1 episodes: {int((df['season1_episodes'] >= 100).sum())}")
log(f"Language counts (Cox): {df['lang'].value_counts().to_dict()}")

# Descriptives used in discussion section of report
log("\n== Rating / episode relationships ==")
log("Mean TMDB rating by language:")
log(df.groupby("lang", observed=True)["vote_average"].mean().round(2).to_string())
log("Mean TMDB rating by genre (lowest first):")
log(df.groupby("genre", observed=True)["vote_average"].mean().round(2).sort_values().to_string())
log(f"Pearson corr(rating, log season-1 episodes) = {df['vote_average'].corr(df['log_episodes']):.3f}")
log(f"Pearson corr(rating, raw season-1 episodes) = {df['vote_average'].corr(df['season1_episodes']):.3f}")

# Cox model quoted values
cph, df = full.fit_model()
cph_nr, _ = norating.fit_model()
cols = ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
key = ["vote_average_z", "C(lang)[T.ko]", "C(lang)[T.other]", "log_episodes_z",
       "C(genre)[T.Reality]", "C(genre)[T.Crime]", "release_year_decade", "C(release_month)[T.4]"]
log("\n== Full Cox model (with rating) ==")
log(cph.summary.loc[key, cols].round(3).to_string())
log("\n== Cox model without rating ==")
log(cph_nr.summary.loc[[k for k in key if k in cph_nr.summary.index], cols].round(3).to_string())
log(f"\nConcordance: with rating {cph.concordance_index_:.3f}; without {cph_nr.concordance_index_:.3f}")

# Release month: this runs the joint likelihood ratio test
no_month = CoxPHFitter().fit(
    df[full.COLS], "duration_weeks", "event_observed",
    formula="C(genre) + C(lang) + vote_average_z + log_episodes_z + release_year_decade")
lr = 2 * (cph.log_likelihood_ - no_month.log_likelihood_)
log(f"\nRelease month (11 dummies) joint LRT: chi2 = {lr:.2f}, df = 11, p = {chi2.sf(lr, 11):.3f}")

# Proportional hazards for cox regression assumptions
ph = proportional_hazard_test(cph, df[full.COLS], time_transform="rank").summary
log(f"\nSchoenfeld: {int((ph['p'] < 0.05).sum())} of {len(ph)} terms with p < .05:")
log(ph.loc[ph["p"] < 0.05, ["test_statistic", "p"]].round(4).to_string())

# Sensitivity: Cox without the 9 duplicate TMDB matches just tested after the fact to see if keeping the 9 duplicates made a difference in our cox regression model
DUP = ["DOC", "Countdown: Paul vs. Tyson", "Love Never Lies: Poland", "Heist", "Physical 100: Italy",
       "S&X", "JoJo's Bizarre Adventure", "Glory", "The Seven Deadly Sins"]
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "master_dedup.csv"
    master[~master["show_title"].isin(DUP)].to_csv(path, index=False)
    original_path = full.MASTER_PATH
    full.MASTER_PATH = path
    cph_dd, df_dd = full.fit_model()
    full.MASTER_PATH = original_path
cmp = cph.summary[["exp(coef)", "p"]].join(cph_dd.summary[["exp(coef)", "p"]], rsuffix="_dedup")
cmp = cmp.loc[[i for i in cmp.index if "month" not in i]]
log(f"\n== Sensitivity: Cox after removing duplicates (n = {len(df_dd)}) ==")
log(cmp.round(3).to_string())
log(f"Max |change in HR| = {(cmp['exp(coef)'] - cmp['exp(coef)_dedup']).abs().max():.3f}")

Path("tables/report_numbers.txt").write_text("\n".join(out) + "\n")