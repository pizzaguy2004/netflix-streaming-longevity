# Compares Cox hazard ratios WITH vs WITHOUT TMDB rating in the model, term by term.
# Needs both summaries (run both model scripts first):
#   cox_regression_summary_with_rating_keep_censored.csv   (model with rating)
#   cox_regression_summary_no_rating_keep_censored.csv     (model without rating)
# Both models keep the 29 right-censored shows (run the *_keep_censored.py scripts first).

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from cox_regression_model_no_rating_keep_censored import load_model_data


ROOT = Path(__file__).resolve().parent
WITH_PATH = ROOT / "cox_regression_summary_with_rating_keep_censored.csv"
WITHOUT_PATH = ROOT / "cox_regression_summary_no_rating_keep_censored.csv"
OUTPUT_PATH = ROOT / "cox_forest_rating_comparison_keep_censored.png"

C_WITH, C_WITHOUT = "#8B95A7", "#14866D"   # gray = with rating, green = without rating
OFFSET = 0.13                              # vertical separation of the two intervals (smaller = closer)
ROW_HEIGHT = 0.33                          # inches per row (smaller = shorter figure)


def main() -> None:
    with_r = pd.read_csv(WITH_PATH).set_index("term")
    without_r = pd.read_csv(WITHOUT_PATH).set_index("term")
    model_data = load_model_data()
    genre_counts = model_data["genre"].value_counts().to_dict()
    language_counts = model_data["lang"].value_counts().to_dict()
    n_total = len(model_data)
    n_events = int(model_data["event_observed"].sum())
    n_censored = n_total - n_events

    keep = [t for t in with_r.index
            if t.startswith(("C(genre)", "C(lang)"))
            or t in ["vote_average_z", "log_episodes_z", "number_of_seasons_z"]]

    lang_names = {"ko": "Korean", "es": "Spanish", "ja": "Japanese", "other": "Other language"}
    rows = []
    for term in keep:
        if term.startswith("C(genre)"):
            group = term.split("[T.", 1)[1].rsplit("]", 1)[0]
            label, grp = f"Genre: {group} (n={genre_counts[group]})", "Genre"
        elif term.startswith("C(lang)"):
            lang = term.split("[T.", 1)[1].rsplit("]", 1)[0]
            label, grp = f"{lang_names[lang]} (n={language_counts[lang]}; vs English)", "Other predictors"
        elif term == "vote_average_z":
            label = f"TMDB rating (+1 SD = {model_data['vote_average'].std():.1f} points)"
            grp = "Other predictors"
        elif term == "log_episodes_z":
            label, grp = "Log episode count (+1 SD)", "Other predictors"
        else:
            label = f"Number of seasons (+1 SD = {model_data['number_of_seasons'].std():.1f})"
            grp = "Other predictors"

        w = with_r.loc[term]
        n = without_r.loc[term] if term in without_r.index else None   # rating row is absent
        rows.append({
            "label": label, "group": grp,
            "hr_w": w["exp(coef)"], "lo_w": w["exp(coef) lower 95%"],
            "hi_w": w["exp(coef) upper 95%"], "p_w": w["p"],
            "hr_n": n["exp(coef)"] if n is not None else None,
            "lo_n": n["exp(coef) lower 95%"] if n is not None else None,
            "hi_n": n["exp(coef) upper 95%"] if n is not None else None,
            "p_n": n["p"] if n is not None else None,
        })
    results = pd.DataFrame(rows)

    predictors = results[results["group"] == "Other predictors"].sort_values("hr_w")
    genres = results[results["group"] == "Genre"].sort_values("hr_w")
    results = pd.concat([predictors, genres], ignore_index=True)

    def draw(y, hr, lo, hi, p, color):
        ax.errorbar(hr, y, xerr=[[hr - lo], [hi - hr]], fmt="o", color=color, ecolor=color,
                    mfc=color if p < 0.05 else "white", mec=color, mew=1.4,
                    capsize=2.4, markersize=5, linewidth=1.5)

    fig_height = ROW_HEIGHT * len(results) + 2.3
    fig, ax = plt.subplots(figsize=(12, fig_height))
    for yi, row in results.iterrows():
        draw(yi - OFFSET, row["hr_w"], row["lo_w"], row["hi_w"], row["p_w"], C_WITH)
        if pd.notna(row["hr_n"]):
            draw(yi + OFFSET, row["hr_n"], row["lo_n"], row["hi_n"], row["p_n"], C_WITHOUT)
        else:                                           # rating row: not in the no-rating model
            ax.text(1.1, yi + OFFSET, "not in no-rating model", color=C_WITHOUT,
                    fontsize=10, va="center", style="italic")

    ax.axvline(1, color="#303744", linestyle="--", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 4.1)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 0.7, 1, 1.4, 2, 3, 4]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.5", "0.7", "1", "1.4", "2", "3", "4"]))
    ax.xaxis.set_minor_locator(NullLocator())
    y = list(range(len(results)))
    ax.set_yticks(y, results["label"])
    ax.set_ylim(len(results) - 0.5, -0.5)
    ax.axhline(len(predictors) - 0.5, color="#C4CBD5", linewidth=1)
    for yi in y[:-1]:                                   # faint row separators
        ax.axhline(yi + 0.5, color="#EEF1F5", linewidth=0.8, zorder=0)
    ax.tick_params(axis="both", labelsize=11)
    ax.set_xlabel("Adjusted hazard ratio (95% CI; log scale)", fontsize=11.5)
    ax.set_title("How removing TMDB rating changes the Top 10 exit estimates", loc="left", pad=30, fontsize=14)
    ax.text(0.5, 1.015, "\u2190 slower exit     faster exit \u2192", transform=ax.transAxes,
            ha="center", va="bottom", color="#4B5563", fontsize=10)
    ax.grid(axis="x", which="major", color="#D9DEE7", linewidth=0.8)
    ax.set_axisbelow(True)

    handles = [
        Line2D([0], [0], marker="o", color=C_WITH, mfc=C_WITH, markersize=6, linewidth=1.5,
               label="With TMDB rating"),
        Line2D([0], [0], marker="o", color=C_WITHOUT, mfc=C_WITHOUT, markersize=6, linewidth=1.5,
               label="Without TMDB rating"),
        Line2D([0], [0], marker="o", color="#4B5563", mfc="white", markersize=6, linewidth=0,
               label="Hollow = p \u2265 .05"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.95,
              edgecolor="#D9DEE7", fontsize=10.5)

    ax.text(0.0, -0.11,
            f"Genre compares with Drama (n={genre_counts['Drama']}); language compares with English "
            f"(n={language_counts['en']}). Filled = p < .05. Both models n={n_total:,} "
            f"({n_events:,} exits; {n_censored} censored); adjust for release month and year.",
            transform=ax.transAxes, fontsize=8.8, color="#4B5563", va="top")
    ax.text(0.0, -0.15,
            "Continuous effects are per +1 SD; episode count is log-transformed. "
            "Estimates are associations, not causal effects.",
            transform=ax.transAxes, fontsize=8.8, color="#4B5563", va="top")
    fig.subplots_adjust(left=0.33, right=0.97, top=0.92, bottom=0.18)
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
