# produces table of summary statistics for numerical features
import pandas as pd
import matplotlib.pyplot as plt
from cox_regression_model import load_model_data

master = load_model_data()

stats = master[["duration_weeks", "vote_average", "season1_episodes"]].describe()

stats = stats.drop(index="count")
stats = stats.rename(
    columns={
        "duration_weeks": "Chart duration (weeks)",
        "vote_average": "TMDB rating (out of 10)",
        "season1_episodes": "Season 1 episodes",
    }
)
stats = stats.round(2)

fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('tight')
ax.axis('off')

table = ax.table(cellText=stats.values, 
                 rowLabels=stats.index, 
                 colLabels=stats.columns, 
                 cellLoc='center', 
                 loc='center')

plt.savefig('dataset_summary_table.png', bbox_inches='tight', dpi=300)
print(stats.to_string())
print("n =", len(master))
d = master['duration_weeks']
print("duration: median", d.median(), "mean", round(d.mean(),2), "75%", d.quantile(.75), "max", d.max())
