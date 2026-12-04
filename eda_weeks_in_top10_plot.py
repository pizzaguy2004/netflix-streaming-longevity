# eda plot showing distribution of number of weeks in top 10 and the number of shows that lasted that number of weeks in the top 10
import numpy as np, matplotlib.pyplot as plt
from cox_regression_model import load_model_data
d = load_model_data()
plt.figure(figsize=(14, 5))
plt.hist(d.duration_weeks, bins=np.arange(0.5, 50.5, 1), color="#91479d", edgecolor="k")
plt.xlabel("# of Weeks in Top 10"); plt.ylabel("# of Shows")
plt.title("Distribution of Shows by Duration in Top 10")
plt.savefig("duration_hist.png", dpi=200, bbox_inches="tight")