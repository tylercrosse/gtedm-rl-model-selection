# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from meta_window_ablation_v2 import (
    DEFAULT_WINDOWS,
    _default_results_dir,
    run_meta_ablation,
    print_results_summary,
    save_results,
)

# %%
windows = DEFAULT_WINDOWS

# Set output directory
results_dir = _default_results_dir()
output_dir = os.path.join(results_dir, "meta_window_ablation")

# Run ablation
df = run_meta_ablation(
    windows=windows,
    sample_size=1000,
    reward_type="clipped",
    epochs=300
)

# Print results
print_results_summary(df)

# Save results
save_results(df, output_dir)

# %%

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Meta-Learning Performance by Window Configuration", fontsize=16)

metrics = [
    ("oracle_gap", "Oracle Gap\n(Oracle - Best Baseline)"),
    ("dqn_gap", "DQN Gap\n(DQN - Best Baseline)"),
    ("oracle_agreement", "Oracle Agreement\n(DQN matches Oracle)"),
]

for ax, (metric, title) in zip(axes, metrics):
    pivot = df.pivot(index="obs_days", columns="pred_days", values=metric)

    if metric == "oracle_agreement":
        cmap = "RdYlGn"
        fmt = ".1%"
    else:
        cmap = "RdYlGn"
        fmt = ".3f"

    sns.heatmap(
        pivot,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        ax=ax,
        cbar_kws={"label": metric.replace("_", " ").title()},
    )

    ax.set_title(title)
    ax.set_xlabel("Prediction Window (days)")
    ax.set_ylabel("Observation Window (days)")

plt.tight_layout()

fig_path = os.path.join(output_dir, "meta_window_ablation_heatmap.png")
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
print(f"📊 Saved heatmap to: {fig_path}")

plt.close()
