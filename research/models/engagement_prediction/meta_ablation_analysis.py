#!/usr/bin/env python3
"""
Analysis script for meta-learning window ablation results.
Creates detailed visualizations and statistical summaries.

Usage:
    python -m research.models.engagement_prediction.meta_ablation_analysis
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

# Import figure utilities
from utils.figure_utils import set_size, RCPARAMS

# Set style
plt.style.use("ggplot")
sns.set_palette("husl")
# plt.rcParams.update(RCPARAMS["full"])

# Output directory
OUTPUT_DIR = Path("results/meta_window_ablation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load results
df = pd.read_csv(OUTPUT_DIR / "meta_window_ablation_results.csv")

# ============================================================================
# Figure 1: Oracle Gap, DQN Gap, and Oracle Agreement Heatmaps
# ============================================================================
# fig, axes = plt.subplots(1, 3, figsize=set_size("full", subplots=(1, 3), aspect="square"))
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))

metrics = [
    ("oracle_gap", "Oracle Gap\n(Oracle - Best Baseline)", "RdYlGn"),
    ("dqn_gap", "DQN Gap\n(DQN - Best Baseline)", "RdBu_r"),
    ("oracle_agreement", "Oracle Agreement\n(% DQN matches Oracle)", "YlOrRd"),
]

for ax, (metric, title, cmap) in zip(axes, metrics):
    pivot = df.pivot(index="obs_days", columns="pred_days", values=metric)

    if metric == "oracle_agreement":
        # Convert to percentage
        pivot = pivot * 100
        fmt = ".1f"
        vmin, vmax = 0, 12
    elif metric == "dqn_gap":
        fmt = ".3f"
        vmin, vmax = -0.03, 0.01
    else:
        fmt = ".3f"
        vmin, vmax = 0.04, 0.16

    sns.heatmap(
        pivot,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        ax=ax,
        cbar_kws={"label": ""},
        linewidths=0.5,
        linecolor="white",
    )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Prediction Window (days)", fontsize=11)
    ax.set_ylabel("Observation Window (days)", fontsize=11)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "meta_ablation_overview_full.pdf", dpi=300, bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "meta_ablation_overview_full.png", dpi=300, bbox_inches="tight")
print(f"✓ Saved: {OUTPUT_DIR / 'meta_ablation_overview_full.pdf'}")
plt.close()

# ============================================================================
# Figure 2: Action Distribution Comparison (Oracle vs DQN)
# ============================================================================
# fig, axes = plt.subplots(2, 2, figsize=set_size("full", subplots=(2, 2)))
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
axes = axes.flatten()

models = ["lr", "rf", "gb", "calib_rf", "stacking"]
model_labels = ["LR", "RF", "GB", "Calib RF", "Stacking"]
colors = sns.color_palette("husl", 5)

# Create config labels
df["config"] = df["obs_days"].astype(str) + "d×" + df["pred_days"].astype(str) + "d"

# Plot 1: Oracle action distribution across all configs
ax = axes[0]
oracle_data = df[[f"oracle_action_{m}" for m in models]].values
x = np.arange(len(df))
bottom = np.zeros(len(df))

for i, (model, label, color) in enumerate(zip(models, model_labels, colors)):
    values = df[f"oracle_action_{model}"].values
    ax.bar(x, values, bottom=bottom, label=label, color=color, width=0.8)
    bottom += values

# ax.set_ylabel("Oracle Action Proportion")
# ax.set_xlabel("Window Configuration")
# ax.set_title("Oracle Action Distribution")
# ax.set_xticks(x)
# ax.set_xticklabels(df["config"], rotation=45, ha="right")
# ax.legend(loc="upper right")
ax.set_ylabel("Oracle Action Proportion", fontsize=11)
ax.set_xlabel("Window Configuration", fontsize=11)
ax.set_title("Oracle Action Distribution", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(df["config"], rotation=45, ha="right", fontsize=8)
ax.legend(loc="upper right", fontsize=8)
ax.set_ylim(0, 1)

# Plot 2: DQN action distribution across all configs
ax = axes[1]
dqn_data = df[[f"dqn_action_{m}" for m in models]].values
bottom = np.zeros(len(df))

for i, (model, label, color) in enumerate(zip(models, model_labels, colors)):
    values = df[f"dqn_action_{model}"].values
    ax.bar(x, values, bottom=bottom, label=label, color=color, width=0.8)
    bottom += values

# ax.set_ylabel("DQN Action Proportion")
# ax.set_xlabel("Window Configuration")
# ax.set_title("DQN Action Distribution")
# ax.set_xticks(x)
# ax.set_xticklabels(df["config"], rotation=45, ha="right")
# ax.legend(loc="upper right")
ax.set_ylabel("DQN Action Proportion", fontsize=11)
ax.set_xlabel("Window Configuration", fontsize=11)
ax.set_title("DQN Action Distribution", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(df["config"], rotation=45, ha="right", fontsize=8)
ax.legend(loc="upper right", fontsize=8)
ax.set_ylim(0, 1)

# Plot 3: Average action proportions (Oracle)
ax = axes[2]
oracle_means = [df[f"oracle_action_{m}"].mean() for m in models]
ax.bar(model_labels, oracle_means, color=colors, alpha=0.7)
# ax.set_ylabel("Average Proportion")
# ax.set_title("Oracle: Average Model Selection")
# ax.set_ylim(0, 1)
# for i, v in enumerate(oracle_means):
#     ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
ax.set_ylabel("Average Proportion", fontsize=11)
ax.set_title("Oracle: Average Model Selection", fontsize=12)
ax.set_ylim(0, 1)
for i, v in enumerate(oracle_means):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)

# Plot 4: Average action proportions (DQN)
ax = axes[3]
dqn_means = [df[f"dqn_action_{m}"].mean() for m in models]
ax.bar(model_labels, dqn_means, color=colors, alpha=0.7)
# ax.set_ylabel("Average Proportion")
# ax.set_title("DQN: Average Model Selection")
# ax.set_ylim(0, 1)
# for i, v in enumerate(dqn_means):
#     ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
ax.set_ylabel("Average Proportion", fontsize=11)
ax.set_title("DQN: Average Model Selection", fontsize=12)
ax.set_ylim(0, 1)
for i, v in enumerate(dqn_means):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "action_distributions_full.pdf", dpi=300, bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "action_distributions_full.png", dpi=300, bbox_inches="tight")
print(f"✓ Saved: {OUTPUT_DIR / 'action_distributions_full.pdf'}")
plt.close()

# ============================================================================
# Figure 3: Gap Analysis by Window Dimension
# ============================================================================
# fig, axes = plt.subplots(
#     2, 2, figsize=set_size("full", subplots=(2, 2))
# )
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))

# By observation window
ax = axes[0, 0]
obs_summary = df.groupby("obs_days")[["oracle_gap", "dqn_gap"]].mean()
x = np.arange(len(obs_summary))
width = 0.35
ax.bar(x - width / 2, obs_summary["oracle_gap"], width, label="Oracle Gap", color="green", alpha=0.7)
ax.bar(x + width / 2, obs_summary["dqn_gap"], width, label="DQN Gap", color="red", alpha=0.7)
# ax.set_xlabel("Observation Window (days)")
# ax.set_ylabel("Average Gap")
# ax.set_title("Gap by Observation Window")
ax.set_xlabel("Observation Window (days)", fontsize=11)
ax.set_ylabel("Average Gap", fontsize=11)
ax.set_title("Gap by Observation Window", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(obs_summary.index)
ax.legend(fontsize=9)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

# By prediction window
ax = axes[0, 1]
pred_summary = df.groupby("pred_days")[["oracle_gap", "dqn_gap"]].mean()
x = np.arange(len(pred_summary))
ax.bar(x - width / 2, pred_summary["oracle_gap"], width, label="Oracle Gap", color="green", alpha=0.7)
ax.bar(x + width / 2, pred_summary["dqn_gap"], width, label="DQN Gap", color="red", alpha=0.7)
# ax.set_xlabel("Prediction Window (days)")
# ax.set_ylabel("Average Gap")
# ax.set_title("Gap by Prediction Window")
ax.set_xlabel("Prediction Window (days)", fontsize=11)
ax.set_ylabel("Average Gap", fontsize=11)
ax.set_title("Gap by Prediction Window", fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(pred_summary.index)
ax.legend(fontsize=9)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

# Oracle gap vs dropout rate
ax = axes[1, 0]
ax.scatter(df["dropout_rate"], df["oracle_gap"], alpha=0.6, s=60, color="green")
z = np.polyfit(df["dropout_rate"], df["oracle_gap"], 1)
p = np.poly1d(z)
x_line = np.linspace(df["dropout_rate"].min(), df["dropout_rate"].max(), 100)
ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2)
ax.set_xlabel("Dropout Rate", fontsize=11)
ax.set_ylabel("Oracle Gap", fontsize=11)
ax.set_title(f"Oracle Gap vs Dropout Rate\n(r={df['dropout_rate'].corr(df['oracle_gap']):.3f})", fontsize=12)
ax.grid(True, alpha=0.3)

# Oracle agreement vs oracle gap
ax = axes[1, 1]
ax.scatter(df["oracle_gap"], df["oracle_agreement"] * 100, alpha=0.6, s=60, color="orange")
z = np.polyfit(df["oracle_gap"], df["oracle_agreement"] * 100, 1)
p = np.poly1d(z)
x_line = np.linspace(df["oracle_gap"].min(), df["oracle_gap"].max(), 100)
ax.plot(x_line, p(x_line), "b--", alpha=0.8, linewidth=2)
# ax.set_xlabel("Oracle Gap")
# ax.set_ylabel("Oracle Agreement (%)")
# ax.set_title(f"Oracle Agreement vs Oracle Gap\n(r={df['oracle_gap'].corr(df['oracle_agreement']):.3f})")
ax.set_xlabel("Oracle Gap", fontsize=11)
ax.set_ylabel("Oracle Agreement (%)", fontsize=11)
ax.set_title(f"Oracle Agreement vs Oracle Gap\n(r={df['oracle_gap'].corr(df['oracle_agreement']):.3f})", fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "gap_analysis_full.pdf", dpi=300, bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "gap_analysis_full.png", dpi=300, bbox_inches="tight")
print(f"✓ Saved: {OUTPUT_DIR / 'gap_analysis_full.pdf'}")
plt.close()

# ============================================================================
# Print Statistical Summary
# ============================================================================
print("\n" + "=" * 80)
print("META-LEARNING WINDOW ABLATION: STATISTICAL ANALYSIS")
print("=" * 80)

print("\n1. ORACLE GAP ANALYSIS")
print("-" * 80)
print(f"   Mean oracle gap: {df['oracle_gap'].mean():.3f} ± {df['oracle_gap'].std():.3f}")
print(f"   Min/Max: {df['oracle_gap'].min():.3f} / {df['oracle_gap'].max():.3f}")
print(f"   Median: {df['oracle_gap'].median():.3f}")

print("\n2. DQN PERFORMANCE")
print("-" * 80)
print(f"   Mean DQN gap: {df['dqn_gap'].mean():.3f} ± {df['dqn_gap'].std():.3f}")
print(f"   Configs with positive DQN gap: {(df['dqn_gap'] > 0).sum()}/16")
print(f"   Configs with zero DQN gap: {(df['dqn_gap'] == 0).sum()}/16")
print(f"   Configs with negative DQN gap: {(df['dqn_gap'] < 0).sum()}/16")

print("\n3. ORACLE AGREEMENT")
print("-" * 80)
print(f"   Mean agreement: {df['oracle_agreement'].mean():.1%} ± {df['oracle_agreement'].std():.1%}")
print(f"   Min/Max: {df['oracle_agreement'].min():.1%} / {df['oracle_agreement'].max():.1%}")

print("\n4. ACTION DISTRIBUTION MISMATCH")
print("-" * 80)
oracle_means = {m: df[f"oracle_action_{m}"].mean() for m in models}
dqn_means = {m: df[f"dqn_action_{m}"].mean() for m in models}

print("   Oracle average selections:")
for m, label in zip(models, model_labels):
    print(f"      {label:12s}: {oracle_means[m]:.1%}")

print("\n   DQN average selections:")
for m, label in zip(models, model_labels):
    print(f"      {label:12s}: {dqn_means[m]:.1%}")

print("\n   Absolute difference (|Oracle - DQN|):")
for m, label in zip(models, model_labels):
    diff = abs(oracle_means[m] - dqn_means[m])
    print(f"      {label:12s}: {diff:.1%}")

print("\n5. CORRELATIONS")
print("-" * 80)
print(f"   Oracle gap vs Dropout rate: r={df['dropout_rate'].corr(df['oracle_gap']):.3f}")
print(f"   Oracle gap vs Oracle agreement: r={df['oracle_gap'].corr(df['oracle_agreement']):.3f}")
print(f"   DQN gap vs Oracle agreement: r={df['dqn_gap'].corr(df['oracle_agreement']):.3f}")

print("\n6. KEY FINDINGS")
print("-" * 80)
print("   ⚠️  DQN severely underperforms: only 2/16 configs show improvement")
print("   ⚠️  Oracle agreement is extremely low (mean 4.8%)")
print("   ⚠️  Major action distribution mismatch:")
print(f"       - Oracle favors LR ({oracle_means['lr']:.1%}), DQN avoids it ({dqn_means['lr']:.1%})")
print(f"       - Oracle rarely picks GB ({oracle_means['gb']:.1%}), DQN picks it often ({dqn_means['gb']:.1%})")
print("   ✓  Oracle gap is substantial (mean 9.7%), showing room for improvement")
print("   ✓  Longer prediction windows show higher oracle gaps (21d/28d: 12%)")

print("\n" + "=" * 80)
print(f"✅ Analysis complete! Figures saved to {OUTPUT_DIR}")
print("=" * 80)
