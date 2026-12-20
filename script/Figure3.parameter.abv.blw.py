import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data (once)
path = "/workspaces/glen.cyn.ecosystem/data/cover.site.ecosystem.shrub.combined.csv"
df = pd.read_csv(path)

# ---------- Figure setup ----------
fig, axes = plt.subplots(
    nrows=2,
    ncols=1,
    figsize=(7, 9),
    sharey=True
)

width = 0.35

# =========================================================
# TOP PANEL — Origin / life history
# =========================================================
metrics_top = ["native", "nonnative", "annual", "perennial", "total"]
labels_top = [
    "Native\nplants",
    "Non-native\nplants",
    "Annual\nplants",
    "Perennial\nplants",
    "Total\nplants"
]

grouped_top = df.groupby("ab")[metrics_top]
means_top = grouped_top.mean().reindex(["below", "above"])
ses_top = (grouped_top.std() / np.sqrt(grouped_top.count())).reindex(["below", "above"])

x_top = np.arange(len(metrics_top))

# --- TOP bars (store returned containers) ---
bars_top_below = axes[0].bar(
    x_top - width / 2,
    means_top.loc["below"],
    width,
    yerr=ses_top.loc["below"],
    facecolor="white",
    edgecolor="black",
    label="Below full pool"
)

bars_top_above = axes[0].bar(
    x_top + width / 2,
    means_top.loc["above"],
    width,
    yerr=ses_top.loc["above"],
    facecolor="darkgray",
    edgecolor="black",
    label="Above full pool"
)

axes[0].set_xticks(x_top)
axes[0].set_xticklabels(labels_top, fontsize=14, ha="center")
axes[0].margins(x=0.03)
axes[0].set_ylabel("Cover (%)", fontsize=16)
axes[0].legend(frameon=False)
axes[0].set_ylim(0, 73)
axes[0].set_yticks(np.arange(0, 71, 10))


# =========================================================
# BOTTOM PANEL — Functional groups
# =========================================================
metrics_bot = ["forb", "grass", "shrub", "tree", "crust"]
labels_bot = ["Forb", "Grass", "Shrub", "Tree", "SBC"]

grouped_bot = df.groupby("ab")[metrics_bot]
means_bot = grouped_bot.mean().reindex(["below", "above"])
ses_bot = (grouped_bot.std() / np.sqrt(grouped_bot.count())).reindex(["below", "above"])

x_bot = np.arange(len(metrics_bot))

# --- BOTTOM bars (store returned containers) ---
bars_bot_below = axes[1].bar(
    x_bot - width / 2,
    means_bot.loc["below"],
    width,
    yerr=ses_bot.loc["below"],
    facecolor="white",
    edgecolor="black"
)

bars_bot_above = axes[1].bar(
    x_bot + width / 2,
    means_bot.loc["above"],
    width,
    yerr=ses_bot.loc["above"],
    facecolor="darkgray",
    edgecolor="black"
)

axes[1].set_xticks(x_bot)
axes[1].set_xticklabels(labels_bot, fontsize=14)
axes[1].set_ylabel("Cover (%)", fontsize=16)
axes[1].set_ylim(0, 73)
axes[1].set_yticks(np.arange(0, 71, 10))

# =========================================================
# Add significance symbols (*, **)
# =========================================================
def add_sig_symbols(ax, metrics, ses, bars_below, bars_above, sig_map,
                    fontsize=16,
                    y_offset_frac=0.000,  # SMALLER than 0.03 -> closer
                    y_offset_pts=-1):      # tiny point nudge
    """
    sig_map keys: (metric_name, "below"/"above") -> symbol "*" or "**"
    Places symbol centered above the target bar at mean + SE + small offset.
    """

    # data-units offset (scaled to axis range)
    y0, y1 = ax.get_ylim()
    y_offset_data = y_offset_frac * (y1 - y0)

    for (metric, group), symbol in sig_map.items():
        idx = metrics.index(metric)
        container = bars_above if group == "above" else bars_below
        patch = container.patches[idx]

        x = patch.get_x() + patch.get_width() / 2

        # place at top of bar + SE, then nudge slightly upward
        y = patch.get_height() + float(ses.loc[group, metric]) + y_offset_data

        ax.annotate(
            symbol,
            (x, y),
            xytext=(0, y_offset_pts),   # small extra nudge in points
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold"
        )

# ---- significance symbol locations ----
sig_top = {
    #("native", "above"): "*",
    #("perennial", "above"): "*",
    ("total", "above"): "*",
}

sig_bot = {
   # ("grass", "above"): "*",
    ("tree", "above"): "*",
    
}

# Add symbols (call AFTER bars are drawn)
add_sig_symbols(
    ax=axes[0],
    metrics=metrics_top,
    ses=ses_top,
    bars_below=bars_top_below,
    bars_above=bars_top_above,
    sig_map=sig_top,
    y_offset_frac=0.006,  # tweak smaller/bigger as needed
    y_offset_pts=1
)

add_sig_symbols(
    ax=axes[1],
    metrics=metrics_bot,
    ses=ses_bot,
    bars_below=bars_bot_below,
    bars_above=bars_bot_above,
    sig_map=sig_bot,
    y_offset_frac=0.006,
    y_offset_pts=1
)

from pathlib import Path
from PIL import Image

# Set tick label font sizes for all panels
#for ax in axes:
#    ax.tick_params(axis="x", labelsize=14)
#    ax.tick_params(axis="y", labelsize=14)

# Set tick label font sizes and tick marks for both panels
for ax in axes:
    ax.tick_params(axis="x", labelsize=14)
    ax.tick_params(axis="y", which="major",
                   labelsize=14,
                   left=True, labelleft=True,
                   right=True, labelright=False,
                   direction="out")

plt.tight_layout()

plt.tight_layout()

# Get the current figure
fig = plt.gcf()

# Save figures at both resolutions
for dpi in [200, 600]:

    output_path = Path(f"Figure3_AbvBlw_{dpi}dpi.png")

    fig.savefig(
        output_path,
        dpi=dpi,
        format="png",
        facecolor="white",
        transparent=False,
        pil_kwargs={"compress_level": 6}
    )

    # Verify that the image saved correctly
    with Image.open(output_path) as img:
        img.load()
        print(f"Saved figure to: {output_path}")
        print(f"Image dimensions: {img.size}")
        print(f"Image resolution: {img.info.get('dpi')}")
        print(f"File size: {output_path.stat().st_size / 1e6:.2f} MB")
        print("Image successfully decoded.\n")

plt.close(fig)

# ---------- Final formatting & save ----------
#plt.tight_layout()

#output_path = "Figure3_AbvBlw.png"
#plt.savefig(output_path, dpi=600, bbox_inches="tight")
#print(f"Saved figure to: {output_path}")


#output_path = "Figure3_AbvBlw_preview.png"
#plt.savefig(output_path, dpi=200, bbox_inches="tight")
#print(f"Saved figure to: {output_path}")

# =========================================================
# Create table of mean values for all bars
# =========================================================

# Top panel table: make metrics the rows, ab groups the columns
table_top = means_top.T.copy()
table_top.index = labels_top
table_top.columns = ["Below full pool", "Above full pool"]

# Bottom panel table
table_bot = means_bot.T.copy()
table_bot.index = labels_bot
table_bot.columns = ["Below full pool", "Above full pool"]

# Combine into one table with a category label
mean_table = pd.concat(
    [table_top, table_bot],
    keys=["Plant origin & life history", "Functional groups"],
    names=["Category", "Metric"]
)

# Save to CSV
table_output_path = "Figure3_AbvBlw.png"
mean_table.to_csv(table_output_path)

print(f"Saved mean values table to: {table_output_path}")

plt.show()
