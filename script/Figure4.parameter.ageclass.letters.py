import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load data
# -----------------------------
path = "/workspaces/glen.cyn.ecosystem/data/cover.site.ecosystem.shrub.combined.csv"
df = pd.read_csv(path)

# Columns to summarize
y_pairs = [
    ("native", "nonnative"),
    ("perennial", "annual"),
    ("woody", "herbaceous")
]

# -----------------------------
# Compute means and 1 SE by ageclassn
# -----------------------------
agg = {}
for col1, col2 in y_pairs:
    agg[col1] = ["mean", "std", "count"]
    agg[col2] = ["mean", "std", "count"]

summ = df.groupby("ageclassn").agg(agg)

# Flatten column names (e.g., ('native','mean') -> 'native_mean')
summ.columns = [f"{c[0]}_{c[1]}" for c in summ.columns]
summ = summ.reset_index().sort_values("ageclassn")

# -----------------------------
# Export means for all plotted parameters to CSV
# -----------------------------
means_csv = summ[[
    "ageclassn",
    "native_mean",
    "nonnative_mean",
    "perennial_mean",
    "annual_mean",
    "woody_mean",
    "herbaceous_mean"
]].copy()

means_csv = means_csv.rename(columns={
    "native_mean": "native",
    "nonnative_mean": "nonnative",
    "perennial_mean": "perennial",
    "annual_mean": "annual",
    "woody_mean": "woody",
    "herbaceous_mean": "herbaceous"
})

csv_output_path = "F5_ageclass_parameter_means.csv"
means_csv.to_csv(csv_output_path, index=False)
print(f"Saved means CSV to: {csv_output_path}")

x = summ["ageclassn"].to_numpy()

def se(prefix: str):
    """Compute standard error from *_std and *_count columns."""
    return summ[f"{prefix}_std"].to_numpy() / np.sqrt(summ[f"{prefix}_count"].to_numpy())

# Means + SE arrays
native_m, native_se = summ["native_mean"].to_numpy(), se("native")
nonnative_m, nonnative_se = summ["nonnative_mean"].to_numpy(), se("nonnative")

perennial_m, perennial_se = summ["perennial_mean"].to_numpy(), se("perennial")
annual_m, annual_se = summ["annual_mean"].to_numpy(), se("annual")

woody_m, woody_se = summ["woody_mean"].to_numpy(), se("woody")
herbaceous_m, herbaceous_se = summ["herbaceous_mean"].to_numpy(), se("herbaceous")

# -----------------------------
# Helpers: find index by x value + label just beyond error bar
# -----------------------------
def idx_at_x(x_arr, x_value):
    matches = np.where(x_arr == x_value)[0]
    if len(matches) == 0:
        raise ValueError(f"x={x_value} not found in ageclassn values: {x_arr}")
    return int(matches[0])

def add_label_at_errorbar(ax, x_arr, y_arr, yerr_arr, x_value, text, where="above",
                          ypad_frac=0.005,   # smaller fractional padding
                          ypad_pts=2,        # small fixed offset in points
                          dx_pts=0,
                          fontsize=12):
    """
    Place bold label just ABOVE or BELOW the error bar for the point at x_value.
    Labels are positioned closer to the error bar.
    """
    i = idx_at_x(x_arr, x_value)

    y0, y1 = ax.get_ylim()
    ypad_data = ypad_frac * (y1 - y0)

    if where.lower() == "above":
        y_text = y_arr[i] + yerr_arr[i] + ypad_data
        va = "bottom"
        offset = (dx_pts, ypad_pts)
    elif where.lower() == "below":
        y_text = y_arr[i] - yerr_arr[i] - ypad_data
        va = "top"
        offset = (dx_pts, -ypad_pts)
    else:
        raise ValueError("where must be 'above' or 'below'")

    ax.annotate(
        text,
        (x_arr[i], y_text),
        xytext=offset,
        textcoords="offset points",
        ha="center",
        va=va,
        fontsize=fontsize,
        fontweight="bold"
    )


# -----------------------------
# Figure setup
# -----------------------------
fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(5, 9), sharex=True)

line_kw = dict(color="black", linewidth=2)
marker1 = dict(marker="o", markersize=7, linestyle="-")
marker2 = dict(marker="s", markersize=7, linestyle="--")

# -----------------------------
# TOP — Native & Non-native cover
# -----------------------------
axes[0].errorbar(
    x, native_m, yerr=native_se,
    capsize=0, **line_kw, **marker1, label="Native"
)
axes[0].errorbar(
    x, nonnative_m, yerr=nonnative_se,
    capsize=0, **line_kw, **marker2, label="Non-native"
)
axes[0].set_ylabel("Cover (%)", fontsize=14)
axes[0].legend(loc="center right", frameon=True)

# --- TOP PANEL LETTERS (corrected b's: now on NATIVE, not NONNATIVE) ---
add_label_at_errorbar(axes[0], x, native_m,    native_se,    x_value=1,  text="a",  where="below")
add_label_at_errorbar(axes[0], x, nonnative_m, nonnative_se, x_value=1,  text="x",  where="above")
add_label_at_errorbar(axes[0], x, nonnative_m, nonnative_se, x_value=2,  text="y",  where="below")
#add_label_at_errorbar(axes[0], x, nonnative_m, nonnative_se, x_value=6,  text="y*", where="below")
add_label_at_errorbar(axes[0], x, nonnative_m, nonnative_se, x_value=25, text="y",  where="below")
add_label_at_errorbar(axes[0], x, nonnative_m, nonnative_se, x_value=40, text="y",  where="above")
add_label_at_errorbar(axes[0], x, nonnative_m, nonnative_se, x_value=50, text="y",  where="below")
add_label_at_errorbar(axes[0], x, native_m, native_se, x_value=2, text="b", where="above")
add_label_at_errorbar(axes[0], x, native_m, native_se, x_value=4, text="bc", where="below")
add_label_at_errorbar(axes[0], x, native_m, native_se, x_value=6, text="bc", where="above")
add_label_at_errorbar(axes[0], x, native_m, native_se, x_value=25, text="c", where="above")
add_label_at_errorbar(axes[0], x, native_m, native_se, x_value=40, text="c", where="below")
add_label_at_errorbar(axes[0], x, native_m, native_se, x_value=50, text="c", where="above")

# -----------------------------
# MIDDLE — Perennial & Annual cover
# -----------------------------
axes[1].errorbar(
    x, perennial_m, yerr=perennial_se,
    capsize=0, **line_kw, **marker1, label="Perennial"
)
axes[1].errorbar(
    x, annual_m, yerr=annual_se,
    capsize=0, **line_kw, **marker2, label="Annual"
)
axes[1].set_ylabel("Cover (%)", fontsize=14)
axes[1].legend(loc="center right", frameon=True)

# --- Middle PANEL LETTERS (as previously requested) ---

add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=1,  text="a",   where="above")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=2,  text="b",  where="above")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=4,  text="bc", where="above")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=6,  text="c", where="above")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=12, text="c",  where="below")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=25, text="c",   where="above")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=40, text="c",  where="above")
add_label_at_errorbar(axes[1], x, perennial_m, perennial_se, x_value=50, text="c",  where="above")

# -----------------------------
# BOTTOM — Herbaceous and woody vegetation
# -----------------------------
axes[2].errorbar(
    x, woody_m, yerr=woody_se,
    capsize=0, **line_kw, **marker1, label="Woody"
)
axes[2].errorbar(
    x, herbaceous_m, yerr=herbaceous_se,
    capsize=0, **line_kw, **marker2, label="Herbaceous"
)

axes[2].set_ylabel("Cover (%)", fontsize=14)
axes[2].set_xlabel("Landscape age (years)", fontsize=14)

# Replace last tick label
axes[2].set_xticks(x)
axes[2].set_xticklabels(["1", "2", "4", "6", "12", "25", "40", ">50"])

axes[2].legend(loc="lower right", frameon=True)
# -----------------------------
# BOTTOM — Herbaceous and woody vegetation
# -----------------------------
#axes[2].errorbar(
#    x, woody_m, yerr=woody_se,
#    capsize=0, **line_kw, **marker1, label="Woody"
#)
#axes[2].errorbar(
#    x, herbaceous_m, yerr=herbaceous_se,
#    capsize=0, **line_kw, **marker2, label="Herbaceous"
#)
#axes[2].set_ylabel("Cover (%)", fontsize=14)
#axes[2].set_xlabel("Landscape age (years)", fontsize=14)
#axes[2].legend(loc="lower right", frameon=True)

# --- BOTTOM PANEL LETTERS (as previously requested) ---

add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=1,  text="a",   where="below")
add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=2,  text="ac",  where="below")
add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=6,  text="bc", where="above")
add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=12, text="bc",  where="below")
add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=25, text="b",   where="above")
add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=40, text="bc",  where="above")
add_label_at_errorbar(axes[2], x, woody_m, woody_se, x_value=50, text="bc",  where="above")

# -----------------------------
# Save
# -----------------------------
# Set tick label font sizes and tick marks for all three panels
for ax in axes:
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", which="major",
                   labelsize=12,
                   left=True, labelleft=True,
                   right=True, labelright=False,
                   direction="out")

plt.tight_layout()

plt.tight_layout()

output_path = "Figure4_ageclass_parameter.png"
plt.savefig(output_path, dpi=600, bbox_inches="tight")
print(f"Saved figure to: {output_path}")

plt.show()
