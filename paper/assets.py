# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Paired repeated-split point plots -> PairedBoxScatter -> param inherit
# (b) Grouped point interval plots -> cross-type inherit -> param inherit
# RULE: native run loads rendered assets; param inherit adapts geometry to the scientific comparison.

# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})

# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"

# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"
FIGURES = PAPER / "figures"
FIGURES.mkdir(exist_ok=True)
METHOD_LIST = ["TreeSHAP", "LIME", "Forest MDI"]
VARIANTS = ["clean", "shortcut"]
OFFSETS = np.linspace(-0.055, 0.055, 10)
NAVY = CATEGORICAL[0]
RED = ACCENT_RED
PLOT_WIDTH = 183 / 25.4

prediction = pd.read_csv(RESULTS / "prediction.csv")
reliance = pd.read_csv(RESULTS / "reliance.csv")
ranking = pd.read_csv(RESULTS / "ranking.csv")
fidelity = pd.read_csv(RESULTS / "fidelity.csv")
agreement = pd.read_csv(RESULTS / "agreement.csv")
orders = pd.read_csv(RESULTS / "orders.csv.gz")
pooled = prediction.query('setting == "pooled"')
ranked = ranking.query('setting == "pooled" and variant == "shortcut"')
score = pooled.pivot(index="seed", columns="variant", values="f1")
donor = fidelity.query('setting == "pooled" and baseline == "donor" and k in [3, 10]')
wide = donor.pivot(index=["subgroup", "variant", "method", "seed"], columns="k",
                   values=["deletion", "insertion_abs_gap"])
delta = pd.DataFrame({
    "deletion": wide["deletion"][10] - wide["deletion"][3],
    "gap_reduction": wide["insertion_abs_gap"][3] - wide["insertion_abs_gap"][10],
})
assert score.shape == (10, 4) and len(delta) == 160
assert len(ranked) == 30
assert np.isfinite(delta.to_numpy()).all()

def panel_title(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=11, fontweight="bold")

def draw_prediction():
    fig, axes = plt.subplots(1, 2, figsize=(PLOT_WIDTH, 2.40), gridspec_kw={"wspace": .37})
    ax, right = axes
    panel_title(ax, "A", "At-risk F1 (%)")
    names = ["grade_absence_blind", "grade_blind", "clean", "shortcut"]
    labels = ["Grades + absences withheld", "Grades withheld", "Clean", "Planted shortcut"]
    for i, (name, label) in enumerate(zip(names, labels)):
        color = RED if name == "shortcut" else (NAVY if name == "clean" else GREY)
        points = 100 * score[name]
        ax.scatter(points, i + OFFSETS, s=14, color=color, alpha=.5, linewidths=0)
        ax.plot([points.min(), points.max()], [i, i], color=color, lw=.7, zorder=0)
        ax.scatter(points.mean(), i, s=31, marker="D", facecolor=color, edgecolor="white", linewidth=.7, zorder=3)
        ax.text(102, i, f"{points.mean():.1f}", ha="left", va="center", color=BLACK if color == GREY else color, weight="bold")
    ax.set(yticks=range(4), yticklabels=labels, ylim=(-.55, 3.55), xlim=(0, 115), xticks=[0, 25, 50, 75, 100])
    panel_title(right, "B", "Shortcut in the Top-3 (%)")
    for i, method in enumerate(reversed(METHOD_LIST)):
        points = 100 * ranked[ranked.method == method].sort_values("seed").shortcut_top3
        right.scatter(points, i + OFFSETS, color=RED, s=14, alpha=.55, linewidths=0)
        right.scatter(points.mean(), i, s=31, marker="D", facecolor=RED, edgecolor="white", linewidth=.7, zorder=3)
        right.text(101.0, i, f"{points.mean():.1f}", ha="left", va="center", color=RED, weight="bold")
    right.set(yticks=range(3), yticklabels=list(reversed(METHOD_LIST)), ylim=(-.45, 2.45),
              xlim=(89, 106.5), xticks=[90, 95, 100])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=.23, right=.98, top=.80, bottom=.16)
    save_cns_figure(fig, FIGURES / "prediction_and_recovery")
    plt.close(fig)

def draw_fidelity():
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(PLOT_WIDTH, 2.62), gridspec_kw={"wspace": .19})
    for idx, (ax, field, title) in enumerate(zip(axes, ("deletion", "gap_reduction"),
                                                 ("Extra deletion drop", "Reduction in insertion error"))):
        panel_title(ax, "AB"[idx], title)
        ax.axvline(0, color=BLACK, lw=.6)
        if field == "deletion":
            ax.axvline(2, color=GREY, lw=.8, ls="--")
        for i, method in enumerate(reversed(METHOD_LIST)):
            for variant, off, color, marker in zip(VARIANTS, (-.15, .15), (NAVY, RED), ("o", "^")):
                values = 100 * delta.loc[("all", variant, method), field].sort_index()
                y = i + off
                ax.scatter(values, y + OFFSETS, color=color, marker=marker, s=13, alpha=.45, linewidths=0)
                ax.scatter(values.mean(), y, color=color, marker=marker, s=34, edgecolors="white", linewidth=.75, zorder=3)
        ax.set(xlim=(-1, 6.9), xticks=[0, 2, 4, 6], xlabel="Top-10 gain over Top-3 (probability points)")
        ax.set_yticks(range(3), labels=list(reversed(METHOD_LIST)))
        ax.set_ylim(-.45, 2.45)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color=NAVY, linestyle="None", label="Clean"),
        Line2D([0], [0], marker="^", color=RED, linestyle="None", label="Planted shortcut"),
    ], loc="lower center", ncol=2, bbox_to_anchor=(.54, -.075))
    fig.subplots_adjust(left=.13, right=.98, top=.80, bottom=.27)
    save_cns_figure(fig, FIGURES / "length_tradeoff")
    plt.close(fig)

def write_values():
    values = {}
    num = lambda x: f"{x:.1f}"
    means = pooled.groupby("variant")[["f1", "auc", "average_precision", "precision", "recall"]].mean()
    for name, key in zip(("Clean", "Shortcut", "GradeBlind", "GradeAbsenceBlind"),
                         ("clean", "shortcut", "grade_blind", "grade_absence_blind")):
        for metric, tag in zip(means.columns, ("F", "AUC", "AP", "Precision", "Recall")):
            values[name + tag] = num(100 * means.loc[key, metric])
    values["FDelta"] = num(100 * (score.shortcut - score.clean).mean())
    values["FDeltaMin"] = num(100 * (score.shortcut - score.clean).min())
    values["FDeltaMax"] = num(100 * (score.shortcut - score.clean).max())
    for label, column in (("FlipRate","flip_rate"), ("FlipRisk","mean_abs_change_risk_probability"),
                          ("ShortcutMatch","observed_test_agreement")):
        values[label] = num(100 * reliance.query('setting == "pooled"')[column].mean())
    values["ShapRecovery"] = num(100 * ranked.query('method == "TreeSHAP"').shortcut_top3.mean())
    metrics = donor.query('subgroup == "all"').groupby(["variant", "method", "k"])[["deletion", "insertion_abs_gap"]].mean()
    for variant, variant_tag in zip(VARIANTS, ("Clean", "Short")):
        for method, label in zip(METHOD_LIST + ["Random"], ["Shap", "Lime", "MDI", "Rand"]):
            series = metrics.loc[(variant, method)]
            for k, size in ((3,"Three"), (10,"Ten")):
                values[f"D{variant_tag}{label}{size}"] = num(100 * series.loc[k, "deletion"])
                values[f"I{variant_tag}{label}{size}"] = num(100 * series.loc[k, "insertion_abs_gap"])
    for cohort in ("all", "flagged"):
        x = delta.loc[cohort].drop(index="Random", level="method")
        combined = 100 * x.groupby(["variant", "method"]).mean()
        prefix = "Flag" if cohort == "flagged" else "All"
        for field, tag in (("deletion","D"),("gap_reduction","I")):
            values[f"{prefix}{tag}Low"] = num(combined[field].min())
            values[f"{prefix}{tag}High"] = num(combined[field].max())
        exceeds = x.deletion.abs().gt(.02)
        values[f"{prefix}Exceed"] = str(int(exceeds.sum()))
        values[f"{prefix}SplitMethods"] = str(len(exceeds))
    mean_base = fidelity.query('setting == "pooled" and baseline == "encoded_mean" and subgroup == "all" and k in [3,10] and method != "Random"')
    b = mean_base.pivot(index=["variant","method","seed"], columns="k", values="deletion")
    dif = (100 * (b[10] - b[3])).groupby(["variant","method"]).mean()
    values["MeanDLow"], values["MeanDHigh"] = num(dif.min()), num(dif.max())
    values["MeanInsertOvershoot"] = str(int(((mean_base.k == 3) & (mean_base.insertion > mean_base.full_probability)).sum()))
    a = agreement.query('setting == "pooled"').groupby(["variant", "method_a", "method_b", "k"]).overlap.mean()
    for variant, tag in zip(VARIANTS, ("Clean","Short")):
        for k, lab in ((3,"Three"),(10,"Ten")):
            comparison = a.loc[variant].xs(k, level="k")
            values[f"Overlap{tag}{lab}Low"] = num(100 * comparison.min())
            values[f"Overlap{tag}{lab}High"] = num(100 * comparison.max())
    for method, label in zip(METHOD_LIST, ("Shap","Lime","MDI")):
        selected = orders.query('setting == "pooled" and variant == "clean" and method == @method')
        assert len(selected) == 990
        top3 = selected.ranked_fields.str.split("|").str[:3]
        for field, tag in zip(("G2","G1","failures","absences"), ("GTwo","GOne","Failure","Absence")):
            values[f"Top{label}{tag}"] = num(100 * top3.map(lambda rank: field in rank).mean())
    outlier = delta.loc[("all", "shortcut", "LIME"), "deletion"]
    seed = int(outlier.idxmax())
    lime_orders = orders.query('setting == "pooled" and variant == "shortcut" and method == "LIME" and seed == @seed')
    g1_in_top_three = lime_orders.ranked_fields.str.split("|").str[:3].map(lambda fields: "G1" in fields)
    values["LimeOutlierSeed"] = str(seed)
    values["LimeOutlierGain"] = num(100 * outlier.loc[seed])
    values["LimeOutlierMissing"] = str(int((~g1_in_top_three).sum()))
    values["LimeOutlierN"] = str(len(lime_orders))
    for setting, tag in (("GP_to_MS","GpMs"), ("MS_to_GP","MsGp")):
        for variant, vtag in zip(VARIANTS, ("Clean","Short")):
            row = prediction.query('setting == @setting and variant == @variant').iloc[0]
            values[f"{tag}{vtag}F"] = num(row.f1 * 100)
        for variant, vtag in zip(VARIANTS, ("Clean","Short")):
            row = fidelity.query('setting == @setting and variant == @variant and baseline == "donor" and method == "TreeSHAP" and subgroup == "all"')
            for k, ktag in ((3,"Three"), (10,"Ten")):
                values[f"{tag}{vtag}D{ktag}"] = num(100 * row.query('k == @k').deletion.item())
                values[f"{tag}{vtag}I{ktag}"] = num(100 * row.query('k == @k').insertion_abs_gap.item())
    (PAPER / "values.tex").write_text(
        "% Generated from results by assets.py.\n" +
        "".join(fr"\newcommand\{name}{{{value}}}" + "\n" for name, value in values.items())
    )

if __name__ == "__main__":
    draw_prediction()
    draw_fidelity()
    write_values()
