"""New figures: sensitivity cone, Pareto frontier, leave-family-out bars, per-model parity grid, SHAP summary, bias-variance panel and uncertainty-calibration panel. Legends are placed outside the plotting area; parity-grid datapoints are black."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

PROJ = Path(__file__).resolve().parent
MODELS_DIR = PROJ / "outputs"
PARITY_DIR = MODELS_DIR / "parity_all_models"
FIG = PROJ / "figures"
FIG.mkdir(exist_ok=True, parents=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})
BLUE = "#2166ac"
RED = "#b2182b"
GREEN = "#1a9850"
GRAY = "#666666"
ORANGE = "#e08214"
PURPLE = "#762a83"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


PROP_LABELS = {
    "NUnfilled": "N unfilled", "NdUnfilled": "Nd unfilled", "NpUnfilled": "Np unfilled",
    "NfUnfilled": "Nf unfilled", "NsUnfilled": "Ns unfilled",
    "NValence": "N valence", "NdValence": "Nd valence", "NpValence": "Np valence",
    "NfValence": "Nf valence", "NsValence": "Ns valence",
    "Electronegativity": "Electronegativity", "Number": "Atomic number",
    "MendeleevNumber": "Mendeleev no.", "MeltingT": "Melting point",
    "CovalentRadius": "Covalent radius", "AtomicWeight": "Atomic weight",
    "Row": "Periodic row", "Column": "Periodic column", "GSvolume_pa": "GS volume/atom",
    "GSbandgap": "GS band gap", "GSmagmom": "GS magnetic moment",
    "SpaceGroupNumber": "Space group no.",
}


def fig_sensitivity_cone():
    d = json.load(open(MODELS_DIR / "v5_sensitivity_grouped_permutation.json"))
    internal = d["in_distribution_mp_internal"]
    transfer = d["cross_database_mp_to_jarvis"]
    n_props = 8
    props = sorted(set(internal) | set(transfer),
                   key=lambda p: -internal.get(p, {}).get("mean_delta_mae", 0))[:n_props]
    conditions = ["In-distribution\n(MP-internal)", "Cross-database\n(MP\u2192JARVIS)"]
    vals = np.array([
        [internal[p]["mean_delta_mae"] for p in props],
        [transfer[p]["mean_delta_mae"] for p in props],
    ])
    vals = np.clip(vals, 0, None)

    fig = plt.figure(figsize=(7.6, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False

    def _cone(ax, x, y, h, radius, color):
        if h <= 0:
            h = 1e-4
        theta = np.linspace(0, 2 * np.pi, 28)
        xs = x + radius * np.cos(theta)
        ys = y + radius * np.sin(theta)
        for i in range(len(theta) - 1):
            ax.plot_trisurf([x, xs[i], xs[i + 1]], [y, ys[i], ys[i + 1]], [h, 0, 0],
                             color=color, shade=True, alpha=0.92, linewidth=0)
        ax.plot(xs, ys, np.zeros_like(xs), color=color, lw=0.3, alpha=0.6)

    colors = [BLUE, RED]
    vmax = vals.max()
    radius = 0.28
    y_pos = [0.0, 2.2]
    x_scale = 1.8
    for ci, cond in enumerate(conditions):
        for pi, p in enumerate(props):
            h = vals[ci, pi] / vmax * 1.0
            xpos = pi * x_scale
            _cone(ax, xpos, y_pos[ci], h, radius, colors[ci])
            label_h = (h + 0.12) if h > 0.04 else 0.12
            ax.text(xpos, y_pos[ci], label_h, f"{vals[ci, pi]:.4f}", ha="center", va="bottom",
                    fontsize=8.2, color="black", zorder=2000,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="#bbbbbb", alpha=0.95, linewidth=0.6))

    ax.set_xticks([pi * x_scale for pi in range(len(props))])
    ax.set_xticklabels([PROP_LABELS.get(p, p) for p in props], rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(conditions, fontsize=8.5)
    ax.set_ylim(-0.7, y_pos[-1] + 0.7)
    ax.set_zlim(0, 1.3)
    ax.set_zlabel("Normalized mean $\\Delta$MAE\n(grouped permutation)", fontsize=8, labelpad=9)
    ax.set_title("Grouped-permutation sensitivity, top 8 elemental-property\ngroups, "
                 "in-distribution vs. cross-database (XGBoost, $\\log_{10}(\\varepsilon_{\\mathrm{total}})$)",
                 fontsize=9)
    ax.view_init(elev=42, azim=-40)
    save(fig, "fig8_sensitivity_cone")


MODEL_CATEGORY = {
    "XGBoost": "Gradient-boosted trees", "LightGBM": "Gradient-boosted trees",
    "CatBoost": "Gradient-boosted trees", "GradientBoosting": "Gradient-boosted trees",
    "AdaBoost": "Gradient-boosted trees",
    "RandomForest": "Bagged / randomized trees", "ExtraTrees": "Bagged / randomized trees",
    "Bagging": "Bagged / randomized trees", "DecisionTree": "Bagged / randomized trees",
    "SVR": "Kernel & instance-based", "kNN": "Kernel & instance-based",
    "GaussianProcess": "Kernel & instance-based",
    "Ridge": "Linear / Bayesian / latent-variable", "Lasso": "Linear / Bayesian / latent-variable",
    "ElasticNet": "Linear / Bayesian / latent-variable",
    "BayesianRidge": "Linear / Bayesian / latent-variable", "PLS": "Linear / Bayesian / latent-variable",
    "MLP": "Neural networks", "DeepMLP": "Neural networks",
}
CATEGORY_STYLE = {
    "Gradient-boosted trees": ("#2166ac", "o"),
    "Bagged / randomized trees": ("#1a9850", "s"),
    "Kernel & instance-based": ("#e08214", "^"),
    "Linear / Bayesian / latent-variable": ("#762a83", "D"),
    "Neural networks": ("#b2182b", "*"),
}


def fig_pareto_frontier():
    pt = json.load(open(MODELS_DIR / "v5_pareto_timing.json"))
    names = list(pt.keys())
    times = np.array([pt[n]["fit_time_s"] for n in names])
    r2 = np.array([pt[n]["r2_mp_to_jarvis"] for n in names])

    order = np.argsort(times)
    times_s, r2_s = times[order], r2[order]
    frontier_t, frontier_r2 = [], []
    best_so_far = -np.inf
    for t, r in zip(times_s, r2_s):
        if r > best_so_far:
            frontier_t.append(t)
            frontier_r2.append(r)
            best_so_far = r

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ft = np.array(frontier_t + [times.max() * 1.3])
    fr = np.array(frontier_r2 + [frontier_r2[-1]])
    ax.fill_between(ft, 0, fr, step="post", color=GREEN, alpha=0.12,
                     label="Achievable region\n(non-dominated envelope)")
    ax.step(ft, fr, where="post", color=GREEN, lw=1.6, zorder=4)

    for cat, (color, marker) in CATEGORY_STYLE.items():
        idx = [i for i, n in enumerate(names) if MODEL_CATEGORY[n] == cat]
        ms = 85 if marker == "*" else 55
        ax.scatter(times[idx], r2[idx], s=ms, color=color, marker=marker,
                   edgecolor="black", linewidth=0.5, zorder=5, label=cat)

    ax.set_xscale("log")
    ax.set_xlabel("Training wall-clock time (s), MP\u2192JARVIS fit", fontsize=10.5)
    ax.set_ylabel("Cross-database $R^2$", fontsize=10.5)
    ax.tick_params(labelsize=9.5)
    ax.set_title("Accuracy-vs-cost Pareto frontier, 19 composition-only models", fontsize=10.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=9.5,
              handlelength=1.6, labelspacing=1.1, markerscale=1.1)
    save(fig, "fig9_pareto_frontier")


def fig_leave_family_out():
    lfo = json.load(open(MODELS_DIR / "v5_leave_family_out.json"))["results"]
    fams = list(lfo.keys())
    x = np.arange(len(fams))
    w = 0.35
    lfo_r2 = [lfo[f]["leave_family_out_r2"] for f in fams]
    matched_r2 = [lfo[f]["matched_random_split_r2"] for f in fams]

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    ax.bar(x - w / 2, matched_r2, width=w, color=GRAY, label="Matched random split\n(same held-out size)")
    ax.bar(x + w / 2, lfo_r2, width=w, color=ORANGE, label="Leave-family-out\n(entire family held out)")
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_ylabel("$R^2$, $\\log_{10}(\\varepsilon_{\\mathrm{total}})$, within Materials Project")
    ax.set_title("Within-database leave-one-chemical-family-out generalization")
    ax.axhline(0, color="black", lw=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    save(fig, "fig10_leave_family_out")


def figs_parity_all_models():
    model_order = ["XGBoost", "LightGBM", "CatBoost", "GradientBoosting", "RandomForest",
                   "ExtraTrees", "Bagging", "AdaBoost", "DecisionTree", "SVR", "kNN",
                   "GaussianProcess", "Ridge", "Lasso", "ElasticNet", "BayesianRidge",
                   "PLS", "MLP", "DeepMLP"]
    assert len(model_order) == 19
    halves = [model_order[:10], model_order[10:]]
    names_out = ["figs6_parity_all_models_1", "figs6b_parity_all_models_2"]
    for half, outname in zip(halves, names_out):
        ncols = 3
        nrows = int(np.ceil(len(half) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(8.8, 2.8 * nrows))
        axes = axes.ravel()
        for i, name in enumerate(half):
            ax = axes[i]
            arr = np.loadtxt(PARITY_DIR / f"{name}_mp_to_jarvis.csv", delimiter=",", skiprows=1)
            true_, pred_ = arr[:, 0], arr[:, 1]
            ax.scatter(true_, pred_, s=2, color="black", alpha=0.25, rasterized=True)
            lo, hi = min(true_.min(), pred_.min()), max(true_.max(), pred_.max())
            ax.plot([lo, hi], [lo, hi], color=RED, lw=0.8)
            r2 = 1 - np.sum((true_ - pred_) ** 2) / np.sum((true_ - true_.mean()) ** 2)
            ax.text(0.04, 0.92, f"{name}\n$R^2$={r2:.3f}", transform=ax.transAxes,
                    fontsize=7.2, va="top", ha="left")
            ax.set_xlabel("True $\\log_{10}(\\varepsilon_{\\mathrm{total}})$", fontsize=7.8)
            ax.set_ylabel("Pred.", fontsize=7.8)
            ax.tick_params(labelsize=7)
        for j in range(len(half), len(axes)):
            axes[j].axis("off")
        fig.suptitle("Materials Project \u2192 JARVIS-DFT zero-shot parity "
                     f"({'models 1-10' if outname.endswith('_1') else 'models 11-19'})",
                     fontsize=9.5, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        save(fig, outname)


def figs_shap_summary():
    s = json.load(open(MODELS_DIR / "v5_shap_summary.json"))["mean_abs_shap_by_property_group"]
    top = sorted(s.items(), key=lambda kv: kv[1])[-12:]
    labels = [PROP_LABELS.get(k, k) for k, _ in top]
    vals = [v for _, v in top]
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.barh(labels, vals, color=PURPLE)
    ax.set_xlabel("Mean $|$SHAP$|$, summed over each elemental-property group")
    ax.set_title("SHAP attribution (XGBoost, MP\u2192JARVIS, 1,000-compound sample)")
    save(fig, "figs7_shap_summary")


def figs_bias_variance():
    bv = json.load(open(MODELS_DIR / "v5_bias_variance.json"))
    labels = ["Near-metallic\n(transfer)", "Non-near-metallic\n(transfer)",
              "Near-metallic\n(JARVIS-internal)", "Non-near-metallic\n(JARVIS-internal)"]
    bias2 = [bv["mp_to_jarvis_transfer"]["near_metallic"]["bias2_mean"],
             bv["mp_to_jarvis_transfer"]["non_near_metallic"]["bias2_mean"],
             bv["jarvis_internal"]["near_metallic"]["bias2_mean"],
             bv["jarvis_internal"]["non_near_metallic"]["bias2_mean"]]
    var = [bv["mp_to_jarvis_transfer"]["near_metallic"]["variance_mean"],
           bv["mp_to_jarvis_transfer"]["non_near_metallic"]["variance_mean"],
           bv["jarvis_internal"]["near_metallic"]["variance_mean"],
           bv["jarvis_internal"]["non_near_metallic"]["variance_mean"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.bar(x, bias2, color=RED, label="Bias$^2$")
    ax.bar(x, var, bottom=bias2, color=BLUE, label="Variance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Mean squared error, $\\log_{10}(\\varepsilon_{\\mathrm{total}})$ ($B$=40 bootstrap refits)")
    ax.set_title("Bootstrap bias-variance decomposition")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    save(fig, "figs8_bias_variance")


def figs_uq_calibration():
    uq = json.load(open(MODELS_DIR / "v5_uq_calibration.json"))
    methods = ["ensemble", "gaussian_process"]
    labels = ["Bootstrap ensemble\n(B=30 XGBoost)", "Gaussian process\n(native uncertainty)"]
    cov90 = [uq[m]["coverage_at_90pct_nominal_z1.645"] for m in methods]
    cov95 = [uq[m]["coverage_at_95pct_nominal_z1.96"] for m in methods]
    rho = [uq[m]["spearman_uncertainty_vs_abs_error"] for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.6))
    x = np.arange(len(methods))
    w = 0.35
    axes[0].bar(x - w / 2, cov90, width=w, color=BLUE, label="Nominal 90%")
    axes[0].bar(x + w / 2, cov95, width=w, color=ORANGE, label="Nominal 95%")
    axes[0].axhline(0.90, color=BLUE, ls="--", lw=0.8)
    axes[0].axhline(0.95, color=ORANGE, ls="--", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylabel("Empirical coverage, MP\u2192JARVIS test set")
    axes[0].set_title("Calibration (coverage)", fontsize=8.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=7.5)

    axes[1].bar(x, rho, color=GREEN)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.5)
    axes[1].set_ylabel("Spearman $\\rho$(uncertainty, $|$error$|$)")
    axes[1].set_title("Ranking usefulness", fontsize=8.5)
    axes[1].axhline(0, color="black", lw=0.6)
    fig.tight_layout()
    save(fig, "figs9_uq_calibration")


if __name__ == "__main__":
    fig_sensitivity_cone()
    fig_pareto_frontier()
    fig_leave_family_out()
    figs_parity_all_models()
    figs_shap_summary()
    figs_bias_variance()
    figs_uq_calibration()
    print("All new figures built.")
