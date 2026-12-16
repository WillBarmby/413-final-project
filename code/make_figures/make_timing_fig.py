"""Fit vs evaluation time for each model (results/fit_and_eval_results.csv).

Run from the project root. Dot plot on a log axis: the times span five
orders of magnitude, and bars on a log axis would encode an arbitrary baseline.
"""

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    BLUE, ORANGE = "#257de0", "#f47230"
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    )

    df = pd.read_csv("results/fit_and_eval_results.csv").set_index("model")
    order = [
        ("als", "Latent factor (ALS)"),
        ("knn", "Neighborhood"),
        ("popularity", "Popularity"),
    ]

    def fmt(s):
        return f"{s:,.0f} s" if s >= 10 else (f"{s:.1f} s" if s >= 1 else f"{s:.2f} s")

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for y, (key, _) in enumerate(order):
        fit, ev = df.loc[key, "fit_seconds"], df.loc[key, "eval_seconds"]
        ax.plot([fit, ev], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter(fit, y, s=60, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3,
                   label="Fit" if y == 0 else None)
        ax.scatter(ev, y, s=60, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=3,
                   label="Evaluation" if y == 0 else None)
        # label the left-hand dot to its left and the right-hand dot to its right
        (lo, lo_c), (hi, hi_c) = sorted([(fit, BLUE), (ev, ORANGE)])
        ax.annotate(fmt(lo), (lo, y), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9, color=INK)
        ax.annotate(fmt(hi), (hi, y), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color=INK)

    ax.set_xscale("log")
    ax.set_xlim(0.004, 40000)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100, 1000, 10000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(range(len(order)), [name for _, name in order])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel("Time in seconds (log scale)", labelpad=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0, pad=6)
    ax.legend(frameon=False, loc="lower left", fontsize=9, bbox_to_anchor=(0.0, 1.0),
              ncol=2, borderaxespad=0.3)
    fig.tight_layout()
    fig.savefig("results/figures/model_timing.png", dpi=300, facecolor="white")
