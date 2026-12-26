if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "mathtext.fontset": "stixsans",
        }
    )

    # lambda_factor_results.csv is written by run_factor_diffs.py; the paper uses the tuned lambda.
    df = pd.read_csv("results/lambda_factor_results.csv")
    df = df[df["lamda"] == 3.98].sort_values("f")

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.set_xscale("log")
    ax.plot(
        df["f"], df["results"], color=BLUE, lw=2, marker="o", ms=6,
        markeredgecolor="white", markeredgewidth=1.2, zorder=3,
    )

    best = df.loc[df["results"].idxmin()]
    ax.annotate(
        f"Best: {best['results']:.2f}% at $f={int(best['f'])}$",
        xy=(best["f"], best["results"]),
        xytext=(best["f"] * 0.9, best["results"] + 2.0),
        fontsize=9, color=INK, ha="center",
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )

    fs = sorted(df["f"].unique())
    ax.xaxis.set_major_locator(FixedLocator(fs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlim(min(fs) * 0.85, max(fs) * 1.15)
    ax.set_ylim(0, None)

    ax.set_xlabel("Number of latent factors $f$ (log scale)", labelpad=8)
    ax.set_ylabel("Expected percentile rank (%, lower is better)", labelpad=8)

    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(length=0, pad=6)

    fig.tight_layout()
    fig.savefig("results/figures/factor_results.png", dpi=300, facecolor="white")
