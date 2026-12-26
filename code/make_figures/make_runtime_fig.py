if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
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
            "ytick.color": MUTED,
        }
    )

    df = pd.read_csv("results/lambda_factor_results.csv")
    df = df[df["lamda"] == 3.98].sort_values("f")
    df["total_seconds"] = df["fit_seconds"] + df["eval_seconds"]

    series = [
        ("fit_seconds", "Fit", BLUE, "-"),
        ("eval_seconds", "Evaluation", ORANGE, "-"),
        ("total_seconds", "Total", INK, "--"),
    ]

    # Least-squares fit of fit time to a + b*f, as a linear reference.
    A = np.c_[np.ones(len(df)), df["f"]]
    a, b = np.linalg.lstsq(A, df["fit_seconds"].values, rcond=None)[0]
    f_grid = np.geomspace(df["f"].min(), df["f"].max(), 400)

    for log in (True, False):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        if log:
            ax.set_xscale("log")
        for col, label, color, ls in series:
            ax.plot(
                df["f"], df[col], color=color, lw=2, ls=ls, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3,
            )

        ax.plot(
            f_grid, a + b * f_grid, color=BLUE, lw=1.4, ls=":", alpha=0.9,
            label=r"Linear fit to fit time: $a + b f$", zorder=2,
        )

        fs = sorted(df["f"].unique())
        if log:
            ax.xaxis.set_major_locator(FixedLocator(fs))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(min(fs) * 0.85, max(fs) * 1.15)
            ax.set_yscale("log")
            ax.set_ylim(70, 2800)
            ax.yaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000]))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.xaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 200]))
            ax.set_xlim(-5, max(fs) + 8)
            ax.set_ylim(0, None)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.tick_params(axis="x", labelsize=8.5)

        suffix = " (log scale)" if log else ""
        ax.set_xlabel(f"Number of latent factors $f${suffix}", labelpad=8)
        ax.set_ylabel(f"Time in seconds{suffix}", labelpad=8)

        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(length=0, pad=6)

        ax.legend(frameon=False, loc="upper left", fontsize=9, handlelength=2.2)

        fig.tight_layout()
        name = "runtime_results" if log else "runtime_results_linear"
        fig.savefig(f"results/figures/{name}.png", dpi=300, facecolor="white")
        plt.close(fig)
