if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv("results/lambda_factor_results.csv")
    fig, ax = plt.subplots()
    for lam, g in df.groupby("lamda"):
        g = g.sort_values("f")
        ax.plot(g["f"], g["results"], marker="o", label=rf"$\lambda={lam:g}$")
    ax.set_xlabel("Number of latent factors $f$")
    ax.set_ylabel("Expected percentile rank (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/figures/lambda_factor_results.png", dpi=300)
