#!/usr/bin/env python3
"""Plot paired C(k) improvement against the halo count."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def bootstrap_ci(values, rng, n_bootstrap):
    """Percentile bootstrap interval for the mean across simulations."""
    indices = rng.integers(
        0,
        len(values),
        size=(n_bootstrap, len(values)),
    )
    boot_means = values[indices].mean(axis=1)
    return np.percentile(boot_means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(
        description="Plot paired improvement versus halo abundance."
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be positive.")

    with args.csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("Input CSV has no rows.")

    required = [
        "sim_id",
        "halo_count",
        "MLP_minus_CIC_Ck",
        "GNN_minus_CIC_Ck",
    ]

    missing = [key for key in required if key not in rows[0]]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    sim_ids = np.array([int(row["sim_id"]) for row in rows])
    counts = np.array([int(row["halo_count"]) for row in rows])

    if len(np.unique(sim_ids)) != len(sim_ids):
        raise ValueError("Duplicate simulation IDs in CSV.")

    improvements = {
        "MLP": np.array([
            float(row["MLP_minus_CIC_Ck"]) for row in rows
        ]),
        "GNN": np.array([
            float(row["GNN_minus_CIC_Ck"]) for row in rows
        ]),
    }

    if (counts <= 0).any():
        raise ValueError("Halo counts must be positive.")

    for model, values in improvements.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{model} has NaN or Inf values.")

    # Sort only by halo count and split into three similarly sized groups.
    order = np.argsort(counts, kind="stable")
    groups = np.array_split(order, 3)
    group_names = ["Low", "Medium", "High"]

    rng = np.random.default_rng(args.seed)
    summary_rows = []

    for group_name, indices in zip(group_names, groups):
        group_counts = counts[indices]

        for model in ("MLP", "GNN"):
            values = improvements[model][indices]
            low, high = bootstrap_ci(values, rng, args.n_bootstrap)

            summary_rows.append({
                "group": group_name,
                "model": model,
                "n_simulations": len(indices),
                "min_halo_count": int(group_counts.min()),
                "max_halo_count": int(group_counts.max()),
                "mean_halo_count": float(group_counts.mean()),
                "mean_delta_ck": float(values.mean()),
                "median_delta_ck": float(np.median(values)),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_positive": int(np.count_nonzero(values > 0)),
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.out_dir / "halo_abundance_group_summary.csv"

    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0]),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "pdf.fonttype": 42,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    colors = {
        "MLP": "#E69F00",
        "GNN": "#009E73",
    }

    for model in ("MLP", "GNN"):
        # Small points: individual simulations.
        ax.scatter(
            counts,
            improvements[model],
            s=32,
            color=colors[model],
            alpha=0.55,
            edgecolors="none",
            label=f"{model}–CFM − CIC–CFM",
        )

        # Large points: group means, with bootstrap intervals.
        for row in summary_rows:
            if row["model"] != model:
                continue

            x = row["mean_halo_count"]
            y = row["mean_delta_ck"]
            yerr = np.array([
                [y - row["ci95_low"]],
                [row["ci95_high"] - y],
            ])

            ax.errorbar(
                x,
                y,
                yerr=yerr,
                fmt="o",
                markersize=10,
                color=colors[model],
                markeredgecolor="black",
                markeredgewidth=0.6,
                capsize=3,
                linewidth=1.3,
                zorder=4,
            )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("Number of halos in the input graph")
    ax.set_ylabel(
        r"$\Delta C = C_{\rm model} - C_{\rm CIC}$"
    )
    ax.set_title(r"Mean cross-correlation up to $k_{\rm Nyq}$")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.subplots_adjust(
        left=0.16,
        right=0.98,
        bottom=0.20,
        top=0.90,
    )

    for extension in ("pdf", "png"):
        path = args.out_dir / f"lh100_ck_vs_halo_count.{extension}"
        fig.savefig(path, dpi=300)
        print("Saved:", path)

    plt.close(fig)

    print("Saved:", summary_path)
    print("\nGroup summaries:")

    for row in summary_rows:
        print(
            f"{row['group']:6s} {row['model']}: "
            f"n={row['n_simulations']}, "
            f"halos={row['min_halo_count']:,}–"
            f"{row['max_halo_count']:,}, "
            f"mean ΔC={row['mean_delta_ck']:.5f}, "
            f"95% CI=[{row['ci95_low']:.5f}, "
            f"{row['ci95_high']:.5f}]"
        )


if __name__ == "__main__":
    main()
