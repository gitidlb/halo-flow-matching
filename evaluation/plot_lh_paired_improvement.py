#!/usr/bin/env python3
"""Plot paired LH reconstruction differences as separate figures.

Positive values indicate improvement relative to CIC.
Each row of the input CSV corresponds to one simulation.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def make_plot(groups, ylabel, title, output_base, rng):
    """Save one paired-comparison plot in PDF and PNG formats."""

    colors = ("#E69F00", "#009E73")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))

    boxes = ax.boxplot(
        groups,
        positions=[1, 2],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops={
            "color": "black",
            "linewidth": 1.5,
        },
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )

    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(0.22)

    for position, group, color in zip(
        (1, 2),
        groups,
        colors,
    ):
        jitter = rng.uniform(
            -0.14,
            0.14,
            size=len(group),
        )

        ax.scatter(
            position + jitter,
            group,
            s=15,
            color=color,
            alpha=0.55,
            edgecolors="none",
            zorder=3,
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["MLP − CIC", "GNN − CIC"])

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    for extension in ("pdf", "png"):
        output_path = output_base.with_suffix(f".{extension}")

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        print("Saved:", output_path)

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(
            "results/LH100-paired-comparison/"
            "paired_metrics_LH1900_1999.csv"
        ),
        help="CSV containing the paired metrics.",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "figures/LH100-paired-comparison"
        ),
        help="Directory for the saved plots.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for horizontal point jitter.",
    )

    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(
            f"CSV file not found: {args.csv}"
        )

    with args.csv.open(newline="") as handle:
        reader = csv.DictReader(handle)

        required = {
            "sim_id",
            "MLP_minus_CIC_Ck",
            "GNN_minus_CIC_Ck",
            "CIC_minus_MLP_VRMSE",
            "CIC_minus_GNN_VRMSE",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                "Missing CSV columns: "
                + ", ".join(sorted(missing))
            )

        rows = list(reader)

    if not rows:
        raise ValueError(
            "CSV has no simulation rows."
        )

    sim_ids = [int(row["sim_id"]) for row in rows]

    if len(sim_ids) != len(set(sim_ids)):
        raise ValueError(
            "Duplicate simulation IDs."
        )

    columns = (
        "MLP_minus_CIC_Ck",
        "GNN_minus_CIC_Ck",
        "CIC_minus_MLP_VRMSE",
        "CIC_minus_GNN_VRMSE",
    )

    values = {
        name: np.array(
            [float(row[name]) for row in rows],
            dtype=np.float64,
        )
        for name in columns
    }

    for name, array in values.items():
        if not np.isfinite(array).all():
            raise ValueError(
                f"Non-finite values in column: {name}"
            )

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(args.seed)

    # Figure 1: cross-correlation improvement.
    make_plot(
        groups=[
            values["MLP_minus_CIC_Ck"],
            values["GNN_minus_CIC_Ck"],
        ],
        ylabel=(
            r"$\Delta C = "
            r"C_{\rm model} - C_{\rm CIC}$"
        ),
        title=(
            r"Cross-correlation "
            r"($k\leq k_{\rm Nyq}$)"
        ),
        output_base=(
            args.out_dir / "lh100_paired_ck"
        ),
        rng=rng,
    )

    # Figure 2: VRMSE reduction.
    make_plot(
        groups=[
            values["CIC_minus_MLP_VRMSE"],
            values["CIC_minus_GNN_VRMSE"],
        ],
        ylabel=(
            r"$\Delta {\rm VRMSE} = "
            r"{\rm VRMSE}_{\rm CIC} - "
            r"{\rm VRMSE}_{\rm model}$"
        ),
        title="Variance-normalized RMSE",
        output_base=(
            args.out_dir / "lh100_paired_vrmse"
        ),
        rng=rng,
    )

    print("\nSimulations:", len(rows))
    print(
        "Positive values indicate improvement "
        "relative to CIC.\n"
    )

    for name in columns:
        array = values[name]

        print(
            "{}: mean={:.5f}, median={:.5f}, "
            "positive={}/{}".format(
                name,
                array.mean(),
                np.median(array),
                np.count_nonzero(array > 0),
                len(array),
            )
        )


if __name__ == "__main__":
    main()