#!/usr/bin/env python3
"""Plot paired cross-correlation improvement versus LH cosmology."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PARAMETERS = [
    ("Omega_m", r"$\Omega_{\rm m}$"),
    ("Omega_b", r"$\Omega_{\rm b}$"),
    ("h", r"$h$"),
    ("n_s", r"$n_{\rm s}$"),
    ("sigma_8", r"$\sigma_8$"),
]

COLORS = {
    "MLP": "#E69F00",
    "GNN": "#009E73",
}


def draw_panel(ax, x, mlp, gnn, xlabel):
    ax.scatter(
        x,
        mlp,
        s=25,
        color=COLORS["MLP"],
        alpha=0.6,
        edgecolors="none",
        label="MLP–CFM − CIC–CFM",
    )

    ax.scatter(
        x,
        gnn,
        s=25,
        color=COLORS["GNN"],
        alpha=0.6,
        edgecolors="none",
        label="GNN–CFM − CIC–CFM",
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(
        r"$\Delta C=C_{\rm model}-C_{\rm CIC}$"
    )
    ax.grid(alpha=0.25)


def main():
    parser = argparse.ArgumentParser(
        description="Plot paired improvement versus cosmological parameters."
    )

    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()

    if not args.csv.is_file():
        raise FileNotFoundError(args.csv)

    with args.csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        raise ValueError("Input CSV contains no rows.")

    required = [
        "sim_id",
        "MLP_minus_CIC_Ck",
        "GNN_minus_CIC_Ck",
    ] + [name for name, _ in PARAMETERS]

    missing = [name for name in required if name not in fields]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    ids = np.array([int(row["sim_id"]) for row in rows])

    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate simulation IDs in input CSV.")

    mlp = np.array([
        float(row["MLP_minus_CIC_Ck"])
        for row in rows
    ])

    gnn = np.array([
        float(row["GNN_minus_CIC_Ck"])
        for row in rows
    ])

    parameter_values = {
        name: np.array([float(row[name]) for row in rows])
        for name, _ in PARAMETERS
    }

    for name, values in [
        ("MLP difference", mlp),
        ("GNN difference", gnn),
        *parameter_values.items(),
    ]:
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN or Inf.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "pdf.fonttype": 42,
    })

    # Combined figure: five panels.
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12.5, 7.3),
        sharey=True,
    )

    axes = axes.flatten()

    for ax, (name, label) in zip(axes, PARAMETERS):
        draw_panel(
            ax,
            parameter_values[name],
            mlp,
            gnn,
            label,
        )

    # The sixth panel is unused.
    axes[-1].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
    )

    fig.tight_layout(rect=(0, 0.07, 1, 1))

    for extension in ("pdf", "png"):
        path = args.out_dir / (
            f"lh100_cosmology_dependence.{extension}"
        )
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("Saved:", path)

    plt.close(fig)

    # Separate figure for each parameter.
    for name, label in PARAMETERS:
        fig, ax = plt.subplots(figsize=(5.2, 4.2))

        draw_panel(
            ax,
            parameter_values[name],
            mlp,
            gnn,
            label,
        )

        ax.legend(frameon=False)
        fig.tight_layout()

        for extension in ("pdf", "png"):
            path = args.out_dir / (
                f"lh100_cosmology_{name}.{extension}"
            )
            fig.savefig(path, dpi=300, bbox_inches="tight")
            print("Saved:", path)

        plt.close(fig)

    print("\nSimulations:", len(rows))
    print("Input CSV:", args.csv)
    print("Positive ΔC means higher C(k) than CIC.")
    print(
        "Each point uses per-observation metrics averaged "
        "over the generated samples."
    )


if __name__ == "__main__":
    main()
