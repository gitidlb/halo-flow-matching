#!/usr/bin/env python3
"""Plot paired LH reconstruction differences as separate figures.

Positive values indicate improvement of the first model over the second.
Each row of the input CSV corresponds to one simulation.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def make_plot(groups, ylabel, title, output_base, rng, intervals):
    """Save one paired-comparison plot in PDF and PNG formats."""

    colors = ("#E69F00", "#009E73", "#0072B2")

    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    boxes = ax.boxplot(
        groups,
        positions=[1, 2, 3],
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

    for position, group, color, label in zip(
        (1, 2, 3),
        groups,
        colors,
        ("MLP vs CIC", "GNN vs CIC", "GNN vs MLP"),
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
            label=label,
        )

    # Offset mean/CI markers from the box and individual observations.
    for position, group, bounds in zip((1, 2, 3), groups, intervals):
        mean = float(np.mean(group))
        low, high = bounds
        ax.plot([position + 0.28] * 2, [low, high], color="black", lw=2, zorder=5)
        ax.scatter(position + 0.28, mean, marker="D", s=28, color="black",
                   zorder=6, label="Mean and 95% bootstrap CI" if position == 1 else None)

    ax.legend(
        loc="upper left",
        fontsize=8,
        frameon=True,
        framealpha=0.9,
    )
    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["MLP − CIC", "GNN − CIC", "GNN − MLP"])

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(
        left=0.16,
        right=0.98,
        bottom=0.20,
        top=0.90,
    )

    for extension in ("pdf", "png"):
        output_path = output_base.with_suffix(f".{extension}")

        fig.savefig(output_path, dpi=300)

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

    parser.add_argument("--n-bootstrap", type=int, default=10000)
    args = parser.parse_args()
    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be at least 100.")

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

    if set(sim_ids) != set(range(1900, 2000)):
        raise ValueError("Expected exactly 100 LH IDs, 1900--1999.")
    rows.sort(key=lambda row: int(row["sim_id"]))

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

    # Difference of paired differences; no independent model resampling.
    values["GNN_minus_MLP_Ck"] = (
        values["GNN_minus_CIC_Ck"] - values["MLP_minus_CIC_Ck"])
    values["MLP_minus_GNN_VRMSE"] = (
        values["CIC_minus_GNN_VRMSE"] - values["CIC_minus_MLP_VRMSE"])
    columns = columns + ("GNN_minus_MLP_Ck", "MLP_minus_GNN_VRMSE")

    # Check difference columns against original per-model metrics where available.
    for name, left, right in (
        ("GNN_minus_MLP_Ck", "GNN_Ck", "MLP_Ck"),
        ("MLP_minus_GNN_VRMSE", "MLP_VRMSE", "GNN_VRMSE"),
    ):
        if left in rows[0] and right in rows[0]:
            direct = np.array([float(r[left]) - float(r[right]) for r in rows])
            np.testing.assert_allclose(values[name], direct, rtol=1e-7, atol=1e-9)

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
    bootstrap_rng = np.random.default_rng(args.seed)
    # Each resampled index is a complete simulation-level paired comparison.
    indices = bootstrap_rng.integers(0, len(rows), size=(args.n_bootstrap, len(rows)))
    summaries, intervals = [], {}
    for name in columns:
        array = values[name]
        low, high = np.percentile(array[indices].mean(axis=1), [2.5, 97.5])
        q25, median, q75 = np.percentile(array, [25, 50, 75])
        intervals[name] = (low, high)
        summaries.append(dict(comparison=name, n=len(array), mean=array.mean(),
                              median=median, q25=q25, q75=q75, iqr=q75-q25,
                              mean_ci95_low=low, mean_ci95_high=high,
                              positive_count=int((array > 0).sum())))
    with (args.out_dir / "paired_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (args.out_dir / "paired_differences.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sim_id"] + list(columns))
        writer.writeheader()
        writer.writerows(dict(sim_id=r["sim_id"],
                              **{c: values[c][i] for c in columns})
                         for i, r in enumerate(rows))
    import json
    (args.out_dir / "bootstrap_settings.json").write_text(json.dumps(dict(
        seed=args.seed, n_bootstrap=args.n_bootstrap, confidence_level=0.95,
        method="paired simulation-level percentile bootstrap of the mean",
        sim_ids=[int(r["sim_id"]) for r in rows],
        box="25th--75th percentiles; median line; whiskers 1.5 IQR",
        markers="black diamond: mean; offset black bar: 95% bootstrap CI",
        vrmse_sign="second model minus first; positive means improvement",
        input_csv=str(args.csv.resolve())), indent=2) + "\n")
    for row in summaries:
        print("{comparison}: mean={mean:.6f}, IQR=[{q25:.6f}, {q75:.6f}], "
              "95% mean CI=[{mean_ci95_low:.6f}, {mean_ci95_high:.6f}], "
              "positive={positive_count}/{n}".format(**row))

    # Figure 1: cross-correlation improvement.
    make_plot(
        groups=[
            values["MLP_minus_CIC_Ck"],
            values["GNN_minus_CIC_Ck"],
            values["GNN_minus_MLP_Ck"],
        ],
        ylabel=(
            r"$\Delta C = "
            r"C_{\rm first} - C_{\rm second}$"
        ),
        title=(
            r"Cross-correlation "
            r"($k\leq k_{\rm Nyq}$)"
        ),
        output_base=(
            args.out_dir / "lh100_paired_ck"
        ),
        rng=rng,
        intervals=[intervals[c] for c in (
            "MLP_minus_CIC_Ck", "GNN_minus_CIC_Ck", "GNN_minus_MLP_Ck")],
    )

    # Figure 2: VRMSE reduction.
    make_plot(
        groups=[
            values["CIC_minus_MLP_VRMSE"],
            values["CIC_minus_GNN_VRMSE"],
            values["MLP_minus_GNN_VRMSE"],
        ],
        ylabel=(
            r"$\Delta {\rm VRMSE} = "
            r"{\rm VRMSE}_{\rm second} - "
            r"{\rm VRMSE}_{\rm first}$"
        ),
        title="Variance-normalized RMSE",
        output_base=(
            args.out_dir / "lh100_paired_vrmse"
        ),
        rng=rng,
        intervals=[intervals[c] for c in (
            "CIC_minus_MLP_VRMSE", "CIC_minus_GNN_VRMSE", "MLP_minus_GNN_VRMSE")],
    )

    print("\nSimulations:", len(rows))
    print(
        "Positive values indicate improvement "
        "of the first model over the second.\n"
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
