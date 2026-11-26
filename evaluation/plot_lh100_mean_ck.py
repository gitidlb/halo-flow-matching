
"""Plot mean C(k) across held-out LH simulations.

For each simulation and model:
    1. Average C(k) over conditional samples.
    2. Average the resulting curves across simulations.

The shaded band is a percentile bootstrap confidence interval for
the mean, resampling simulation IDs. It is not posterior uncertainty.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def load_curves(folder, sim_ids, expected_samples):
    """Load k and sample-averaged C(k) for every simulation."""
    curves = []
    reference_k = None

    for sim_id in sim_ids:
        k_path = folder / f"k_sim{sim_id}.npy"
        ck_path = folder / f"ck_sim{sim_id}.npy"

        if not k_path.is_file():
            raise FileNotFoundError(k_path)

        if not ck_path.is_file():
            raise FileNotFoundError(ck_path)

        k = np.asarray(np.load(k_path), dtype=np.float64)
        ck = np.asarray(np.load(ck_path), dtype=np.float64)

        if k.ndim != 1 or ck.ndim != 2:
            raise ValueError(
                f"Unexpected shape for sim {sim_id}: "
                f"k={k.shape}, C(k)={ck.shape}"
            )

        if ck.shape != (expected_samples, len(k)):
            raise ValueError(
                f"sim {sim_id}: expected C(k) shape "
                f"({expected_samples}, {len(k)}), got {ck.shape}"
            )

        if reference_k is None:
            reference_k = k
        elif k.shape != reference_k.shape or not np.allclose(
            k, reference_k
        ):
            raise ValueError(
                f"k grid differs for sim {sim_id} in {folder}"
            )

        # One C(k) curve per simulation.
        curves.append(ck.mean(axis=0))

    return reference_k, np.stack(curves, axis=0)


def bootstrap_mean_ci(curves, indices, batch_size=200):
    """Compute pointwise 95% percentile bootstrap CIs for the mean."""
    n_bootstrap = len(indices)
    n_k = curves.shape[1]
    bootstrap_means = np.empty(
        (n_bootstrap, n_k),
        dtype=np.float64,
    )

    for start in range(0, n_bootstrap, batch_size):
        end = min(start + batch_size, n_bootstrap)

        # Shape: (bootstrap batch, observations, k bins).
        bootstrap_means[start:end] = (
            curves[indices[start:end]].mean(axis=1)
        )

    low = np.percentile(bootstrap_means, 2.5, axis=0)
    high = np.percentile(bootstrap_means, 97.5, axis=0)

    return low, high


def main():
    parser = argparse.ArgumentParser(
        description="Compare mean C(k) across held-out LH simulations."
    )

    parser.add_argument("--cic-dir", type=Path, required=True)
    parser.add_argument("--mlp-dir", type=Path, required=True)
    parser.add_argument("--gnn-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)

    parser.add_argument("--sim-start", type=int, default=1900)
    parser.add_argument("--sim-end", type=int, default=1999)
    parser.add_argument("--samples-per-obs", type=int, default=10)

    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--box-size", type=float, default=1000.0)

    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.sim_end < args.sim_start:
        raise ValueError("--sim-end must be >= --sim-start")

    if args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be positive")

    if args.samples_per_obs <= 0:
        raise ValueError("--samples-per-obs must be positive")

    if args.grid_size <= 0 or args.box_size <= 0:
        raise ValueError("Grid size and box size must be positive")

    sim_ids = list(range(args.sim_start, args.sim_end + 1))
    n_obs = len(sim_ids)

    folders = {
        "CIC": args.cic_dir,
        "MLP": args.mlp_dir,
        "GNN": args.gnn_dir,
    }

    curves_by_model = {}
    reference_k = None

    for model, folder in folders.items():
        print(f"Loading {model}: {folder}")

        k, curves = load_curves(
            folder,
            sim_ids,
            args.samples_per_obs,
        )

        if reference_k is None:
            reference_k = k
        elif k.shape != reference_k.shape or not np.allclose(
            k, reference_k
        ):
            raise ValueError(f"{model} uses a different k grid")

        curves_by_model[model] = curves

    k_nyq = np.pi * args.grid_size / args.box_size

    # The plot focuses on the range used for the paper's summaries.
    keep = (
        np.isfinite(reference_k)
        & (reference_k > 0)
        & (reference_k <= k_nyq)
    )

    if not np.any(keep):
        raise ValueError("No k bins found below Nyquist.")

    k_plot = reference_k[keep]

    for model in curves_by_model:
        curves_by_model[model] = curves_by_model[model][:, keep]

        if not np.isfinite(curves_by_model[model]).all():
            raise ValueError(
                f"{model} has NaN or Inf in the plotted k range."
            )

    # The same resampled simulation IDs are used for all models,
    # preserving the paired structure.
    rng = np.random.default_rng(args.seed)

    indices = rng.integers(
        0,
        n_obs,
        size=(args.n_bootstrap, n_obs),
    )

    results = {}

    for model, curves in curves_by_model.items():
        print(f"Bootstrap: {model}")

        mean = curves.mean(axis=0)
        std = curves.std(axis=0, ddof=1) if n_obs > 1 else np.zeros_like(mean)

        low, high = bootstrap_mean_ci(curves, indices)

        results[model] = {
            "mean": mean,
            "std": std,
            "ci_low": low,
            "ci_high": high,
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save the plotted values and uncertainty intervals.
    csv_path = args.out_dir / "lh100_mean_ck_bootstrap.csv"

    columns = ["k_h_per_mpc"]

    for model in ("CIC", "MLP", "GNN"):
        columns.extend([
            f"{model}_mean",
            f"{model}_std_across_simulations",
            f"{model}_ci95_low",
            f"{model}_ci95_high",
        ])

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for i, kval in enumerate(k_plot):
            row = {"k_h_per_mpc": kval}

            for model in ("CIC", "MLP", "GNN"):
                row[f"{model}_mean"] = results[model]["mean"][i]
                row[f"{model}_std_across_simulations"] = (
                    results[model]["std"][i]
                )
                row[f"{model}_ci95_low"] = results[model]["ci_low"][i]
                row[f"{model}_ci95_high"] = results[model]["ci_high"][i]

            writer.writerow(row)

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.6, 4.6))

    colors = {
        "CIC": "#0072B2",
        "MLP": "#E69F00",
        "GNN": "#009E73",
    }

    for model in ("CIC", "MLP", "GNN"):
        result = results[model]

        ax.plot(
            k_plot,
            result["mean"],
            color=colors[model],
            linewidth=1.8,
            label=f"{model}–CFM",
        )

        ax.fill_between(
            k_plot,
            result["ci_low"],
            result["ci_high"],
            color=colors[model],
            alpha=0.16,
            linewidth=0,
        )

    ax.axvline(
        k_nyq,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=r"$k_{\rm Nyq}$",
    )

    ax.set_xscale("log")
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Mean cross-correlation $C(k)$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()

    for extension in ("pdf", "png"):
        path = args.out_dir / f"lh100_mean_ck_bootstrap.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("Saved:", path)

    plt.close(fig)

    print("Saved:", csv_path)
    print("Observations:", n_obs)
    print("Samples per observation:", args.samples_per_obs)
    print("Bootstrap resamples:", args.n_bootstrap)
    print(f"Nyquist: {k_nyq:.6f} h/Mpc")
    print("Shading: pointwise 95% bootstrap CI for the mean across simulations.")


if __name__ == "__main__":
    main()
