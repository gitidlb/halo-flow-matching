#!/usr/bin/env python3
"""Plot mean P(k), T(k), and C(k) across held-out simulations.

For each model:
  1. Compute the mean curve across samples for each simulation.
  2. Compute the mean of those curves across simulations.
  3. Bootstrap simulation IDs for a pointwise 95% CI of the mean.

For P(k), the mean truth spectrum is also plotted.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


MODELS = ("CIC", "MLP", "GNN")
METRICS = ("ck", "pk", "tk")

COLORS = {
    "CIC": "#0072B2",
    "MLP": "#E69F00",
    "GNN": "#009E73",
}


def load_simulation(folder, sim_id, expected_samples):
    """Load one simulation's k grid and sample-wise spectra."""

    k_path = folder / f"k_sim{sim_id}.npy"

    if not k_path.is_file():
        raise FileNotFoundError(k_path)

    k = np.asarray(np.load(k_path), dtype=np.float64)

    if k.ndim != 1:
        raise ValueError(
            f"{k_path}: expected a one-dimensional k array, got {k.shape}"
        )

    result = {}

    for metric in METRICS:
        path = folder / f"{metric}_sim{sim_id}.npy"

        if not path.is_file():
            raise FileNotFoundError(path)

        values = np.asarray(np.load(path), dtype=np.float64)

        expected_shape = (expected_samples, len(k))

        if values.shape != expected_shape:
            raise ValueError(
                f"{path}: expected shape {expected_shape}, "
                f"got {values.shape}"
            )

        # One curve per simulation: mean across generated samples.
        result[metric] = values.mean(axis=0)

    truth_path = folder / f"truth_pk_sim{sim_id}.npy"

    if not truth_path.is_file():
        raise FileNotFoundError(truth_path)

    truth_pk = np.asarray(np.load(truth_path), dtype=np.float64)

    if truth_pk.shape != k.shape:
        raise ValueError(
            f"{truth_path}: expected shape {k.shape}, "
            f"got {truth_pk.shape}"
        )

    return k, result, truth_pk


def bootstrap_mean_ci(curves, indices, batch_size=200):
    """Pointwise 95% percentile bootstrap CI for the mean curve."""

    n_bootstrap = len(indices)
    n_k = curves.shape[1]

    boot_means = np.empty(
        (n_bootstrap, n_k),
        dtype=np.float64,
    )

    for start in range(0, n_bootstrap, batch_size):
        end = min(start + batch_size, n_bootstrap)

        boot_means[start:end] = (
            curves[indices[start:end]].mean(axis=1)
        )

    return (
        np.percentile(boot_means, 2.5, axis=0),
        np.percentile(boot_means, 97.5, axis=0),
    )


def summarize(curves, bootstrap_indices):
    """Mean, between-simulation std, and bootstrap CI."""

    mean = curves.mean(axis=0)

    if len(curves) > 1:
        std = curves.std(axis=0, ddof=1)
    else:
        std = np.zeros_like(mean)

    low, high = bootstrap_mean_ci(curves, bootstrap_indices)

    return {
        "mean": mean,
        "std": std,
        "ci_low": low,
        "ci_high": high,
    }


def save_csv(path, k, model_results, truth_result=None):
    """Save one metric's plotted values and uncertainty intervals."""

    columns = ["k_h_per_mpc"]

    for model in MODELS:
        columns.extend([
            f"{model}_mean",
            f"{model}_std_across_simulations",
            f"{model}_ci95_low",
            f"{model}_ci95_high",
        ])

    if truth_result is not None:
        columns.extend([
            "truth_mean",
            "truth_std_across_simulations",
            "truth_ci95_low",
            "truth_ci95_high",
        ])

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for i, kval in enumerate(k):
            row = {"k_h_per_mpc": float(kval)}

            for model in MODELS:
                result = model_results[model]

                row[f"{model}_mean"] = result["mean"][i]
                row[f"{model}_std_across_simulations"] = result["std"][i]
                row[f"{model}_ci95_low"] = result["ci_low"][i]
                row[f"{model}_ci95_high"] = result["ci_high"][i]

            if truth_result is not None:
                row["truth_mean"] = truth_result["mean"][i]
                row["truth_std_across_simulations"] = truth_result["std"][i]
                row["truth_ci95_low"] = truth_result["ci_low"][i]
                row["truth_ci95_high"] = truth_result["ci_high"][i]

            writer.writerow(row)

    print("Saved:", path)


def plot_metric(
    metric,
    k,
    k_nyq,
    model_results,
    out_dir,
    truth_result=None,
):
    """Save a single metric plot in PDF and PNG formats."""

    fig, ax = plt.subplots(figsize=(5, 4))

    for model in MODELS:
        result = model_results[model]

        ax.plot(
            k,
            result["mean"],
            color=COLORS[model],
            linewidth=1.8,
            label=f"{model}–CFM",
        )

        ax.fill_between(
            k,
            result["ci_low"],
            result["ci_high"],
            color=COLORS[model],
            alpha=0.16,
            linewidth=0,
        )

    if metric == "pk":
        if truth_result is None:
            raise ValueError("Truth spectrum required for P(k).")

        ax.plot(
            k,
            truth_result["mean"],
            color="black",
            linestyle="--",
            linewidth=1.5,
            label="Mean ground truth",
        )

        ax.set_yscale("log")
        ax.set_ylabel(r"Mean power spectrum $P(k)$")

    elif metric == "tk":
        ax.axhline(
            1.0,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            label=r"$T(k)=1$",
        )

        ax.set_ylabel(r"Mean transfer function $T(k)$")

        ax.set_ylim(0.8, 1.4)
        ax.set_yticks(np.arange(0.8, 1.41, 0.1))

    elif metric == "ck":
        ax.set_ylabel(r"Mean cross-correlation $C(k)$")

    ax.axvline(
        k_nyq,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=r"$k_{\rm Nyq}$",
    )

    ax.set_xscale("linear")
    ax.set_xlim(0.0, 0.5)
    if k_nyq < 0.5:
        ax.axvspan(k_nyq, 0.5, facecolor="gray", alpha=0.12, zorder=0)
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.subplots_adjust(
        left=0.17,
        right=0.97,
        bottom=0.18,
        top=0.90,
    )

    for extension in ("pdf", "png"):
        path = out_dir / f"lh100_mean_{metric}_bootstrap.{extension}"
        fig.savefig(path, dpi=300)
        print("Saved:", path)

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot mean P(k), T(k), and C(k) across LH simulations."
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

    if args.samples_per_obs <= 0:
        raise ValueError("--samples-per-obs must be positive")

    if args.grid_size <= 0 or args.box_size <= 0:
        raise ValueError("--grid-size and --box-size must be positive")

    if args.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be positive")

    sim_ids = list(range(args.sim_start, args.sim_end + 1))
    n_obs = len(sim_ids)

    folders = {
        "CIC": args.cic_dir,
        "MLP": args.mlp_dir,
        "GNN": args.gnn_dir,
    }

    curves = {
        model: {metric: [] for metric in METRICS}
        for model in MODELS
    }

    truth_curves = []
    reference_k = None

    for sim_id in sim_ids:
        truth_reference = None

        for model in MODELS:
            k, spectra, truth_pk = load_simulation(
                folders[model],
                sim_id,
                args.samples_per_obs,
            )

            if reference_k is None:
                reference_k = k
            elif k.shape != reference_k.shape or not np.allclose(
                k,
                reference_k,
                equal_nan=True,
            ):
                raise ValueError(
                    f"Different k grid for {model} sim{sim_id}"
                )

            # Ensure all models used the same truth spectrum.
            if truth_reference is None:
                truth_reference = truth_pk
            elif not np.allclose(
                truth_pk,
                truth_reference,
                rtol=1e-5,
                atol=1e-10,
                equal_nan=True,
            ):
                raise ValueError(
                    f"Truth P(k) differs for {model} sim{sim_id}. "
                    "Check evaluation settings and input truth files."
                )

            for metric in METRICS:
                curves[model][metric].append(spectra[metric])

        truth_curves.append(truth_reference)

    k_nyq = np.pi * args.grid_size / args.box_size

    keep = (
        np.isfinite(reference_k)
        & (reference_k > 0)
        & (reference_k <= 0.5)
    )

    if not np.any(keep):
        raise ValueError("No positive k bins found at or below 0.5 h/Mpc.")

    k_plot = reference_k[keep]

    for model in MODELS:
        for metric in METRICS:
            array = np.stack(curves[model][metric], axis=0)[:, keep]

            if not np.isfinite(array).all():
                raise ValueError(
                    f"{model} {metric}: NaN or Inf in plotted k range."
                )

            if metric == "pk" and np.any(array <= 0):
                raise ValueError(
                    f"{model} P(k) contains non-positive values "
                    "in the plotted range."
                )

            curves[model][metric] = array

    truth_curves = np.stack(truth_curves, axis=0)[:, keep]

    if not np.isfinite(truth_curves).all():
        raise ValueError("Truth P(k) contains NaN or Inf.")

    if np.any(truth_curves <= 0):
        raise ValueError("Truth P(k) contains non-positive values.")

    # Identical bootstrap resamples are used for the three models
    # and ground truth, preserving the simulation pairing.
    rng = np.random.default_rng(args.seed)

    bootstrap_indices = rng.integers(
        0,
        n_obs,
        size=(args.n_bootstrap, n_obs),
    )

    results = {}

    for metric in METRICS:
        print(f"Computing bootstrap: {metric}")

        results[metric] = {
            model: summarize(
                curves[model][metric],
                bootstrap_indices,
            )
            for model in MODELS
        }

    truth_result = summarize(
        truth_curves,
        bootstrap_indices,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    for metric in METRICS:
        metric_truth = truth_result if metric == "pk" else None

        save_csv(
            args.out_dir / f"lh100_mean_{metric}_bootstrap.csv",
            k_plot,
            results[metric],
            truth_result=metric_truth,
        )

        plot_metric(
            metric,
            k_plot,
            k_nyq,
            results[metric],
            args.out_dir,
            truth_result=metric_truth,
        )

    print("\nDone.")
    print("Observations:", n_obs)
    print("Samples per observation:", args.samples_per_obs)
    print("Bootstrap resamples:", args.n_bootstrap)
    print("Bootstrap seed:", args.seed)
    print(f"Nyquist: {k_nyq:.6f} h/Mpc")
    print("Gray background: k above Nyquist; displayed x-range: 0 to 0.5 h/Mpc.")
    print(
        "Shading: pointwise 95% bootstrap CI for the mean "
        "across simulation IDs."
    )
    print(
        "Note: these are statistics of individual generated samples, "
        "averaged first within and then across observations."
    )


if __name__ == "__main__":
    main()
