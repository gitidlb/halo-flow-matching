#!/usr/bin/env python3
"""Compare true and sampled IC statistics as a function of halo CIC field.

This adapts a common posterior diagnostic to halo-conditioned IC
reconstruction. Each voxel is assigned to a bin according to its late-time
halo CIC conditioning value. Within each bin, the script compares the mean and
standard deviation of the true initial-condition field against the distribution
of all posterior samples.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
    "FIDUCIAL": list(range(10)),
}


def ensure_3d(array, nside, name):
    array = np.asarray(array).squeeze()
    if array.size != nside**3:
        raise ValueError(f"{name} must contain {nside**3} values; got {array.shape}.")
    return array.reshape(nside, nside, nside)


def find_truth_file(truth_dir, sim_id, sim_index):
    candidates = [
        f"truth{sim_index}.npy", f"truth_{sim_index}.npy",
        f"truth_sim{sim_id}.npy", f"sim{sim_id}.npy",
        f"df_m_z=127_sim{sim_id}.npy", f"df_m_z=127_sim{sim_id:04d}.npy",
    ]
    for name in candidates:
        path = os.path.join(truth_dir, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Could not find truth for sim {sim_id} in {truth_dir}.")


def standardize(field, enabled):
    field = field.astype(np.float64)
    if not enabled:
        return field
    return (field - field.mean()) / field.std()


def load_samples(posterior_dir, nside, n_samples):
    path = os.path.join(posterior_dir, "sample0.npy")
    samples = np.load(path, mmap_mode="r")
    if samples.size % (nside**3) != 0:
        raise ValueError(f"Unexpected posterior sample shape: {samples.shape}")
    samples = samples.reshape(-1, nside, nside, nside)
    if samples.shape[0] < n_samples:
        raise ValueError(f"Only {samples.shape[0]} posterior samples found; need {n_samples}.")
    return samples[:n_samples], path


def bin_edges(values, n_bins, mode):
    if mode == "quantile":
        edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    else:
        lo, hi = np.quantile(values, [0.01, 0.99])
        edges = np.linspace(lo, hi, n_bins + 1)
    edges = np.unique(edges)
    if len(edges) < 3:
        raise ValueError("The halo CIC field has insufficient variation for binning.")
    return edges


def std_error_of_std(std, count):
    """Normal-approximation standard error for a standard deviation estimate."""
    return std / np.sqrt(max(2 * (count - 1), 1))


def binned_statistics(truth, samples, observation, n_bins, bin_mode):
    y = observation.ravel().astype(np.float64)
    x_truth = truth.ravel().astype(np.float64)
    sample_matrix = samples.reshape(samples.shape[0], -1)
    edges = bin_edges(y, n_bins, bin_mode)
    labels = np.clip(np.digitize(y, edges[1:-1]), 0, len(edges) - 2)

    result = {key: [] for key in (
        "y", "truth_mean", "truth_mean_se", "inferred_mean", "inferred_mean_se",
        "truth_std", "truth_std_se", "inferred_std", "inferred_std_se", "n_voxels",
    )}
    for idx in range(len(edges) - 1):
        mask = labels == idx
        n_voxels = int(mask.sum())
        if n_voxels < 2:
            continue
        truth_values = x_truth[mask]
        # Each posterior draw at each voxel is a realization from the inferred
        # conditional field distribution for the selected halo-CIC bin.
        inferred_values = np.asarray(sample_matrix[:, mask], dtype=np.float64).ravel()

        truth_mean = float(np.mean(truth_values))
        inferred_mean = float(np.mean(inferred_values))
        truth_std = float(np.std(truth_values, ddof=1))
        inferred_std = float(np.std(inferred_values, ddof=1))

        result["y"].append(float(np.mean(y[mask])))
        result["truth_mean"].append(truth_mean)
        result["truth_mean_se"].append(truth_std / np.sqrt(n_voxels))
        result["inferred_mean"].append(inferred_mean)
        result["inferred_mean_se"].append(inferred_std / np.sqrt(inferred_values.size))
        result["truth_std"].append(truth_std)
        result["truth_std_se"].append(std_error_of_std(truth_std, n_voxels))
        result["inferred_std"].append(inferred_std)
        result["inferred_std_se"].append(std_error_of_std(inferred_std, inferred_values.size))
        result["n_voxels"].append(n_voxels)

    return {key: np.asarray(value) for key, value in result.items()}


def plot_statistics(stats, observation_label, output_base, title):
    y = stats["y"]
    delta_mean = stats["inferred_mean"] - stats["truth_mean"]
    delta_std = stats["inferred_std"] - stats["truth_std"]
    delta_mean_se = np.sqrt(stats["inferred_mean_se"]**2 + stats["truth_mean_se"]**2)
    delta_std_se = np.sqrt(stats["inferred_std_se"]**2 + stats["truth_std_se"]**2)

    inferred_color = "#80a9d6"
    truth_color = "black"
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(6.6, 10.5),
                             gridspec_kw={"hspace": 0.03})

    axes[0].errorbar(y, stats["inferred_mean"], yerr=stats["inferred_mean_se"],
                      fmt="o", color=inferred_color, ecolor=inferred_color,
                      capsize=2, label="Inferred posterior samples")
    axes[0].errorbar(y, stats["truth_mean"], yerr=stats["truth_mean_se"],
                      fmt="o", color=truth_color, ecolor=truth_color,
                      capsize=2, label="Truth")
    axes[0].set_ylabel(r"Mean $\mu_x$")
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")

    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.5)
    axes[1].errorbar(y, delta_mean, yerr=delta_mean_se, fmt="o",
                      color=inferred_color, ecolor=inferred_color, capsize=2)
    axes[1].set_ylabel(r"$\Delta\mu_x$")

    axes[2].errorbar(y, stats["inferred_std"], yerr=stats["inferred_std_se"],
                      fmt="o", color=inferred_color, ecolor=inferred_color, capsize=2)
    axes[2].errorbar(y, stats["truth_std"], yerr=stats["truth_std_se"],
                      fmt="o", color=truth_color, ecolor=truth_color, capsize=2)
    axes[2].set_ylabel(r"Standard deviation $\sigma_x$")

    axes[3].axhline(0.0, color="black", linestyle="--", linewidth=1.5)
    axes[3].errorbar(y, delta_std, yerr=delta_std_se, fmt="o",
                      color=inferred_color, ecolor=inferred_color, capsize=2)
    axes[3].set_ylabel(r"$\Delta\sigma_x$")
    axes[3].set_xlabel(observation_label)

    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(title, y=0.995, fontsize=12)
    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot posterior IC statistics binned by late-time halo CIC field."
    )
    parser.add_argument("--posterior-dir", required=True)
    parser.add_argument("--truth-dir", required=True)
    parser.add_argument("--observation-path", required=True,
                        help="CIC halo conditioning field (.npy) for the same simulation.")
    parser.add_argument("--dataset", required=True, choices=SIM_IDS_BY_DATASET)
    parser.add_argument("--sim-id", required=True, type=int)
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument("--n-bins", type=int, default=30)
    parser.add_argument("--bin-mode", choices=("quantile", "linear"), default="quantile")
    parser.add_argument("--truth-normalization", choices=("per-field", "none"), default="per-field")
    parser.add_argument("--observation-label", default="Late-time CIC halo field $y$")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    if args.sim_id not in SIM_IDS_BY_DATASET[args.dataset]:
        raise ValueError(f"sim_id={args.sim_id} is not configured for {args.dataset}.")
    os.makedirs(args.out_dir, exist_ok=True)
    sim_index = SIM_IDS_BY_DATASET[args.dataset].index(args.sim_id)
    truth_path = find_truth_file(args.truth_dir, args.sim_id, sim_index)
    truth = ensure_3d(np.load(truth_path), args.nside, "truth")
    truth = standardize(truth, args.truth_normalization == "per-field")
    observation = ensure_3d(np.load(args.observation_path), args.nside, "observation")
    samples, sample_path = load_samples(args.posterior_dir, args.nside, args.n_samples)

    stats = binned_statistics(truth, samples, observation, args.n_bins, args.bin_mode)
    base = os.path.join(args.out_dir, f"posterior_binned_{args.dataset.lower()}_sim{args.sim_id}")
    plot_statistics(
        stats, args.observation_label, base,
        f"{args.dataset} simulation {args.sim_id}: {args.n_samples} posterior samples",
    )
    np.savez_compressed(base + "_statistics.npz", **stats)
    print(f"Truth: {truth_path}")
    print(f"Observation: {args.observation_path}")
    print(f"Samples: {sample_path}")
    print(f"Saved: {base}.pdf and {base}.png")


if __name__ == "__main__":
    main()
