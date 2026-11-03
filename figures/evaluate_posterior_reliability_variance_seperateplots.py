import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
    "FIDUCIAL": list(range(10)),
}


def ensure_3d(field, nside):
    field = np.asarray(field).squeeze()
    if field.size != nside**3:
        raise ValueError(
            f"Expected {nside}^3 values, but found array with shape {field.shape}."
        )
    return field.reshape(nside, nside, nside)


def find_truth_file(truth_dir, sim_id, sim_index):
    candidates = [
        f"truth{sim_index}.npy",
        f"truth_{sim_index}.npy",
        f"truth_sim{sim_id}.npy",
        f"sim{sim_id}.npy",
        f"df_m_z=127_sim{sim_id}.npy",
        f"df_m_z=127_sim{sim_id:04d}.npy",
    ]
    for name in candidates:
        path = os.path.join(truth_dir, name)
        if os.path.isfile(path):
            return path

    files = sorted(
        os.path.join(truth_dir, name)
        for name in os.listdir(truth_dir)
        if name.endswith(".npy")
    )
    for path in files:
        name = os.path.basename(path)
        if str(sim_id) in name or f"{sim_id:04d}" in name:
            return path

    if len(files) > sim_index:
        return files[sim_index]
    raise FileNotFoundError(f"No truth field found for sim {sim_id} in {truth_dir}")


def standardize_truth(truth, mode):
    truth = np.asarray(truth, dtype=np.float64)
    if mode == "none":
        return truth, {"mean": 0.0, "std": 1.0, "mode": "none"}

    mean = float(np.mean(truth))
    std = float(np.std(truth))
    if std <= 0:
        raise ValueError("Truth field has zero standard deviation.")
    return (truth - mean) / std, {
        "mean": mean,
        "std": std,
        "mode": "per_field_zero_mean_unit_variance",
    }


def load_samples(sample_path, nside, expected_samples):
    """Open a flattened sample array without loading every draw at once."""
    samples = np.load(sample_path, mmap_mode="r")
    if samples.size % (nside**3) != 0:
        raise ValueError(f"Unexpected sample array shape: {samples.shape}")

    samples = samples.reshape(-1, nside, nside, nside)
    if samples.shape[0] < expected_samples:
        raise ValueError(
            f"{sample_path} has {samples.shape[0]} samples; "
            f"expected at least {expected_samples}."
        )
    return samples[:expected_samples]


def streaming_mean_and_std(samples):
    """Numerically stable sample mean and sample standard deviation (ddof=1)."""
    n = 0
    mean = None
    m2 = None
    for sample in samples:
        x = np.asarray(sample, dtype=np.float64)
        n += 1
        if mean is None:
            mean = np.zeros_like(x)
            m2 = np.zeros_like(x)
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)

    if n < 2:
        raise ValueError("At least two posterior samples are required.")
    variance = m2 / (n - 1)
    return mean, np.sqrt(np.maximum(variance, 0.0))


def project(field, depth):
    return np.mean(field[:, :, :depth], axis=2)


def save_figure(fig, output_base):
    """Save one standalone figure as both PDF and high-resolution PNG."""
    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_map_panel(image, panel_title, cmap, output_base, title, *,
                   vmin=None, vmax=None, norm=None):
    """Save a standalone map panel with its own colorbar."""
    fig, ax = plt.subplots(figsize=(4.5, 4.0), constrained_layout=True)
    rendered = ax.imshow(
        image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, norm=norm
    )
    ax.set_title(panel_title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(rendered, ax=ax, fraction=0.047, pad=0.04)
    save_figure(fig, output_base)


def make_maps_figure(truth, mean, std, z, depth, output_base, title):
    truth_2d = project(truth, depth)
    mean_2d = project(mean, depth)
    std_2d = project(std, depth)
    z_2d = project(z, depth)

    field_limit = np.quantile(np.abs(np.concatenate([truth_2d.ravel(), mean_2d.ravel()])), 0.995)
    field_limit = max(float(field_limit), 1e-6)
    std_limit = max(float(np.quantile(std_2d, 0.995)), 1e-6)
    z_limit = max(float(np.quantile(np.abs(z_2d), 0.995)), 2.0)

    panels = [
        (truth_2d, "Ground truth", "viridis", -field_limit, field_limit, None, "map_ground_truth"),
        (mean_2d, "Posterior mean", "viridis", -field_limit, field_limit, None, "map_posterior_mean"),
        (std_2d, "Posterior std.", "inferno", 0.0, std_limit, None, "map_posterior_std"),
        (
            z_2d,
            r"Standardized residual $z$",
            "RdBu_r",
            None,
            None,
            TwoSlopeNorm(vmin=-z_limit, vcenter=0.0, vmax=z_limit),
            "map_standardized_residual",
        ),
    ]
    for image, panel_title, cmap, vmin, vmax, norm, suffix in panels:
        save_map_panel(
            image, panel_title, cmap, output_base + "_" + suffix, title,
            vmin=vmin, vmax=vmax, norm=norm,
        )


def make_mean_error_variance_figure(
    truth, mean, variance, depth, nside, box_size, output_base, title
):
    """Save full-volume posterior mean, signed error, and variance projections.

    All panels cover the complete transverse simulation volume. The signed
    error is posterior_mean - ground_truth: positive values are overestimates
    and negative values are underestimates. Variance is computed voxel-wise
    before projection, rather than from projected draws.
    """
    truth_2d = project(truth, depth)
    mean_2d = project(mean, depth)
    error_2d = mean_2d - truth_2d
    variance_2d = project(variance, depth)

    mean_limit = max(float(np.quantile(np.abs(mean_2d), 0.995)), 1e-6)
    error_limit = max(float(np.quantile(np.abs(error_2d), 0.995)), 1e-6)
    variance_vmin = float(np.quantile(variance_2d, 0.01))
    variance_vmax = float(np.quantile(variance_2d, 0.995))
    if variance_vmax <= variance_vmin:
        variance_vmax = variance_vmin + 1e-8

    extent = (0.0, float(box_size), 0.0, float(box_size))
    fig, ax = plt.subplots(figsize=(5.6, 4.7), constrained_layout=True)
    mean_image = ax.imshow(
        mean_2d,
        origin="lower",
        extent=extent,
        cmap="viridis",
        vmin=-mean_limit,
        vmax=mean_limit,
        interpolation="nearest",
    )
    ax.set_title("Posterior mean", fontsize=12)
    ax.set_xlabel(r"$x\;[h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$y\;[h^{-1}\,\mathrm{Mpc}]$")
    mean_colorbar = fig.colorbar(mean_image, ax=ax, fraction=0.047, pad=0.025)
    save_figure(fig, output_base + "_posterior_mean")

    fig, ax = plt.subplots(figsize=(5.6, 4.7), constrained_layout=True)
    error_image = ax.imshow(
        error_2d,
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-error_limit,
        vmax=error_limit,
        interpolation="nearest",
    )
    ax.set_title(r"Signed error $\mu_{\rm post}-x_{\rm true}$", fontsize=12)
    ax.set_xlabel(r"$x\;[h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$y\;[h^{-1}\,\mathrm{Mpc}]$")
    error_colorbar = fig.colorbar(error_image, ax=ax, fraction=0.047, pad=0.025)
    save_figure(fig, output_base + "_signed_error")

    fig, ax = plt.subplots(figsize=(5.6, 4.7), constrained_layout=True)
    variance_image = ax.imshow(
        variance_2d,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=variance_vmin,
        vmax=variance_vmax,
        interpolation="nearest",
    )
    ax.set_title("Posterior variance", fontsize=12)
    ax.set_xlabel(r"$x\;[h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$y\;[h^{-1}\,\mathrm{Mpc}]$")
    variance_colorbar = fig.colorbar(variance_image, ax=ax, fraction=0.047, pad=0.025)
    save_figure(fig, output_base + "_posterior_variance")

    return {
        "projection_depth_cells": int(depth),
        "projection_depth_mpc_h": float(depth * box_size / nside),
        "transverse_box_size_mpc_h": float(box_size),
        "mean_display_limit_quantile_0p995": mean_limit,
        "error_display_limit_quantile_0p995": error_limit,
        "variance_display_vmin_quantile_0p01": variance_vmin,
        "variance_display_vmax_quantile_0p995": variance_vmax,
    }


def make_uncertainty_error_figure(
    reconstruction_error, variance, depth, box_size, output_base, title, n_bins=20
):
    """Compare realized squared error against predicted posterior variance.

    Squared error and posterior variance have identical units. The right-hand
    panel bins voxels by predicted variance and compares the mean squared
    error (MSE) with the mean posterior variance. Perfect marginal agreement
    follows the diagonal MSE = variance.
    """
    squared_error_2d = project(reconstruction_error**2, depth)
    variance_2d = project(variance, depth)

    # Use identical color limits so the first two panels are directly
    # comparable. The 99.5th percentile preserves contrast.
    display_max = max(
        float(np.quantile(squared_error_2d, 0.995)),
        float(np.quantile(variance_2d, 0.995)),
        1e-8,
    )
    extent = (0.0, float(box_size), 0.0, float(box_size))

    flat_variance = variance.ravel()
    flat_squared_error = (reconstruction_error**2).ravel()
    edges = np.quantile(flat_variance, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        raise ValueError("Posterior variance has insufficient spread for binning.")

    bin_id = np.clip(np.digitize(flat_variance, edges[1:-1]), 0, len(edges) - 2)
    binned_variance, binned_mse = [], []
    for index in range(len(edges) - 1):
        in_bin = bin_id == index
        if np.any(in_bin):
            binned_variance.append(float(np.mean(flat_variance[in_bin])))
            binned_mse.append(float(np.mean(flat_squared_error[in_bin])))
    binned_variance = np.asarray(binned_variance)
    binned_mse = np.asarray(binned_mse)

    fig, ax = plt.subplots(figsize=(5.6, 4.7), constrained_layout=True)
    error_image = ax.imshow(
        squared_error_2d,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=0.0,
        vmax=display_max,
        interpolation="nearest",
    )
    ax.set_title(r"Squared error $(\mu_{\rm post}-x_{\rm true})^2$", fontsize=12)
    ax.set_xlabel(r"$x\;[h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$y\;[h^{-1}\,\mathrm{Mpc}]$")
    error_colorbar = fig.colorbar(error_image, ax=ax, fraction=0.047, pad=0.025)
    save_figure(fig, output_base + "_squared_error")

    fig, ax = plt.subplots(figsize=(5.6, 4.7), constrained_layout=True)
    variance_image = ax.imshow(
        variance_2d,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=0.0,
        vmax=display_max,
        interpolation="nearest",
    )
    ax.set_title("Posterior variance", fontsize=12)
    ax.set_xlabel(r"$x\;[h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$y\;[h^{-1}\,\mathrm{Mpc}]$")
    variance_colorbar = fig.colorbar(variance_image, ax=ax, fraction=0.047, pad=0.025)
    save_figure(fig, output_base + "_uncertainty_variance")

    max_axis = max(float(np.max(binned_variance)), float(np.max(binned_mse)), 1e-8)
    fig, ax = plt.subplots(figsize=(5.6, 4.7), constrained_layout=True)
    ax.plot([0.0, max_axis], [0.0, max_axis], "k--", linewidth=1.8,
                 label=r"Ideal: MSE $=$ variance")
    ax.plot(binned_variance, binned_mse, "o-", color="#c44e52", linewidth=1.8,
                 markersize=4.5, label="Variance bins")
    ax.set_xlabel("Mean posterior variance")
    ax.set_ylabel("Mean squared reconstruction error")
    # ax.set_title("Uncertainty--error consistency", fontsize=12)
    ax.set_xlim(0.0, max_axis)
    ax.set_ylim(0.0, max_axis)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True, loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    save_figure(fig, output_base + "_uncertainty_error_calibration")

    correlation = float(np.corrcoef(flat_variance, flat_squared_error)[0, 1])
    return {
        "n_variance_bins": int(len(binned_variance)),
        "variance_squared_error_pearson_r": correlation,
        "mean_squared_error": float(np.mean(flat_squared_error)),
        "mean_posterior_variance": float(np.mean(flat_variance)),
        "mse_to_variance_ratio": float(np.mean(flat_squared_error) / np.mean(flat_variance)),
    }


def make_coverage_figure(z_values, summary, output_base, title):
    finite_z = z_values[np.isfinite(z_values)]
    display_z = finite_z[(finite_z >= -5.0) & (finite_z <= 5.0)]

    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)

    bins = np.linspace(-5.0, 5.0, 81)
    ax.hist(
        display_z,
        bins=bins,
        density=True,
        color="#4c72b0",
        alpha=0.72,
        label="Voxel-wise standardized residuals",
    )

    x = np.linspace(-5.0, 5.0, 600)
    normal_pdf = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
    ax.plot(
        x,
        normal_pdf,
        color="black",
        linestyle="--",
        linewidth=2.0,
        label=r"$\mathcal{N}(0,1)$",
    )

    ax.set_xlabel(r"$z=(x_{\rm true}-\mu_{\rm post})/\sigma_{\rm post}$")
    ax.set_ylabel("Density")
    ax.set_xlim(-5.0, 5.0)

    # No title above the coverage plot.
    # ax.set_title(title, fontsize=11)

    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, frameon=True, loc="upper left")

    annotation = (
        f"mean(z) = {summary['z_mean']:.3f}\n"
        f"std(z) = {summary['z_std']:.3f}\n"
        f"P(|z| ≤ 1) = {summary['coverage_1sigma']:.3f}\n"
        f"P(|z| ≤ 1.96) = {summary['coverage_95']:.3f}"
    )
    ax.text(
        0.98,
        0.04,
        annotation,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    fig.savefig(output_base + "_coverage.pdf", bbox_inches="tight")
    fig.savefig(output_base + "_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate posterior uncertainty and marginal coverage for one IC reconstruction."
    )
    parser.add_argument("--posterior-dir", required=True,
                        help="Directory containing sample0.npy from the 100-sample run.")
    parser.add_argument("--truth-dir", required=True)
    parser.add_argument("--dataset", required=True, choices=SIM_IDS_BY_DATASET)
    parser.add_argument("--sim-id", required=True, type=int)
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument(
        "--box-size",
        type=float,
        default=1000.0,
        help=r"Simulation box side length in h^-1 Mpc (default: 1000).",
    )
    parser.add_argument(
        "--projection-depth",
        type=int,
        default=16,
        help="Depth of 2-D projection in cells; 16 cells correspond to 125 h^-1 Mpc.",
    )
    parser.add_argument("--sigma-floor", type=float, default=1e-6,
                        help="Numerical floor used only in the z-score denominator.")
    parser.add_argument("--truth-normalization", choices=("per-field", "none"),
                        default="per-field",
                        help="Use per-field normalization when this matches training preprocessing.")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    if not 1 <= args.projection_depth <= args.nside:
        raise ValueError("--projection-depth must be between 1 and nside.")
    if args.sim_id not in SIM_IDS_BY_DATASET[args.dataset]:
        raise ValueError(f"sim_id={args.sim_id} is not a configured {args.dataset} test ID.")

    os.makedirs(args.out_dir, exist_ok=True)
    sim_index = SIM_IDS_BY_DATASET[args.dataset].index(args.sim_id)
    truth_path = find_truth_file(args.truth_dir, args.sim_id, sim_index)
    truth_raw = ensure_3d(np.load(truth_path), args.nside)
    truth, normalization = standardize_truth(truth_raw, args.truth_normalization)

    sample_path = os.path.join(args.posterior_dir, "sample0.npy")
    samples = load_samples(sample_path, args.nside, args.n_samples)
    mean, std = streaming_mean_and_std(samples)
    variance = std**2
    reconstruction_error = mean - truth

    z = (truth - mean) / np.maximum(std, args.sigma_floor)
    finite = np.isfinite(z)
    z_values = z[finite]

    summary = {
        "dataset": args.dataset,
        "sim_id": args.sim_id,
        "n_samples": args.n_samples,
        "n_voxels": int(z_values.size),
        "truth_path": truth_path,
        "sample_path": sample_path,
        "truth_normalization": normalization,
        "sigma_floor": args.sigma_floor,
        "z_mean": float(np.mean(z_values)),
        "z_std": float(np.std(z_values)),
        "coverage_1sigma": float(np.mean(np.abs(z_values) <= 1.0)),
        "coverage_95": float(np.mean(np.abs(z_values) <= 1.96)),
        "posterior_std_mean": float(np.mean(std)),
        "posterior_std_median": float(np.median(std)),
        "posterior_variance_mean": float(np.mean(variance)),
        "posterior_variance_median": float(np.median(variance)),
        "posterior_mean_rmse": float(np.sqrt(np.mean(reconstruction_error**2))),
        "posterior_mean_mae": float(np.mean(np.abs(reconstruction_error))),
    }

    base = os.path.join(args.out_dir, f"posterior_reliability_{args.dataset.lower()}_sim{args.sim_id}")
    np.savez_compressed(
        base + "_fields.npz",
        truth=truth.astype(np.float32),
        posterior_mean=mean.astype(np.float32),
        posterior_std=std.astype(np.float32),
        posterior_variance=variance.astype(np.float32),
        posterior_mean_error=reconstruction_error.astype(np.float32),
        standardized_residual=z.astype(np.float32),
    )
    title = f"{args.dataset} simulation {args.sim_id}: {args.n_samples} posterior samples"
    make_maps_figure(truth, mean, std, z, args.projection_depth, base, title)
    variance_display = make_mean_error_variance_figure(
        truth, mean, variance, args.projection_depth, args.nside, args.box_size, base, title
    )
    summary["variance_figure"] = variance_display
    summary["uncertainty_error_diagnostic"] = make_uncertainty_error_figure(
        reconstruction_error, variance, args.projection_depth, args.box_size, base, title
    )
    with open(base + "_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    make_coverage_figure(z_values, summary, base, title)

    print(json.dumps(summary, indent=2))
    print("Saved:")
    print(f"  {base}_map_ground_truth.pdf")
    print(f"  {base}_map_posterior_mean.pdf")
    print(f"  {base}_posterior_mean.pdf")
    print(f"  {base}_map_posterior_std.pdf")
    print(f"  {base}_map_standardized_residual.pdf")
    print(f"  {base}_signed_error.pdf")
    print(f"  {base}_posterior_variance.pdf")
    print(f"  {base}_squared_error.pdf")
    print(f"  {base}_uncertainty_variance.pdf")
    print(f"  {base}_uncertainty_error_calibration.pdf")
    print(f"  {base}_coverage.pdf")
    print(f"  {base}_summary.json")
    print(f"  {base}_fields.npz")


if __name__ == "__main__":
    main()