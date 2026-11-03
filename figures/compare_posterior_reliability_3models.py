#!/usr/bin/env python3
"""Compare posterior reliability and Fourier-space diversity for three CFM models.

For one fixed halo observation, the script evaluates ensembles of conditional
initial-condition samples from CIC-CFM, MLP-CFM, and GNN-CFM. It writes:

1. standardized-residual/PICP figure,
2. uncertainty--error calibration figure,
3. combined posterior-reliability figure,
4. diversity-power-spectrum figure,
5. JSON and LaTex summaries.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from nbodykit import setup_logging
from nbodykit.lab import ArrayMesh, FFTPower


SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
    "FIDUCIAL": list(range(10)),
}

MODEL_SPECS = {
    "CIC-CFM": ("#d62728", "cic_posterior_dir"),
    "MLP-CFM": ("#ff7f0e", "mlp_posterior_dir"),
    "GNN-CFM": ("#2ca02c", "gnn_posterior_dir"),
}


def ensure_3d(field, nside):
    field = np.asarray(field).squeeze()

    if field.size != nside**3:
        raise ValueError(f"Expected {nside}^3 values, found {field.shape}.")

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

    raise FileNotFoundError(
        f"No truth field found for simulation {sim_id} in {truth_dir}"
    )


def standardize_truth(truth, mode):
    truth = np.asarray(truth, dtype=np.float64)

    if mode == "none":
        return truth, {"mode": "none", "mean": 0.0, "std": 1.0}

    mean = float(np.mean(truth))
    std = float(np.std(truth))

    if std <= 0:
        raise ValueError("Truth field has zero standard deviation.")

    return (
        (truth - mean) / std,
        {
            "mode": "per_field_zero_mean_unit_variance",
            "mean": mean,
            "std": std,
        },
    )


def load_samples(posterior_dir, nside, n_samples):
    path = os.path.join(posterior_dir, "sample0.npy")

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing sample file: {path}")

    samples = np.load(path, mmap_mode="r")

    if samples.size % (nside**3) != 0:
        raise ValueError(f"Unexpected sample shape in {path}: {samples.shape}")

    samples = samples.reshape(-1, nside, nside, nside)

    if samples.shape[0] < n_samples:
        raise ValueError(
            f"{path} has {samples.shape[0]} samples; need {n_samples}."
        )

    return samples[:n_samples], path


def streaming_mean_and_std(samples):
    """Voxel-wise posterior mean and unbiased standard deviation."""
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

    std = np.sqrt(np.maximum(m2 / (n - 1), 0.0))
    return mean, std


def power_spectrum(field, box_size, kmax):
    """Return isotropic 3D power spectrum, excluding k=0."""
    mesh = ArrayMesh(
        np.asarray(field, dtype=np.float32),
        BoxSize=box_size,
    )

    result = FFTPower(mesh, mode="1d", kmax=kmax).power
    power = np.asarray(result["power"].real)
    k = np.asarray(result["k"])

    valid = (k > 0.0) & np.isfinite(power) & (power > 0.0)

    return k[valid], power[valid]


def diversity_power_spectrum(samples, posterior_mean, truth, box_size, kmax):
    """Estimate P_div(k)/P_true(k) from posterior-sample deviations."""
    k_ref, p_truth = power_spectrum(truth, box_size, kmax)

    summed_power = np.zeros_like(p_truth, dtype=np.float64)
    n = 0

    for sample in samples:
        deviation = (
            np.asarray(sample, dtype=np.float32)
            - posterior_mean.astype(np.float32)
        )

        k, p_dev = power_spectrum(deviation, box_size, kmax)

        if k.shape != k_ref.shape or not np.allclose(k, k_ref):
            raise RuntimeError(
                "Inconsistent k bins while computing diversity power."
            )

        summed_power += p_dev
        n += 1

    if n < 2:
        raise ValueError("At least two posterior samples are required.")

    p_div = summed_power / (n - 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = p_div / p_truth

    valid = np.isfinite(ratio) & (ratio > 0.0)

    return (
        k_ref[valid],
        p_div[valid],
        p_truth[valid],
        ratio[valid],
    )


def binned_calibration(variance, squared_error, n_bins):
    flat_variance = variance.ravel()
    flat_error = squared_error.ravel()

    edges = np.unique(
        np.quantile(flat_variance, np.linspace(0.0, 1.0, n_bins + 1))
    )

    if len(edges) < 3:
        raise ValueError(
            "Posterior variance has insufficient spread for binning."
        )

    bin_id = np.clip(
        np.digitize(flat_variance, edges[1:-1]),
        0,
        len(edges) - 2,
    )

    mean_variance = []
    mean_error = []

    for index in range(len(edges) - 1):
        selected = bin_id == index

        if np.any(selected):
            mean_variance.append(float(np.mean(flat_variance[selected])))
            mean_error.append(float(np.mean(flat_error[selected])))

    return np.asarray(mean_variance), np.asarray(mean_error)


def log_k_band_summary(k, diversity_ratio):
    """Mean diversity ratio in three equal-width log-k bands."""
    log_k = np.log10(k)
    edges = np.linspace(log_k.min(), log_k.max(), 4)

    output = {}
    labels = ("large_scale", "intermediate_scale", "small_scale")

    for label, lo, hi in zip(labels, edges[:-1], edges[1:]):
        selected = (
            (log_k >= lo)
            & (
                (log_k < hi)
                if label != labels[-1]
                else (log_k <= hi)
            )
        )
        output[label] = float(np.mean(diversity_ratio[selected]))

    return output


def evaluate_model(
    name,
    posterior_dir,
    truth,
    nside,
    n_samples,
    sigma_floor,
    n_bins,
    box_size,
    kmax,
):
    samples, sample_path = load_samples(
        posterior_dir,
        nside,
        n_samples,
    )

    mean, std = streaming_mean_and_std(samples)
    variance = std**2

    error = mean - truth
    squared_error = error**2

    z = (truth - mean) / np.maximum(std, sigma_floor)
    z_values = z[np.isfinite(z)]

    bin_var, bin_mse = binned_calibration(
        variance,
        squared_error,
        n_bins,
    )

    k, p_div, p_truth, diversity_ratio = diversity_power_spectrum(
        samples,
        mean,
        truth,
        box_size,
        kmax,
    )

    return {
        "sample_path": sample_path,
        "z": z_values,
        "binned_variance": bin_var,
        "binned_mse": bin_mse,
        "picp_68": float(np.mean(np.abs(z_values) <= 1.0)),
        "picp_95": float(np.mean(np.abs(z_values) <= 1.96)),
        "z_mean": float(np.mean(z_values)),
        "z_std": float(np.std(z_values)),
        "posterior_mean_rmse": float(np.sqrt(np.mean(squared_error))),
        "mean_posterior_variance": float(np.mean(variance)),
        "mean_squared_error": float(np.mean(squared_error)),
        "mse_to_variance_ratio": float(
            np.mean(squared_error) / np.mean(variance)
        ),
        "variance_squared_error_pearson_r": float(
            np.corrcoef(
                variance.ravel(),
                squared_error.ravel(),
            )[0, 1]
        ),
        "k": k,
        "diversity_power": p_div,
        "truth_power": p_truth,
        "diversity_ratio": diversity_ratio,
        "diversity_ratio_logk_bands": log_k_band_summary(
            k,
            diversity_ratio,
        ),
    }


def json_summary(values):
    keys = (
        "sample_path",
        "picp_68",
        "picp_95",
        "z_mean",
        "z_std",
        "posterior_mean_rmse",
        "mean_posterior_variance",
        "mean_squared_error",
        "mse_to_variance_ratio",
        "variance_squared_error_pearson_r",
        "diversity_ratio_logk_bands",
    )

    return {key: values[key] for key in keys}


def save_latex_metrics_table(
    results,
    output_path,
    dataset,
    sim_id,
    n_samples,
):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        (
            r"Model & Posterior-mean RMSE $\downarrow$ & "
            r"PICP$_{68}$ & PICP$_{95}$ & MSE/variance \\"
        ),
        r"\midrule",
    ]

    for name, values in results.items():
        lines.append(
            f"{name} & {values['posterior_mean_rmse']:.3f} & "
            f"{values['picp_68']:.3f} & "
            f"{values['picp_95']:.3f} & "
            f"{values['mse_to_variance_ratio']:.3f} \\\\"
        )

    lines.extend([
        r"Ideal calibration & -- & 0.683 & 0.950 & 1.000 \\",
        r"\bottomrule",
        r"\end{tabular}",
        (
            r"\caption{Posterior-reliability evaluation for a representative "
            f"held-out {dataset.title()} realization (simulation {sim_id}) "
            f"using {n_samples} conditional samples per model. PICP denotes "
            r"the prediction interval coverage probability for Gaussian "
            r"central 68\% and 95\% intervals.}"
        ),
        r"\label{tab:posterior_reliability}",
        r"\end{table}",
        "",
    ])

    with open(output_path, "w") as handle:
        handle.write("\n".join(lines))


def save_figure(fig, output_base):
    """Save one figure as PDF and PNG."""
    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_standardized_residuals(ax, results):
    bins = np.linspace(-5.0, 5.0, 81)
    x = np.linspace(-5.0, 5.0, 600)
    normal_pdf = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)

    ax.plot(
        x,
        normal_pdf,
        "k--",
        linewidth=2.0,
        label=r"$\mathcal{N}(0,1)$",
    )

    for name, values in results.items():
        color = MODEL_SPECS[name][0]
        z = values["z"]
        z = z[(z >= -5.0) & (z <= 5.0)]

        density, edges = np.histogram(
            z,
            bins=bins,
            density=True,
        )

        centers = 0.5 * (edges[:-1] + edges[1:])

        ax.plot(
            centers,
            density,
            color=color,
            linewidth=2.0,
            label=(
                f"{name}: "
                f"PICP$_{{68}}$={values['picp_68']:.3f}"
            ),
        )

    ax.set_xlabel(
        r"$z=(x_{\rm true}-\mu_{\rm post})/\sigma_{\rm post}$"
    )
    ax.set_ylabel("Density")
    ax.set_xlim(-5.0, 5.0)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, frameon=True, loc="upper left")


def plot_variance_calibration(ax, results):
    ax.axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label="Ideal calibration",
    )

    for name, values in results.items():
        n_points = len(values["binned_variance"])
        quantile_centers = (
            np.arange(n_points) + 0.5
        ) / n_points

        calibration_ratio = (
            values["binned_mse"]
            / np.maximum(values["binned_variance"], 1e-12)
        )

        ax.plot(
            quantile_centers,
            calibration_ratio,
            "o-",
            color=MODEL_SPECS[name][0],
            linewidth=2.0,
            markersize=4.5,
            label=name,
        )

    ax.set_xlabel("Posterior-variance quantile")
    ax.set_ylabel(
        r"Binned MSE / binned posterior variance"
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.5)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, frameon=True, loc="best")


def make_standardized_residual_figure(results, output_base):
    fig, ax = plt.subplots(
        figsize=(5.5, 4.0),
        constrained_layout=True,
    )

    plot_standardized_residuals(ax, results)
    save_figure(fig, output_base)


def make_calibration_figure(results, output_base):
    fig, ax = plt.subplots(
        figsize=(5.5, 4.0),
        constrained_layout=True,
    )

    plot_variance_calibration(ax, results)
    save_figure(fig, output_base)


def make_reliability_figure(results, output_base):
    """Combined two-panel reliability figure."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.0, 4.0),
        constrained_layout=True,
    )

    plot_standardized_residuals(axes[0], results)
    plot_variance_calibration(axes[1], results)

    save_figure(fig, output_base)


def make_diversity_figure(results, output_base, nside, box_size):
    fig, ax = plt.subplots(
        figsize=(5.7, 4.1),
        constrained_layout=True,
    )

    for name, values in results.items():
        ax.plot(
            values["k"],
            values["diversity_ratio"],
            color=MODEL_SPECS[name][0],
            linewidth=2.2,
            label=name,
        )

    k_nyquist = np.pi * nside / box_size

    ax.axvspan(
        k_nyquist,
        ax.get_xlim()[1],
        color="#8ecae6",
        alpha=0.20,
        label=r"$k>k_{\rm Nyq}$",
    )

    ax.axvline(
        k_nyquist,
        color="#1d4e89",
        linestyle="--",
        linewidth=1.3,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$P_{\rm div}(k) / P_{\rm true}(k)$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=True, fontsize=8, loc="best")

    save_figure(fig, output_base)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare PICP, calibration, and diversity spectra "
            "for three CFM models."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=SIM_IDS_BY_DATASET,
    )
    parser.add_argument("--sim-id", required=True, type=int)
    parser.add_argument("--cic-posterior-dir", required=True)
    parser.add_argument("--mlp-posterior-dir", required=True)
    parser.add_argument("--gnn-posterior-dir", required=True)
    parser.add_argument("--truth-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument("--box-size", type=float, default=1000.0)
    parser.add_argument("--kmax", type=float, default=1.0)
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--n-bins", type=int, default=12)
    parser.add_argument("--sigma-floor", type=float, default=1e-6)

    parser.add_argument(
        "--truth-normalization",
        choices=("per-field", "none"),
        default="per-field",
    )

    args = parser.parse_args()

    setup_logging("warning")

    sim_ids = SIM_IDS_BY_DATASET[args.dataset]

    if args.sim_id not in sim_ids:
        raise ValueError(
            f"sim_id={args.sim_id} is not in "
            f"{args.dataset}: {sim_ids}"
        )

    sim_index = sim_ids.index(args.sim_id)
    os.makedirs(args.out_dir, exist_ok=True)

    truth_path = find_truth_file(
        args.truth_dir,
        args.sim_id,
        sim_index,
    )

    truth = ensure_3d(
        np.load(truth_path),
        args.nside,
    )

    truth, truth_metadata = standardize_truth(
        truth,
        "per-field"
        if args.truth_normalization == "per-field"
        else "none",
    )

    posterior_dirs = {
        "CIC-CFM": args.cic_posterior_dir,
        "MLP-CFM": args.mlp_posterior_dir,
        "GNN-CFM": args.gnn_posterior_dir,
    }

    results = {}

    for name, posterior_dir in posterior_dirs.items():
        print(f"Evaluating {name} ...")

        results[name] = evaluate_model(
            name=name,
            posterior_dir=posterior_dir,
            truth=truth,
            nside=args.nside,
            n_samples=args.n_samples,
            sigma_floor=args.sigma_floor,
            n_bins=args.n_bins,
            box_size=args.box_size,
            kmax=args.kmax,
        )

    base = os.path.join(
        args.out_dir,
        f"posterior_{args.dataset.lower()}_sim{args.sim_id}",
    )

    # Separate figures
    make_standardized_residual_figure(
        results,
        base + "_standardized_residuals",
    )

    make_calibration_figure(
        results,
        base + "_uncertainty_error_calibration",
    )

    make_diversity_figure(
        results,
        base + "_diversity_power",
        args.nside,
        args.box_size,
    )

    # Combined reliability figure
    make_reliability_figure(
        results,
        base + "_reliability",
    )

    save_latex_metrics_table(
        results,
        base + "_picp_table.tex",
        args.dataset,
        args.sim_id,
        args.n_samples,
    )

    summary = {
        "dataset": args.dataset,
        "sim_id": args.sim_id,
        "n_samples": args.n_samples,
        "truth_path": truth_path,
        "truth_normalization": truth_metadata,
        "diversity_definition": (
            "P_div(k)=sum_s P[x_s-mu_post](k)/(N_s-1); "
            "reported as P_div(k)/P_true(k)"
        ),
        "models": {
            name: json_summary(values)
            for name, values in results.items()
        },
    }

    with open(base + "_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    print("\nSaved:")

    for suffix in (
        "_standardized_residuals.pdf",
        "_standardized_residuals.png",
        "_uncertainty_error_calibration.pdf",
        "_uncertainty_error_calibration.png",
        "_reliability.pdf",
        "_reliability.png",
        "_diversity_power.pdf",
        "_diversity_power.png",
        "_picp_table.tex",
        "_summary.json",
    ):
        print(" ", base + suffix)


if __name__ == "__main__":
    main()