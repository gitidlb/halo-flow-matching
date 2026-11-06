#!/usr/bin/env python3
"""Compare posterior reliability and Fourier-space diversity for three CFM models.

For each selected halo observation, the script evaluates ensembles of conditional
initial-condition samples from CIC-CFM, MLP-CFM, and GNN-CFM. It writes:

1. standardized-residual/PICP figure,
2. uncertainty--error calibration figure,
3. combined posterior-reliability figure,
4. diversity-power-spectrum figure,
5. JSON and LaTex summaries.
"""

import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import json
import os

import matplotlib.pyplot as plt
import numpy as np


SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
    "FIDUCIAL": list(range(10)),
}

MODEL_SPECS = {
    "CIC-CFM": ("#0072B2", "cic_posterior_dir"),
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


def load_samples(posterior_dir, nside, n_samples, sim_id):
    """Select an observation-major block using the recorded ordering."""
    folder = Path(posterior_dir)
    path = folder / "sample0.npy"
    with (folder / "posterior_meta0.json").open() as handle:
        meta = json.load(handle)
    ids = [int(x) for x in meta["obs_ids"]]
    per_obs = int(meta["samples_per_obs"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Metadata contains empty or duplicate observation IDs")
    if sim_id not in ids:
        raise ValueError("Simulation {} not in {}".format(sim_id, ids))
    if not 2 <= n_samples <= per_obs:
        raise ValueError("Requested sample count must be between 2 and {}".format(per_obs))
    arr = np.load(str(path), mmap_mode="r")
    expected = len(ids) * per_obs
    # Accept flattened (N*S,1,D,D,D)/(N*S,D,D,D) and explicit observation axes.
    allowed = ((expected, 1, nside, nside, nside),
               (expected, nside, nside, nside),
               (len(ids), per_obs, 1, nside, nside, nside),
               (len(ids), per_obs, nside, nside, nside))
    if arr.shape not in allowed:
        raise ValueError("{}: unexpected shape {}; metadata expects {} fields".format(path, arr.shape, expected))
    flat = arr.reshape(expected, nside, nside, nside)
    first = ids.index(sim_id) * per_obs
    return flat[first:first + n_samples], str(path)


def exact_truth_file(truth_dir, sim_id):
    candidates = [Path(truth_dir) / name for name in (
        "df_m_z=127_sim{}.npy".format(sim_id),
        "df_m_z=127_sim{:04d}.npy".format(sim_id),
        "truth_sim{}.npy".format(sim_id),
    )]
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError("No exact truth file for simulation {} in {}".format(sim_id, truth_dir))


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
    from nbodykit.lab import ArrayMesh, FFTPower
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
    sim_id,
):
    samples, sample_path = load_samples(
        posterior_dir,
        nside,
        n_samples,
        sim_id,
    )

    mean, std = streaming_mean_and_std(samples)
    variance = std**2

    error = mean - truth
    squared_error = error**2

    z = (truth - mean) / np.maximum(std, sigma_floor)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite standardized residuals: check sample and truth values")
    z_values = z.ravel()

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
        counts, edges = np.histogram(z, bins=bins)
        # Normalize by all voxels, including tails outside the displayed range.
        density = counts / (len(z) * np.diff(edges))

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
    ax.set_ylim(bottom=0.0)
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


SCALAR_KEYS = (
    "picp_68", "picp_95", "z_mean", "z_std", "posterior_mean_rmse",
    "mean_posterior_variance", "mean_squared_error", "mse_to_variance_ratio",
    "variance_squared_error_pearson_r",
)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_results(rows, out_dir, n_samples):
    """Equal weight per observation; SD describes variation between observations."""
    summaries = []
    for model in MODEL_SPECS:
        selected = [row for row in rows if row["model"] == model]
        for metric in SCALAR_KEYS:
            values = np.array([row[metric] for row in selected], dtype=float)
            if not np.isfinite(values).all():
                print("WARNING: non-finite {} for {}; summary is NaN".format(metric, model))
            summaries.append({
                "model": model, "metric": metric,
                "n_observations": len(selected),
                "mean": float(values.mean()),
                "std_across_observations": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
            })
    write_csv(out_dir / "posterior_mean_std_across_observations.csv", summaries)
    lookup = {(r["model"], r["metric"]): r for r in summaries}
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & Posterior-mean RMSE & PICP$_{68}$ & PICP$_{95}$ & MSE/variance \\",
             r"\midrule"]
    metrics = ("posterior_mean_rmse", "picp_68", "picp_95", "mse_to_variance_ratio")
    for model in MODEL_SPECS:
        cells = []
        for metric in metrics:
            row = lookup[(model, metric)]
            cells.append("${:.3f} \\pm {:.3f}$".format(row["mean"], row["std_across_observations"]))
        lines.append(model + " & " + " & ".join(cells) + r" \\")
    lines += [r"Reference & -- & 0.683 & 0.950 & 1.000 \\", r"\bottomrule",
              r"\end{tabular}",
              r"\caption{Posterior diagnostics on " + str(len(rows) // 3) +
              " Fiducial observations using " + str(n_samples) +
              r" conditional reconstructions per observation and model. Values are means $\pm$ sample standard deviations across observations. Coverage uses posterior-mean $\pm1$ and $\pm1.96$ voxel-wise posterior standard deviations; Gaussian nominal coverages are shown as references. These marginal diagnostics do not establish joint posterior calibration.}",
              r"\label{tab:posterior_multi}", r"\end{table}"]
    (out_dir / "posterior_aggregate_table.tex").write_text("\n".join(lines) + "\n")

    # Per-observation plots reveal variation hidden by aggregate means.
    for metric, label, reference in (
        ("picp_68", "Voxel-wise coverage (mean ± 1 posterior SD)", 0.682689492),
        ("picp_95", "Voxel-wise coverage (mean ± 1.96 posterior SD)", 0.950004210),
        ("mse_to_variance_ratio", "Voxel-mean squared error / mean posterior variance", 1.0),
        ("posterior_mean_rmse", "Posterior-mean RMSE (normalized target space)", None),
    ):
        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        for model in MODEL_SPECS:
            selected = [row for row in rows if row["model"] == model]
            ax.plot([r["sim_id"] for r in selected], [r[metric] for r in selected],
                    "o-", color=MODEL_SPECS[model][0], label=model)
        if reference is not None:
            ax.axhline(reference, color="black", linestyle="--", label="Reference")
        ax.set_xlabel("Fiducial simulation ID")
        ax.set_ylabel(label)
        ax.set_xticks(sorted(set(r["sim_id"] for r in rows)))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        fig.tight_layout()
        save_figure(fig, str(out_dir / ("across_observations_" + metric)))
    return summaries


def plot_saved_aggregate(args):
    """Replot saved diagnostics, without loading samples or running FFTs."""
    root = args.out_dir
    ids = list(range(args.sim_start, args.sim_end + 1))
    ref_id = args.reference_sim
    if ref_id not in ids:
        raise ValueError("--reference-sim must belong to the selected simulation range")
    target = root / "aggregate_diagnostics"
    target.mkdir(parents=True, exist_ok=True)
    all_curves = {}
    reference = {}
    for model in MODEL_SPECS:
        loaded = []
        for sim_id in ids:
            path = root / "sim{:04d}".format(sim_id) / (model + "_diagnostic_curves.npz")
            with np.load(str(path)) as data:
                d = {key: data[key].copy() for key in data.files}
            if not np.isfinite(d["binned_variance"]).all() or np.any(d["binned_variance"] <= 0):
                raise ValueError("Invalid variance bins in {}".format(path))
            d["calibration_ratio"] = d["binned_mse"] / np.maximum(d["binned_variance"], 1e-12)
            d["density"] = d["z_hist_counts"] / (float(d["z_total"]) * np.diff(d["z_hist_edges"]))
            for key in ("density", "calibration_ratio", "diversity_ratio"):
                if not np.isfinite(d[key]).all():
                    raise ValueError("Non-finite {} in {}".format(key, path))
            if loaded:
                for key in ("k", "z_hist_edges"):
                    if d[key].shape != loaded[0][key].shape or not np.allclose(d[key], loaded[0][key]):
                        raise ValueError("Mismatched {} grids in {}".format(key, path))
                if d["calibration_ratio"].shape != loaded[0]["calibration_ratio"].shape:
                    raise ValueError("Different quantile bin counts; cannot average directly")
            loaded.append(d)
            if sim_id == ref_id:
                reference[model] = d
        all_curves[model] = loaded
    mean_curves = {}
    for model, loaded in all_curves.items():
        mean_curves[model] = dict(loaded[0])
        for key in ("density", "calibration_ratio", "diversity_ratio"):
            stack = np.stack([d[key] for d in loaded])
            mean_curves[model][key] = stack.mean(axis=0)
            mean_curves[model][key + "_std"] = stack.std(axis=0, ddof=1) if len(ids) > 1 else np.zeros_like(stack[0])

    def draw(kind, curves):
        fig, ax = plt.subplots(figsize=(5.7, 4.1), constrained_layout=True)
        if kind == "standardized_residuals":
            x = np.linspace(-5, 5, 600)
            ax.plot(x, np.exp(-x*x/2)/np.sqrt(2*np.pi), "k--", linewidth=2, label=r"$\mathcal{N}(0,1)$")
            for model, d in curves.items():
                centers = (d["z_hist_edges"][:-1] + d["z_hist_edges"][1:])/2
                ax.plot(centers, d["density"], color=MODEL_SPECS[model][0], linewidth=2, label=model)
            ax.set(xlim=(-5, 5), xlabel=r"$z=(x_{\rm true}-\mu_{\rm post})/\sigma_{\rm post}$", ylabel="Density")
            ax.grid(alpha=0.22)
            ax.legend(fontsize=8, frameon=True, loc="upper left")
        elif kind == "uncertainty_error_calibration":
            ax.axhline(1, color="black", linestyle="--", linewidth=1.8, label="Ideal calibration")
            for model, d in curves.items():
                n = len(d["calibration_ratio"])
                ax.plot((np.arange(n)+0.5)/n, d["calibration_ratio"], "o-", color=MODEL_SPECS[model][0], linewidth=2, markersize=4.5, label=model)
            ax.set(xlim=(0, 1), xlabel="Posterior-variance quantile", ylabel="Binned MSE / binned posterior variance")
            ax.set_ylim(0.8, 1.2)
            ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
            ax.grid(alpha=0.22)
            ax.legend(fontsize=8, frameon=True, loc="best")
        else:
            for model, d in curves.items():
                ax.plot(d["k"], d["diversity_ratio"], color=MODEL_SPECS[model][0], linewidth=2.2, label=model)
            nyquist = np.pi * args.nside / args.box_size
            ax.axvspan(nyquist, ax.get_xlim()[1], color="0.93", alpha=1.0, linewidth=0, zorder=0, label=r"$k>k_{\rm Nyq}$")
            ax.axvline(nyquist, color="black", linestyle="--", linewidth=1.3)
            ax.set(xscale="log", yscale="log", xlabel=r"$k\;[h\,\mathrm{Mpc}^{-1}]$", ylabel=r"$P_{\rm div}(k) / P_{\rm true}(k)$")
            ax.grid(alpha=0.25, which="both")
            ax.legend(frameon=True, fontsize=8, loc="best")
        return fig, ax

    limits = {}
    mapping = {"standardized_residuals": "density", "uncertainty_error_calibration": "calibration_ratio", "diversity_power": "diversity_ratio"}
    for kind, key in mapping.items():
        # Recreate reference axes from the saved sim9 curves, using original styling.
        ref_fig, ref_ax = draw(kind, reference)
        xlim, ylim = ref_ax.get_xlim(), ref_ax.get_ylim()
        plt.close(ref_fig)

        fig, ax = draw(kind, mean_curves)
        ax.set_xlim(xlim)

        if kind == "uncertainty_error_calibration":
            ylim = (0.4, 1.6)
            ax.set_yticks([0.4, 0.7, 1.0, 1.3, 1.6])

        ax.set_ylim(ylim)

        limits[kind] = {
            "xlim": list(xlim),
            "ylim": list(ylim),
            "reference_sim": ref_id,
        }

        for model, d in mean_curves.items():
            if np.any((d[key] < ylim[0]) | (d[key] > ylim[1])):
                print("WARNING: {} {} extends outside reference y limits; inspect saved CSV.".format(model, kind))
        save_figure(fig, str(target / ("posterior_fiducial_all_observations_" + kind)))
        exported = []
        for model, d in mean_curves.items():
            if key == "density":
                x = (d["z_hist_edges"][:-1]+d["z_hist_edges"][1:])/2
            elif key == "calibration_ratio":
                x = (np.arange(len(d[key]))+0.5)/len(d[key])
            else:
                x = d["k"]
            for j in range(len(x)):
                exported.append({"model": model, "x": float(x[j]), "mean": float(d[key][j]), "std_across_observations": float(d[key+"_std"][j]), "n_observations": len(ids)})
        write_csv(target / (kind + "_mean_curves.csv"), exported)
    (target / "plot_settings.json").write_text(json.dumps({"axes": limits, "aggregation": "Equal-weight mean of per-observation densities or ratios; SD across observations, ddof=1; no shaded band", "sim_ids": ids}, indent=2)+"\n")
    print("Aggregate figures and CSVs saved:", target)


def main():
    parser = argparse.ArgumentParser(description="Evaluate voxel reliability and diversity separately for ten Fiducial observations.")
    for model in ("cic", "mlp", "gnn"):
        parser.add_argument("--{}-posterior-dir".format(model))
    parser.add_argument("--truth-dir")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sim-start", type=int, default=0)
    parser.add_argument("--sim-end", type=int, default=9)
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--nside", type=int, default=128)
    parser.add_argument("--box-size", type=float, default=1000.0)
    parser.add_argument("--kmax", type=float, default=1.0)
    parser.add_argument("--n-bins", type=int, default=12)
    parser.add_argument("--sigma-floor", type=float, default=1e-6)
    parser.add_argument("--truth-normalization", choices=("per-field", "none"), default="per-field")
    parser.add_argument("--check-only", action="store_true", help="Check all observation blocks and truths without FFTs or voxel evaluation.")
    parser.add_argument("--plot-only", action="store_true", help="Generate the three aggregate diagnostic plots from saved NPZ files only.")
    parser.add_argument("--reference-sim", type=int, default=9, help="Use this observation to reproduce the individual plot axis ranges.")
    args = parser.parse_args()
    if not 0 <= args.sim_start <= args.sim_end <= 9:
        parser.error("Fiducial simulation range must be within 0–9")
    if args.n_samples < 2 or args.nside <= 0 or args.n_bins < 2 or args.sigma_floor <= 0 or args.box_size <= 0 or args.kmax <= 0:
        parser.error("Invalid sample count, grid size, bins, floor, box size or kmax")
    ids = list(range(args.sim_start, args.sim_end + 1))
    if args.plot_only:
        plot_saved_aggregate(args)
        return
    if not all((args.cic_posterior_dir, args.mlp_posterior_dir, args.gnn_posterior_dir, args.truth_dir)):
        parser.error("Full evaluation requires all three posterior directories and --truth-dir")
    folders = {name: getattr(args, spec[1]) for name, spec in MODEL_SPECS.items()}
    # Fail before expensive computation if any required observation is absent.
    metadata = {}
    for model, folder in folders.items():
        with (Path(folder) / "posterior_meta0.json").open() as handle:
            metadata[model] = json.load(handle)
        for sim_id in ids:
            samples, path = load_samples(folder, args.nside, args.n_samples, sim_id)
            print("[OK] {} sim{}: {} samples selected".format(model, sim_id, len(samples)), flush=True)
            del samples
    for sim_id in ids:
        exact_truth_file(args.truth_dir, sim_id)
    for key in ("sampler", "steps"):
        recorded = [metadata[m].get(key) for m in MODEL_SPECS]
        if any(x is None for x in recorded) or any(x != recorded[0] for x in recorded):
            raise ValueError("Missing or mismatched {} across models: {}".format(key, recorded))
    if args.check_only:
        print("Checks passed. No statistics or figures computed.")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    settings = vars(args).copy()
    settings["out_dir"] = str(args.out_dir)
    settings["metadata"] = metadata
    settings["aggregation"] = "Sample statistics within each observation; equal-weight mean and ddof=1 SD across observations."
    (args.out_dir / "evaluation_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    for sim_id in ids:
        truth_path = exact_truth_file(args.truth_dir, sim_id)
        truth = ensure_3d(np.load(truth_path), args.nside)
        truth, truth_metadata = standardize_truth(truth, args.truth_normalization)
        results = {}
        obs_dir = args.out_dir / "sim{:04d}".format(sim_id)
        obs_dir.mkdir(exist_ok=True)
        for model, folder in folders.items():
            print("Evaluating sim{} {} ...".format(sim_id, model), flush=True)
            values = evaluate_model(model, folder, truth, args.nside, args.n_samples,
                                    args.sigma_floor, args.n_bins, args.box_size, args.kmax, sim_id)
            results[model] = values
            rows.append(dict({"sim_id": sim_id, "model": model, "n_samples": args.n_samples},
                             **{key: values[key] for key in SCALAR_KEYS}))
            # Curve data allow figures to be reproduced without repeating FFTs.
            edges = np.linspace(-5, 5, 81)
            counts, edges = np.histogram(values["z"], bins=edges)
            np.savez(obs_dir / (model + "_diagnostic_curves.npz"),
                     k=values["k"], diversity_power=values["diversity_power"],
                     truth_power=values["truth_power"], diversity_ratio=values["diversity_ratio"],
                     binned_variance=values["binned_variance"], binned_mse=values["binned_mse"],
                     z_hist_edges=edges, z_hist_counts=counts, z_total=len(values["z"]),
                     z_below_range=int((values["z"] < edges[0]).sum()),
                     z_above_range=int((values["z"] > edges[-1]).sum()))
        base = str(obs_dir / ("posterior_fiducial_sim{}".format(sim_id)))
        make_standardized_residual_figure(results, base + "_standardized_residuals")
        make_calibration_figure(results, base + "_uncertainty_error_calibration")
        make_diversity_figure(results, base + "_diversity_power", args.nside, args.box_size)
        make_reliability_figure(results, base + "_reliability")
        save_latex_metrics_table(results, base + "_picp_table.tex", "FIDUCIAL", sim_id, args.n_samples)
        summary = {"sim_id": sim_id, "truth_path": truth_path, "truth_normalization": truth_metadata,
                   "n_samples": args.n_samples, "models": {m: json_summary(v) for m, v in results.items()}}
        Path(base + "_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        write_csv(args.out_dir / "posterior_per_observation.csv", rows)
        del results, truth, values
        print("Saved observation {}".format(sim_id), flush=True)
    summaries = aggregate_results(rows, args.out_dir, args.n_samples)
    plot_saved_aggregate(args)
    for row in summaries:
        print("{} {}: {:.4f} ± {:.4f}".format(row["model"], row["metric"], row["mean"], row["std_across_observations"]))
    print("Completed:", args.out_dir)


if __name__ == "__main__":
    main()
