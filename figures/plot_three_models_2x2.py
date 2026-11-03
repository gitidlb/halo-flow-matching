#!/usr/bin/env python3
"""Create a 2x2 spectral comparison for CIC-, MLP-, and GNN-CFM.

The figure contains P(k) and C(k) in the larger top row, followed by the
power-spectrum ratio and transfer function in the lower row.  It uses one
simulation and averages each curve over its posterior samples.
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from nbodykit import setup_logging
from nbodykit.lab import ArrayMesh, FFTPower
import scienceplots  # Registers the science plotting style.
from tqdm import tqdm


plt.style.use(["science", "no-latex", "ieee"])
logging.basicConfig(level=logging.WARNING)
setup_logging("warning")

NSIDE = 128
BOX_SIZE = 1000.0
N_SAMPLES_PER_SIM = 10

SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "FIDUCIAL": list(range(10)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
}
MODEL_COLORS = {
    "CIC-CFM": "#d62728",
    "MLP-CFM": "#ff7f0e",
    "GNN-CFM": "#2ca02c",
}
NYQUIST_COLOR = "#1f77b4"
BEYOND_NYQUIST_COLOR = "#9ecae1"


def normalize_field(field):
    field = field.astype(np.float32)
    return (field - field.mean()) / (field.std() + 1e-8)


def power_spectrum(field):
    result = FFTPower(ArrayMesh(field, BoxSize=BOX_SIZE), mode="1d", kmax=1.0).power
    power = result["power"].real[1:]
    k = result["k"][1:]
    valid = np.isfinite(k) & np.isfinite(power) & (k > 0)
    return power[valid], k[valid]


def cross_correlation(prediction, truth):
    prediction_mesh = ArrayMesh(prediction, BoxSize=BOX_SIZE)
    truth_mesh = ArrayMesh(truth, BoxSize=BOX_SIZE)
    cross_result = FFTPower(first=prediction_mesh, second=truth_mesh, mode="1d", kmax=1.0).power
    prediction_result = FFTPower(prediction_mesh, mode="1d", kmax=1.0).power
    truth_result = FFTPower(truth_mesh, mode="1d", kmax=1.0).power
    cross = cross_result["power"].real[1:]
    prediction_power = prediction_result["power"].real[1:]
    truth_power = truth_result["power"].real[1:]
    k = cross_result["k"][1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = cross / np.sqrt(prediction_power * truth_power)
    valid = np.isfinite(k) & np.isfinite(correlation) & (k > 0)
    return correlation[valid]


def find_truth_file(truth_dir, sim_id, sim_index):
    candidates = [
        f"truth{sim_index}.npy", f"truth_{sim_index}.npy", f"truth_sim{sim_id}.npy",
        f"sim{sim_id}.npy", f"df_m_z=127_sim{sim_id}.npy", f"df_m_z=127_sim{sim_id:04d}.npy",
    ]
    for name in candidates:
        path = os.path.join(truth_dir, name)
        if os.path.exists(path):
            return path

    files = sorted(os.path.join(truth_dir, name) for name in os.listdir(truth_dir) if name.endswith(".npy"))
    for path in files:
        if str(sim_id) in os.path.basename(path) or f"{sim_id:04d}" in os.path.basename(path):
            return path
    if len(files) > sim_index:
        return files[sim_index]
    raise FileNotFoundError(f"No truth field found for simulation {sim_id} in {truth_dir}")


def load_samples(sample_dir, sim_index):
    sample_path = os.path.join(sample_dir, "sample0.npy")
    if not os.path.exists(sample_path):
        raise FileNotFoundError(f"Missing sample file: {sample_path}")
    samples = np.load(sample_path, mmap_mode="r").reshape(-1, NSIDE, NSIDE, NSIDE)
    start = sim_index * N_SAMPLES_PER_SIM
    end = start + N_SAMPLES_PER_SIM
    if samples.shape[0] < end:
        raise ValueError(f"{sample_path} has {samples.shape[0]} samples; need samples [{start}:{end}].")
    return samples[start:end]


def process_model(sample_dir, truth, sim_index):
    sample_powers, sample_correlations = [], []
    for sample in load_samples(sample_dir, sim_index):
        power, k = power_spectrum(sample)
        sample_powers.append(power)
        sample_correlations.append(cross_correlation(sample, truth))

    powers = np.asarray(sample_powers)
    correlations = np.asarray(sample_correlations)
    return {
        "k": k,
        "mean_pk": np.nanmean(powers, axis=0),
        "std_pk": np.nanstd(powers, axis=0),
        "mean_ck": np.nanmean(correlations, axis=0),
        "std_ck": np.nanstd(correlations, axis=0),
    }


def style_axis(ax, k_nyquist, xmin, xmax):
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_axisbelow(True)
    ax.grid(which="both", color="0.75", linestyle=":", linewidth=0.9, alpha=0.65)
    ax.axvspan(k_nyquist, xmax, facecolor=BEYOND_NYQUIST_COLOR, alpha=0.25, zorder=0)
    ax.axvline(k_nyquist, color=NYQUIST_COLOR, linestyle=":", linewidth=1.5, zorder=3)


def plot_band(ax, k, mean, std, color):
    ax.plot(k, mean, color=color, linewidth=2.2, zorder=2)
    ax.fill_between(k, mean - std, mean + std, color=color, alpha=0.14, linewidth=0, zorder=1)


def plot_figure(results, truth_k, truth_pk, dataset, sim_id, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    k = truth_k
    k_nyquist = np.pi * NSIDE / BOX_SIZE
    xmin, xmax = k[0], k[-1]

    fig, axes = plt.subplots(
        2, 2, figsize=(11.2, 8.5), sharex="col",
        gridspec_kw={"height_ratios": [1.6, 1.0], "hspace": 0.08, "wspace": 0.28},
    )
    ax_pk, ax_ck = axes[0]
    ax_ratio, ax_tk = axes[1]

    # Top row: physical power spectrum and phase correlation.
    ax_pk.plot(k, truth_pk, color="black", linestyle="--", linewidth=2.0, zorder=2)
    ax_ck.axhline(1.0, color="black", linestyle="--", linewidth=1.5, zorder=2)
    # Bottom row: relative power and transfer function.
    ax_ratio.axhline(1.0, color="black", linestyle="--", linewidth=1.5, zorder=2)
    ax_tk.axhline(1.0, color="black", linestyle="--", linewidth=1.5, zorder=2)

    for label, result in results.items():
        color = MODEL_COLORS[label]
        mean_pk, std_pk = result["mean_pk"], result["std_pk"]
        with np.errstate(divide="ignore", invalid="ignore"):
            power_ratio = mean_pk / truth_pk
            ratio_std = std_pk / truth_pk
            transfer = np.sqrt(power_ratio)
            # Delta method: propagates the posterior-sample standard deviation of P(k) to T(k).
            transfer_std = 0.5 * ratio_std / np.sqrt(power_ratio)

        plot_band(ax_pk, k, mean_pk, std_pk, color)
        plot_band(ax_ck, k, result["mean_ck"], result["std_ck"], color)
        plot_band(ax_ratio, k, power_ratio, ratio_std, color)
        plot_band(ax_tk, k, transfer, transfer_std, color)

    ax_pk.set_yscale("log")
    ax_pk.set_ylabel(r"$P(k)\;[h^{-3}\,\mathrm{Mpc}^{3}]$")
    ax_ck.set_ylabel(r"Cross-correlation $C(k)$")
    ax_ratio.set_ylabel(r"$P_{\rm pred}/P_{\rm true}$")
    ax_tk.set_ylabel(r"Transfer $T(k)$")
    ax_ck.set_ylim(0.4, 1.03)
    ax_ratio.set_ylim(0.8, 1.2)
    ax_tk.set_ylim(0.8, 1.2)
    ax_pk.set_title(r"(a) Power spectrum", loc="left")
    ax_ck.set_title(r"(b) Phase correlation", loc="left")
    ax_ratio.set_title(r"(c) Relative power", loc="left")
    ax_tk.set_title(r"(d) Transfer function", loc="left")

    for ax in axes.ravel():
        style_axis(ax, k_nyquist, xmin, xmax)
    for ax in axes[1]:
        ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")

    handles = [
        Line2D([0], [0], color="black", linestyle="--", linewidth=2.0, label="Ground truth"),
        Line2D([0], [0], color=NYQUIST_COLOR, linestyle=":", linewidth=1.5, label=r"$k_{\rm Nyq}$"),
        Patch(facecolor=BEYOND_NYQUIST_COLOR, alpha=0.25, label=r"$k > k_{\rm Nyq}$"),
        *[Line2D([0], [0], color=color, linewidth=2.2, label=label)
          for label, color in MODEL_COLORS.items()],
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(f"{dataset} simulation {sim_id}: mean over {N_SAMPLES_PER_SIM} posterior samples", y=0.965)
    fig.subplots_adjust(top=0.88)

    output_base = os.path.join(out_dir, f"spectral_grid_{dataset.lower()}_sim{sim_id}")
    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_base}.pdf and {output_base}.png")


def main():
    parser = argparse.ArgumentParser(description="Create a 2x2 P(k)/C(k) comparison for three CFM models.")
    parser.add_argument("--dataset", required=True, choices=("LH", "FIDUCIAL", "BSQ"))
    parser.add_argument("--sim-id", required=True, type=int)
    parser.add_argument("--cic-dir", required=True)
    parser.add_argument("--mlp-dir", required=True)
    parser.add_argument("--gnn-dir", required=True)
    parser.add_argument("--truth-dir", required=True)
    parser.add_argument("--out-dir", default="figures_output/spectral_grid")
    args = parser.parse_args()

    sim_ids = SIM_IDS_BY_DATASET[args.dataset]
    if args.sim_id not in sim_ids:
        raise ValueError(f"sim_id={args.sim_id} is not in {args.dataset}: {sim_ids}")
    sim_index = sim_ids.index(args.sim_id)
    truth_path = find_truth_file(args.truth_dir, args.sim_id, sim_index)
    truth = normalize_field(np.load(truth_path).reshape(NSIDE, NSIDE, NSIDE))
    truth_pk, truth_k = power_spectrum(truth)

    paths = {"CIC-CFM": args.cic_dir, "MLP-CFM": args.mlp_dir, "GNN-CFM": args.gnn_dir}
    results = {}
    for label, sample_dir in tqdm(paths.items(), desc=f"Processing {args.dataset} simulation {args.sim_id}"):
        results[label] = process_model(sample_dir, truth, sim_index)

    plot_figure(results, truth_k, truth_pk, args.dataset, args.sim_id, args.out_dir)


if __name__ == "__main__":
    main()
