#!/usr/bin/env python3
"""Plot P(k), C(k), and T(k) for CIC-, MLP-, and GNN-CFM.

The script selects one simulation from LH, BSQ, or Fiducial and averages
the spectral quantities over its NUM_SAMPLES_PER_SIM generated samples.
The region beyond the grid Nyquist frequency is shaded light blue.
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from nbodykit import setup_logging
from nbodykit.lab import ArrayMesh, FFTPower
import scienceplots  # Registers the ``science`` matplotlib style.
from tqdm import tqdm


plt.style.use(["science", "no-latex", "ieee"])
logging.basicConfig(level=logging.WARNING)
setup_logging("warning")

NSIDE = 128
BOX_SIZE = 1000.0
NUM_SAMPLES_PER_SIM = 10

W_FIG_VERT, H_FIG_VERT = 5.5, 6.8
W_FIG_SINGLE, H_FIG_SINGLE = 5.5, 3.8

SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "FIDUCIAL": list(range(10)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
}

LABEL_COLORS = {
    "CIC-CFM-baseline": "#d62728",
    "MLP-CFM": "#ff7f0e",
    "GNN-CFM": "#2ca02c",
}

NYQUIST_COLOR = "#1f77b4"
BEYOND_NYQUIST_COLOR = "#9ecae1"


def pspec(field, boxsize=BOX_SIZE):
    mesh = ArrayMesh(field, BoxSize=boxsize)
    result = FFTPower(mesh, mode="1d", kmax=1.0).power
    return result["power"].real, result["k"]


def cross_pspec(x, y, boxsize=BOX_SIZE):
    mesh_x = ArrayMesh(x, BoxSize=boxsize)
    mesh_y = ArrayMesh(y, BoxSize=boxsize)
    p_xy = FFTPower(first=mesh_x, second=mesh_y, mode="1d", kmax=1.0).power
    p_xx = FFTPower(mesh_x, mode="1d", kmax=1.0).power
    p_yy = FFTPower(mesh_y, mode="1d", kmax=1.0).power

    with np.errstate(divide="ignore", invalid="ignore"):
        ck = p_xy["power"].real / np.sqrt(p_xx["power"].real * p_yy["power"].real)
    return ck, p_xy["k"]


def normalize_field(field):
    field = field.astype(np.float32)
    return (field - field.mean()) / (field.std() + 1e-8)


def find_truth_file(truth_dir, sim_id, sim_index):
    candidates = [
        os.path.join(truth_dir, f"truth{sim_index}.npy"),
        os.path.join(truth_dir, f"truth_{sim_index}.npy"),
        os.path.join(truth_dir, f"truth_sim{sim_id}.npy"),
        os.path.join(truth_dir, f"sim{sim_id}.npy"),
        os.path.join(truth_dir, f"df_m_z=127_sim{sim_id}.npy"),
        os.path.join(truth_dir, f"df_m_z=127_sim{sim_id:04d}.npy"),
    ]
    for path in candidates:
        if os.path.exists(path):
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
    raise FileNotFoundError(f"No truth field found for simulation {sim_id} in {truth_dir}")


def load_truth(truth_dir, sim_id, sim_index):
    if not os.path.isdir(truth_dir):
        raise FileNotFoundError(f"Missing truth directory: {truth_dir}")
    truth_path = find_truth_file(truth_dir, sim_id, sim_index)
    return np.load(truth_path).reshape(NSIDE, NSIDE, NSIDE), truth_path


def load_samples(data_path, sim_id, sim_index):
    sample_path = os.path.join(data_path, "sample0.npy")
    if not os.path.exists(sample_path):
        raise FileNotFoundError(f"Missing sample file: {sample_path}")
    samples_all = np.load(sample_path).reshape(-1, NSIDE, NSIDE, NSIDE)
    start = sim_index * NUM_SAMPLES_PER_SIM
    end = start + NUM_SAMPLES_PER_SIM
    if samples_all.shape[0] < end:
        raise ValueError(
            f"{sample_path} contains {samples_all.shape[0]} samples; "
            f"need samples [{start}:{end}] for simulation {sim_id}."
        )
    return samples_all[start:end], f"{sample_path} [slice {start}:{end}]"


def process_single_run(data_path, truth_dir, sim_id, sim_index):
    samples, sample_path = load_samples(data_path, sim_id, sim_index)
    truth, truth_path = load_truth(truth_dir, sim_id, sim_index)
    truth = normalize_field(truth)

    truth_pk, truth_k = pspec(truth)
    truth_pk, truth_k = truth_pk[1:], truth_k[1:]
    sample_pk, sample_ck, sample_tk = [], [], []

    for sample in samples:
        pk, k = pspec(sample)
        pk, k = pk[1:], k[1:]
        ck, _ = cross_pspec(sample, truth)
        ck = ck[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            tk = np.sqrt(pk / truth_pk)
        sample_pk.append(pk)
        sample_ck.append(ck)
        sample_tk.append(tk)

    print(f"{data_path}\n  samples: {sample_path}\n  truth:   {truth_path}")
    return {
        "k": k,
        "truth_k": truth_k,
        "truth_pk": truth_pk,
        "mean_pk": np.nanmean(sample_pk, axis=0),
        "std_pk": np.nanstd(sample_pk, axis=0),
        "mean_ck": np.nanmean(sample_ck, axis=0),
        "std_ck": np.nanstd(sample_ck, axis=0),
        "mean_tk": np.nanmean(sample_tk, axis=0),
        "std_tk": np.nanstd(sample_tk, axis=0),
    }


def style_axis(ax, k_nyquist, xmin):
    """Apply log x-axis, dotted grid, and post-Nyquist shading."""
    ax.set_xscale("log")
    ax.set_xlim(left=xmin)
    ax.set_axisbelow(True)
    ax.grid(which="both", color="0.75", linestyle=":", linewidth=0.8, alpha=0.65)

    # The auto-selected x limit is available after plotting the curves.
    xmax = ax.get_xlim()[1]
    ax.axvspan(
        k_nyquist,
        xmax,
        facecolor=BEYOND_NYQUIST_COLOR,
        alpha=0.25,
        zorder=0,
    )
    ax.axvline(
        k_nyquist,
        color=NYQUIST_COLOR,
        linestyle=":",
        linewidth=1.8,
        zorder=3,
    )


def legend_handles():
    return [
        Line2D([0], [0], color="black", linestyle="--", linewidth=3.0, label="Ground truth"),
        Line2D([0], [0], color=NYQUIST_COLOR, linestyle=":", linewidth=1.8, label=r"$k_{\rm Nyq}$"),
        Patch(facecolor=BEYOND_NYQUIST_COLOR, alpha=0.25, label=r"$k > k_{\rm Nyq}$"),
        *[
            Line2D([0], [0], color=color, linestyle="-", linewidth=1.4, label=label)
            for label, color in LABEL_COLORS.items()
        ],
    ]


def plot_metric(ax, results, truth_k, truth_pk, metric):
    first_k = next(iter(results.values()))["k"]
    if metric == "pk":
        # Increase this linewidth further if you want an even bolder truth curve.
        ax.plot(truth_k, truth_pk, color="black", linestyle="--", linewidth=3.0)
        mean_key, std_key, ylabel = "mean_pk", "std_pk", r"$P(k)$"
        ax.set_yscale("log")
    elif metric == "ck":
        ax.axhline(1.0, color="black", linestyle="--", linewidth=2.0)
        mean_key, std_key, ylabel = "mean_ck", "std_ck", r"$C(k)$"
        ax.set_ylim(0.0, 1.05)
    elif metric == "tk":
        ax.axhline(1.0, color="black", linestyle="--", linewidth=2.0)
        mean_key, std_key, ylabel = "mean_tk", "std_tk", r"$T(k)$"
        ax.set_ylim(0.0, 1.6)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    else:
        raise ValueError("metric must be one of: pk, ck, tk")

    for label, result in results.items():
        color = LABEL_COLORS[label]
        ax.plot(result["k"], result[mean_key], color=color, linestyle="-", linewidth=1.4)
        ax.fill_between(
            result["k"],
            result[mean_key] - result[std_key],
            result[mean_key] + result[std_key],
            color=color,
            alpha=0.12,
        )
    ax.set_ylabel(ylabel, fontsize=12)
    return first_k[0]


def save_plots(results, truth_k, truth_pk, k_nyquist, output_base):
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(W_FIG_VERT, H_FIG_VERT),
        gridspec_kw={"height_ratios": [2.0, 1.2, 1.2]},
    )
    for ax, metric in zip(axes, ["pk", "ck", "tk"]):
        xmin = plot_metric(ax, results, truth_k, truth_pk, metric)
        style_axis(ax, k_nyquist, xmin)
    axes[-1].set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$", fontsize=12)
    axes[0].legend(handles=legend_handles(), fontsize=8.5, frameon=True, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(output_base + "_vertical.pdf", bbox_inches="tight")
    fig.savefig(output_base + "_vertical.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    for metric in ["pk", "ck", "tk"]:
        fig, ax = plt.subplots(figsize=(W_FIG_SINGLE, H_FIG_SINGLE))
        xmin = plot_metric(ax, results, truth_k, truth_pk, metric)
        style_axis(ax, k_nyquist, xmin)
        ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$", fontsize=12)
        ax.legend(handles=legend_handles(), fontsize=8.5, frameon=True, loc="best", ncol=2)
        fig.tight_layout()
        fig.savefig(output_base + f"_{metric}.pdf", bbox_inches="tight")
        fig.savefig(output_base + f"_{metric}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def save_expanded_range_plots(results, truth_k, truth_pk, k_nyquist, output_base):
    """Same-size, full-range plots with a piecewise logarithmic k-axis.

    Display widths: 25% below k=0.1, 60% from 0.1 to Nyquist,
    and 15% above Nyquist. Physical k values and spectra are unchanged.
    The original plots are still produced by save_plots().
    """
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    k_arrays = [np.asarray(truth_k)] + [np.asarray(r["k"]) for r in results.values()]
    positive = np.concatenate([k[np.isfinite(k) & (k > 0)] for k in k_arrays])
    if not positive.size:
        raise ValueError("No finite positive k values for the weighted axis.")
    xmin = float(positive.min())
    # Match the full-range single-panel log plot's usual 5% right margin.
    xmax = float(positive.max() * (positive.max() / xmin) ** 0.05)
    if not xmin < 0.1 < k_nyquist < xmax:
        raise ValueError("Weighted axis requires xmin < 0.1 < Nyquist < xmax.")
    log_knots = np.log10([xmin, 0.1, k_nyquist, xmax])
    display_knots = np.array([0.0, 0.25, 0.85, 1.0])

    def interpolate_extrapolate(values, source, target):
        values = np.asarray(values, dtype=float)
        result = np.interp(values, source, target)
        left = target[0] + (values - source[0]) * (target[1] - target[0]) / (source[1] - source[0])
        right = target[-1] + (values - source[-1]) * (target[-1] - target[-2]) / (source[-1] - source[-2])
        return np.where(values < source[0], left,
                        np.where(values > source[-1], right, result))

    def forward(k):
        with np.errstate(divide="ignore", invalid="ignore"):
            logk = np.log10(np.maximum(np.asarray(k, dtype=float), np.finfo(float).tiny))
        return interpolate_extrapolate(logk, log_knots, display_knots)

    def inverse(position):
        return 10.0 ** interpolate_extrapolate(position, display_knots, log_knots)

    ticks = [v for v in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
             if xmin <= v <= xmax]
    labels = [f"{v:g}" for v in ticks]
    ticks.append(k_nyquist)
    labels.append(r"$k_{\rm Nyq}$")
    # Keep the compressed right interval readable.
    if xmax >= 0.6:
        ticks.append(0.6)
        labels.append("0.6")

    for metric in ["pk", "ck", "tk"]:
        fig, ax = plt.subplots(figsize=(W_FIG_SINGLE, H_FIG_SINGLE))
        plot_metric(ax, results, truth_k, truth_pk, metric)
        ax.set_xscale("function", functions=(forward, inverse))
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter(labels))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True)
        ax.grid(which="major", color="0.75", linestyle=":", linewidth=0.5, alpha=0.65)
        ax.axvspan(k_nyquist, xmax, facecolor=BEYOND_NYQUIST_COLOR, alpha=0.25, zorder=0)
        ax.axvline(k_nyquist, color=NYQUIST_COLOR, linestyle=":", linewidth=1.4, zorder=3)
        ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$ (piecewise log scale)", fontsize=11)
        ax.legend(handles=legend_handles(), fontsize=8.5, frameon=True, loc="best", ncol=2)
        fig.tight_layout()
        fig.savefig(output_base + f"_{metric}_weighted_k.pdf", bbox_inches="tight")
        fig.savefig(output_base + f"_{metric}_weighted_k.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare CIC-, MLP-, and GNN-CFM for one simulation.")
    parser.add_argument("--dataset", required=True, choices=["LH", "FIDUCIAL", "BSQ"])
    parser.add_argument("--sim_id", required=True, type=int)
    parser.add_argument("--cic_dir", required=True)
    parser.add_argument("--mlp_dir", required=True)
    parser.add_argument("--gnn_dir", required=True)
    parser.add_argument("--truth_dir", required=True, help="Directory containing the IC truth .npy files.")
    parser.add_argument("--out_dir", default="figures_output/compare_3models_single_sim")
    args = parser.parse_args()

    sim_ids = SIM_IDS_BY_DATASET[args.dataset]
    if args.sim_id not in sim_ids:
        raise ValueError(f"sim_id={args.sim_id} is not in {args.dataset}: {sim_ids}")
    sim_index = sim_ids.index(args.sim_id)
    os.makedirs(args.out_dir, exist_ok=True)

    experiments = [
        ("CIC-CFM-baseline", args.cic_dir),
        ("MLP-CFM", args.mlp_dir),
        ("GNN-CFM", args.gnn_dir),
    ]
    results = {}
    for label, path in tqdm(experiments, desc=f"Processing {args.dataset} sim {args.sim_id}"):
        results[label] = process_single_run(path, args.truth_dir, args.sim_id, sim_index)

    first = next(iter(results.values()))
    k_nyquist = np.pi * NSIDE / BOX_SIZE
    output_base = os.path.join(args.out_dir, f"comparison_3models_{args.dataset.lower()}_sim{args.sim_id}")
    save_plots(results, first["truth_k"], first["truth_pk"], k_nyquist, output_base)
    save_expanded_range_plots(results, first["truth_k"], first["truth_pk"], k_nyquist, output_base)
    print(f"Saved plots with prefix: {output_base}")


if __name__ == "__main__":
    main()
