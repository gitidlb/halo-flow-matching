#!/usr/bin/env python3
"""Evaluate CIC--CFM samples and report C(k) at common reference scales.

In addition to the existing C(k), P(k), T(k), and VRMSE summaries, this
script reports C(k) at the Fourier bins nearest k=0.2 and 0.4 h/Mpc.
For each observation, metrics are first averaged over its generated samples;
the final mean and standard deviation are then computed across observations.

Usage:
  python evaluation/evaluate_cic_1ch_with_ck_reference.py \
      SAMPLING_DIR TRUTH_DIR [OUTPUT_DIR]
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


# Evaluation settings. These match the previous evaluation script.
EVAL_SPACE = "normalized"  # "normalized" or "physical"
NORM_MODE = "per_truth"    # "per_truth", "global", or "none"
GLOBAL_MEAN = None
GLOBAL_STD = None
BOX_SIZE = 1000.0
KMAX = 1.0
NBINS = 60
REFERENCE_KS = (0.2, 0.4)


def kgrid_3d(n, boxsize):
    freq = 2.0 * np.pi
    kx = np.fft.fftfreq(n, d=boxsize / n) * freq
    ky = np.fft.fftfreq(n, d=boxsize / n) * freq
    kz = np.fft.rfftfreq(n, d=boxsize / n) * freq
    kx, ky, kz = np.meshgrid(kx, ky, kz, indexing="ij")
    return np.sqrt(kx**2 + ky**2 + kz**2)


def shell_average(values, kgrid, kmax, nbins):
    bins = np.linspace(0.0, kmax, nbins + 1)
    kflat = kgrid.ravel()
    vflat = values.ravel()
    valid = (kflat > 0.0) & (kflat <= kmax)
    which = np.digitize(kflat[valid], bins) - 1
    result = np.full(nbins, np.nan, dtype=np.float64)
    for idx in range(nbins):
        selected = which == idx
        if np.any(selected):
            result[idx] = np.mean(vflat[valid][selected])
    return result, 0.5 * (bins[:-1] + bins[1:])


def spectra_and_cross_correlation(pred, truth, boxsize, kmax, nbins):
    pred = np.asarray(pred, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)
    if pred.shape != truth.shape or pred.ndim != 3:
        raise ValueError(f"Expected matching 3D fields, got {pred.shape} and {truth.shape}")

    volume = boxsize**3
    pred_k = np.fft.rfftn(pred)
    truth_k = np.fft.rfftn(truth)
    kgrid = kgrid_3d(pred.shape[0], boxsize)

    p_pred, ks = shell_average((pred_k * pred_k.conj()).real / volume, kgrid, kmax, nbins)
    p_truth, _ = shell_average((truth_k * truth_k.conj()).real / volume, kgrid, kmax, nbins)
    p_cross, _ = shell_average((pred_k * truth_k.conj()).real / volume, kgrid, kmax, nbins)
    with np.errstate(divide="ignore", invalid="ignore"):
        ck = p_cross / np.sqrt(p_pred * p_truth)
        tk = np.sqrt(p_pred / p_truth)
    return p_pred, p_truth, ck, tk, ks


def prepare_for_evaluation(samples, truth):
    samples = np.asarray(samples, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32).squeeze()
    if truth.ndim != 3:
        raise ValueError(f"Truth must be 3D after squeeze, got {truth.shape}")

    if NORM_MODE == "per_truth":
        mean, std = float(truth.mean()), float(truth.std()) + 1e-6
    elif NORM_MODE == "global":
        if GLOBAL_MEAN is None or GLOBAL_STD is None:
            raise ValueError("Set GLOBAL_MEAN and GLOBAL_STD for global normalization.")
        mean, std = float(GLOBAL_MEAN), float(GLOBAL_STD) + 1e-6
    elif NORM_MODE == "none":
        mean, std = 0.0, 1.0
    else:
        raise ValueError(f"Unknown NORM_MODE: {NORM_MODE}")

    if EVAL_SPACE == "normalized":
        return samples, (truth - mean) / std if NORM_MODE != "none" else truth
    if EVAL_SPACE == "physical":
        return samples * std + mean if NORM_MODE != "none" else samples, truth
    raise ValueError(f"Unknown EVAL_SPACE: {EVAL_SPACE}")


def vrmse(pred, truth):
    mse = np.mean((np.asarray(pred, dtype=np.float64) - truth) ** 2)
    variance = np.mean((truth - truth.mean()) ** 2)
    return float(np.sqrt(mse / (variance + 1e-6)))


def mean_over_k(values, ks, kmax):
    select = np.isfinite(values) & np.isfinite(ks) & (ks <= kmax)
    return float(np.mean(values[select])) if np.any(select) else np.nan


def mean_relative_power_error(pred, truth, ks, kmax):
    select = np.isfinite(pred) & np.isfinite(truth) & (ks <= kmax)
    if not np.any(select):
        return np.nan
    return float(np.mean(np.abs(pred[select] - truth[select]) / np.maximum(np.abs(truth[select]), 1e-30)))


def mean_transfer_error(transfer, ks, kmax):
    select = np.isfinite(transfer) & np.isfinite(ks) & (ks <= kmax)
    return float(np.mean(np.abs(transfer[select] - 1.0))) if np.any(select) else np.nan


def value_at_nearest_k(values, ks, target_k):
    """Return value and actual bin center nearest the requested k."""
    valid = np.isfinite(values) & np.isfinite(ks)
    if not np.any(valid):
        return np.nan, np.nan
    candidates = np.where(valid)[0]
    index = candidates[np.argmin(np.abs(ks[candidates] - target_k))]
    return float(values[index]), float(ks[index])


def evaluate_observation(samples, truth, grid_size):
    samples, truth = prepare_for_evaluation(samples, truth)
    powers, correlations, transfers, errors = [], [], [], []
    truth_power = None
    ks = None
    for sample in samples:
        pk, truth_power, ck, tk, ks = spectra_and_cross_correlation(
            sample, truth, BOX_SIZE, KMAX, NBINS
        )
        powers.append(pk)
        correlations.append(ck)
        transfers.append(tk)
        errors.append(vrmse(sample, truth))

    powers = np.asarray(powers)
    correlations = np.asarray(correlations)
    transfers = np.asarray(transfers)
    mean_pk = np.nanmean(powers, axis=0)
    mean_ck = np.nanmean(correlations, axis=0)
    mean_tk = np.nanmean(transfers, axis=0)
    k_nyq = np.pi * grid_size / BOX_SIZE

    summary = {
        "mean_ck_k<=0.1": mean_over_k(mean_ck, ks, 0.1),
        "mean_ck_k<=0.2": mean_over_k(mean_ck, ks, 0.2),
        "mean_ck_k<=0.3": mean_over_k(mean_ck, ks, 0.3),
        "mean_ck_before_nyquist": mean_over_k(mean_ck, ks, k_nyq),
        "pk_err_k<=0.1": mean_relative_power_error(mean_pk, truth_power, ks, 0.1),
        "pk_err_k<=0.2": mean_relative_power_error(mean_pk, truth_power, ks, 0.2),
        "pk_err_k<=0.3": mean_relative_power_error(mean_pk, truth_power, ks, 0.3),
        "pk_err_before_nyquist": mean_relative_power_error(mean_pk, truth_power, ks, k_nyq),
        "tk_err_k<=0.1": mean_transfer_error(mean_tk, ks, 0.1),
        "tk_err_k<=0.2": mean_transfer_error(mean_tk, ks, 0.2),
        "tk_err_k<=0.3": mean_transfer_error(mean_tk, ks, 0.3),
        "tk_err_before_nyquist": mean_transfer_error(mean_tk, ks, k_nyq),
        "mean_vrmse": float(np.mean(errors)),
        "std_vrmse_across_samples": float(np.std(errors)),
        "k_nyquist": float(k_nyq),
    }
    for target_k in REFERENCE_KS:
        value, actual_k = value_at_nearest_k(mean_ck, ks, target_k)
        label = f"{target_k:.1f}"
        summary[f"ck_at_k~{label}"] = value
        summary[f"k_bin_for_ck~{label}"] = actual_k

    return {
        "ks": ks, "pk": powers, "ck": correlations, "tk": transfers,
        "truth_pk": truth_power, "mean_pk": mean_pk, "mean_ck": mean_ck,
        "mean_tk": mean_tk, "std_pk": np.nanstd(powers, axis=0),
        "std_ck": np.nanstd(correlations, axis=0),
        "std_tk": np.nanstd(transfers, axis=0), "summary": summary,
    }


def find_truth(truth_dir, sim_id):
    candidates = [
        f"df_m_z=127_sim{sim_id}.npy",
        f"df_m_z=127_sim{sim_id:04d}.npy",
        f"truth_sim{sim_id}.npy",
        f"truth{sim_id}.npy",
    ]
    for name in candidates:
        path = os.path.join(truth_dir, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"No truth file found for sim{sim_id} in {truth_dir}")


def write_dict(path, title, data):
    with open(path, "w") as handle:
        handle.write(title + "\n" + "=" * len(title) + "\n")
        for key, value in data.items():
            handle.write(f"{key}: {value:.8f}\n")


def save_table_summary(out_dir, per_observation):
    keys = [
        "mean_ck_k<=0.1", "mean_ck_k<=0.2", "mean_ck_k<=0.3",
        "mean_ck_before_nyquist", "ck_at_k~0.2", "ck_at_k~0.4",
        "pk_err_k<=0.1", "pk_err_k<=0.2", "pk_err_k<=0.3",
        "pk_err_before_nyquist", "tk_err_k<=0.1", "tk_err_k<=0.2",
        "tk_err_k<=0.3", "tk_err_before_nyquist", "mean_vrmse",
    ]
    stats = {}
    for key in keys:
        values = np.asarray([row[key] for row in per_observation], dtype=np.float64)
        stats[key + "_mean"] = float(np.nanmean(values))
        stats[key + "_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0

    np.savez(os.path.join(out_dir, "table_mean_std_across_observations.npz"), **stats)
    with open(os.path.join(out_dir, "table_mean_std_across_observations.txt"), "w") as handle:
        handle.write("Table-ready mean +/- std across observations\n")
        handle.write("Each observation is averaged over generated samples first.\n")
        handle.write("The reported standard deviation is across observations.\n\n")
        for key in keys:
            handle.write(f"{key}: {stats[key + '_mean']:.3f} +/- {stats[key + '_std']:.3f}\n")
        handle.write("\nReference-bin centers used:\n")
        for target_k in REFERENCE_KS:
            label = f"{target_k:.1f}"
            actual = per_observation[0][f"k_bin_for_ck~{label}"]
            handle.write(f"requested k={target_k:.1f}: actual bin center={actual:.8f} h/Mpc\n")
    return stats


def plot_spectra(path, ks, mean_pk, std_pk, mean_ck, std_ck, mean_tk, std_tk, truth_pk):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(5.0, 7.0))
    axes[0].plot(ks, mean_pk, label="Mean reconstructed $P(k)$")
    axes[0].fill_between(ks, mean_pk - 2 * std_pk, mean_pk + 2 * std_pk, alpha=0.25)
    axes[0].plot(ks, truth_pk, "k--", lw=1.5, label="Truth $P(k)$")
    axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_ylabel("$P(k)$"); axes[0].legend()
    axes[1].plot(ks, mean_ck, label="Mean $C(k)$")
    axes[1].fill_between(ks, mean_ck - 2 * std_ck, mean_ck + 2 * std_ck, alpha=0.25)
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    for target_k in REFERENCE_KS:
        axes[1].axvline(target_k, color="0.5", ls=":", lw=1)
    axes[1].set_xscale("log"); axes[1].set_ylabel("$C(k)$"); axes[1].legend()
    axes[2].plot(ks, mean_tk, label="Mean $T(k)$")
    axes[2].fill_between(ks, mean_tk - 2 * std_tk, mean_tk + 2 * std_tk, alpha=0.25)
    axes[2].axhline(1.0, color="k", ls="--", lw=1)
    axes[2].set_xscale("log"); axes[2].set_xlabel(r"$k\,[h\,\mathrm{Mpc}^{-1}]$")
    axes[2].set_ylabel("$T(k)$"); axes[2].yaxis.set_major_formatter(FormatStrFormatter("%.2f")); axes[2].legend()
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Usage: python evaluate_cic_1ch_with_ck_reference.py SAMPLING_DIR TRUTH_DIR [OUTPUT_DIR]")
    sampling_dir, truth_dir = sys.argv[1], sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) == 4 else os.path.join(sampling_dir, "evaluation_ck_reference")
    os.makedirs(out_dir, exist_ok=True)
    bundle_path = os.path.join(sampling_dir, "posterior_bundle0.npz")
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(f"Missing sampler output: {bundle_path}")

    bundle = np.load(bundle_path)
    if "samples" not in bundle or "obs_ids" not in bundle:
        raise KeyError("posterior_bundle0.npz must contain 'samples' and 'obs_ids'.")
    samples = bundle["samples"].astype(np.float32)
    sim_ids = [int(item) for item in bundle["obs_ids"]]
    if samples.ndim == 6 and samples.shape[2] == 1:
        samples = samples[:, :, 0]
    if samples.ndim != 5:
        raise ValueError(f"Expected (n_obs,n_samples,N,N,N), got {samples.shape}")
    if samples.shape[0] != len(sim_ids):
        raise ValueError("The number of obs_ids does not match the sample bundle.")

    print(f"Samples: {samples.shape}; evaluation: {EVAL_SPACE}/{NORM_MODE}")
    grid_size = samples.shape[-1]
    per_observation, results = [], []
    for obs_index, sim_id in enumerate(sim_ids):
        truth_path = find_truth(truth_dir, sim_id)
        result = evaluate_observation(samples[obs_index], np.load(truth_path), grid_size)
        row = {"sim_id": sim_id, **result["summary"]}
        per_observation.append(row); results.append(result)
        write_dict(os.path.join(out_dir, f"summary_sim{sim_id}.txt"), f"Summary for sim{sim_id}", result["summary"])
        np.save(os.path.join(out_dir, f"ck_sim{sim_id}.npy"), result["ck"])
        np.save(os.path.join(out_dir, f"k_sim{sim_id}.npy"), result["ks"])
        print(f"sim{sim_id}: C(k~0.2)={row['ck_at_k~0.2']:.4f} at {row['k_bin_for_ck~0.2']:.4f}; "
              f"C(k~0.4)={row['ck_at_k~0.4']:.4f} at {row['k_bin_for_ck~0.4']:.4f}")

    with open(os.path.join(out_dir, "summary_per_observation.txt"), "w") as handle:
        for row in per_observation:
            handle.write(f"Observation: sim{row['sim_id']}\n")
            for key, value in row.items():
                if key != "sim_id": handle.write(f"{key}: {value:.8f}\n")
            handle.write("\n")
    stats = save_table_summary(out_dir, per_observation)

    all_pk = np.concatenate([item["pk"] for item in results], axis=0)
    all_ck = np.concatenate([item["ck"] for item in results], axis=0)
    all_tk = np.concatenate([item["tk"] for item in results], axis=0)
    mean_truth = np.mean(np.stack([item["truth_pk"] for item in results]), axis=0)
    ks = results[0]["ks"]
    np.save(os.path.join(out_dir, "mean_ck_all.npy"), np.nanmean(all_ck, axis=0))
    plot_spectra(os.path.join(out_dir, "spectra_all_samples.pdf"), ks,
                 np.nanmean(all_pk, axis=0), np.nanstd(all_pk, axis=0),
                 np.nanmean(all_ck, axis=0), np.nanstd(all_ck, axis=0),
                 np.nanmean(all_tk, axis=0), np.nanstd(all_tk, axis=0), mean_truth)
    print("\nReference-scale results across observations:")
    for target_k in REFERENCE_KS:
        key = f"ck_at_k~{target_k:.1f}"
        actual_k = per_observation[0][f"k_bin_for_ck~{target_k:.1f}"]
        print(f"  C(k~{target_k:.1f}; actual k={actual_k:.4f}) = {stats[key + '_mean']:.4f} +/- {stats[key + '_std']:.4f}")
    print(f"\nSaved evaluation files in: {out_dir}")


if __name__ == "__main__":
    main()
