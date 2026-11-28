#!/usr/bin/env python3
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


# ============================================================
# Evaluation-space settings
# ============================================================
eval_space = "normalized"   # "normalized" or "physical"
norm_mode = "per_truth"     # "per_truth", "global", or "none"

global_mean = None
global_std = None


# ============================================================
# FFT-based spectra
# ============================================================
def _kgrid_3d(N, boxsize):
    kx = np.fft.fftfreq(N, d=boxsize / N) * 2.0 * np.pi
    ky = np.fft.fftfreq(N, d=boxsize / N) * 2.0 * np.pi
    kz = np.fft.rfftfreq(N, d=boxsize / N) * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    return np.sqrt(KX**2 + KY**2 + KZ**2)


def pspec_fft(x, boxsize=1000.0, kmax=1.0, nbins=60):
    x = np.asarray(x, dtype=np.float32)
    N = x.shape[0]
    assert x.shape == (N, N, N)

    vol = boxsize**3
    xk = np.fft.rfftn(x)
    pk3d = (xk * np.conj(xk)).real / vol

    kgrid = _kgrid_3d(N, boxsize)
    k_flat = kgrid.ravel()
    pk_flat = pk3d.ravel()

    mask = (k_flat > 0) & (k_flat <= kmax)
    k_flat = k_flat[mask]
    pk_flat = pk_flat[mask]

    bins = np.linspace(0.0, kmax, nbins + 1)
    which = np.digitize(k_flat, bins) - 1

    Pk = np.zeros(nbins, dtype=np.float64)
    for i in range(nbins):
        sel = which == i
        if np.any(sel):
            Pk[i] = float(np.mean(pk_flat[sel]))

    kcent = 0.5 * (bins[:-1] + bins[1:])
    return Pk.astype(np.float64), kcent.astype(np.float64)


def cross_corr_fft(x, y, boxsize=1000.0, kmax=1.0, nbins=60, eps=1e-30):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    N = x.shape[0]
    assert x.shape == (N, N, N)
    assert y.shape == (N, N, N)

    vol = boxsize**3
    xk = np.fft.rfftn(x)
    yk = np.fft.rfftn(y)

    pxy3d = (xk * np.conj(yk)).real / vol
    pxx3d = (xk * np.conj(xk)).real / vol
    pyy3d = (yk * np.conj(yk)).real / vol

    kgrid = _kgrid_3d(N, boxsize)
    k_flat = kgrid.ravel()

    mask = (k_flat > 0) & (k_flat <= kmax)
    k_flat = k_flat[mask]

    pxy = pxy3d.ravel()[mask]
    pxx = pxx3d.ravel()[mask]
    pyy = pyy3d.ravel()[mask]

    bins = np.linspace(0.0, kmax, nbins + 1)
    which = np.digitize(k_flat, bins) - 1

    Ck = np.zeros(nbins, dtype=np.float64)

    for i in range(nbins):
        sel = which == i
        if np.any(sel):
            num = float(np.mean(pxy[sel]))
            den = float(np.sqrt(max(np.mean(pxx[sel]) * np.mean(pyy[sel]), eps)))
            Ck[i] = num / den

    kcent = 0.5 * (bins[:-1] + bins[1:])
    return Ck.astype(np.float64), kcent.astype(np.float64)


# ============================================================
# Normalization helper
# ============================================================
def prepare_sample_truth_for_eval(
    samples,
    truth,
    eval_space="normalized",
    norm_mode="per_truth",
    global_mean=None,
    global_std=None,
    eps=1e-6,
):
    samples = np.asarray(samples, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.float32)

    if norm_mode == "per_truth":
        mu = float(truth.mean())
        sig = float(truth.std()) + eps
    elif norm_mode == "global":
        if global_mean is None or global_std is None:
            raise ValueError("global_mean/global_std must be provided when norm_mode='global'")
        mu = float(global_mean)
        sig = float(global_std) + eps
    elif norm_mode == "none":
        mu = 0.0
        sig = 1.0
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")

    if eval_space == "normalized":
        truth_eval = (truth - mu) / sig if norm_mode != "none" else truth
        samples_eval = samples
    elif eval_space == "physical":
        truth_eval = truth
        samples_eval = samples * sig + mu if norm_mode != "none" else samples
    else:
        raise ValueError(f"Unknown eval_space: {eval_space}")

    return samples_eval.astype(np.float32), truth_eval.astype(np.float32)


# ============================================================
# VRMSE helpers
# ============================================================
def compute_vrmse(pred, true, eps=1e-6):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)

    mse = np.mean((pred - true) ** 2)
    var_true = np.mean((true - true.mean()) ** 2)

    return float(np.sqrt(mse / (var_true + eps)))


def compute_vrmse_set(samples, truth, eps=1e-6):
    vals = [compute_vrmse(s, truth, eps=eps) for s in samples]
    vals = np.asarray(vals, dtype=np.float64)
    return vals, float(vals.mean()), float(vals.std())


# ============================================================
# Scalar metric helpers
# ============================================================
def mean_over_k(arr, ks, kmin=None, kmax=None):
    arr = np.asarray(arr, dtype=np.float64)
    ks = np.asarray(ks, dtype=np.float64)

    sel = np.ones_like(ks, dtype=bool)
    if kmin is not None:
        sel &= (ks >= float(kmin))
    if kmax is not None:
        sel &= (ks <= float(kmax))

    if not np.any(sel):
        return np.nan

    return float(np.nanmean(arr[sel]))


def mean_abs_rel_err(pred, true, ks, kmin=None, kmax=None, eps=1e-30):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    ks = np.asarray(ks, dtype=np.float64)

    sel = np.ones_like(ks, dtype=bool)
    if kmin is not None:
        sel &= (ks >= float(kmin))
    if kmax is not None:
        sel &= (ks <= float(kmax))

    if not np.any(sel):
        return np.nan

    rel = np.abs(pred[sel] - true[sel]) / np.maximum(np.abs(true[sel]), eps)
    return float(np.nanmean(rel))


def mean_abs_err_from_one(arr, ks, kmin=None, kmax=None):
    arr = np.asarray(arr, dtype=np.float64)
    ks = np.asarray(ks, dtype=np.float64)

    sel = np.ones_like(ks, dtype=bool)
    if kmin is not None:
        sel &= (ks >= float(kmin))
    if kmax is not None:
        sel &= (ks <= float(kmax))

    if not np.any(sel):
        return np.nan

    return float(np.nanmean(np.abs(arr[sel] - 1.0)))


# ============================================================
# Evaluation functions
# ============================================================
def evaluate_one_truth(samples, truth, boxsize=1000.0, kmax=1.0, nbins=60):
    truth = np.asarray(truth, dtype=np.float32)
    samples = np.asarray(samples, dtype=np.float32)

    if truth.ndim == 4 and truth.shape[0] == 1:
        truth = truth[0]
    truth = np.squeeze(truth)

    truth_pk, ks = pspec_fft(truth, boxsize=boxsize, kmax=kmax, nbins=nbins)

    pks, cks = [], []
    for s in samples:
        pk, _ = pspec_fft(s, boxsize=boxsize, kmax=kmax, nbins=nbins)
        ck, _ = cross_corr_fft(s, truth, boxsize=boxsize, kmax=kmax, nbins=nbins)
        pks.append(pk)
        cks.append(ck)

    pks = np.stack(pks, axis=0)
    cks = np.stack(cks, axis=0)

    tf = np.sqrt(np.maximum(pks, 1e-30) / np.maximum(truth_pk[None, :], 1e-30))

    vrmse_per_sample, mean_vrmse, std_vrmse = compute_vrmse_set(samples, truth)

    return {
        "ks": ks,
        "truth_pk": truth_pk,
        "pk": pks,
        "ck": cks,
        "tf": tf,
        "vrmse_per_sample": vrmse_per_sample,
        "mean_vrmse": mean_vrmse,
        "std_vrmse": std_vrmse,
        "mean_pk": pks.mean(axis=0),
        "std_pk": pks.std(axis=0),
        "mean_ck": cks.mean(axis=0),
        "std_ck": cks.std(axis=0),
        "mean_tf": tf.mean(axis=0),
        "std_tf": tf.std(axis=0),
    }


def build_summary_dict(
    mean_pk,
    mean_ck,
    mean_tf,
    truth_pk,
    ks,
    mean_vrmse=None,
    std_vrmse=None,
    grid_size=128,
    boxsize=1000.0,
):
    k_nyq = np.pi * grid_size / boxsize

    # P/T errors below are ensemble-curve diagnostics; main() replaces
    # them with per-sample errors before writing observation/global summaries.
    out = {
        "mean_ck_k<=0.1": mean_over_k(mean_ck, ks, kmax=0.1),
        "mean_ck_k<=0.2": mean_over_k(mean_ck, ks, kmax=0.2),
        "mean_ck_k<=0.3": mean_over_k(mean_ck, ks, kmax=0.3),
        "mean_ck_before_nyquist": mean_over_k(mean_ck, ks, kmax=k_nyq),

        "mean_pk_k<=0.1": mean_over_k(mean_pk, ks, kmax=0.1),
        "mean_pk_k<=0.2": mean_over_k(mean_pk, ks, kmax=0.2),
        "mean_pk_k<=0.3": mean_over_k(mean_pk, ks, kmax=0.3),
        "mean_pk_before_nyquist": mean_over_k(mean_pk, ks, kmax=k_nyq),

        "mean_truth_pk_k<=0.1": mean_over_k(truth_pk, ks, kmax=0.1),
        "mean_truth_pk_k<=0.2": mean_over_k(truth_pk, ks, kmax=0.2),
        "mean_truth_pk_k<=0.3": mean_over_k(truth_pk, ks, kmax=0.3),
        "mean_truth_pk_before_nyquist": mean_over_k(truth_pk, ks, kmax=k_nyq),

        "mean_tk_k<=0.1": mean_over_k(mean_tf, ks, kmax=0.1),
        "mean_tk_k<=0.2": mean_over_k(mean_tf, ks, kmax=0.2),
        "mean_tk_k<=0.3": mean_over_k(mean_tf, ks, kmax=0.3),
        "mean_tk_before_nyquist": mean_over_k(mean_tf, ks, kmax=k_nyq),

        "pk_err_k<=0.1": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=0.1),
        "pk_err_k<=0.2": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=0.2),
        "pk_err_k<=0.3": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=0.3),
        "pk_err_before_nyquist": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=k_nyq),

        "tk_err_k<=0.1": mean_abs_err_from_one(mean_tf, ks, kmax=0.1),
        "tk_err_k<=0.2": mean_abs_err_from_one(mean_tf, ks, kmax=0.2),
        "tk_err_k<=0.3": mean_abs_err_from_one(mean_tf, ks, kmax=0.3),
        "tk_err_before_nyquist": mean_abs_err_from_one(mean_tf, ks, kmax=k_nyq),

        "k_nyquist": float(k_nyq),
    }

    if mean_vrmse is not None:
        out["mean_vrmse"] = float(mean_vrmse)
    if std_vrmse is not None:
        out["std_vrmse"] = float(std_vrmse)

    return out


# ============================================================
# Save helpers
# ============================================================
def save_summary_txt(path, title, summary):
    with open(path, "w") as f:
        f.write(f"{title}\n")
        f.write("=" * len(title) + "\n")
        for k, v in summary.items():
            f.write(f"{k}: {v:.8f}\n")


def save_per_observation_txt(path, per_obs_rows):
    with open(path, "w") as f:
        f.write("Per-observation summary\n")
        f.write("=======================\n\n")
        for row in per_obs_rows:
            f.write(f"Observation: sim{row['sim_id']}\n")
            for k, v in row.items():
                if k == "sim_id":
                    continue
                f.write(f"{k}: {v:.8f}\n")
            f.write("\n")


def save_table_ready_obs_stats(out_dir, per_obs_rows):
    """
    Saves mean ± std across observations.

    Each observation has already been averaged over its generated samples.
    Therefore, this std measures observation-to-observation variability.
    """
    table_keys = [
        "mean_ck_k<=0.1",
        "mean_ck_k<=0.2",
        "mean_ck_k<=0.3",
        "mean_ck_before_nyquist",

        "pk_err_k<=0.1",
        "pk_err_k<=0.2",
        "pk_err_k<=0.3",
        "pk_err_before_nyquist",

        "tk_err_k<=0.1",
        "tk_err_k<=0.2",
        "tk_err_k<=0.3",
        "tk_err_before_nyquist",

        "mean_vrmse",
    ]

    obs_level_stats = {}

    for key in table_keys:
        vals = np.array([row[key] for row in per_obs_rows], dtype=np.float64)

        obs_level_stats[key + "_mean"] = float(np.nanmean(vals))

        if len(vals) > 1:
            obs_level_stats[key + "_std"] = float(np.nanstd(vals, ddof=1))
        else:
            obs_level_stats[key + "_std"] = 0.0

    np.savez(
        os.path.join(out_dir, "table_mean_std_across_observations.npz"),
        **obs_level_stats,
    )

    with open(os.path.join(out_dir, "table_mean_std_across_observations.txt"), "w") as f:
        f.write("Table-ready mean ± std across observations\n")
        f.write("Each observation is averaged over its generated samples first.\n")
        f.write("Std is computed across observations using ddof=1.\n")
        f.write("==========================================================\n\n")

        for key in table_keys:
            mean_val = obs_level_stats[key + "_mean"]
            std_val = obs_level_stats[key + "_std"]
            f.write(f"{key}: {mean_val:.3f} ± {std_val:.3f}\n")

    print("\n===== Table-ready mean ± std across observations =====")
    for key in table_keys:
        mean_val = obs_level_stats[key + "_mean"]
        std_val = obs_level_stats[key + "_std"]
        print(f"{key}: {mean_val:.3f} ± {std_val:.3f}")

    print(
        "\n[OK] Saved table-ready statistics to:",
        os.path.join(out_dir, "table_mean_std_across_observations.txt"),
    )


# ============================================================
# Plot helper
# ============================================================
def plot_global_spectra(
    out_pdf,
    ks,
    mean_pk,
    std_pk,
    mean_ck,
    std_ck,
    mean_tf,
    std_tf,
    mean_truth_pk,
):
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(5, 7))

    axs[0].plot(ks, mean_pk, label="Mean inferred P(k)")
    axs[0].fill_between(ks, mean_pk - 2 * std_pk, mean_pk + 2 * std_pk, alpha=0.3)
    axs[0].plot(ks, mean_truth_pk, "k--", lw=1, label="Mean truth P(k)")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("P(k)")
    axs[0].legend()

    axs[1].plot(ks, mean_ck, label="Mean C(k)")
    axs[1].fill_between(ks, mean_ck - 2 * std_ck, mean_ck + 2 * std_ck, alpha=0.3)
    axs[1].axhline(1.0, color="k", ls="--", lw=1)
    axs[1].set_xscale("log")
    axs[1].set_ylabel("C(k)")
    axs[1].legend()

    axs[2].plot(ks, mean_tf, label="Mean T(k)")
    axs[2].fill_between(ks, mean_tf - 2 * std_tf, mean_tf + 2 * std_tf, alpha=0.3)
    axs[2].axhline(1.0, color="k", ls="--", lw=1)
    axs[2].set_xscale("log")
    axs[2].set_xlabel(r"k [h Mpc$^{-1}$]")
    axs[2].set_ylabel("T(k)")
    axs[2].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axs[2].legend()

    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================
def samplewise_spectral_errors(res, grid_size, boxsize):
    """Absolute errors per sample, equally averaged over bins and samples."""
    ranges = {
        "k<=0.1": 0.1,
        "k<=0.2": 0.2,
        "k<=0.3": 0.3,
        "before_nyquist": np.pi * grid_size / boxsize,
    }
    summary, per_sample = {}, {}
    for name, upper in ranges.items():
        pk_errors = np.asarray([
            mean_abs_rel_err(pk, res["truth_pk"], res["ks"], kmax=upper)
            for pk in res["pk"]
        ], dtype=np.float64)
        tk_errors = np.asarray([
            mean_abs_err_from_one(tk, res["ks"], kmax=upper)
            for tk in res["tf"]
        ], dtype=np.float64)
        for prefix, values in (("pk_err_", pk_errors), ("tk_err_", tk_errors)):
            key = prefix + name
            summary[key] = float(np.nanmean(values))
            per_sample[key] = values
    return summary, per_sample


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate samplewise reconstruction spectra.",
    )
    parser.add_argument(
        "sampling_dir",
        help="Directory containing posterior_bundle0.npz.",
    )
    parser.add_argument(
        "truth_dir",
        help="Directory containing the ground-truth density fields.",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        help="Output directory; defaults to sampling_dir/evaluation_samplewise.",
    )
    args = parser.parse_args()

    base_dir = args.sampling_dir
    truth_dir = args.truth_dir
    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else os.path.join(base_dir, "evaluation_samplewise")
    )
    bundle_path = os.path.join(base_dir, "posterior_bundle0.npz")
    os.makedirs(out_dir, exist_ok=True)

    boxsize = 1000.0
    kmax = 1.0
    nbins = 60

    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(
            f"Missing {bundle_path}. Run the GNN sampler first; it creates posterior_bundle0.npz."
        )

    bundle = np.load(bundle_path)
    if "samples" not in bundle or "obs_ids" not in bundle:
        raise KeyError("posterior_bundle0.npz must contain 'samples' and 'obs_ids'")

    samples_all = bundle["samples"].astype(np.float32)
    sim_ids = [int(x) for x in bundle["obs_ids"]]

    # Sampler saves (n_obs, n_samples, 1, N, N, N).
    if samples_all.ndim == 6 and samples_all.shape[2] == 1:
        samples_all = samples_all[:, :, 0]
    if samples_all.ndim != 5:
        raise ValueError(
            "Expected samples with shape (n_obs,n_samples,N,N,N), "
            f"got {samples_all.shape}"
        )

    n_obs, n_samples_per_obs = samples_all.shape[:2]
    if len(sim_ids) != n_obs:
        raise ValueError(f"Bundle has {len(sim_ids)} IDs but {n_obs} observation arrays")

    grid_size = samples_all.shape[-1]

    print("\n==== Data Statistics Check ====")
    print("samples_all shape:", samples_all.shape)
    print("eval_space:", eval_space)
    print("norm_mode :", norm_mode)
    print("================================\n")

    per_obs_results = []
    per_obs_summary_rows = []

    for i in range(n_obs):
        sim_id = sim_ids[i]
        # Standard file name for the corrected Latin-Hypercube z=127 IC set.
        truth_path = os.path.join(truth_dir, f"df_m_z=127_sim{sim_id}.npy")
        if not os.path.isfile(truth_path):
            # Also support the legacy evaluation naming convention.
            truth_path = os.path.join(truth_dir, f"truth_sim{sim_id}.npy")
        if not os.path.isfile(truth_path):
            raise FileNotFoundError(
                f"No truth file found for sim{sim_id}. Tried df_m_z=127_sim{sim_id}.npy "
                f"and truth_sim{sim_id}.npy in {truth_dir}"
            )

        truth = np.load(truth_path).astype(np.float32)
        samples_i = samples_all[i].astype(np.float32)

        print(f"\n[obs {i}] before eval transform")
        print("  truth mean/std:", float(truth.mean()), float(truth.std()))
        print("  sample mean/std:", float(samples_i.mean()), float(samples_i.std()))

        samples_eval, truth_eval = prepare_sample_truth_for_eval(
            samples=samples_i,
            truth=truth,
            eval_space=eval_space,
            norm_mode=norm_mode,
            global_mean=global_mean,
            global_std=global_std,
        )

        print(f"[obs {i}] after eval transform")
        print("  truth_eval mean/std:", float(truth_eval.mean()), float(truth_eval.std()))
        print("  samples_eval mean/std:", float(samples_eval.mean()), float(samples_eval.std()))

        res = evaluate_one_truth(
            samples=samples_eval,
            truth=truth_eval,
            boxsize=boxsize,
            kmax=kmax,
            nbins=nbins,
        )
        per_obs_results.append(res)

        summary_i = build_summary_dict(
            mean_pk=res["mean_pk"],
            mean_ck=res["mean_ck"],
            mean_tf=res["mean_tf"],
            truth_pk=res["truth_pk"],
            ks=res["ks"],
            mean_vrmse=res["mean_vrmse"],
            std_vrmse=res["std_vrmse"],
            grid_size=grid_size,
            boxsize=boxsize,
        )

        spectral_summary, spectral_per_sample = samplewise_spectral_errors(
            res, grid_size, boxsize
        )
        summary_i.update(spectral_summary)
        np.savez(
            os.path.join(out_dir, f"spectral_errors_per_sample_sim{sim_id}.npz"),
            **spectral_per_sample,
        )

        row = {"sim_id": sim_id}
        row.update(summary_i)
        per_obs_summary_rows.append(row)

        np.save(os.path.join(out_dir, f"pk_sim{sim_id}.npy"), res["pk"])
        np.save(os.path.join(out_dir, f"ck_sim{sim_id}.npy"), res["ck"])
        np.save(os.path.join(out_dir, f"tk_sim{sim_id}.npy"), res["tf"])
        np.save(os.path.join(out_dir, f"vrmse_sim{sim_id}.npy"), res["vrmse_per_sample"])
        np.save(os.path.join(out_dir, f"k_sim{sim_id}.npy"), res["ks"])
        np.save(os.path.join(out_dir, f"truth_pk_sim{sim_id}.npy"), res["truth_pk"])

        save_summary_txt(
            os.path.join(out_dir, f"summary_sim{sim_id}.txt"),
            title=f"Summary for sim{sim_id}",
            summary=summary_i,
        )

    all_pks = np.concatenate([r["pk"] for r in per_obs_results], axis=0)
    all_cks = np.concatenate([r["ck"] for r in per_obs_results], axis=0)
    all_tfs = np.concatenate([r["tf"] for r in per_obs_results], axis=0)
    all_vrmse = np.concatenate([r["vrmse_per_sample"] for r in per_obs_results], axis=0)
    all_truth_pks = np.stack([r["truth_pk"] for r in per_obs_results], axis=0)

    ks = per_obs_results[0]["ks"]

    mean_pk_all = all_pks.mean(axis=0)
    std_pk_all = all_pks.std(axis=0)

    mean_ck_all = all_cks.mean(axis=0)
    std_ck_all = all_cks.std(axis=0)

    mean_tf_all = all_tfs.mean(axis=0)
    std_tf_all = all_tfs.std(axis=0)

    mean_vrmse_all = float(all_vrmse.mean())
    std_vrmse_all = float(all_vrmse.std())

    mean_truth_pk_all = all_truth_pks.mean(axis=0)

    global_summary = build_summary_dict(
        mean_pk=mean_pk_all,
        mean_ck=mean_ck_all,
        mean_tf=mean_tf_all,
        truth_pk=mean_truth_pk_all,
        ks=ks,
        mean_vrmse=mean_vrmse_all,
        std_vrmse=std_vrmse_all,
        grid_size=grid_size,
        boxsize=boxsize,
    )

    # Match global error summaries to the equal-weight observation-level table.
    for key in per_obs_summary_rows[0]:
        if key.startswith(("pk_err_", "tk_err_")):
            global_summary[key] = float(np.nanmean([
                row[key] for row in per_obs_summary_rows
            ]))

    with open(os.path.join(out_dir, "evaluation_protocol.txt"), "w") as stream:
        stream.write(
            "P/T errors: absolute error per sample, then mean over selected "
            "bin centers and conditional samples; finally equal-weight mean "
            "across observations. P error is relative to each observation's "
            "truth spectrum. C and VRMSE retain the original definitions.\n"
            "FFT implementation, normalization, and binning are retained "
            "from the supplied evaluation script for comparability.\n"
        )

    total_generated = n_obs * n_samples_per_obs
    np.save(os.path.join(out_dir, f"pk_all_{total_generated}samples.npy"), all_pks)
    np.save(os.path.join(out_dir, f"ck_all_{total_generated}samples.npy"), all_cks)
    np.save(os.path.join(out_dir, f"tk_all_{total_generated}samples.npy"), all_tfs)
    np.save(os.path.join(out_dir, f"vrmse_all_{total_generated}samples.npy"), all_vrmse)
    np.save(os.path.join(out_dir, f"truth_pk_all_{n_obs}obs.npy"), all_truth_pks)
    np.save(os.path.join(out_dir, "k_all.npy"), ks)

    np.save(os.path.join(out_dir, "mean_pk_all.npy"), mean_pk_all)
    np.save(os.path.join(out_dir, "mean_ck_all.npy"), mean_ck_all)
    np.save(os.path.join(out_dir, "mean_tk_all.npy"), mean_tf_all)
    np.save(os.path.join(out_dir, "mean_truth_pk_all.npy"), mean_truth_pk_all)

    save_summary_txt(
        os.path.join(out_dir, f"summary_all_{total_generated}samples.txt"),
        title=f"Global summary over {total_generated} samples from {n_obs} observations",
        summary=global_summary,
    )

    save_per_observation_txt(
        os.path.join(out_dir, "summary_per_observation.txt"),
        per_obs_rows=per_obs_summary_rows,
    )

    save_table_ready_obs_stats(out_dir, per_obs_summary_rows)

    plot_global_spectra(
        out_pdf=os.path.join(out_dir, f"spectra_all_{total_generated}samples.pdf"),
        ks=ks,
        mean_pk=mean_pk_all,
        std_pk=std_pk_all,
        mean_ck=mean_ck_all,
        std_ck=std_ck_all,
        mean_tf=mean_tf_all,
        std_tf=std_tf_all,
        mean_truth_pk=mean_truth_pk_all,
    )

    print(f"[OK] Done. Results saved in: {out_dir}")


if __name__ == "__main__":
    main()
