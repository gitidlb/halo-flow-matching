#!/usr/bin/env python3
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


HALO_COUNTS = {
    # LH
    1990: 171732,
    1002: 329916,
    1009: 498397,

    # BSQ
    9972: 185729,
    22112: 327500,
    23885: 506406,
}


def get_original_index(sim_id):
    """
    Original index in the 10-observation order.
    Needed when using combined truth.npy.
    """
    index_map = {
        # LH original order: sim1000 ... sim1009
        1001: 1,
        1002: 2,
        1009: 9,

        # BSQ original order:
        # 9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382
        9972: 5,
        22112: 6,
        23885: 4,
    }
    return index_map.get(sim_id, None)


def load_truth(truth_root, sim_id, obs_index=None, original_index=None):
    """
    Supports:
    1. Separate truth files:
       df_m_z=127_simXXXX.npy, truth_simXXXX.npy, simXXXX.npy

    2. Combined truth.npy inside a folder

    3. truth_root directly pointing to a .npy file
    """

    idx = original_index if original_index is not None else obs_index

    # Case 1: truth_root is directly a .npy file
    if os.path.isfile(truth_root) and truth_root.endswith(".npy"):
        truth_all = np.load(truth_root).astype(np.float32)

        if truth_all.ndim == 5 and truth_all.shape[1] == 1:
            truth_all = truth_all[:, 0]

        if truth_all.ndim == 4:
            if idx is None:
                raise ValueError("Need obs_index or original_index for combined truth file.")
            return truth_all[idx], f"{truth_root}[{idx}]"

        if truth_all.ndim == 3:
            return truth_all, truth_root

        raise ValueError(f"Unexpected truth file shape: {truth_all.shape}")

    # Case 2: separate truth files inside folder
    candidates = [
        os.path.join(truth_root, f"df_m_z=127_sim{sim_id}.npy"),
        os.path.join(truth_root, f"truth_sim{sim_id}.npy"),
        os.path.join(truth_root, f"sim{sim_id}.npy"),
    ]

    for path in candidates:
        if os.path.isfile(path):
            return np.load(path).astype(np.float32), path

    # Case 3: combined truth.npy inside folder
    combined_truth = os.path.join(truth_root, "truth.npy")

    if os.path.isfile(combined_truth):
        truth_all = np.load(combined_truth).astype(np.float32)

        if truth_all.ndim == 5 and truth_all.shape[1] == 1:
            truth_all = truth_all[:, 0]

        if truth_all.ndim == 4:
            if idx is None:
                raise ValueError("Need obs_index or original_index for combined truth.npy.")
            return truth_all[idx], f"{combined_truth}[{idx}]"

        if truth_all.ndim == 3:
            return truth_all, combined_truth

        raise ValueError(f"Unexpected truth.npy shape: {truth_all.shape}")

    raise FileNotFoundError(
        f"Could not find truth for sim{sim_id}. Tried separate files and truth.npy in:\n{truth_root}"
    )


def _kgrid_3d(N, boxsize):
    kx = np.fft.fftfreq(N, d=boxsize / N) * 2.0 * np.pi
    ky = np.fft.fftfreq(N, d=boxsize / N) * 2.0 * np.pi
    kz = np.fft.rfftfreq(N, d=boxsize / N) * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    return np.sqrt(KX**2 + KY**2 + KZ**2)


def pspec_fft(x, boxsize=1000.0, kmax=1.0, nbins=60):
    x = np.asarray(x, dtype=np.float32)
    N = x.shape[0]
    xk = np.fft.rfftn(x)
    pk3d = (xk * np.conj(xk)).real / boxsize**3

    kgrid = _kgrid_3d(N, boxsize)
    k_flat = kgrid.ravel()
    pk_flat = pk3d.ravel()

    mask = (k_flat > 0) & (k_flat <= kmax)
    k_flat = k_flat[mask]
    pk_flat = pk_flat[mask]

    bins = np.linspace(0.0, kmax, nbins + 1)
    which = np.digitize(k_flat, bins) - 1

    Pk = np.zeros(nbins)
    for i in range(nbins):
        sel = which == i
        if np.any(sel):
            Pk[i] = np.mean(pk_flat[sel])

    kcent = 0.5 * (bins[:-1] + bins[1:])
    return Pk, kcent


def cross_corr_fft(x, y, boxsize=1000.0, kmax=1.0, nbins=60, eps=1e-30):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    xk = np.fft.rfftn(x)
    yk = np.fft.rfftn(y)

    pxy3d = (xk * np.conj(yk)).real / boxsize**3
    pxx3d = (xk * np.conj(xk)).real / boxsize**3
    pyy3d = (yk * np.conj(yk)).real / boxsize**3

    kgrid = _kgrid_3d(x.shape[0], boxsize)
    k_flat = kgrid.ravel()

    mask = (k_flat > 0) & (k_flat <= kmax)
    k_flat = k_flat[mask]

    pxy = pxy3d.ravel()[mask]
    pxx = pxx3d.ravel()[mask]
    pyy = pyy3d.ravel()[mask]

    bins = np.linspace(0.0, kmax, nbins + 1)
    which = np.digitize(k_flat, bins) - 1

    Ck = np.zeros(nbins)
    for i in range(nbins):
        sel = which == i
        if np.any(sel):
            num = np.mean(pxy[sel])
            den = np.sqrt(max(np.mean(pxx[sel]) * np.mean(pyy[sel]), eps))
            Ck[i] = num / den

    kcent = 0.5 * (bins[:-1] + bins[1:])
    return Ck, kcent


def prepare_sample_truth_for_eval(samples, truth, eps=1e-6):
    mu = float(truth.mean())
    sig = float(truth.std()) + eps
    truth_eval = (truth - mu) / sig
    samples_eval = samples
    return samples_eval.astype(np.float32), truth_eval.astype(np.float32)


def compute_vrmse(pred, true, eps=1e-6):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)

    mse = np.mean((pred - true) ** 2)
    var_true = np.mean((true - true.mean()) ** 2)

    return float(np.sqrt(mse / (var_true + eps)))


def compute_vrmse_set(samples, truth, eps=1e-6):
    vals = [compute_vrmse(np.squeeze(s), truth, eps=eps) for s in samples]
    vals = np.asarray(vals, dtype=np.float64)
    return vals, float(vals.mean()), float(vals.std())


def mean_over_k(arr, ks, kmax=None):
    sel = np.ones_like(ks, dtype=bool)
    if kmax is not None:
        sel &= ks <= float(kmax)
    return float(np.nanmean(arr[sel])) if np.any(sel) else np.nan


def mean_abs_rel_err(pred, true, ks, kmax=None, eps=1e-30):
    sel = np.ones_like(ks, dtype=bool)
    if kmax is not None:
        sel &= ks <= float(kmax)
    rel = np.abs(pred[sel] - true[sel]) / np.maximum(np.abs(true[sel]), eps)
    return float(np.nanmean(rel)) if np.any(sel) else np.nan


def mean_abs_err_from_one(arr, ks, kmax=None):
    sel = np.ones_like(ks, dtype=bool)
    if kmax is not None:
        sel &= ks <= float(kmax)
    return float(np.nanmean(np.abs(arr[sel] - 1.0))) if np.any(sel) else np.nan


def evaluate_one_truth(samples, truth, boxsize=1000.0, kmax=1.0, nbins=60):
    truth = np.squeeze(truth).astype(np.float32)
    samples = samples.astype(np.float32)

    truth_pk, ks = pspec_fft(truth, boxsize, kmax, nbins)

    pks, cks = [], []
    for s in samples:
        s = np.squeeze(s)
        pk, _ = pspec_fft(s, boxsize, kmax, nbins)
        ck, _ = cross_corr_fft(s, truth, boxsize, kmax, nbins)
        pks.append(pk)
        cks.append(ck)

    pks = np.stack(pks)
    cks = np.stack(cks)
    tf = np.sqrt(np.maximum(pks, 1e-30) / np.maximum(truth_pk[None, :], 1e-30))

    vrmse_per_sample, mean_vrmse, std_vrmse = compute_vrmse_set(samples, truth)

    return {
        "ks": ks,
        "truth_pk": truth_pk,
        "pk": pks,
        "ck": cks,
        "tf": tf,
        "mean_pk": pks.mean(axis=0),
        "std_pk": pks.std(axis=0),
        "mean_ck": cks.mean(axis=0),
        "std_ck": cks.std(axis=0),
        "mean_tf": tf.mean(axis=0),
        "std_tf": tf.std(axis=0),
        "vrmse_per_sample": vrmse_per_sample,
        "mean_vrmse": mean_vrmse,
        "std_vrmse": std_vrmse,
    }


def build_summary_dict(
    mean_pk,
    mean_ck,
    mean_tf,
    truth_pk,
    ks,
    grid_size=128,
    boxsize=1000.0,
    mean_vrmse=None,
    std_vrmse=None,
):
    k_nyq = np.pi * grid_size / boxsize
    return {
        "mean_ck_k<=0.1": mean_over_k(mean_ck, ks, 0.1),
        "mean_ck_k<=0.2": mean_over_k(mean_ck, ks, 0.2),
        "mean_ck_k<=0.3": mean_over_k(mean_ck, ks, 0.3),
        "mean_ck_before_nyquist": mean_over_k(mean_ck, ks, k_nyq),

        "mean_pk_k<=0.1": mean_over_k(mean_pk, ks, 0.1),
        "mean_pk_k<=0.2": mean_over_k(mean_pk, ks, 0.2),
        "mean_pk_k<=0.3": mean_over_k(mean_pk, ks, 0.3),
        "mean_pk_before_nyquist": mean_over_k(mean_pk, ks, k_nyq),

        "mean_truth_pk_k<=0.1": mean_over_k(truth_pk, ks, 0.1),
        "mean_truth_pk_k<=0.2": mean_over_k(truth_pk, ks, 0.2),
        "mean_truth_pk_k<=0.3": mean_over_k(truth_pk, ks, 0.3),
        "mean_truth_pk_before_nyquist": mean_over_k(truth_pk, ks, k_nyq),

        "mean_tk_k<=0.1": mean_over_k(mean_tf, ks, 0.1),
        "mean_tk_k<=0.2": mean_over_k(mean_tf, ks, 0.2),
        "mean_tk_k<=0.3": mean_over_k(mean_tf, ks, 0.3),
        "mean_tk_before_nyquist": mean_over_k(mean_tf, ks, k_nyq),

        "pk_err_k<=0.1": mean_abs_rel_err(mean_pk, truth_pk, ks, 0.1),
        "pk_err_k<=0.2": mean_abs_rel_err(mean_pk, truth_pk, ks, 0.2),
        "pk_err_k<=0.3": mean_abs_rel_err(mean_pk, truth_pk, ks, 0.3),
        "pk_err_before_nyquist": mean_abs_rel_err(mean_pk, truth_pk, ks, k_nyq),

        "tk_err_k<=0.1": mean_abs_err_from_one(mean_tf, ks, 0.1),
        "tk_err_k<=0.2": mean_abs_err_from_one(mean_tf, ks, 0.2),
        "tk_err_k<=0.3": mean_abs_err_from_one(mean_tf, ks, 0.3),
        "tk_err_before_nyquist": mean_abs_err_from_one(mean_tf, ks, k_nyq),

        "mean_vrmse": float(mean_vrmse) if mean_vrmse is not None else np.nan,
        "std_vrmse": float(std_vrmse) if std_vrmse is not None else np.nan,

        "k_nyquist": float(k_nyq),
    }


def save_summary_txt(path, title, summary):
    with open(path, "w") as f:
        f.write(f"{title}\n")
        f.write("=" * len(title) + "\n")
        for k, v in summary.items():
            f.write(f"{k}: {float(v):.8f}\n")


def save_per_observation_txt(path, rows):
    with open(path, "w") as f:
        f.write("Per-observation summary\n")
        f.write("=======================\n\n")
        for row in rows:
            f.write(f"Observation: sim{row['sim_id']}\n")
            for k, v in row.items():
                if k != "sim_id":
                    f.write(f"{k}: {float(v):.8f}\n")
            f.write("\n")


def plot_global_spectra(out_pdf, ks, mean_pk, std_pk, mean_ck, std_ck, mean_tf, std_tf, mean_truth_pk):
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


def plot_sparsity_three_sims(out_pdf, out_png, per_obs_results, obs_ids):
    colors = ["red", "blue", "green"]
    regimes = ["Sparse", "Medium", "Dense"]

    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(6.5, 8.5))

    for j, sim_id in enumerate(obs_ids):
        res = per_obs_results[j]
        ks = res["ks"]

        mean_pk = res["mean_pk"]
        mean_ck = res["mean_ck"]
        mean_tk = res["mean_tf"]
        truth_pk = res["truth_pk"]

        halo_count = HALO_COUNTS.get(sim_id, None)
        if halo_count is None:
            label = f"{regimes[j]}: sim{sim_id}"
        else:
            label = f"{regimes[j]}: sim{sim_id}, N={halo_count:,}"

        color = colors[j]
        pk_ratio = mean_pk / np.maximum(truth_pk, 1e-30)

        axs[0].plot(ks, pk_ratio, color=color, lw=2.2, label=label)
        axs[1].plot(ks, mean_ck, color=color, lw=2.2, label=label)
        axs[2].plot(ks, mean_tk, color=color, lw=2.2, label=label)

    axs[0].axhline(1.0, color="black", ls="--", lw=1)
    axs[0].set_xscale("log")
    axs[0].set_ylabel(r"$P_\mathrm{pred}(k) / P_\mathrm{true}(k)$")
    axs[0].set_title("Power Spectrum Ratio")

    axs[1].axhline(1.0, color="black", ls="--", lw=1)
    axs[1].set_xscale("log")
    axs[1].set_ylabel(r"$C(k)$")
    axs[1].set_title("Cross-Correlation")

    axs[2].axhline(1.0, color="black", ls="--", lw=1)
    axs[2].set_xscale("log")
    axs[2].set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
    axs[2].set_ylabel(r"$T(k)$")
    axs[2].set_title("Transfer Function")
    axs[2].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    for ax in axs:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

    print("[OK] Saved sparsity plot:")
    print(f"  {out_pdf}")
    print(f"  {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--id_file", required=True)
    parser.add_argument("--sample_file", default="sample_3obs.npy")
    parser.add_argument("--truth_root", required=True)
    parser.add_argument("--out_name", default="evaluation_3obs")
    parser.add_argument("--n_samples_per_obs", type=int, default=10)
    parser.add_argument("--boxsize", type=float, default=1000.0)
    parser.add_argument("--kmax", type=float, default=1.0)
    parser.add_argument("--nbins", type=int, default=60)
    args = parser.parse_args()

    obs_ids = np.loadtxt(args.id_file, dtype=int)
    obs_ids = np.atleast_1d(obs_ids).astype(int).tolist()

    sample_path = os.path.join(args.base_dir, args.sample_file)
    truth_root = args.truth_root
    out_dir = os.path.join(args.base_dir, args.out_name)
    os.makedirs(out_dir, exist_ok=True)

    samples_all = np.load(sample_path).astype(np.float32)

    if samples_all.ndim == 5 and samples_all.shape[1] == 1:
        samples_all = samples_all[:, 0]

    if samples_all.ndim != 4:
        raise ValueError(f"Unexpected sample shape after squeeze: {samples_all.shape}")

    n_obs = len(obs_ids)
    expected_total = n_obs * args.n_samples_per_obs

    if samples_all.shape[0] != expected_total:
        raise ValueError(
            f"Expected {expected_total} samples, got {samples_all.shape[0]}. "
            f"Check id_file or n_samples_per_obs."
        )

    samples_all = samples_all.reshape(n_obs, args.n_samples_per_obs, *samples_all.shape[1:])
    grid_size = samples_all.shape[-1]

    print("samples_all shape:", samples_all.shape)
    print("obs_ids:", obs_ids)
    print("truth_root:", truth_root)

    per_obs_results = []
    per_obs_summary_rows = []

    for i, sim_id in enumerate(obs_ids):
        original_index = get_original_index(sim_id)

        truth, truth_path = load_truth(
            truth_root=truth_root,
            sim_id=sim_id,
            obs_index=i,
            original_index=original_index,
        )

        samples_i = samples_all[i].astype(np.float32)

        print(f"\n[obs {i}] sim={sim_id}")
        print("truth_path:", truth_path)
        print("truth mean/std:", float(truth.mean()), float(truth.std()))
        print("sample mean/std:", float(samples_i.mean()), float(samples_i.std()))

        samples_eval, truth_eval = prepare_sample_truth_for_eval(samples_i, truth)

        res = evaluate_one_truth(
            samples=samples_eval,
            truth=truth_eval,
            boxsize=args.boxsize,
            kmax=args.kmax,
            nbins=args.nbins,
        )

        per_obs_results.append(res)

        summary_i = build_summary_dict(
            mean_pk=res["mean_pk"],
            mean_ck=res["mean_ck"],
            mean_tf=res["mean_tf"],
            truth_pk=res["truth_pk"],
            ks=res["ks"],
            grid_size=grid_size,
            boxsize=args.boxsize,
            mean_vrmse=res["mean_vrmse"],
            std_vrmse=res["std_vrmse"],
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
    mean_truth_pk_all = all_truth_pks.mean(axis=0)

    mean_vrmse_all = float(all_vrmse.mean())
    std_vrmse_all = float(all_vrmse.std())

    global_summary = build_summary_dict(
        mean_pk=mean_pk_all,
        mean_ck=mean_ck_all,
        mean_tf=mean_tf_all,
        truth_pk=mean_truth_pk_all,
        ks=ks,
        grid_size=grid_size,
        boxsize=args.boxsize,
        mean_vrmse=mean_vrmse_all,
        std_vrmse=std_vrmse_all,
    )

    np.save(os.path.join(out_dir, "pk_all_samples.npy"), all_pks)
    np.save(os.path.join(out_dir, "ck_all_samples.npy"), all_cks)
    np.save(os.path.join(out_dir, "tk_all_samples.npy"), all_tfs)
    np.save(os.path.join(out_dir, "vrmse_all_samples.npy"), all_vrmse)
    np.save(os.path.join(out_dir, "truth_pk_all_obs.npy"), all_truth_pks)
    np.save(os.path.join(out_dir, "k_all.npy"), ks)

    np.save(os.path.join(out_dir, "mean_pk_all.npy"), mean_pk_all)
    np.save(os.path.join(out_dir, "mean_ck_all.npy"), mean_ck_all)
    np.save(os.path.join(out_dir, "mean_tk_all.npy"), mean_tf_all)
    np.save(os.path.join(out_dir, "mean_truth_pk_all.npy"), mean_truth_pk_all)

    save_summary_txt(
        os.path.join(out_dir, "summary_all_samples.txt"),
        title="Global summary over all samples",
        summary=global_summary,
    )

    save_per_observation_txt(
        os.path.join(out_dir, "summary_per_observation.txt"),
        per_obs_summary_rows,
    )

    plot_global_spectra(
        out_pdf=os.path.join(out_dir, "spectra_all_samples.pdf"),
        ks=ks,
        mean_pk=mean_pk_all,
        std_pk=std_pk_all,
        mean_ck=mean_ck_all,
        std_ck=std_ck_all,
        mean_tf=mean_tf_all,
        std_tf=std_tf_all,
        mean_truth_pk=mean_truth_pk_all,
    )

    plot_sparsity_three_sims(
        out_pdf=os.path.join(out_dir, "sparsity_three_sims_pk_ck_tk.pdf"),
        out_png=os.path.join(out_dir, "sparsity_three_sims_pk_ck_tk.png"),
        per_obs_results=per_obs_results,
        obs_ids=obs_ids,
    )

    print(f"\n[OK] Done. Results saved in: {out_dir}")
    print(f"Global mean VRMSE: {mean_vrmse_all:.6f} ± {std_vrmse_all:.6f}")


if __name__ == "__main__":
    main()