import numpy as np
from models.utils import get_config
import matplotlib.pyplot as plt
import os
import sys
from nbodykit.lab import ArrayMesh, FFTPower
from matplotlib.ticker import FormatStrFormatter
import matplotlib
import scienceplots

plt.style.use(['science', 'no-latex', 'ieee'])
RdYlBu_r = matplotlib.cm.get_cmap('RdYlBu_r')

# -----------------------------
# plotting parameters
# -----------------------------
pix_cut = 8
fs = 10
h = 3
w = 4

# -----------------------------
# config
# -----------------------------
config = get_config('./configs/cic_1ch.json')
Nside = config.data.image_size
DEVICE = config.device

# ============================================================
# Evaluation-space settings
# ============================================================
eval_space = "normalized"   # "normalized" or "physical"
norm_mode = "per_truth"     # "per_truth", "global", or "none"

global_mean = None
global_std = None


# -----------------------------
# metric functions
# -----------------------------
def pspec(x, boxsize=1000.0):
    mesh = ArrayMesh(x, BoxSize=boxsize)
    result = FFTPower(mesh, mode='1d', kmax=1.0)
    PS = result.power
    return PS['power'].real, PS['k']


def cross_pspec(x, y, boxsize=1000.0):
    meshx = ArrayMesh(x, BoxSize=boxsize)
    meshy = ArrayMesh(y, BoxSize=boxsize)

    resultxy = FFTPower(first=meshx, mode='1d', second=meshy, kmax=1.0)
    resultxx = FFTPower(first=meshx, mode='1d', kmax=1.0)
    resultyy = FFTPower(first=meshy, mode='1d', kmax=1.0)

    PS_xy = resultxy.power['power'].real
    PS_xx = resultxx.power['power'].real
    PS_yy = resultyy.power['power'].real
    k = resultxy.power['k']

    Ck = PS_xy / np.sqrt(np.maximum(PS_xx * PS_yy, 1e-30))
    return Ck, k


# -----------------------------
# normalization helper
# -----------------------------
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


# -----------------------------
# VRMSE helpers
# -----------------------------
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


# -----------------------------
# scalar helpers
# -----------------------------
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


def build_scalar_summaries(
    mean_pk,
    truth_pk,
    mean_ck,
    mean_tf,
    ks,
    grid_size,
    boxsize,
    mean_vrmse=None,
    std_vrmse=None,
):
    k_nyq = np.pi * grid_size / boxsize

    out = {
        "grid_size": int(grid_size),
        "boxsize": float(boxsize),
        "k_nyquist": float(k_nyq),

        "mean_pk_k_le_0p1": mean_over_k(mean_pk, ks, kmax=0.1),
        "mean_pk_k_le_0p2": mean_over_k(mean_pk, ks, kmax=0.2),
        "mean_pk_k_le_0p3": mean_over_k(mean_pk, ks, kmax=0.3),
        "mean_pk_before_nyquist": mean_over_k(mean_pk, ks, kmax=k_nyq),

        "mean_truth_pk_k_le_0p1": mean_over_k(truth_pk, ks, kmax=0.1),
        "mean_truth_pk_k_le_0p2": mean_over_k(truth_pk, ks, kmax=0.2),
        "mean_truth_pk_k_le_0p3": mean_over_k(truth_pk, ks, kmax=0.3),
        "mean_truth_pk_before_nyquist": mean_over_k(truth_pk, ks, kmax=k_nyq),

        "mean_ck_k_le_0p1": mean_over_k(mean_ck, ks, kmax=0.1),
        "mean_ck_k_le_0p2": mean_over_k(mean_ck, ks, kmax=0.2),
        "mean_ck_k_le_0p3": mean_over_k(mean_ck, ks, kmax=0.3),
        "mean_ck_before_nyquist": mean_over_k(mean_ck, ks, kmax=k_nyq),

        "mean_tk_k_le_0p1": mean_over_k(mean_tf, ks, kmax=0.1),
        "mean_tk_k_le_0p2": mean_over_k(mean_tf, ks, kmax=0.2),
        "mean_tk_k_le_0p3": mean_over_k(mean_tf, ks, kmax=0.3),
        "mean_tk_before_nyquist": mean_over_k(mean_tf, ks, kmax=k_nyq),

        "pk_err_k_le_0p1": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=0.1),
        "pk_err_k_le_0p2": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=0.2),
        "pk_err_k_le_0p3": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=0.3),
        "pk_err_before_nyquist": mean_abs_rel_err(mean_pk, truth_pk, ks, kmax=k_nyq),

        "tk_err_k_le_0p1": mean_abs_err_from_one(mean_tf, ks, kmax=0.1),
        "tk_err_k_le_0p2": mean_abs_err_from_one(mean_tf, ks, kmax=0.2),
        "tk_err_k_le_0p3": mean_abs_err_from_one(mean_tf, ks, kmax=0.3),
        "tk_err_before_nyquist": mean_abs_err_from_one(mean_tf, ks, kmax=k_nyq),
    }

    if mean_vrmse is not None:
        out["mean_vrmse"] = float(mean_vrmse)
    if std_vrmse is not None:
        out["std_vrmse"] = float(std_vrmse)

    return out


def save_summary_txt(path, title, summary):
    with open(path, "w") as f:
        f.write(title + "\n")
        f.write("=" * len(title) + "\n")
        for k, v in summary.items():
            if isinstance(v, (int, np.integer)):
                f.write(f"{k}: {v}\n")
            else:
                f.write(f"{k}: {float(v):.8f}\n")


def evaluate_one_observation(samples, truth):
    """
    samples: (Ns, N, N, N)
    truth:   (N, N, N)
    """
    truth_pspec, truth_k = pspec(truth)
    truth_pspec = truth_pspec[1:]
    truth_k = truth_k[1:]

    samples_pspec = []
    samples_crosspspec = []
    samples_k = []

    for sample in samples:
        ps, k = pspec(sample)
        ps_cross, k_cross = cross_pspec(sample, truth)

        samples_pspec.append(ps[1:])
        samples_crosspspec.append(ps_cross[1:])
        samples_k.append(k[1:])

    samples_pspec = np.array(samples_pspec)
    samples_crosspspec = np.array(samples_crosspspec)
    samples_k = np.array(samples_k)

    tf_set = []
    for i in range(samples_pspec.shape[0]):
        tf_set.append(
            np.sqrt(
                np.maximum(samples_pspec[i], 1e-30)
                / np.maximum(truth_pspec, 1e-30)
            )
        )
    tf_set = np.array(tf_set)

    vrmse_per_sample, mean_vrmse, std_vrmse = compute_vrmse_set(samples, truth)

    return {
        "truth_pspec": truth_pspec,
        "truth_k": truth_k,
        "samples_pspec": samples_pspec,
        "samples_crosspspec": samples_crosspspec,
        "samples_k": samples_k,
        "tf_set": tf_set,
        "vrmse_per_sample": vrmse_per_sample,
        "mean_vrmse": mean_vrmse,
        "std_vrmse": std_vrmse,

        # mean/std over generated samples for this one observation
        "mean_pspec": np.mean(samples_pspec, axis=0),
        "std_pspec": np.std(samples_pspec, axis=0),
        "mean_crossps": np.mean(samples_crosspspec, axis=0),
        "std_crossps": np.std(samples_crosspspec, axis=0),
        "mean_tf": np.mean(tf_set, axis=0),
        "std_tf": np.std(tf_set, axis=0),
    }


def save_table_ready_obs_stats(out_dir, per_obs_rows):
    """
    Computes mean ± std across observations.

    Important:
    Each observation scalar is already averaged over its generated samples.
    Therefore this std reflects variation across the 10 test observations,
    which is the best value to report in Table 1.
    """
    table_keys = [
        "mean_ck_k_le_0p1",
        "mean_ck_k_le_0p2",
        "mean_ck_k_le_0p3",
        "mean_ck_before_nyquist",

        "pk_err_k_le_0p1",
        "pk_err_k_le_0p2",
        "pk_err_k_le_0p3",
        "pk_err_before_nyquist",

        "tk_err_k_le_0p1",
        "tk_err_k_le_0p2",
        "tk_err_k_le_0p3",
        "tk_err_before_nyquist",

        "mean_vrmse",
    ]

    obs_level_stats = {}

    for key in table_keys:
        vals = np.array([row[key] for row in per_obs_rows], dtype=np.float64)

        obs_level_stats[key + "_mean"] = float(np.nanmean(vals))

        # Use sample std across observations.
        # If only one observation exists, std is set to 0.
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


def results_10obs(config, data_path):
    out_dir = os.path.join(data_path, "evaluation_10obs")
    os.makedirs(out_dir, exist_ok=True)

    sample_file = os.path.join(data_path, "sample0.npy")
    truth_file = os.path.join(data_path, "truth.npy")
    obs_file = os.path.join(data_path, "observation.npy")

    samples_all = np.load(sample_file)
    truth_all = np.load(truth_file)
    observation_all = np.load(obs_file)

    if samples_all.ndim == 5 and samples_all.shape[1] == 1:
        samples_all = samples_all[:, 0]
    elif samples_all.ndim != 4:
        raise ValueError(f"Unexpected sample0.npy shape: {samples_all.shape}")

    if truth_all.ndim == 5 and truth_all.shape[1] == 1:
        truth_all = truth_all[:, 0]
    elif truth_all.ndim == 4:
        pass
    else:
        raise ValueError(f"Unexpected truth.npy shape: {truth_all.shape}")

    if observation_all.ndim in [4, 5]:
        pass
    else:
        raise ValueError(f"Unexpected observation.npy shape: {observation_all.shape}")

    n_obs = truth_all.shape[0]
    n_samples_total = samples_all.shape[0]

    if n_samples_total % n_obs != 0:
        raise ValueError(
            f"Total samples {n_samples_total} not divisible by number of truths {n_obs}"
        )

    n_samples_per_obs = n_samples_total // n_obs
    samples_all = samples_all.reshape(n_obs, n_samples_per_obs, Nside, Nside, Nside)

    print("\n==== Data Statistics Check ====")
    print("sample0.npy shape after reshape:", samples_all.shape)
    print("truth.npy shape:", truth_all.shape)
    print("observation.npy shape:", observation_all.shape)
    print("n_obs:", n_obs)
    print("n_samples_per_obs:", n_samples_per_obs)
    print("eval_space:", eval_space)
    print("norm_mode :", norm_mode)
    print("================================\n")

    per_obs_results = []
    per_obs_rows = []

    for i in range(n_obs):
        truth_i = np.asarray(truth_all[i], dtype=np.float32).reshape(Nside, Nside, Nside)
        samples_i = np.asarray(samples_all[i], dtype=np.float32)

        print(f"\n[obs {i}] before eval transform")
        print("  truth mean/std:", float(truth_i.mean()), float(truth_i.std()))
        print("  sample mean/std:", float(samples_i.mean()), float(samples_i.std()))

        samples_eval, truth_eval = prepare_sample_truth_for_eval(
            samples=samples_i,
            truth=truth_i,
            eval_space=eval_space,
            norm_mode=norm_mode,
            global_mean=global_mean,
            global_std=global_std,
        )

        print(f"[obs {i}] after eval transform")
        print("  truth_eval mean/std:", float(truth_eval.mean()), float(truth_eval.std()))
        print("  samples_eval mean/std:", float(samples_eval.mean()), float(samples_eval.std()))

        res_i = evaluate_one_observation(samples_eval, truth_eval)
        per_obs_results.append(res_i)

        ks_i = res_i["samples_k"][-1]

        summary_i = build_scalar_summaries(
            mean_pk=res_i["mean_pspec"],
            truth_pk=res_i["truth_pspec"],
            mean_ck=res_i["mean_crossps"],
            mean_tf=res_i["mean_tf"],
            ks=ks_i,
            grid_size=Nside,
            boxsize=1000.0,
            mean_vrmse=res_i["mean_vrmse"],
            std_vrmse=res_i["std_vrmse"],
        )

        row = {"obs_index": i}
        row.update(summary_i)
        per_obs_rows.append(row)

        np.save(os.path.join(out_dir, f"pspec_obs{i}.npy"), res_i["samples_pspec"])
        np.save(os.path.join(out_dir, f"cross_corr_obs{i}.npy"), res_i["samples_crosspspec"])
        np.save(os.path.join(out_dir, f"tf_obs{i}.npy"), res_i["tf_set"])
        np.save(os.path.join(out_dir, f"vrmse_obs{i}.npy"), res_i["vrmse_per_sample"])
        np.save(os.path.join(out_dir, f"k_obs{i}.npy"), res_i["samples_k"])

        save_summary_txt(
            os.path.join(out_dir, f"summary_obs{i}.txt"),
            f"Summary for observation {i}",
            summary_i,
        )

    # ============================================================
    # Existing global statistics over all 100 samples
    # ============================================================
    all_pspec = np.concatenate([r["samples_pspec"] for r in per_obs_results], axis=0)
    all_cross = np.concatenate([r["samples_crosspspec"] for r in per_obs_results], axis=0)
    all_tf = np.concatenate([r["tf_set"] for r in per_obs_results], axis=0)
    all_vrmse = np.concatenate([r["vrmse_per_sample"] for r in per_obs_results], axis=0)

    all_truth_pspec = np.stack([r["truth_pspec"] for r in per_obs_results], axis=0)
    mean_truth_pspec = np.mean(all_truth_pspec, axis=0)

    ks_global = per_obs_results[0]["samples_k"][-1]

    mean_pspec_all = np.mean(all_pspec, axis=0)
    std_pspec_all = np.std(all_pspec, axis=0)

    mean_cross_all = np.mean(all_cross, axis=0)
    std_cross_all = np.std(all_cross, axis=0)

    mean_tf_all = np.mean(all_tf, axis=0)
    std_tf_all = np.std(all_tf, axis=0)

    mean_vrmse_all = float(all_vrmse.mean())
    std_vrmse_all = float(all_vrmse.std())

    global_summary = build_scalar_summaries(
        mean_pk=mean_pspec_all,
        truth_pk=mean_truth_pspec,
        mean_ck=mean_cross_all,
        mean_tf=mean_tf_all,
        ks=ks_global,
        grid_size=Nside,
        boxsize=1000.0,
        mean_vrmse=mean_vrmse_all,
        std_vrmse=std_vrmse_all,
    )

    np.save(os.path.join(out_dir, "pspec_all_100samples.npy"), all_pspec)
    np.save(os.path.join(out_dir, "cross_corr_all_100samples.npy"), all_cross)
    np.save(os.path.join(out_dir, "tf_all_100samples.npy"), all_tf)
    np.save(os.path.join(out_dir, "vrmse_all_100samples.npy"), all_vrmse)
    np.save(os.path.join(out_dir, "truth_pspec_all_10obs.npy"), all_truth_pspec)
    np.save(os.path.join(out_dir, "k_all.npy"), ks_global)

    np.save(os.path.join(out_dir, "mean_pspec_all.npy"), mean_pspec_all)
    np.save(os.path.join(out_dir, "mean_cross_all.npy"), mean_cross_all)
    np.save(os.path.join(out_dir, "mean_tf_all.npy"), mean_tf_all)

    np.savez(os.path.join(out_dir, "scalar_summary_all_100samples.npz"), **global_summary)
    save_summary_txt(
        os.path.join(out_dir, "summary_all_100samples.txt"),
        "Global summary over all 100 samples",
        global_summary,
    )

    # ============================================================
    # Save per-observation summaries
    # ============================================================
    with open(os.path.join(out_dir, "summary_per_observation.txt"), "w") as f:
        f.write("Per-observation summary\n")
        f.write("=======================\n\n")
        for row in per_obs_rows:
            f.write(f"Observation {row['obs_index']}\n")
            for k, v in row.items():
                if k == "obs_index":
                    continue
                if isinstance(v, (int, np.integer)):
                    f.write(f"{k}: {v}\n")
                else:
                    f.write(f"{k}: {float(v):.8f}\n")
            f.write("\n")

    # ============================================================
    # NEW: Table-ready mean ± std across observations
    # ============================================================
    save_table_ready_obs_stats(out_dir, per_obs_rows)

    # ============================================================
    # Plot existing global curves
    # ============================================================
    fig, axs = plt.subplots(3, sharex=True, sharey=False, height_ratios=[2, 1, 1])
    fig.set_size_inches((w, h * 2))

    axs[0].plot(ks_global, mean_pspec_all, color="#82A8D1", label="Inferred")
    axs[0].fill_between(
        ks_global,
        mean_pspec_all - 2 * std_pspec_all,
        mean_pspec_all + 2 * std_pspec_all,
        alpha=0.5,
        color="#82A8D1",
    )
    axs[0].plot(ks_global, mean_truth_pspec, color="k", ls="--", lw=1, label="Truth mean")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].tick_params(axis="x", which="both", length=0)
    axs[0].set_ylabel(r"$P(k)$")
    axs[0].legend()
    axs[0].set_xlim(left=ks_global[0])

    axs[1].plot(ks_global, mean_cross_all, color="#82A8D1")
    axs[1].fill_between(
        ks_global,
        mean_cross_all - 2 * std_cross_all,
        mean_cross_all + 2 * std_cross_all,
        alpha=0.5,
        color="#82A8D1",
    )
    axs[1].axhline(1.0, color="k", ls="--", lw=1)
    axs[1].set_xscale("log")
    axs[1].tick_params(axis="x", which="both", length=0)
    axs[1].set_ylabel(r"$C(k)$")
    axs[1].set_xlim(left=ks_global[0])

    axs[2].plot(ks_global, mean_tf_all, color="#82A8D1")
    axs[2].fill_between(
        ks_global,
        mean_tf_all - 2 * std_tf_all,
        mean_tf_all + 2 * std_tf_all,
        alpha=0.5,
        color="#82A8D1",
    )
    axs[2].axhline(1.0, color="k", ls="--", lw=1)
    axs[2].set_xscale("log")
    axs[2].set_xlabel(r"$k$ [$h \ \mathrm{Mpc}^{-1}$]")
    axs[2].set_ylabel(r"$T(k)$")
    axs[2].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axs[2].set_xlim(left=ks_global[0])

    plt.subplots_adjust(hspace=0)
    plt.savefig(os.path.join(out_dir, "pspec_all_100samples.pdf"), bbox_inches="tight")
    plt.close()

    print(f"[OK] Done. Saved evaluation in: {out_dir}")


if __name__ == "__main__":
    cosmo_dir = str(sys.argv[1])
    data_path = config.model.workdir + cosmo_dir
    results_10obs(config, data_path)