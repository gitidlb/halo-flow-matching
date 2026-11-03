#!/usr/bin/env python3
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import TwoSlopeNorm
import scienceplots

plt.style.use(["science", "no-latex", "ieee"])


SIM_IDS_BY_DATASET = {
    "LH": list(range(1990,2000)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
    "Fiducial": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
}

NUM_SAMPLES_PER_SIM = 10
Nside = 128
BOX_SIZE = 1000.0
PIX_CUT = 8

USE_SAMPLE_MEAN = True
NORMALIZE_TRUTH = True
ERROR_MODE = "signed"   # "signed" or "absolute"


ROW1_MODELS = [
    "CIC-CFM (1 feature)",
    "MLP-CFM (1 feature)",
    "GNN-CFM (1 feature)",
]

ROW2_MODELS = [
    "CIC-CFM (5 features)",
    "MLP-CFM (5 features)",
    "GNN-CFM (5 features)",
]

ERROR_MODELS = [
    "CIC-CFM (1 feature)",
    "MLP-CFM (1 feature)",
    "GNN-CFM (1 feature)",
    "CIC-CFM (5 features)",
    "MLP-CFM (5 features)",
    "GNN-CFM (5 features)",
]


def safe_name(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


def normalize_field(x):
    x = x.astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-8)


def load_array(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return np.load(path)


def ensure_3d(field):
    field = np.asarray(field).squeeze()
    if field.ndim != 3:
        raise ValueError(f"Expected 3D field, got shape {field.shape}")
    return field.reshape(Nside, Nside, Nside)


def load_samples_for_sim(run_dir, sim_index, sim_id, dataset):
    sample_path = os.path.join(run_dir, "sample0.npy")
    samples_all = load_array(sample_path)
    samples_all = samples_all.reshape(-1, Nside, Nside, Nside)

    start = sim_index * NUM_SAMPLES_PER_SIM
    end = start + NUM_SAMPLES_PER_SIM

    if samples_all.shape[0] < end:
        raise ValueError(
            f"{sample_path} has only {samples_all.shape[0]} samples, "
            f"but need slice [{start}:{end}] for {dataset} sim {sim_id}."
        )

    samples = samples_all[start:end]
    return samples, f"{sample_path} [slice {start}:{end}]"


def find_truth_file(truth_dir, sim_id, sim_index):
    candidates = [
        os.path.join(truth_dir, f"truth{sim_index}.npy"),
        os.path.join(truth_dir, f"truth_{sim_index}.npy"),
        os.path.join(truth_dir, f"truth_sim{sim_id}.npy"),
        os.path.join(truth_dir, f"sim{sim_id}.npy"),
        os.path.join(truth_dir, f"df_m_z=127_sim{sim_id}.npy"),
        os.path.join(truth_dir, f"df_m_z=127_sim{sim_id:04d}.npy"),
    ]

    for p in candidates:
        if os.path.exists(p):
            return p

    npy_files = sorted([
        os.path.join(truth_dir, f)
        for f in os.listdir(truth_dir)
        if f.endswith(".npy")
    ])

    for p in npy_files:
        name = os.path.basename(p)
        if str(sim_id) in name or f"{sim_id:04d}" in name:
            return p

    if len(npy_files) > sim_index:
        return npy_files[sim_index]

    raise FileNotFoundError(
        f"Could not find truth file for sim {sim_id} in {truth_dir}"
    )


def load_truth_for_sim(run_dir, truth_mode, sim_id, sim_index):
    if truth_mode == "inside":
        truth_path = os.path.join(run_dir, "truth.npy")
        truth_all = load_array(truth_path)

        if truth_all.ndim == 3:
            truth = truth_all
        elif truth_all.ndim == 4:
            if truth_all.shape[0] == 100:
                truth = truth_all[sim_index * NUM_SAMPLES_PER_SIM]
            else:
                truth = truth_all[sim_index]
        elif truth_all.ndim == 5:
            if truth_all.shape[0] == 100:
                truth = truth_all[sim_index * NUM_SAMPLES_PER_SIM, 0]
            else:
                truth = truth_all[sim_index, 0]
        else:
            raise ValueError(f"Unexpected truth shape: {truth_all.shape}")

        return ensure_3d(truth), truth_path

    if truth_mode == "truth_folder":
        truth_dir = os.path.join(run_dir, "truth_files")
        if not os.path.isdir(truth_dir):
            raise FileNotFoundError(f"Missing truth folder: {truth_dir}")

        truth_path = find_truth_file(truth_dir, sim_id, sim_index)
        truth = load_array(truth_path)
        return ensure_3d(truth), truth_path

    raise ValueError("truth_mode must be 'inside' or 'truth_folder'")


def load_observation_for_sim(run_dir, sim_index):
    obs_path = os.path.join(run_dir, "observation.npy")
    obs_all = load_array(obs_path)
    obs_all = np.asarray(obs_all)

    if obs_all.ndim == 3:
        obs = obs_all
    elif obs_all.ndim == 4:
        if obs_all.shape[0] == 100:
            obs = obs_all[sim_index * NUM_SAMPLES_PER_SIM]
        else:
            obs = obs_all[sim_index]
    elif obs_all.ndim == 5:
        if obs_all.shape[0] == 100:
            obs = obs_all[sim_index * NUM_SAMPLES_PER_SIM, 0]
        else:
            obs = obs_all[sim_index, 0]
    else:
        raise ValueError(f"Unexpected observation shape: {obs_all.shape}")

    return ensure_3d(obs), obs_path


def make_2d_projection(field3d, pix_cut=PIX_CUT):
    return np.mean(field3d[:, :, :pix_cut], axis=2)


def get_reconstruction(samples4d):
    if USE_SAMPLE_MEAN:
        return np.mean(samples4d, axis=0)
    return samples4d[0]


def arrays_close(a, b, tol=1e-6):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    return np.allclose(a, b, atol=tol, rtol=0)


def add_imshow_with_colorbar(ax, img, title, cmap, vmin=None, vmax=None, norm=None):
    im = ax.imshow(
        img,
        extent=(0, BOX_SIZE, 0, BOX_SIZE),
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
    )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.04)
    plt.colorbar(im, cax=cax)
    return im


def save_single_panel(img, title, out_base, cmap, vmin=None, vmax=None, norm=None):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    add_imshow_with_colorbar(
        ax=ax,
        img=img,
        title=title,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
    )
    plt.tight_layout()
    plt.savefig(out_base + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_base}.png")
    print(f"Saved: {out_base}.pdf")


def main():
    parser = argparse.ArgumentParser(
        description="Generate qualitative reconstruction and error-map comparison figures."
    )

    parser.add_argument("--dataset", required=True, choices=["LH", "BSQ", "FIDUCIAL"])
    parser.add_argument("--sim_id", required=True, type=int)

    parser.add_argument("--cic_1_dir", required=True)
    parser.add_argument("--cic_5_dir", required=True)
    parser.add_argument("--mlp_1_dir", required=True)
    parser.add_argument("--mlp_5_dir", required=True)
    parser.add_argument("--gnn_1_dir", required=True)
    parser.add_argument("--gnn_5_dir", required=True)

    parser.add_argument(
        "--out_dir",
        default="figures_output/qualitative_comparison",
    )

    args = parser.parse_args()

    dataset = args.dataset
    sim_id = args.sim_id

    if sim_id not in SIM_IDS_BY_DATASET[dataset]:
        raise ValueError(
            f"sim_id={sim_id} is not in {dataset}: {SIM_IDS_BY_DATASET[dataset]}"
        )

    sim_index = SIM_IDS_BY_DATASET[dataset].index(sim_id)

    output_dir = args.out_dir
    os.makedirs(output_dir, exist_ok=True)

    runs = {
        "CIC-CFM (1 feature)": {
            "path": args.cic_1_dir,
            "truth_mode": "inside",
        },
        "CIC-CFM (5 features)": {
            "path": args.cic_5_dir,
            "truth_mode": "inside",
        },
        "MLP-CFM (1 feature)": {
            "path": args.mlp_1_dir,
            "truth_mode": "truth_folder",
        },
        "MLP-CFM (5 features)": {
            "path": args.mlp_5_dir,
            "truth_mode": "truth_folder",
        },
        "GNN-CFM (1 feature)": {
            "path": args.gnn_1_dir,
            "truth_mode": "truth_folder",
        },
        "GNN-CFM (5 features)": {
            "path": args.gnn_5_dir,
            "truth_mode": "truth_folder",
        },
    }

    print(f"\nBuilding 2D comparison plot for {dataset} sim ID {sim_id} ...")
    print(f"sim_index = {sim_index}")
    print(
        f"Using sample0.npy slice "
        f"[{sim_index * NUM_SAMPLES_PER_SIM}:{(sim_index + 1) * NUM_SAMPLES_PER_SIM}]"
    )

    loaded = {}
    reference_obs = None
    reference_truth = None

    for label, cfg in runs.items():
        run_dir = cfg["path"]
        truth_mode = cfg["truth_mode"]

        samples, sample_path = load_samples_for_sim(
            run_dir=run_dir,
            sim_index=sim_index,
            sim_id=sim_id,
            dataset=dataset,
        )
        truth, truth_path = load_truth_for_sim(
            run_dir=run_dir,
            truth_mode=truth_mode,
            sim_id=sim_id,
            sim_index=sim_index,
        )
        observation, obs_path = load_observation_for_sim(
            run_dir=run_dir,
            sim_index=sim_index,
        )

        if NORMALIZE_TRUTH:
            truth = normalize_field(truth)

        recon_3d = get_reconstruction(samples)

        print(f"\n[{label}]")
        print(f"  run dir           : {run_dir}")
        print(f"  sample path       : {sample_path}")
        print(f"  truth path        : {truth_path}")
        print(f"  observation path  : {obs_path}")
        print(f"  samples shape     : {samples.shape}")
        print(
            f"  reconstruction    : {recon_3d.shape}, "
            f"mean/std = {recon_3d.mean():.4e}/{recon_3d.std():.4e}"
        )
        print(
            f"  truth             : {truth.shape}, "
            f"mean/std = {truth.mean():.4e}/{truth.std():.4e}"
        )
        print(
            f"  observation       : {observation.shape}, "
            f"mean/std = {observation.mean():.4e}/{observation.std():.4e}"
        )

        if reference_obs is None:
            reference_obs = observation.copy()
        elif not arrays_close(reference_obs, observation):
            print(f"  WARNING: observation in {label} is not exactly identical to reference.")

        if reference_truth is None:
            reference_truth = truth.copy()
        elif not arrays_close(reference_truth, truth):
            print(f"  WARNING: truth in {label} is not exactly identical to reference.")

        loaded[label] = {
            "run_dir": run_dir,
            "samples": samples,
            "recon_3d": recon_3d,
            "truth_3d": truth,
            "obs_3d": observation,
        }

    obs_2d = make_2d_projection(reference_obs)
    truth_2d = make_2d_projection(reference_truth)

    recon_2d = {}
    error_2d = {}

    for label, item in loaded.items():
        r2d = make_2d_projection(item["recon_3d"])
        recon_2d[label] = r2d

        if ERROR_MODE == "signed":
            e2d = r2d - truth_2d
        elif ERROR_MODE == "absolute":
            e2d = np.abs(r2d - truth_2d)
        else:
            raise ValueError("ERROR_MODE must be 'signed' or 'absolute'")

        error_2d[label] = e2d

    field_stack = [truth_2d] + [recon_2d[k] for k in runs.keys()]
    field_vmin = min(np.min(x) for x in field_stack)
    field_vmax = max(np.max(x) for x in field_stack)

    obs_vmin = np.min(obs_2d)
    obs_vmax = np.max(obs_2d)

    if ERROR_MODE == "signed":
        err_absmax = max(np.max(np.abs(x)) for x in error_2d.values())
        err_norm = TwoSlopeNorm(vmin=-err_absmax, vcenter=0.0, vmax=err_absmax)
        err_vmin, err_vmax = None, None
    else:
        err_norm = None
        err_vmin = 0.0
        err_vmax = max(np.max(x) for x in error_2d.values())

    save_single_panel(
        img=obs_2d,
        title=f"Observation ({dataset} sim {sim_id})",
        out_base=os.path.join(output_dir, f"{dataset.lower()}_sim{sim_id}_observation"),
        cmap="inferno",
        vmin=obs_vmin,
        vmax=obs_vmax,
    )

    save_single_panel(
        img=truth_2d,
        title=f"Ground Truth ({dataset} sim {sim_id})",
        out_base=os.path.join(output_dir, f"{dataset.lower()}_sim{sim_id}_ground_truth"),
        cmap="viridis",
        vmin=field_vmin,
        vmax=field_vmax,
    )

    for label in runs.keys():
        save_single_panel(
            img=recon_2d[label],
            title=label,
            out_base=os.path.join(
                output_dir,
                f"{dataset.lower()}_sim{sim_id}_{safe_name(label)}_reconstruction",
            ),
            cmap="viridis",
            vmin=field_vmin,
            vmax=field_vmax,
        )

        save_single_panel(
            img=error_2d[label],
            title=f"Error: {label}",
            out_base=os.path.join(
                output_dir,
                f"{dataset.lower()}_sim{sim_id}_{safe_name(label)}_error",
            ),
            cmap="RdYlBu_r",
            vmin=err_vmin,
            vmax=err_vmax,
            norm=err_norm,
        )

    fig1 = plt.figure(figsize=(17, 6.8))
    gs1 = fig1.add_gridspec(2, 5, wspace=0.35, hspace=0.28)

    row1_titles = ["Observation"] + ROW1_MODELS + ["Ground Truth"]
    row2_titles = ["Observation"] + ROW2_MODELS + ["Ground Truth"]

    row1_imgs = [
        obs_2d,
        recon_2d[ROW1_MODELS[0]],
        recon_2d[ROW1_MODELS[1]],
        recon_2d[ROW1_MODELS[2]],
        truth_2d,
    ]

    row2_imgs = [
        obs_2d,
        recon_2d[ROW2_MODELS[0]],
        recon_2d[ROW2_MODELS[1]],
        recon_2d[ROW2_MODELS[2]],
        truth_2d,
    ]

    row_cmaps = ["inferno", "viridis", "viridis", "viridis", "viridis"]
    row_vmins = [obs_vmin, field_vmin, field_vmin, field_vmin, field_vmin]
    row_vmaxs = [obs_vmax, field_vmax, field_vmax, field_vmax, field_vmax]

    for j in range(5):
        ax = fig1.add_subplot(gs1[0, j])
        add_imshow_with_colorbar(
            ax,
            row1_imgs[j],
            row1_titles[j],
            cmap=row_cmaps[j],
            vmin=row_vmins[j],
            vmax=row_vmaxs[j],
        )

    for j in range(5):
        ax = fig1.add_subplot(gs1[1, j])
        add_imshow_with_colorbar(
            ax,
            row2_imgs[j],
            row2_titles[j],
            cmap=row_cmaps[j],
            vmin=row_vmins[j],
            vmax=row_vmaxs[j],
        )

    out1_png = os.path.join(
        output_dir,
        f"{dataset.lower()}_sim{sim_id}_2row_reconstruction_comparison.png",
    )
    out1_pdf = os.path.join(
        output_dir,
        f"{dataset.lower()}_sim{sim_id}_2row_reconstruction_comparison.pdf",
    )

    plt.savefig(out1_png, dpi=300, bbox_inches="tight")
    plt.savefig(out1_pdf, bbox_inches="tight")
    plt.close(fig1)

    print("\nSaved Figure 1:")
    print(f"  {out1_png}")
    print(f"  {out1_pdf}")

    fig2 = plt.figure(figsize=(12, 7.0))
    gs2 = fig2.add_gridspec(2, 3, wspace=0.35, hspace=0.30)

    for j, label in enumerate(ERROR_MODELS):
        ax = fig2.add_subplot(gs2[j // 3, j % 3])
        add_imshow_with_colorbar(
            ax,
            error_2d[label],
            f"Error: {label}",
            cmap="RdYlBu_r",
            vmin=err_vmin,
            vmax=err_vmax,
            norm=err_norm,
        )

    out2_png = os.path.join(
        output_dir,
        f"{dataset.lower()}_sim{sim_id}_error_maps.png",
    )
    out2_pdf = os.path.join(
        output_dir,
        f"{dataset.lower()}_sim{sim_id}_error_maps.pdf",
    )

    plt.savefig(out2_png, dpi=300, bbox_inches="tight")
    plt.savefig(out2_pdf, bbox_inches="tight")
    plt.close(fig2)

    print("\nSaved Figure 2:")
    print(f"  {out2_png}")
    print(f"  {out2_pdf}")

    print("\nDone.")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()