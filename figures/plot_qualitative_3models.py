#!/usr/bin/env python3
"""Qualitative comparison of CIC, MLP, and GNN halo-conditioned CFM models.

Top row: halo observation, IC ground truth, CIC-CFM baseline, MLP-CFM,
and GNN-CFM.
Bottom row: signed residuals or absolute projected errors for three models.
Use --error-mode signed, absolute, or both (default).
Absolute error = abs(project(mean reconstruction) - project(truth));
this is not the projection of a 3D absolute error.

The script saves:
  1. individual panels with color bars;
  2. one combined qualitative comparison figure.
"""

import argparse
import os
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import scienceplots
from tqdm import tqdm


plt.style.use(["science", "no-latex", "ieee"])

NSIDE = 128
BOX_SIZE = 1000.0
PIX_CUT = 8



def normalize_field(field):
    field = np.asarray(field, dtype=np.float32)
    if field.std() <= 0:
        raise ValueError("Truth must have positive standard deviation")
    return (field - field.mean()) / (field.std() + 1e-8)


def ensure_3d(field):
    field = np.asarray(field).squeeze()

    if field.ndim != 3:
        raise ValueError(
            f"Expected a 3D field, found shape {field.shape}."
        )

    if field.shape != (NSIDE, NSIDE, NSIDE) or not np.isfinite(field).all():
        raise ValueError("Expected a finite 128-cubed field, found " + str(field.shape))
    return field


def find_truth_file(truth_dir, sim_id, sim_index=None):
    # Never infer truth identity from alphabetical order or substring matches.
    candidates = [f"df_m_z=127_sim{sim_id}.npy",
                  f"df_m_z=127_sim{sim_id:04d}.npy",
                  f"truth_sim{sim_id}.npy", f"sim{sim_id}.npy"]
    for name in candidates:
        path = os.path.join(truth_dir, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"No exact truth filename for sim {sim_id}; use --truth-file.")


def load_truth(truth_dir, sim_id, truth_file=None):
    path = truth_file or find_truth_file(truth_dir, sim_id)
    return ensure_3d(np.load(path, allow_pickle=False)), path


def read_metadata(run_dir):
    path = os.path.join(run_dir, "posterior_meta0.json")
    with open(path) as stream:
        meta = json.load(stream)
    ids = [int(x) for x in meta["obs_ids"]]
    per_obs = int(meta["samples_per_obs"])
    if not ids or len(ids) != len(set(ids)) or per_obs < 1:
        raise ValueError("Invalid observation metadata: " + path)
    return ids, per_obs


def load_model_samples(run_dir, sim_id, requested):
    ids, per_obs = read_metadata(run_dir)
    if sim_id not in ids or not 1 <= requested <= per_obs:
        raise ValueError(f"Missing sim {sim_id} or insufficient samples in {run_dir}")
    path = os.path.join(run_dir, "sample0.npy")
    samples = np.load(path, mmap_mode="r", allow_pickle=False)
    n = NSIDE
    total = len(ids)*per_obs
    allowed = ((total,n,n,n),(total,1,n,n,n),
               (len(ids),per_obs,n,n,n),(len(ids),per_obs,1,n,n,n))
    if samples.shape not in allowed:
        raise ValueError("Sample shape does not match metadata: " + str(samples.shape))
    start = ids.index(sim_id)*per_obs
    end = start+requested
    fields = samples.reshape(total,n,n,n)[start:end]
    if not np.isfinite(fields).all():
        raise ValueError("Nonfinite reconstructions: " + path)
    return fields, path, start, end


def load_observation(observation_dir, dataset, sim_id, observation_file=None, channel=0):
    # Prefer explicitly identified per-simulation files.
    if observation_file:
        path = observation_file
    else:
        names = [f"halo_{dataset.lower()}_{sim_id:04d}.npy",
                 f"halo_{dataset.lower()}_{sim_id}.npy",
                 f"halo_{dataset.lower()}_5ch_{sim_id:04d}.npy",
                 f"halo_{dataset.lower()}_5ch_{sim_id}.npy"]
        path = next((os.path.join(observation_dir,x) for x in names
                     if os.path.isfile(os.path.join(observation_dir,x))), None)
    if path:
        arr = np.load(path,mmap_mode="r",allow_pickle=False)
        if arr.ndim == 4:
            if not 0 <= channel < arr.shape[0]:
                raise ValueError("Observation channel out of range")
            arr = arr[channel]
        elif channel != 0:
            raise ValueError("Single-channel observation requires channel 0")
        return ensure_3d(arr), path
    path = os.path.join(observation_dir,"observation.npy")
    ids, per_obs = read_metadata(observation_dir)
    if sim_id not in ids:
        raise ValueError("Observation ID missing from observation metadata")
    arr = np.load(path,mmap_mode="r",allow_pickle=False)
    index = ids.index(sim_id)
    if arr.ndim in (4,5):
        if arr.shape[0] == len(ids):
            arr = arr[index]
        elif arr.shape[0] == len(ids)*per_obs:
            arr = arr[index*per_obs]
        else:
            raise ValueError("Observation shape does not match metadata")
    elif arr.ndim != 3 or len(ids) != 1:
        raise ValueError("Ambiguous combined observation layout")
    if arr.ndim == 4:
        if not 0 <= channel < arr.shape[0]:
            raise ValueError("Observation channel out of range")
        arr = arr[channel]
    elif channel != 0:
        raise ValueError("Single-channel observation requires channel 0")
    return ensure_3d(arr),path


def project_to_2d(field):
    """Mean projection through the first PIX_CUT cells along axis 2."""
    return np.mean(field[:, :, :PIX_CUT], axis=2)


def draw_image(ax, image, title, cmap, vmin=None, vmax=None, norm=None):
    artist = ax.imshow(
        image,
        extent=(0, BOX_SIZE, 0, BOX_SIZE),
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    return artist


def save_individual_panel(
    image,
    title,
    output_base,
    cmap,
    vmin=None,
    vmax=None,
    norm=None,
    colorbar_label=None,
):
    """Save one map as a standalone PDF and PNG."""
    fig, ax = plt.subplots(
        figsize=(4.2, 3.8),
        constrained_layout=True,
    )

    artist = draw_image(
        ax,
        image,
        title,
        cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
    )

    colorbar = fig.colorbar(
        artist,
        ax=ax,
        fraction=0.046,
        pad=0.03,
    )

    if colorbar_label is not None:
        colorbar.set_label(colorbar_label, fontsize=9)

    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create a qualitative CIC/MLP/GNN reconstruction comparison."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=("LH", "BSQ", "FIDUCIAL"),
    )

    parser.add_argument("--sim-id", required=True, type=int)

    parser.add_argument(
        "--cic-dir",
        required=True,
        help="CIC baseline sample directory.",
    )

    parser.add_argument(
        "--mlp-dir",
        required=True,
        help="Five-feature MLP sample directory.",
    )

    parser.add_argument(
        "--gnn-dir",
        required=True,
        help="Five-feature GNN sample directory.",
    )

    parser.add_argument(
        "--truth-dir",
        required=True,
        help="Directory containing IC truth .npy fields.",
    )

    parser.add_argument(
        "--observation-dir",
        default=None,
        help=(
            "Directory containing CIC halo observation files. "
            "Defaults to --cic-dir."
        ),
    )

    parser.add_argument(
        "--out-dir",
        default="figures_output/qualitative_3models",
    )

    parser.add_argument("--n-samples", type=int, default=10,
                        help="First N samples for this observation, default 10.")
    parser.add_argument("--truth-file", default=None,
                        help="Explicit per-simulation truth file, overriding filename lookup.")
    parser.add_argument("--observation-file", default=None,
                        help="Explicit per-simulation 3D or channel-first 4D halo grid.")
    parser.add_argument("--observation-channel", type=int, default=0)
    parser.add_argument("--error-mode", choices=("signed", "absolute", "both"),
                        default="both", help="Error panels to save; both uses separate subfolders.")
    args = parser.parse_args()
    if args.n_samples < 1 or args.observation_channel < 0:
        parser.error("Sample count must be positive; channel must be nonnegative.")

    observation_dir = args.observation_dir or args.cic_dir

    os.makedirs(args.out_dir, exist_ok=True)

    truth, truth_path = load_truth(
        args.truth_dir,
        args.sim_id,
        args.truth_file,
    )

    truth = normalize_field(truth)

    observation, observation_path = load_observation(
        observation_dir,
        args.dataset,
        args.sim_id,
        args.observation_file,
        args.observation_channel,
    )

    paths = {
        "CIC-CFM baseline": args.cic_dir,
        "MLP-CFM": args.mlp_dir,
        "GNN-CFM": args.gnn_dir,
    }

    reconstructions = {}

    for label, run_dir in tqdm(
        paths.items(),
        desc=f"Loading {args.dataset} sim {args.sim_id}",
    ):
        samples, sample_path, start, end = load_model_samples(
            run_dir,
            args.sim_id,
            args.n_samples,
        )

        # Mean reconstruction over the selected posterior samples.
        reconstructions[label] = np.mean(samples, axis=0)


        print(f"{label}: {sample_path} [slice {start}:{end}]")

    observation_2d = project_to_2d(observation)
    truth_2d = project_to_2d(truth)

    reconstruction_2d = {
        label: project_to_2d(field)
        for label, field in reconstructions.items()
    }

    modes = ("signed", "absolute") if args.error_mode == "both" else (args.error_mode,)
    for mode in modes:
        output_dir = os.path.join(args.out_dir, mode)
        os.makedirs(output_dir, exist_ok=True)
        residual_2d = {
            label: (np.abs(reconstruction_2d[label] - truth_2d)
                    if mode == "absolute" else reconstruction_2d[label] - truth_2d)
            for label in paths
        }

        # Shared scale for truth and all reconstruction panels.
        field_images = [
            truth_2d,
            *reconstruction_2d.values(),
        ]

        field_vmin = min(np.nanmin(image) for image in field_images)
        field_vmax = max(np.nanmax(image) for image in field_images)

        # Symmetric shared scale for all signed residual maps.
        residual_absmax = max(
            np.nanmax(np.abs(image))
            for image in residual_2d.values()
        )

        if mode == "absolute":
            residual_norm = plt.Normalize(vmin=0.0, vmax=max(float(residual_absmax), 1e-8))
            error_cmap = "inferno"
            error_title = "Absolute error"
            error_label = "|Reconstruction $-$ truth|"
        else:
            residual_norm = TwoSlopeNorm(
                vmin=-max(residual_absmax, np.finfo(float).eps),
                vcenter=0.0,
                vmax=max(residual_absmax, np.finfo(float).eps))
            error_cmap = "RdYlBu"
            error_title = "Residual"
            error_label = "Reconstruction $-$ truth"


        individual_panels = [
            (
                "observation",
                observation_2d,
                "Halo observation",
                "inferno",
                None,
                None,
                None,
                "Projected observation",
            ),
            (
                "ground_truth",
                truth_2d,
                "Ground truth",
                "viridis",
                field_vmin,
                field_vmax,
                None,
                "Normalized IC density",
            ),
            (
                "cic_reconstruction",
                reconstruction_2d["CIC-CFM baseline"],
                "CIC-CFM baseline",
                "viridis",
                field_vmin,
                field_vmax,
                None,
                "Normalized IC density",
            ),
            (
                "mlp_5feature_reconstruction",
                reconstruction_2d["MLP-CFM"],
                "MLP-CFM",
                "viridis",
                field_vmin,
                field_vmax,
                None,
                "Normalized IC density",
            ),
            (
                "gnn_5feature_reconstruction",
                reconstruction_2d["GNN-CFM"],
                "GNN-CFM",
                "viridis",
                field_vmin,
                field_vmax,
                None,
                "Normalized IC density",
            ),
            (
                "cic_residual",
                residual_2d["CIC-CFM baseline"],
                f"{error_title}: CIC-CFM baseline",
                error_cmap,
                None,
                None,
                residual_norm,
                error_label,
            ),
            (
                "mlp_5feature_residual",
                residual_2d["MLP-CFM"],
                f"{error_title}: MLP-CFM",
                error_cmap,
                None,
                None,
                residual_norm,
                error_label,
            ),
            (
                "gnn_5feature_residual",
                residual_2d["GNN-CFM"],
                f"{error_title}: GNN-CFM",
                error_cmap,
                None,
                None,
                residual_norm,
                error_label,
            ),
        ]

        for (
            suffix,
            image,
            title,
            cmap,
            vmin,
            vmax,
            norm,
            colorbar_label,
        ) in individual_panels:
            panel_base = os.path.join(
                output_dir,
                f"{args.dataset.lower()}_sim{args.sim_id}_{suffix}",
            )

            save_individual_panel(
                image=image,
                title=title,
                output_base=panel_base,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                colorbar_label=colorbar_label,
            )

        # Combined figure.
        fig = plt.figure(
            figsize=(15.6, 6.2),
            constrained_layout=True,
        )

        outer = fig.add_gridspec(
            2,
            1,
            height_ratios=(1.0, 0.88),
            hspace=0.06,
        )

        top_grid = outer[0].subgridspec(1, 5, wspace=0.08)
        bottom_grid = outer[1].subgridspec(1, 3, wspace=0.12)

        top_axes = [
            fig.add_subplot(top_grid[0, index])
            for index in range(5)
        ]

        bottom_axes = [
            fig.add_subplot(bottom_grid[0, index])
            for index in range(3)
        ]

        observation_artist = draw_image(
            top_axes[0],
            observation_2d,
            "Halo observation",
            "inferno",
        )

        field_artist = draw_image(
            top_axes[1],
            truth_2d,
            "Ground truth",
            "viridis",
            field_vmin,
            field_vmax,
        )

        for ax, (label, image) in zip(
            top_axes[2:],
            reconstruction_2d.items(),
        ):
            draw_image(
                ax,
                image,
                label,
                "viridis",
                field_vmin,
                field_vmax,
            )

        residual_artist = None

        for ax, (label, image) in zip(
            bottom_axes,
            residual_2d.items(),
        ):
            residual_artist = draw_image(
                ax,
                image,
                f"{error_title}: {label}",
                error_cmap,
                norm=residual_norm,
            )

        observation_cbar = fig.colorbar(
            observation_artist,
            ax=top_axes[0],
            fraction=0.046,
            pad=0.02,
        )

        observation_cbar.set_label(
            "Projected observation",
            fontsize=9,
        )

        field_cbar = fig.colorbar(
            field_artist,
            ax=top_axes[1:],
            fraction=0.022,
            pad=0.015,
        )

        field_cbar.set_label(
            "Normalized IC density",
            fontsize=9,
        )

        residual_cbar = fig.colorbar(
            residual_artist,
            ax=bottom_axes,
            fraction=0.025,
            pad=0.018,
        )

        residual_cbar.set_label(
            error_label,
            fontsize=9,
        )

        fig.suptitle(
            f"{args.dataset} simulation {args.sim_id}: "
            f"mean projection over {PIX_CUT} cells; "
            f"reconstructions average {args.n_samples} samples",
            fontsize=12,
        )

        output_base = os.path.join(
            output_dir,
            f"qualitative_3models_{args.dataset.lower()}_sim{args.sim_id}",
        )

        fig.savefig(output_base + ".pdf", bbox_inches="tight")
        fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")

        plt.close(fig)

        print(f"Truth: {truth_path}")
        print(f"Observation: {observation_path}")
        print(f"Saved: {output_base}.pdf and {output_base}.png")
        print(f"Saved 8 individual panels in: {output_dir}")

if __name__ == "__main__":
    main()