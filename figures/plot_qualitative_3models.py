#!/usr/bin/env python3
"""Qualitative comparison of CIC, MLP, and GNN halo-conditioned CFM models.

Top row: halo observation, IC ground truth, CIC-CFM baseline, MLP-CFM,
and GNN-CFM.
Bottom row: signed residual maps for the three reconstructions.

The script saves:
  1. individual panels with color bars;
  2. one combined qualitative comparison figure.
"""

import argparse
import os

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import scienceplots
from tqdm import tqdm


plt.style.use(["science", "no-latex", "ieee"])

NSIDE = 128
BOX_SIZE = 1000.0
N_SAMPLES_PER_SIM = 10
PIX_CUT = 8

SIM_IDS_BY_DATASET = {
    "LH": list(range(1990, 2000)),
    "BSQ": [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382],
    "FIDUCIAL": list(range(10)),
}


def normalize_field(field):
    field = np.asarray(field, dtype=np.float32)
    return (field - field.mean()) / (field.std() + 1e-8)


def ensure_3d(field):
    field = np.asarray(field).squeeze()

    if field.ndim != 3:
        raise ValueError(
            f"Expected a 3D field, found shape {field.shape}."
        )

    return field.reshape(NSIDE, NSIDE, NSIDE)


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
        filename = os.path.basename(path)

        if str(sim_id) in filename or f"{sim_id:04d}" in filename:
            return path

    if len(files) > sim_index:
        return files[sim_index]

    raise FileNotFoundError(
        f"No truth file found for simulation {sim_id} in {truth_dir}"
    )


def load_truth(truth_dir, sim_id, sim_index):
    truth_path = find_truth_file(truth_dir, sim_id, sim_index)
    return ensure_3d(np.load(truth_path)), truth_path


def load_model_samples(run_dir, sim_index):
    path = os.path.join(run_dir, "sample0.npy")

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing sample file: {path}")

    samples = np.load(path, mmap_mode="r").reshape(
        -1,
        NSIDE,
        NSIDE,
        NSIDE,
    )

    start = sim_index * N_SAMPLES_PER_SIM
    end = (sim_index + 1) * N_SAMPLES_PER_SIM

    if samples.shape[0] < end:
        raise ValueError(
            f"{path} has {samples.shape[0]} samples; "
            f"need samples [{start}:{end}]."
        )

    return samples[start:end], path


def load_observation(observation_dir, dataset, sim_id, sim_index):
    """Load a combined observation file or a per-simulation CIC halo grid."""
    combined_path = os.path.join(observation_dir, "observation.npy")

    per_simulation_candidates = [
        os.path.join(
            observation_dir,
            f"halo_{dataset.lower()}_{sim_id:04d}.npy",
        ),
        os.path.join(
            observation_dir,
            f"halo_{dataset.lower()}_{sim_id}.npy",
        ),
    ]

    if os.path.isfile(combined_path):
        path = combined_path
    else:
        path = next(
            (
                candidate
                for candidate in per_simulation_candidates
                if os.path.isfile(candidate)
            ),
            None,
        )

        if path is None:
            expected = " or ".join(
                [combined_path, *per_simulation_candidates]
            )

            raise FileNotFoundError(
                f"Could not find an observation file. Expected: {expected}"
            )

    observation = np.load(path, mmap_mode="r")

    # A per-simulation halo grid already corresponds to the requested catalog.
    if path != combined_path:
        selected = observation

    elif observation.ndim == 3:
        selected = observation

    elif observation.ndim == 4:
        index = (
            sim_index * N_SAMPLES_PER_SIM
            if observation.shape[0] == 100
            else sim_index
        )
        selected = observation[index]

    elif observation.ndim == 5:
        index = (
            sim_index * N_SAMPLES_PER_SIM
            if observation.shape[0] == 100
            else sim_index
        )
        selected = observation[index, 0]

    else:
        raise ValueError(
            f"Unexpected observation shape: {observation.shape}"
        )

    return ensure_3d(selected), path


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

    args = parser.parse_args()

    sim_ids = SIM_IDS_BY_DATASET[args.dataset]

    if args.sim_id not in sim_ids:
        raise ValueError(
            f"sim_id={args.sim_id} is not in "
            f"{args.dataset}: {sim_ids}"
        )

    sim_index = sim_ids.index(args.sim_id)
    observation_dir = args.observation_dir or args.cic_dir

    os.makedirs(args.out_dir, exist_ok=True)

    truth, truth_path = load_truth(
        args.truth_dir,
        args.sim_id,
        sim_index,
    )

    truth = normalize_field(truth)

    observation, observation_path = load_observation(
        observation_dir,
        args.dataset,
        args.sim_id,
        sim_index,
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
        samples, sample_path = load_model_samples(
            run_dir,
            sim_index,
        )

        # Mean reconstruction over ten posterior samples.
        reconstructions[label] = np.mean(samples, axis=0)

        start = sim_index * N_SAMPLES_PER_SIM
        end = (sim_index + 1) * N_SAMPLES_PER_SIM

        print(f"{label}: {sample_path} [slice {start}:{end}]")

    observation_2d = project_to_2d(observation)
    truth_2d = project_to_2d(truth)

    reconstruction_2d = {
        label: project_to_2d(field)
        for label, field in reconstructions.items()
    }

    residual_2d = {
        label: reconstruction_2d[label] - truth_2d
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

    residual_norm = TwoSlopeNorm(
        vmin=-residual_absmax,
        vcenter=0.0,
        vmax=residual_absmax,
    )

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
            "Residual: CIC-CFM baseline",
            "RdYlBu",
            None,
            None,
            residual_norm,
            "Reconstruction $-$ truth",
        ),
        (
            "mlp_5feature_residual",
            residual_2d["MLP-CFM"],
            "Residual: MLP-CFM",
            "RdYlBu",
            None,
            None,
            residual_norm,
            "Reconstruction $-$ truth",
        ),
        (
            "gnn_5feature_residual",
            residual_2d["GNN-CFM"],
            "Residual: GNN-CFM",
            "RdYlBu",
            None,
            None,
            residual_norm,
            "Reconstruction $-$ truth",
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
            args.out_dir,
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
            f"Residual: {label}",
            "RdYlBu",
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
        "Reconstruction $-$ truth",
        fontsize=9,
    )

    fig.suptitle(
        f"{args.dataset} simulation {args.sim_id}: "
        f"mean projection over {PIX_CUT} cells; "
        f"reconstructions average {N_SAMPLES_PER_SIM} samples",
        fontsize=12,
    )

    output_base = os.path.join(
        args.out_dir,
        f"qualitative_3models_{args.dataset.lower()}_sim{args.sim_id}",
    )

    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Truth: {truth_path}")
    print(f"Observation: {observation_path}")
    print(f"Saved: {output_base}.pdf and {output_base}.png")
    print(f"Saved 8 individual panels in: {args.out_dir}")


if __name__ == "__main__":
    main()