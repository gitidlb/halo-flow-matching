#!/usr/bin/env python3

import argparse
import json
import os

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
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
        raise ValueError(f"Expected a 3D field, found shape {field.shape}.")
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
    sample_path = os.path.join(run_dir, "sample0.npy")

    if not os.path.isfile(sample_path):
        raise FileNotFoundError(f"Missing sample file: {sample_path}")

    samples = np.load(sample_path, mmap_mode="r").reshape(
        -1, NSIDE, NSIDE, NSIDE
    )

    start = sim_index * N_SAMPLES_PER_SIM
    end = (sim_index + 1) * N_SAMPLES_PER_SIM

    if samples.shape[0] < end:
        raise ValueError(
            f"{sample_path} has {samples.shape[0]} samples; "
            f"need samples [{start}:{end}]."
        )

    return samples[start:end], sample_path


def load_observation(observation_dir, dataset, sim_id, sim_index):
    """Load a combined observation file or a per-simulation CIC halo grid."""
    combined_path = os.path.join(observation_dir, "observation.npy")

    per_simulation_candidates = [
        os.path.join(observation_dir, f"halo_{dataset.lower()}_{sim_id:04d}.npy"),
        os.path.join(observation_dir, f"halo_{dataset.lower()}_{sim_id}.npy"),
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

    if path != combined_path:
        selected = observation
    elif observation.ndim == 3:
        selected = observation
    elif observation.ndim == 4:
        selected = (
            observation[sim_index * N_SAMPLES_PER_SIM]
            if observation.shape[0] == 100
            else observation[sim_index]
        )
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


def draw_image(
    ax,
    image,
    title,
    cmap,
    vmin=None,
    vmax=None,
    norm=None,
    extent=None,
):
    ax.imshow(
        image,
        extent=(0, BOX_SIZE, 0, BOX_SIZE) if extent is None else extent,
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


def save_individual_panel(
    image,
    title,
    output_base,
    cmap,
    vmin=None,
    vmax=None,
    norm=None,
    extent=None,
    zoom_bounds=None,
):
    """Save one panel without a color bar."""
    fig, ax = plt.subplots(figsize=(4.2, 3.8), constrained_layout=True)

    draw_image(
        ax=ax,
        image=image,
        title=title,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        extent=extent,
    )

    if zoom_bounds is not None:
        draw_zoom_box(ax, zoom_bounds)

    fig.savefig(output_base + ".pdf", bbox_inches="tight")
    fig.savefig(output_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_colorbar_guide(
    output_base,
    cmap,
    label,
    vmin=None,
    vmax=None,
    norm=None,
):
    """Save a standalone horizontal color-scale guide."""
    if norm is None:
        norm = plt.Normalize(vmin=vmin, vmax=vmax)

    figure, axis = plt.subplots(figsize=(4.5, 0.75))
    colorbar = figure.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=axis,
        orientation="horizontal",
    )
    if label:
        colorbar.set_label(label, fontsize=10)

    figure.savefig(output_base + ".pdf", bbox_inches="tight")
    figure.savefig(output_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def crop_image(image, bounds):
    """Crop image using bounds: (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = bounds
    return image[y0:y1, x0:x1]


def crop_extent(bounds):
    """Convert grid-cell crop limits to physical box coordinates."""
    x0, x1, y0, y1 = bounds
    cell_size = BOX_SIZE / NSIDE
    return (
        x0 * cell_size,
        x1 * cell_size,
        y0 * cell_size,
        y1 * cell_size,
    )


def draw_zoom_box(ax, bounds):
    """Mark the selected zoom region with an unfilled black rectangle."""
    x0, x1, y0, y1 = crop_extent(bounds)
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor="black",
            linewidth=1.5,
            linestyle="-",
            zorder=10,
        )
    )


def save_zoom_outputs(
    args,
    bounds,
    observation_2d,
    truth_2d,
    reconstruction_2d,
    residual_2d,
    observation_vmin,
    observation_vmax,
    field_vmin,
    field_vmax,
    residual_norm,
    output_base,
):
    """Save individual and combined panels for one common zoom region."""
    x0, x1, y0, y1 = bounds
    extent = crop_extent(bounds)

    observation = crop_image(observation_2d, bounds)
    truth = crop_image(truth_2d, bounds)

    reconstructions = {
        label: crop_image(image, bounds)
        for label, image in reconstruction_2d.items()
    }

    residuals = {
        label: crop_image(image, bounds)
        for label, image in residual_2d.items()
    }

    individual_panels = [
        (
            "observation_zoom",
            observation,
            "Halo observation (zoom)",
            "inferno",
            observation_vmin,
            observation_vmax,
            None,
        ),
        (
            "ground_truth_zoom",
            truth,
            "Ground truth (zoom)",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "cic_reconstruction_zoom",
            reconstructions["CIC-CFM"],
            "CIC-CFM(zoom)",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "mlp_5feature_reconstruction_zoom",
            reconstructions["MLP-CFM"],
            "MLP-CFM (zoom)",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "gnn_5feature_reconstruction_zoom",
            reconstructions["GNN-CFM"],
            "GNN-CFM (zoom)",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "cic_residual_zoom",
            residuals["CIC-CFM"],
            "Absolute residual: CIC-CFM",
            "inferno",
            None,
            None,
            residual_norm,
        ),
        (
            "mlp_5feature_residual_zoom",
            residuals["MLP-CFM"],
            "Absolute residual: MLP-CFM (zoom)",
            "inferno",
            None,
            None,
            residual_norm,
        ),
        (
            "gnn_5feature_residual_zoom",
            residuals["GNN-CFM"],
            "Absolute residual: GNN-CFM (zoom)",
            "inferno",
            None,
            None,
            residual_norm,
        ),
    ]

    for suffix, image, title, cmap, vmin, vmax, norm in individual_panels:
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
            extent=extent,
        )

    fig = plt.figure(figsize=(15.6, 6.2), constrained_layout=True)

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

    draw_image(
        top_axes[0],
        observation,
        "Halo observation (zoom)",
        "inferno",
        observation_vmin,
        observation_vmax,
        extent=extent,
    )

    draw_image(
        top_axes[1],
        truth,
        "Ground truth (zoom)",
        "viridis",
        field_vmin,
        field_vmax,
        extent=extent,
    )

    for ax, (label, image) in zip(top_axes[2:], reconstructions.items()):
        draw_image(
            ax,
            image,
            f"{label} (zoom)",
            "viridis",
            field_vmin,
            field_vmax,
            extent=extent,
        )

    for ax, (label, image) in zip(bottom_axes, residuals.items()):
        draw_image(
            ax,
            image,
            f"Absolute residual: {label} (zoom)",
            "inferno",
            norm=residual_norm,
            extent=extent,
        )

    fig.suptitle(
        f"{args.dataset} simulation {args.sim_id}: "
        f"common zoom x=[{x0}:{x1}], y=[{y0}:{y1}]",
        fontsize=12,
    )

    zoom_output_base = output_base + "_zoom"

    fig.savefig(zoom_output_base + ".pdf", bbox_inches="tight")
    fig.savefig(zoom_output_base + ".png", dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(
        f"Saved zoomed comparison: "
        f"{zoom_output_base}.pdf and {zoom_output_base}.png"
    )


def select_improvement_zoom(cic_residual, gnn_residual, window_size):
    """Maximize mean absolute-error reduction in a displayed square window.

    Bounds refer to imshow coordinates: columns=x, rows=y, half-open.
    Ties select the first window in row-major order. No periodic wrapping.
    """
    if cic_residual.shape != gnn_residual.shape or cic_residual.ndim != 2:
        raise ValueError("Residuals must be matching 2D arrays.")
    height, width = cic_residual.shape
    if not 1 <= window_size <= min(height, width):
        raise ValueError("--zoom-size must fit inside the displayed map.")
    improvement = np.abs(cic_residual.astype(np.float64)) - np.abs(gnn_residual.astype(np.float64))
    if not np.isfinite(improvement).all():
        raise ValueError("Cannot select a zoom from non-finite residuals.")
    integral = np.pad(improvement, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    w = window_size
    scores = (integral[w:, w:] - integral[:-w, w:]
              - integral[w:, :-w] + integral[:-w, :-w]) / (w * w)
    y0, x0 = np.unravel_index(np.argmax(scores), scores.shape)
    bounds = [int(x0), int(x0 + w), int(y0), int(y0 + w)]
    crop = np.s_[y0:y0 + w, x0:x0 + w]
    cic_mae = float(np.mean(np.abs(cic_residual[crop])))
    gnn_mae = float(np.mean(np.abs(gnn_residual[crop])))
    return bounds, {
        "selection": "maximum mean absolute projected error reduction: CIC minus GNN",
        "bounds_pixels_x0_x1_y0_y1": bounds,
        "bounds_convention": "half-open, displayed x=columns and y=rows",
        "window_size_pixels": int(w),
        "mean_absolute_error_reduction": float(scores[y0, x0]),
        "cic_projected_mae": cic_mae,
        "gnn_projected_mae": gnn_mae,
        "relative_mae_reduction_percent": float(100 * (cic_mae - gnn_mae) / cic_mae) if cic_mae > 0 else None,
        "fraction_pixels_gnn_lower_absolute_error": float(np.mean(improvement[crop] > 0)),
        "n_windows_evaluated": int(scores.size),
        "projection_depth_cells": PIX_CUT,
        "samples_per_sim": N_SAMPLES_PER_SIM,
        "error_definition": "abs(project(mean_reconstruction) - project(truth))",
        "interpretation": "Truth-selected best local improvement, not a representative or independent evaluation region.",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create a qualitative CIC/MLP/GNN reconstruction comparison."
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
        help="Halo CIC observation directory. Defaults to --cic-dir.",
    )

    parser.add_argument(
        "--zoom-pixels",
        nargs=4,
        type=int,
        metavar=("X0", "X1", "Y0", "Y1"),
        default=None,
        help="Optional crop in grid cells: X0 X1 Y0 Y1.",
    )

    parser.add_argument(
        "--out-dir",
        default="figures_output/qualitative_3models",
    )

    parser.add_argument("--auto-zoom", action="store_true",
                        help="Select the region maximizing CIC minus GNN absolute projected error.")
    parser.add_argument("--zoom-size", type=int, default=48,
                        help="Square automatic zoom side in pixels (default: 48).")
    args = parser.parse_args()
    if args.auto_zoom and args.zoom_pixels is not None:
        parser.error("Choose --auto-zoom or --zoom-pixels, not both.")

    sim_ids = SIM_IDS_BY_DATASET[args.dataset]

    if args.sim_id not in sim_ids:
        raise ValueError(
            f"sim_id={args.sim_id} is not in {args.dataset}: {sim_ids}"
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

    run_paths = {
        "CIC-CFM": args.cic_dir,
        "MLP-CFM": args.mlp_dir,
        "GNN-CFM": args.gnn_dir,
    }

    reconstructions = {}

    for label, run_dir in tqdm(
        run_paths.items(),
        desc=f"Loading {args.dataset} sim {args.sim_id}",
    ):
        samples, sample_path = load_model_samples(run_dir, sim_index)

        # Posterior mean over ten generated IC realizations.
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
        label: np.abs(reconstruction_2d[label] - truth_2d)
        for label in run_paths
    }

    if args.auto_zoom:
        args.zoom_pixels, zoom_metadata = select_improvement_zoom(
            residual_2d["CIC-CFM"], residual_2d["GNN-CFM"], args.zoom_size
        )
        zoom_metadata.update({
            "dataset": args.dataset, "sim_id": args.sim_id,
            "truth_path": truth_path, "sample_directories": run_paths,
            "physical_bounds_mpc_h": list(crop_extent(args.zoom_pixels)),
        })
        metadata_path = os.path.join(args.out_dir, f"{args.dataset.lower()}_sim{args.sim_id}_zoom_selection.json")
        with open(metadata_path, "w") as handle:
            json.dump(zoom_metadata, handle, indent=2)
        print("Automatic zoom bounds (X0 X1 Y0 Y1):", *args.zoom_pixels)
        print("Projected MAE: CIC={:.6f}, GNN={:.6f}".format(
            zoom_metadata["cic_projected_mae"], zoom_metadata["gnn_projected_mae"]))
        print("Selected maximum local improvement; see:", metadata_path)
        if zoom_metadata["mean_absolute_error_reduction"] <= 0:
            print("No positive mean improvement found for this window size.")

    field_images = [truth_2d, *reconstruction_2d.values()]

    field_vmin = min(np.nanmin(image) for image in field_images)
    field_vmax = max(np.nanmax(image) for image in field_images)

    residual_absmax = max(
        np.nanmax(np.abs(image))
        for image in residual_2d.values()
    )

    residual_norm = plt.Normalize(
        vmin=0.0,
        vmax=max(float(residual_absmax), 1e-8),
    )

    observation_vmin = np.nanmin(observation_2d)
    observation_vmax = np.nanmax(observation_2d)

    # Standalone color-scale guides for use when assembling panels in LaTex.
    colorbar_base = os.path.join(
        args.out_dir,
        f"{args.dataset.lower()}_sim{args.sim_id}",
    )
    save_colorbar_guide(
        output_base=colorbar_base + "_colorbar_observation",
        cmap="inferno",
        label="",
        vmin=observation_vmin,
        vmax=observation_vmax,
    )
    save_colorbar_guide(
        output_base=colorbar_base + "_colorbar_ground_truth",
        cmap="viridis",
        label="",
        vmin=field_vmin,
        vmax=field_vmax,
    )
    save_colorbar_guide(
        output_base=colorbar_base + "_colorbar_reconstruction",
        cmap="viridis",
        label="",
        vmin=field_vmin,
        vmax=field_vmax,
    )
    save_colorbar_guide(
        output_base=colorbar_base + "_colorbar_residual",
        cmap="inferno",
        label="",
        norm=residual_norm,
    )

    if args.zoom_pixels is not None:
        x0, x1, y0, y1 = args.zoom_pixels

        if not (
            0 <= x0 < x1 <= NSIDE
            and 0 <= y0 < y1 <= NSIDE
        ):
            raise ValueError(
                "--zoom-pixels must satisfy "
                "0 <= X0 < X1 <= 128 and 0 <= Y0 < Y1 <= 128."
            )

    individual_panels = [
        (
            "observation",
            observation_2d,
            "Halo observation",
            "inferno",
            observation_vmin,
            observation_vmax,
            None,
        ),
        (
            "ground_truth",
            truth_2d,
            "Ground truth",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "cic_reconstruction",
            reconstruction_2d["CIC-CFM"],
            "CIC-CFM",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "mlp_5feature_reconstruction",
            reconstruction_2d["MLP-CFM"],
            "MLP-CFM",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "gnn_5feature_reconstruction",
            reconstruction_2d["GNN-CFM"],
            "GNN-CFM",
            "viridis",
            field_vmin,
            field_vmax,
            None,
        ),
        (
            "cic_residual",
            residual_2d["CIC-CFM"],
            "Absolute residual: CIC-CFM",
            "inferno",
            None,
            None,
            residual_norm,
        ),
        (
            "mlp_5feature_residual",
            residual_2d["MLP-CFM"],
            "Absolute residual: MLP-CFM",
            "inferno",
            None,
            None,
            residual_norm,
        ),
        (
            "gnn_5feature_residual",
            residual_2d["GNN-CFM"],
            "Absolute residual: GNN-CFM",
            "inferno",
            None,
            None,
            residual_norm,
        ),
    ]

    for suffix, image, title, cmap, vmin, vmax, norm in individual_panels:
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
            zoom_bounds=(
                args.zoom_pixels
                if suffix.endswith("residual") and args.zoom_pixels is not None
                else None
            ),
        )

    # Additional full-extent residual maps without the crop rectangle.
    # Reuse exactly the same image, normalization and figure dimensions.
    for suffix, image, title, cmap, vmin, vmax, norm in individual_panels:
        if suffix.endswith("residual"):
            clean_base = os.path.join(
                args.out_dir,
                f"{args.dataset.lower()}_sim{args.sim_id}_{suffix}_no_box",
            )
            save_individual_panel(
                image=image,
                title=title,
                output_base=clean_base,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                zoom_bounds=None,
            )

    # Combined visualization, also without color bars.
    fig = plt.figure(figsize=(15.6, 6.2), constrained_layout=True)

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

    draw_image(
        top_axes[0],
        observation_2d,
        "Halo observation",
        "inferno",
        observation_vmin,
        observation_vmax,
    )

    draw_image(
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

    for ax, (label, image) in zip(
        bottom_axes,
        residual_2d.items(),
    ):
        draw_image(
            ax,
            image,
            f"Absolute residual: {label}",
            "inferno",
            norm=residual_norm,
        )

        if args.zoom_pixels is not None:
            draw_zoom_box(ax, args.zoom_pixels)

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

    if args.zoom_pixels is not None:
        save_zoom_outputs(
            args=args,
            bounds=args.zoom_pixels,
            observation_2d=observation_2d,
            truth_2d=truth_2d,
            reconstruction_2d=reconstruction_2d,
            residual_2d=residual_2d,
            observation_vmin=observation_vmin,
            observation_vmax=observation_vmax,
            field_vmin=field_vmin,
            field_vmax=field_vmax,
            residual_norm=residual_norm,
            output_base=output_base,
        )

    print(f"Truth: {truth_path}")
    print(f"Observation: {observation_path}")
    print(f"Saved: {output_base}.pdf and {output_base}.png")
    print(f"Saved individual panels in: {args.out_dir}")


if __name__ == "__main__":
    main()