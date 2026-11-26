#!/usr/bin/env python3
"""Held-out LH summary-rank diagnostics and empirical ensemble CRPS."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_samplewise_spectra import prepare_sample_truth_for_eval


# Fixed before inspecting diagnostic results.
BANDS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30)]
NAMES = [
    "power_k0_0p05",
    "power_k0p05_0p15",
    "power_k0p15_0p30",
    "filtered_density_center",
]
LABELS = [
    r"Band power: $0<k\leq0.05$",
    r"Band power: $0.05<k\leq0.15$",
    r"Band power: $0.15<k\leq0.30$",
    r"Filtered density at box center: $R=10\,h^{-1}\mathrm{Mpc}$",
]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup_summaries(n, boxsize):
    """Use full FFT so every Fourier mode has equal weight."""
    k = np.fft.fftfreq(n, d=boxsize / n) * 2 * np.pi
    k2 = (
        k[:, None, None] ** 2
        + k[None, :, None] ** 2
        + k[None, None, :] ** 2
    )
    kmag = np.sqrt(k2)
    masks = [(kmag > lo) & (kmag <= hi) for lo, hi in BANDS]
    if any(not mask.any() for mask in masks):
        raise ValueError("An empty Fourier band was selected.")

    # Periodic Gaussian smoothing and evaluation at index (n/2,n/2,n/2).
    gaussian = np.exp(-0.5 * k2 * 10.0 ** 2)
    axis_phase = np.exp(2j * np.pi * np.fft.fftfreq(n) * (n // 2))
    center_phase = (
        axis_phase[:, None, None]
        * axis_phase[None, :, None]
        * axis_phase[None, None, :]
    )
    center_kernel = gaussian * center_phase

    def summarize(field):
        field = np.asarray(field, dtype=np.float32)
        if field.shape != (n, n, n) or not np.isfinite(field).all():
            raise ValueError("Invalid field shape or non-finite values.")
        fk = np.fft.fftn(field)

        # Standard P(k) normalization: V * |FFT / number_of_voxels|^2.
        power = (fk.real ** 2 + fk.imag ** 2) * (
            boxsize ** 3 / float(field.size ** 2)
        )
        values = [float(power[mask].mean()) for mask in masks]
        filtered_center = float(
            np.sum(fk * center_kernel).real / field.size
        )
        values.append(filtered_center)
        return np.array(values)

    return summarize


def empirical_crps(draws, truth):
    """CRPS of the empirical ensemble; includes diagonal pair terms."""
    return float(
        np.abs(draws - truth).mean()
        - 0.5 * np.abs(draws[:, None] - draws[None, :]).mean()
    )


def randomized_rank(draws, truth, rng):
    """Uniform tie breaking among all possible ranks of the truth."""
    below = int(np.count_nonzero(draws < truth))
    equal = int(np.count_nonzero(draws == truth))
    return below + int(rng.integers(equal + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cic-dir", type=Path, required=True)
    parser.add_argument("--mlp-dir", type=Path, required=True)
    parser.add_argument("--gnn-dir", type=Path, required=True)
    parser.add_argument("--truth-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids_expected = list(range(1900, 2000))
    folders = {
        "CIC": args.cic_dir,
        "MLP": args.mlp_dir,
        "GNN": args.gnn_dir,
    }
    rows = []
    summarize = setup_summaries(128, 1000.0)

    for model, folder in folders.items():
        bundle_path = folder / "posterior_bundle0.npz"
        print("Loading:", model, bundle_path, flush=True)
        with np.load(bundle_path, allow_pickle=False) as bundle:
            ids_raw = np.asarray(bundle["obs_ids"]).reshape(-1)
            ids = ids_raw.astype(int)
            if not np.array_equal(ids_raw, ids):
                raise ValueError("Non-integer observation IDs.")
            samples = bundle["samples"]

        if samples.ndim == 6 and samples.shape[2] == 1:
            samples = samples[:, :, 0]
        if samples.shape != (100, 10, 128, 128, 128):
            raise ValueError("Unexpected sample shape: " + str(samples.shape))
        if len(ids) != 100 or set(ids.tolist()) != set(ids_expected):
            raise ValueError("Expected unique LH IDs 1900--1999.")

        lookup = {int(sim_id): i for i, sim_id in enumerate(ids)}

        for sim_id in ids_expected:
            path = args.truth_dir / f"df_m_z=127_sim{sim_id}.npy"
            if not path.is_file():
                path = args.truth_dir / f"truth_sim{sim_id}.npy"
            truth = np.squeeze(np.load(path, allow_pickle=False))
            draws = np.asarray(samples[lookup[sim_id]], dtype=np.float32)

            # Matches the normalization protocol used in section (c).
            draws, truth = prepare_sample_truth_for_eval(
                samples=draws, truth=truth,
                eval_space="normalized", norm_mode="per_truth",
            )
            truth_values = summarize(truth)
            draw_values = np.stack([summarize(draw) for draw in draws])
            if not np.isfinite(draw_values).all():
                raise ValueError("Non-finite summary values.")

            for j, name in enumerate(NAMES):
                z = draw_values[:, j]
                # Reproducible, matched tie-breaking seed across models.
                rng = np.random.default_rng(
                    np.random.SeedSequence([args.seed, sim_id, j])
                )
                row = dict(
                    model=model, sim_id=sim_id, summary=name,
                    truth=truth_values[j],
                    ensemble_mean=float(z.mean()),
                    rank=randomized_rank(z, truth_values[j], rng),
                    crps=empirical_crps(z, truth_values[j]),
                )
                row.update({f"draw_{s}": float(z[s]) for s in range(10)})
                rows.append(row)

            print(f"[OK] {model} sim{sim_id}", flush=True)

        del samples
        # Preserve completed results if a later model fails.
        write_csv(args.out_dir / "summary_values_ranks_crps.csv", rows)

    stats = []
    counts_rows = []
    colors = {"CIC": "#0072B2", "MLP": "#E69F00", "GNN": "#009E73"}

    for name, label in zip(NAMES, LABELS):
        fig, axes = plt.subplots(
            1, 3, figsize=(11, 3.5), sharex=True, sharey=True
        )
        max_count = 0
        for ax, model in zip(axes, folders):
            selected = [
                row for row in rows
                if row["model"] == model and row["summary"] == name
            ]
            if len(selected) != 100:
                raise ValueError("Incomplete observation set.")
            ranks = np.array([row["rank"] for row in selected])
            counts = np.bincount(ranks, minlength=11)
            max_count = max(max_count, int(counts.max()))
            crps = np.array([row["crps"] for row in selected])

            stats.append(dict(
                model=model, summary=name, n_observations=100,
                mean_crps=float(crps.mean()),
                std_crps_across_boxes=float(crps.std(ddof=1)),
            ))
            for rank, count in enumerate(counts):
                counts_rows.append(dict(
                    model=model, summary=name, rank=rank, count=int(count)
                ))

            ax.bar(range(11), counts, color=colors[model], alpha=0.75)
            ax.axhline(
                100 / 11, color="black", linestyle="--",
                label="Uniform expectation",
            )
            ax.set_title(model + "–CFM")
            ax.set_xlabel("Rank of truth among 10 draws")
            ax.set_xticks(range(11))
            ax.grid(axis="y", alpha=0.2)

        axes[0].set_ylabel("Number of LH boxes")
        axes[0].legend(fontsize=8)
        axes[0].set_ylim(0, max(max_count * 1.15, 12))
        fig.suptitle(label)
        fig.tight_layout()
        for extension in ("pdf", "png"):
            fig.savefig(
                args.out_dir / f"ranks_{name}.{extension}",
                dpi=300, bbox_inches="tight",
            )
        plt.close(fig)

    write_csv(args.out_dir / "crps_mean_std.csv", stats)
    write_csv(args.out_dir / "rank_counts.csv", counts_rows)
    settings = dict(
        models={m: str(p.resolve()) for m, p in folders.items()},
        truth_dir=str(args.truth_dir.resolve()),
        sim_ids=ids_expected, draws_per_box=10, seed=args.seed,
        grid_size=128, boxsize_Mpc_h=1000.0,
        power_bands=BANDS,
        power_weighting="Equal weight per full-FFT mode; lower exclusive, upper inclusive",
        power_normalization="V * abs(FFT / Nvox)^2",
        gaussian_radius_Mpc_h=10.0,
        filtered_location_grid_index=[64, 64, 64],
        normalization="Truth standardized with std+1e-6; draws unchanged",
        crps="Empirical ensemble CRPS, pair denominator 2*S*S",
        rank="Number of draws below truth; exact ties randomized",
        aggregation="100 equal-weight boxes; CRPS sample SD ddof=1",
        limitations=[
            "Held-out summary-rank diagnostic; not proof of joint posterior calibration.",
            "Formal SBC interpretation requires appropriate joint test-data sampling.",
            "CRPS values have the units of each summary.",
            "No retraining-seed uncertainty is measured.",
        ],
    )
    (args.out_dir / "diagnostic_settings.json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )
    for row in stats:
        print(
            "{model} {summary}: CRPS={mean_crps:.6g} +/- "
            "{std_crps_across_boxes:.6g}".format(**row)
        )
    print("Saved:", args.out_dir)


if __name__ == "__main__":
    main()