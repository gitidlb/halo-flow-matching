#!/usr/bin/env python3
"""Samplewise Fourier-wedge correlations across 100 held-out LH boxes."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_samplewise_spectra import prepare_sample_truth_for_eval


MODELS = ("CIC", "MLP", "GNN")
WEDGES = ("transverse", "parallel")
COLORS = ("#0072B2", "#E69F00", "#009E73")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_geometry(n, boxsize, kmax, nbins):
    k = np.fft.fftfreq(n, d=boxsize / n) * 2 * np.pi
    kmag = np.sqrt(
        k[:, None, None] ** 2
        + k[None, :, None] ** 2
        + k[None, None, :] ** 2
    )
    mu = np.divide(
        np.broadcast_to(np.abs(k)[None, None, :], kmag.shape),
        kmag,
        out=np.zeros_like(kmag),
        where=kmag > 0,
    )
    edges = np.linspace(0, kmax, nbins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    bins = np.searchsorted(edges, kmag, side="right") - 1
    nyquist = np.pi * n / boxsize

    # Match the previous shell edges, but explicitly restrict modes
    # to below Nyquist and use the full FFT with equal mode weights.
    valid = (kmag > 0) & (kmag < nyquist)
    valid &= (bins >= 0) & (bins < nbins)

    geometry = []
    for wedge_mask in (mu < 0.5, mu >= 0.5):
        indices = np.flatnonzero((valid & wedge_mask).ravel())
        selected_bins = bins.ravel()[indices]
        counts = np.bincount(selected_bins, minlength=nbins)
        geometry.append((indices, selected_bins, counts))

    return centers, nyquist, geometry


def binned_mean(values, bins, counts):
    total = np.bincount(bins, weights=values, minlength=len(counts))
    return np.divide(
        total, counts,
        out=np.full(len(counts), np.nan),
        where=counts > 0,
    )


def correlate(fk, truth_fk, geometry):
    output = []
    for indices, bins, counts in geometry:
        x = fk.ravel()[indices]
        y = truth_fk.ravel()[indices]
        cross = binned_mean((x * y.conj()).real, bins, counts)
        px = binned_mean(np.abs(x) ** 2, bins, counts)
        py = binned_mean(np.abs(y) ** 2, bins, counts)
        denominator = np.sqrt(px * py)
        ck = np.divide(
            cross, denominator,
            out=np.full_like(cross, np.nan),
            where=denominator > 0,
        )
        output.append(ck)
    return np.stack(output)


def bootstrap_bounds(curves, indices):
    # Input: observation x valid Fourier bin.
    means = curves[indices].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cic-dir", type=Path, required=True)
    parser.add_argument("--mlp-dir", type=Path, required=True)
    parser.add_argument("--gnn-dir", type=Path, required=True)
    parser.add_argument("--truth-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.n_bootstrap < 100:
        parser.error("--n-bootstrap must be at least 100.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sim_ids = np.arange(1900, 2000)
    folders = (args.cic_dir, args.mlp_dir, args.gnn_dir)
    ks, nyquist, geometry = make_geometry(128, 1000.0, 1.0, 60)
    all_curves = []

    for model, folder in zip(MODELS, folders):
        print("Loading:", model, flush=True)
        with np.load(folder / "posterior_bundle0.npz",
                     allow_pickle=False) as bundle:
            raw_ids = np.asarray(bundle["obs_ids"]).reshape(-1)
            ids = raw_ids.astype(int)
            if not np.array_equal(raw_ids, ids):
                raise ValueError("Non-integer observation IDs.")
            samples = bundle["samples"]

        if samples.ndim == 6 and samples.shape[2] == 1:
            samples = samples[:, :, 0]
        if samples.shape != (100, 10, 128, 128, 128):
            raise ValueError("Unexpected shape: " + str(samples.shape))
        if len(ids) != 100 or set(ids.tolist()) != set(sim_ids.tolist()):
            raise ValueError("Expected unique IDs 1900--1999.")
        lookup = {int(s): i for i, s in enumerate(ids)}

        model_curves = []
        for sim_id in sim_ids:
            truth_path = args.truth_dir / f"df_m_z=127_sim{sim_id}.npy"
            if not truth_path.is_file():
                truth_path = args.truth_dir / f"truth_sim{sim_id}.npy"
            truth = np.squeeze(np.load(truth_path, allow_pickle=False))
            draws = np.asarray(samples[lookup[int(sim_id)]], dtype=np.float32)
            if truth.shape != (128, 128, 128):
                raise ValueError("Unexpected truth shape.")
            if not np.isfinite(truth).all() or not np.isfinite(draws).all():
                raise ValueError("Non-finite fields.")

            draws, truth = prepare_sample_truth_for_eval(
                draws, truth,
                eval_space="normalized", norm_mode="per_truth",
            )
            truth_fk = np.fft.fftn(truth)
            individual = np.stack([
                correlate(np.fft.fftn(draw), truth_fk, geometry)
                for draw in draws
            ])
            # Average individual-draw correlations, NOT fields.
            mean_curves = individual.mean(axis=0)
            for w, (_, _, counts) in enumerate(geometry):
                if not np.isfinite(mean_curves[w, counts > 0]).all():
                    raise ValueError("Invalid correlation in an occupied bin.")
            model_curves.append(mean_curves)
            print(f"[OK] {model} sim{sim_id}", flush=True)

        model_curves = np.stack(model_curves)
        np.savez(
            args.out_dir / f"wedge_ck_{model.lower()}.npz",
            sim_ids=sim_ids, k=ks, ck=model_curves,
            mode_counts=np.stack([g[2] for g in geometry]),
        )
        all_curves.append(model_curves)
        del samples

    # Shape: model x observation x wedge x Fourier bin.
    curves = np.stack(all_curves)
    bootstrap_rng = np.random.default_rng(args.seed)
    bootstrap_ids = bootstrap_rng.integers(
        0, 100, size=(args.n_bootstrap, 100)
    )
    curve_rows, scalar_rows = [], []

    comparisons = [
        ("MLP_minus_CIC", 1, 0),
        ("GNN_minus_CIC", 2, 0),
        ("GNN_minus_MLP", 2, 1),
    ]

    for difference in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

        for w, wedge in enumerate(WEDGES):
            ax = axes[w]
            counts = geometry[w][2]
            keep = (counts > 0) & (ks < nyquist)
            k_selected = ks[keep]

            if difference:
                series = [
                    (name, curves[a, :, w, :][:, keep]
                     - curves[b, :, w, :][:, keep], color)
                    for (name, a, b), color in zip(
                        comparisons, ("#E69F00", "#009E73", "#0072B2")
                    )
                ]
            else:
                series = [
                    (model, curves[m, :, w, :][:, keep], color)
                    for m, (model, color) in enumerate(zip(MODELS, COLORS))
                ]

            for name, values, color in series:
                mean = values.mean(axis=0)
                low, high = bootstrap_bounds(values, bootstrap_ids)
                ax.plot(k_selected, mean, color=color, label=name.replace("_", " "))
                ax.fill_between(k_selected, low, high, color=color, alpha=0.18)

                for j, kval in enumerate(k_selected):
                    curve_rows.append(dict(
                        kind="difference" if difference else "model",
                        series=name, wedge=wedge, k=kval,
                        n_full_fft_modes=int(counts[keep][j]),
                        mean=mean[j], mean_ci95_low=low[j],
                        mean_ci95_high=high[j],
                    ))

                # Equal-weight mean over valid bin centers below Nyquist.
                scalars = values.mean(axis=1)
                slo, shi = np.percentile(
                    scalars[bootstrap_ids].mean(axis=1), [2.5, 97.5]
                )
                for sim_id, value in zip(sim_ids, scalars):
                    scalar_rows.append(dict(
                        kind="difference" if difference else "model",
                        series=name, wedge=wedge,
                        sim_id=int(sim_id), mean_ck_below_nyquist=value,
                    ))
                print(
                    f"{wedge} {name}: mean={scalars.mean():.6f}; "
                    f"SD={scalars.std(ddof=1):.6f}; "
                    f"95% mean CI=[{slo:.6f}, {shi:.6f}]"
                )

            ax.set_title(wedge.capitalize())
            ax.set_xscale("log")
            ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
            ax.axvline(nyquist, color="gray", ls=":", lw=1)
            if difference:
                ax.axhline(0, color="black", ls="--", lw=1)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

        axes[0].set_ylabel(
            r"$\Delta C(k)$" if difference else r"$C(k)$"
        )
        fig.tight_layout()
        stem = "wedge_ck_improvements" if difference else "wedge_ck_models"
        for extension in ("pdf", "png"):
            fig.savefig(
                args.out_dir / f"{stem}.{extension}",
                dpi=300, bbox_inches="tight",
            )
        plt.close(fig)

                
        # Save each improvement wedge separately.
        if difference:
            shared_xlim = axes[0].get_xlim()
            shared_ylim = axes[0].get_ylim()

            for w, wedge in enumerate(WEDGES):
                fig_single, ax_single = plt.subplots(figsize=(5, 4))

                counts = geometry[w][2]
                keep = (counts > 0) & (ks < nyquist)
                k_selected = ks[keep]

                for (name, a, b), color in zip(
                    comparisons, ("#E69F00", "#009E73", "#0072B2")
                ):
                    values = (
                        curves[a, :, w, :][:, keep]
                        - curves[b, :, w, :][:, keep]
                    )
                    mean = values.mean(axis=0)
                    low, high = bootstrap_bounds(values, bootstrap_ids)

                    ax_single.plot(
                        k_selected, mean,
                        color=color, label=name.replace("_", " "),
                    )
                    ax_single.fill_between(
                        k_selected, low, high,
                        color=color, alpha=0.18,
                    )

                ax_single.set_title(wedge.capitalize())
                ax_single.set_xscale("log")
                ax_single.set_xlim(shared_xlim)
                ax_single.set_ylim(shared_ylim)
                ax_single.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
                ax_single.set_ylabel(r"$\Delta C(k)$")
                ax_single.axvline(
                    nyquist, color="gray", ls=":", lw=1,
                )
                ax_single.axhline(
                    0, color="black", ls="--", lw=1,
                )
                ax_single.grid(alpha=0.2)
                ax_single.legend(fontsize=8)

                # Identical margins and canvas sizes for both panels.
                fig_single.subplots_adjust(
                    left=0.17, right=0.97, bottom=0.18, top=0.90,
                )

                for extension in ("pdf", "png"):
                    fig_single.savefig(
                        args.out_dir
                        / f"wedge_ck_improvements_{wedge.lower()}.{extension}",
                        dpi=300,
                    )

                plt.close(fig_single)

    write_csv(args.out_dir / "wedge_curve_statistics.csv", curve_rows)
    write_csv(args.out_dir / "wedge_scalar_per_observation.csv", scalar_rows)
    settings = dict(
        sim_ids=sim_ids.tolist(), samples_per_observation=10,
        rsd_axis=2, transverse_mu="[0,0.5)", parallel_mu="[0.5,1]",
        boxsize_Mpc_h=1000, grid_size=128,
        bin_edges=np.linspace(0, 1, 61).tolist(),
        mode_selection="0 < |k| < k_Nyquist; full FFT; equal mode weights",
        empty_bins="NaN and omitted, never replaced by zero",
        aggregation="Mean C(k) across draws, then equal-weight boxes",
        normalization="Truth standardized with std+1e-6; draws unchanged",
        bootstrap="Paired observation-level percentile bootstrap",
        n_bootstrap=args.n_bootstrap, seed=args.seed,
        confidence_intervals="Pointwise 95%; not simultaneous bands",
        note="Conjugate modes are not independent bootstrap observations",
        inputs={m: str(p.resolve()) for m, p in zip(MODELS, folders)},
    )
    (args.out_dir / "wedge_settings.json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )
    print("Saved:", args.out_dir)


if __name__ == "__main__":
    main()