

#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import evaluate_samplewise_spectra as original


def main():
    parser = argparse.ArgumentParser(
        description="Compare samplewise and 10-draw posterior-mean accuracy."
    )
    parser.add_argument("--sampling-dir", type=Path, required=True)
    parser.add_argument("--truth-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sim-start", type=int, default=1900)
    parser.add_argument("--sim-end", type=int, default=1999)
    parser.add_argument("--n-samples", type=int, default=10)
    args = parser.parse_args()

    if args.sim_end < args.sim_start or args.n_samples < 2:
        parser.error("Invalid simulation range or sample count.")

    # Match the supplied evaluator exactly.
    boxsize, kmax, nbins = 1000.0, 1.0, 60

    bundle_path = args.sampling_dir / "posterior_bundle0.npz"
    print("Loading:", bundle_path, flush=True)

    with np.load(bundle_path, allow_pickle=False) as bundle:
        ids_raw = np.asarray(bundle["obs_ids"]).reshape(-1)
        ids = ids_raw.astype(int)
        if not np.array_equal(ids_raw, ids):
            raise ValueError("Observation IDs must be integers.")
        samples = bundle["samples"]

    if samples.ndim == 6 and samples.shape[2] == 1:
        samples = samples[:, :, 0]

    if samples.ndim != 5 or samples.shape[0] != len(ids):
        raise ValueError("Unexpected samples shape: {}".format(samples.shape))
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Duplicate observation IDs.")
    if samples.shape[1] != args.n_samples:
        raise ValueError(
            "Expected exactly {} draws per observation; found {}."
            .format(args.n_samples, samples.shape[1])
        )
    if len(set(samples.shape[-3:])) != 1:
        raise ValueError("Expected cubic fields.")

    requested = list(range(args.sim_start, args.sim_end + 1))
    index = {int(sim_id): i for i, sim_id in enumerate(ids)}
    missing = sorted(set(requested) - set(index))
    if missing:
        raise ValueError("Missing simulation IDs: {}".format(missing))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    samplewise_curves, posterior_mean_curves = [], []

    for sim_id in requested:
        truth_path = args.truth_dir / (
            "df_m_z=127_sim{}.npy".format(sim_id)
        )
        if not truth_path.is_file():
            truth_path = args.truth_dir / "truth_sim{}.npy".format(sim_id)
        if not truth_path.is_file():
            raise FileNotFoundError("Missing truth for sim{}".format(sim_id))

        truth = np.squeeze(np.load(truth_path, allow_pickle=False))
        draws = np.asarray(samples[index[sim_id]], dtype=np.float32)

        if truth.shape != draws.shape[1:]:
            raise ValueError("Truth/sample shape mismatch for sim{}".format(sim_id))
        if not np.isfinite(truth).all() or not np.isfinite(draws).all():
            raise ValueError("Non-finite values for sim{}".format(sim_id))

        # Same evaluation transform as the original script:
        # normalize truth; leave the normalized generated fields unchanged.
        draws, truth = original.prepare_sample_truth_for_eval(
            samples=draws,
            truth=truth,
            eval_space="normalized",
            norm_mode="per_truth",
        )

        # Existing samplewise calculation.
        result = original.evaluate_one_truth(
            draws, truth, boxsize=boxsize, kmax=kmax, nbins=nbins
        )
        ks = result["ks"]

        # New calculation: average fields BEFORE evaluating.
        # Do not standardize this mean field again.
        mean_field = draws.mean(axis=0, dtype=np.float64)
        mean_ck, mean_ks = original.cross_corr_fft(
            mean_field, truth,
            boxsize=boxsize, kmax=kmax, nbins=nbins
        )
        np.testing.assert_array_equal(ks, mean_ks)
        mean_vrmse = original.compute_vrmse(mean_field, truth)

        row = {
            "sim_id": sim_id,
            "n_samples": args.n_samples,
            "samplewise_vrmse": result["mean_vrmse"],
            "posterior_mean_vrmse": mean_vrmse,
        }

        ranges = {
            "k_le_0p1": 0.1,
            "k_le_0p2": 0.2,
            "k_le_0p3": 0.3,
            "before_nyquist": np.pi * draws.shape[-1] / boxsize,
        }
        for label, upper in ranges.items():
            row["samplewise_ck_" + label] = original.mean_over_k(
                result["mean_ck"], ks, kmax=upper
            )
            row["posterior_mean_ck_" + label] = original.mean_over_k(
                mean_ck, ks, kmax=upper
            )

        rows.append(row)
        samplewise_curves.append(result["mean_ck"])
        posterior_mean_curves.append(mean_ck)
        print(
            "sim{}: samplewise VRMSE={:.6f}; mean-field VRMSE={:.6f}"
            .format(sim_id, result["mean_vrmse"], mean_vrmse),
            flush=True,
        )

    csv_path = args.out_dir / "accuracy_per_observation.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for key in rows[0]:
        if key in ("sim_id", "n_samples"):
            continue
        values = np.array([row[key] for row in rows], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite metric: " + key)
        summary[key] = {
            "mean": float(values.mean()),
            "std_across_observations": (
                float(values.std(ddof=1)) if len(values) > 1 else None
            ),
        }

    report = {
        "n_observations": len(rows),
        "n_samples_per_observation": args.n_samples,
        "sampling_bundle": str(bundle_path.resolve()),
        "truth_dir": str(args.truth_dir.resolve()),
        "evaluation": "Original FFT, binning, VRMSE and per-truth normalization",
        "mean_field": "Arithmetic mean of normalized draws; no renormalization",
        "aggregation": "Equal-weight observations; sample SD with ddof=1",
        "metrics": summary,
    }
    (args.out_dir / "accuracy_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    with (args.out_dir / "table_mean_std.txt").open("w") as handle:
        for key, values in summary.items():
            sd = values["std_across_observations"]
            line = "{}: {:.6f} +/- {}".format(
                key, values["mean"],
                "{:.6f}".format(sd) if sd is not None else "undefined"
            )
            handle.write(line + "\n")
            print(line)

    np.savez(
        args.out_dir / "ck_curves_per_observation.npz",
        sim_ids=np.asarray(requested),
        k=ks,
        samplewise_ck=np.stack(samplewise_curves),
        posterior_mean_ck=np.stack(posterior_mean_curves),
    )
    print("Saved:", args.out_dir, flush=True)


if __name__ == "__main__":
    main()