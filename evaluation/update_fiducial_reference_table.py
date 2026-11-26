#!/usr/bin/env python3
"""Rebuild Fiducial diagnostic tables from saved observation-level metrics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    with args.csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    metrics = (
        "posterior_mean_rmse",
        "picp_68",
        "picp_95",
        "mse_to_variance_ratio",
    )
    required = {"sim_id", "model", "n_samples"} | set(metrics)
    if not rows or not required.issubset(rows[0]):
        raise ValueError("CSV is empty or missing required columns.")

    models = list(dict.fromkeys(row["model"] for row in rows))
    if len(models) != 3:
        raise ValueError("Expected three models.")

    sample_counts = {int(row["n_samples"]) for row in rows}
    if sample_counts != {100}:
        raise ValueError("This table requires exactly 100 draws per observation.")

    n = 100
    factor = np.sqrt(1.0 + 1.0 / n)
    references = {
        "picp_68": float(2 * t.cdf(1.0 / factor, df=n - 1) - 1),
        "picp_95": float(2 * t.cdf(1.96 / factor, df=n - 1) - 1),
        "mse_to_variance_ratio": 1.0 + 1.0 / n,
    }

    summaries = []
    table_rows = []
    for model in models:
        selected = [row for row in rows if row["model"] == model]
        ids = [int(row["sim_id"]) for row in selected]
        if len(ids) != 10 or set(ids) != set(range(10)):
            raise ValueError(
                "Expected each Fiducial ID 0--9 exactly once for " + model
            )

        cells = []
        for metric in metrics:
            values = np.array(
                [float(row[metric]) for row in selected], dtype=np.float64
            )
            if not np.isfinite(values).all():
                raise ValueError("Non-finite metric: " + metric)

            mean = float(values.mean())
            sd = float(values.std(ddof=1))
            summaries.append({
                "model": model,
                "metric": metric,
                "n_observations": 10,
                "n_samples_per_observation": n,
                "mean": mean,
                "std_across_observations": sd,
                "gaussian_finite_sample_reference": references.get(metric, ""),
            })
            cells.append(r"${:.4f} \pm {:.4f}$".format(mean, sd))
            print("{} {}: {:.6f} +/- {:.6f}".format(
                model, metric, mean, sd
            ))

        table_rows.append(model + " & " + " & ".join(cells) + r" \\")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "finite_sample_metrics.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    latex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Voxel-wise diagnostics across ten Fiducial realizations,",
        r"using 100 conditional draws per realization and model.",
        r"Values are means $\pm$ sample standard deviations between boxes.",
        r"The Gaussian finite-sample coverage references assume independent",
        r"conditional draws and truth, unbiased sample variance, and an",
        r"inactive standard-deviation floor. The MSE/variance reference",
        r"is a ratio-of-expectations benchmark, not an exact expectation",
        r"of the measured spatial ratio. These marginal diagnostics",
        r"do not establish joint posterior calibration.}",
        r"\label{tab:fiducial_finite_sample}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Mean-field RMSE & PICP$_{68}$ & PICP$_{95}$ & MSE/variance \\",
        r"\midrule",
    ]
    latex.extend(table_rows)
    latex.extend([
        r"\midrule",
        r"100-draw Gaussian ref. & -- & "
        + "{:.4f} & {:.4f} & {:.4f}".format(
            references["picp_68"],
            references["picp_95"],
            references["mse_to_variance_ratio"],
        )
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (args.out_dir / "table3_finite_sample.tex").write_text(
        "\n".join(latex) + "\n"
    )

    metadata = {
        "input_csv": str(args.csv.resolve()),
        "n_samples": n,
        "variance_ddof": 1,
        "coverage_half_widths_in_sample_sd": [1.0, 1.96],
        "reference_distribution": "sqrt(1+1/N) * Student-t(N-1)",
        "references": references,
        "mse_variance_note": (
            "1+1/N is the ratio-of-expectations Gaussian benchmark; "
            "not the expectation of a voxel-wise ratio or an exact "
            "finite-volume spatial-ratio expectation."
        ),
        "between_box_sd_ddof": 1,
    }
    (args.out_dir / "reference_settings.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print("\n100-draw references:", references)
    print("Saved:", args.out_dir)


if __name__ == "__main__":
    main()