#!/usr/bin/env python3
"""Build paired CIC/MLP/GNN metrics from per-observation evaluations.

The input summary files must contain one entry per simulation with:
  - mean_ck_before_nyquist
  - mean_vrmse

These metrics should already be averaged over the conditional samples
for each observation.

Positive differences indicate improvement relative to CIC.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np


def read_summary(path):
    """Read per-observation metrics from an evaluation summary."""
    if not path.is_file():
        raise FileNotFoundError(f"Summary file not found: {path}")

    data = {}
    sim_id = None

    for line in path.read_text().splitlines():
        match = re.match(r"^Observation:\s*sim(\d+)", line)

        if match:
            sim_id = int(match.group(1))

            if sim_id in data:
                raise ValueError(
                    f"Duplicate simulation ID {sim_id} in {path}"
                )

            data[sim_id] = {}
            continue

        if sim_id is not None and ":" in line:
            key, value = line.split(":", 1)

            try:
                data[sim_id][key.strip()] = float(value.strip())
            except ValueError:
                continue

    if not data:
        raise ValueError(f"No observations found in {path}")

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Create paired CIC/MLP/GNN comparison metrics."
    )

    parser.add_argument(
        "--cic-dir",
        type=Path,
        required=True,
        help="CIC evaluation directory.",
    )
    parser.add_argument(
        "--mlp-dir",
        type=Path,
        required=True,
        help="MLP evaluation directory.",
    )
    parser.add_argument(
        "--gnn-dir",
        type=Path,
        required=True,
        help="GNN evaluation directory.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        required=True,
        help="Path for the paired output CSV.",
    )
    parser.add_argument(
        "--sim-start",
        type=int,
        default=1900,
        help="First expected simulation ID, inclusive.",
    )
    parser.add_argument(
        "--sim-end",
        type=int,
        default=1999,
        help="Last expected simulation ID, inclusive.",
    )

    args = parser.parse_args()

    if args.sim_end < args.sim_start:
        raise ValueError("--sim-end must be >= --sim-start")

    folders = {
        "CIC": args.cic_dir,
        "MLP": args.mlp_dir,
        "GNN": args.gnn_dir,
    }

    data = {
        model: read_summary(folder / "summary_per_observation.txt")
        for model, folder in folders.items()
    }

    expected = set(range(args.sim_start, args.sim_end + 1))

    for model, values in data.items():
        found = set(values)

        if found != expected:
            missing = sorted(expected - found)
            unexpected = sorted(found - expected)

            raise ValueError(
                f"{model} IDs do not match the requested range.\n"
                f"Missing: {missing}\n"
                f"Unexpected: {unexpected}"
            )

    ck_key = "mean_ck_before_nyquist"
    vrmse_key = "mean_vrmse"

    rows = []

    for sim_id in sorted(expected):
        row = {"sim_id": sim_id}

        for model in ("CIC", "MLP", "GNN"):
            metrics = data[model][sim_id]

            for key in (ck_key, vrmse_key):
                if key not in metrics:
                    raise KeyError(
                        f"Missing '{key}' for {model} sim{sim_id}"
                    )

                if not np.isfinite(metrics[key]):
                    raise ValueError(
                        f"Non-finite '{key}' for {model} sim{sim_id}"
                    )

            row[f"{model}_Ck"] = metrics[ck_key]
            row[f"{model}_VRMSE"] = metrics[vrmse_key]

        row["MLP_minus_CIC_Ck"] = (
            row["MLP_Ck"] - row["CIC_Ck"]
        )
        row["CIC_minus_MLP_VRMSE"] = (
            row["CIC_VRMSE"] - row["MLP_VRMSE"]
        )

        row["GNN_minus_CIC_Ck"] = (
            row["GNN_Ck"] - row["CIC_Ck"]
        )
        row["CIC_minus_GNN_VRMSE"] = (
            row["CIC_VRMSE"] - row["GNN_VRMSE"]
        )

        rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    with args.out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved paired CSV: {args.out_csv}")
    print(f"Number of simulations: {len(rows)}")
    print("Positive differences indicate improvement relative to CIC.\n")

    for model in ("MLP", "GNN"):
        metrics = (
            ("C(k) improvement", f"{model}_minus_CIC_Ck"),
            ("VRMSE reduction", f"CIC_minus_{model}_VRMSE"),
        )

        for label, key in metrics:
            values = np.asarray([row[key] for row in rows])

            print(
                f"{model} {label}: "
                f"mean={values.mean():.5f}, "
                f"median={np.median(values):.5f}, "
                f"positive={np.count_nonzero(values > 0)}/{len(values)}"
            )


if __name__ == "__main__":
    main()