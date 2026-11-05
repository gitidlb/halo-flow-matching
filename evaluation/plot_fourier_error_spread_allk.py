#!/usr/bin/env python3
"""Plot Fourier coefficient RMSE and posterior RMS standard deviation.

Separate figures for CIC, MLP, and GNN:
- Logarithmic k-axis.
- Identical y-axis limits and ticks.
- Dashed vertical Nyquist line and x-axis label.
- No shaded region.

The final band average is extended horizontally to Nyquist for display.
No new sampling, FFTs, or posterior evaluation are performed.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
    NullFormatter,
)


MODELS = ("CIC", "MLP", "GNN")

COLORS = {
    "CIC": "#0072B2",
    "MLP": "#E69F00",
    "GNN": "#009E73",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sim-start", type=int, default=0)
    parser.add_argument("--sim-end", type=int, default=9)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--box-size", type=float, default=1000.0)
    parser.add_argument("--x-max", type=float, default=0.5)

    args = parser.parse_args()

    if args.sim_end < args.sim_start:
        parser.error("--sim-end must be >= --sim-start.")

    if (
        args.grid_size <= 0
        or not np.isfinite(args.box_size)
        or args.box_size <= 0
    ):
        parser.error("Grid size and box size must be positive.")

    k_nyq = np.pi * args.grid_size / args.box_size

    if not np.isfinite(args.x_max) or args.x_max < k_nyq:
        parser.error("--x-max must be finite and at least Nyquist.")

    sim_ids = list(range(args.sim_start, args.sim_end + 1))
    sim_id_set = set(sim_ids)

    required = {
        "sim_id",
        "model",
        "k_min",
        "k_max",
        "component_rmse",
        "mean_component_variance",
        "n_components",
    }

    with args.csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                "Missing CSV columns: " + ", ".join(sorted(missing))
            )

        rows = [
            row
            for row in reader
            if int(row["sim_id"]) in sim_id_set
            and row["model"] in MODELS
        ]

    bands = sorted({
        (float(row["k_min"]), float(row["k_max"]))
        for row in rows
    })

    if not bands:
        raise ValueError("No rows found for the selected simulations.")

    if not np.isclose(bands[0][0], 0):
        raise ValueError("Expected frequency bands starting at zero.")

    if not np.isclose(bands[-1][1], k_nyq):
        raise ValueError(
            "This script expects the final frequency band "
            "to end at Nyquist."
        )

    for index, (low, high) in enumerate(bands):
        if (
            not np.isfinite([low, high]).all()
            or low < 0
            or high <= low
        ):
            raise ValueError("Invalid frequency band.")

        if index and not np.isclose(low, bands[index - 1][1]):
            raise ValueError("Frequency bands are not contiguous.")

    output = []

    for model in MODELS:
        for low, high in bands:
            selected_rows = [
                row
                for row in rows
                if row["model"] == model
                and float(row["k_min"]) == low
                and float(row["k_max"]) == high
            ]

            selected_ids = [
                int(row["sim_id"])
                for row in selected_rows
            ]

            if (
                len(selected_ids) != len(sim_ids)
                or set(selected_ids) != sim_id_set
            ):
                raise ValueError(
                    "Missing or duplicate simulations for "
                    "{} in band {}.".format(model, (low, high))
                )

            component_counts = {
                int(row["n_components"])
                for row in selected_rows
            }

            if len(component_counts) != 1:
                raise ValueError(
                    "Different component counts across observations "
                    "for {} in band {}.".format(model, (low, high))
                )

            n_components = component_counts.pop()

            if n_components <= 0:
                raise ValueError("Component counts must be positive.")

            rmse = np.array([
                float(row["component_rmse"])
                for row in selected_rows
            ])

            variance = np.array([
                float(row["mean_component_variance"])
                for row in selected_rows
            ])

            if (
                not np.isfinite(rmse).all()
                or not np.isfinite(variance).all()
                or (rmse < 0).any()
                or (variance < 0).any()
            ):
                raise ValueError(
                    "Invalid error or variance values for {}.".format(model)
                )

            # Average MSE and variance before taking square roots.
            mean_mse = float(np.mean(rmse ** 2))
            mean_variance = float(np.mean(variance))

            output.append({
                "model": model,
                "k_min": low,
                "k_max": high,
                "k_midpoint": 0.5 * (low + high),
                "n_observations": len(sim_ids),
                "n_components_per_observation": n_components,
                "mean_component_mse": mean_mse,
                "mean_posterior_variance": mean_variance,
                "coefficient_rmse": float(np.sqrt(mean_mse)),
                "posterior_rms_sd": float(np.sqrt(mean_variance)),
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    x = np.array([
        0.5 * (low + high)
        for low, high in bands
    ])

    x_min = float(x[0] * 0.85)

    # Display the final band average through its upper boundary.
    x_extended = np.append(x, k_nyq)
    original_markers = list(range(len(x)))

    maximum = max(
        max(row["coefficient_rmse"], row["posterior_rms_sd"])
        for row in output
    )

    upper_target = maximum * 1.15 if maximum > 0 else 1.0

    y_locator = MaxNLocator(
        nbins=6,
        steps=[1, 2, 2.5, 5, 10],
    )

    y_ticks = y_locator.tick_values(0, upper_target)
    y_ticks = y_ticks[y_ticks >= 0]
    y_max = float(y_ticks[-1])

    first_power = int(np.floor(np.log10(x_min)))
    last_power = int(np.ceil(np.log10(args.x_max)))

    decade_ticks = [
        10.0 ** power
        for power in range(first_power, last_power + 1)
        if x_min <= 10.0 ** power <= args.x_max
        and not np.isclose(10.0 ** power, k_nyq)
    ]

    x_ticks = sorted(decade_ticks + [float(k_nyq)])
    log_formatter = LogFormatterMathtext(base=10.0)

    def format_k_tick(value, position):
        if np.isclose(value, k_nyq):
            return r"$k_{\rm Nyq}$"
        return log_formatter(value, position)

    for model in MODELS:
        model_rows = [
            row for row in output if row["model"] == model
        ]

        rmse_values = np.array([
            row["coefficient_rmse"]
            for row in model_rows
        ])

        sd_values = np.array([
            row["posterior_rms_sd"]
            for row in model_rows
        ])

        # Display extension only; not an additional measurement.
        rmse_extended = np.append(rmse_values, rmse_values[-1])
        sd_extended = np.append(sd_values, sd_values[-1])

        fig, ax = plt.subplots(figsize=(5.2, 4.2))

        # Dashed Nyquist line; no shaded region.
        ax.axvline(
            k_nyq,
            color="black",
            linestyle="--",
            linewidth=1.2,
            zorder=2,
        )

        ax.plot(
            x_extended,
            rmse_extended,
            "o-",
            color=COLORS[model],
            linewidth=1.8,
            markersize=4,
            markevery=original_markers,
            label="Coefficient RMSE",
        )

        ax.plot(
            x_extended,
            sd_extended,
            "s--",
            color="black",
            linewidth=1.5,
            markersize=4,
            markevery=original_markers,
            label="Posterior RMS standard deviation",
        )

        ax.set_title(model + "–CFM")

        ax.set_xscale("log")
        ax.set_xlim(x_min, args.x_max)

        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(format_k_tick))

        ax.xaxis.set_minor_locator(
            LogLocator(
                base=10.0,
                subs=np.arange(2, 10),
                numticks=100,
            )
        )
        ax.xaxis.set_minor_formatter(NullFormatter())

        ax.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$")
        ax.set_ylabel("Fourier coefficient units")

        ax.set_ylim(0, y_max)
        ax.set_yticks(y_ticks)
        ax.tick_params(axis="y", labelleft=True)

        ax.ticklabel_format(
            axis="y",
            style="sci",
            scilimits=(0, 0),
            useOffset=False,
        )

        ax.grid(axis="y", alpha=0.25)

        ax.legend(
            frameon=False,
            fontsize=8,
            loc="upper left",
        )

        fig.subplots_adjust(
            left=0.17,
            right=0.97,
            bottom=0.17,
            top=0.88,
        )

        for extension in ("pdf", "png"):
            path = args.out_dir / (
                "fourier_error_vs_spread_allk_"
                + model.lower()
                + "."
                + extension
            )
            fig.savefig(path, dpi=300)
            print("Saved:", path)

        plt.close(fig)

    csv_path = args.out_dir / "fourier_error_vs_spread_allk.csv"

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(output[0]),
        )
        writer.writeheader()
        writer.writerows(output)

    settings = {
        "input_csv": str(args.csv.resolve()),
        "sim_ids": sim_ids,
        "nyquist": float(k_nyq),
        "nyquist_display": (
            "Dashed vertical line and labeled x-axis tick; no shading"
        ),
        "x_scale": "log",
        "x_positions": x.tolist(),
        "x_ticks": x_ticks,
        "x_limits": [x_min, args.x_max],
        "y_scale": "linear",
        "y_limits": [0.0, y_max],
        "y_ticks": y_ticks.tolist(),
        "figure_size_inches": [5.2, 4.2],
        "definition": (
            "Coefficient RMSE = sqrt(mean across observations of "
            "per-observation component_rmse squared). "
            "Posterior RMS SD = sqrt(mean across observations of "
            "mean_component_variance). "
            "Components are equally weighted within each band; "
            "observations are equally weighted."
        ),
        "final_band_display": (
            "The final band-average value is extended horizontally "
            "from its midpoint to Nyquist for display only. "
            "No additional endpoint measurement is implied."
        ),
        "note": (
            "Real and imaginary components are assessed separately. "
            "Markers indicate band midpoints. "
            "These diagnostics do not establish joint posterior calibration."
        ),
    }

    settings_path = args.out_dir / "plot_settings.json"
    settings_path.write_text(
        json.dumps(settings, indent=2) + "\n"
    )

    print("Saved:", csv_path)
    print("Saved:", settings_path)
    print("Observations per model:", len(sim_ids))
    print("Frequency bands:", len(bands))
    print("Nyquist: {:.6f} h/Mpc".format(k_nyq))


if __name__ == "__main__":
    main()