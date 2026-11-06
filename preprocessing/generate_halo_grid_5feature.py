#!/usr/bin/env python3
"""Generate five-channel CIC halo grids from Quijote FoF catalogs.

Channels:
    0: halo count, optionally converted to overdensity
    1: halo mass sum, optionally converted to overdensity
    2: CIC-weighted mean peculiar vx
    3: CIC-weighted mean peculiar vy
    4: CIC-weighted mean peculiar vz

Optional velocity scaling divides channels 2--4 by vel_scale.
Thinning is disabled unless target_n_halos is explicitly provided.
"""

import argparse
import json
import os

import numpy as np
import readfof
import MAS_library as MASL
import redshift_space_library as RSL


def select_halos(pos, vel, mass, target_n_halos, seed, sim_id):
    """Apply identical deterministic thinning to all halo properties."""
    n_before = len(pos)

    if target_n_halos is None or n_before <= target_n_halos:
        return pos, vel, mass

    rng = np.random.default_rng(seed + sim_id)
    keep = rng.choice(
        n_before,
        size=target_n_halos,
        replace=False,
    )
    return pos[keep], vel[keep], mass[keep]


def generate_halo_grid_5feature_one_sim(
    sim_id,
    input_dir,
    output_dir,
    grid=128,
    snapnum=4,
    box_size=1000.0,
    hubble=100.0,
    redshift=0.0,
    mass_cut=1.32e13,
    use_redshift_space=False,
    rsd_axis=2,
    vel_weight_mode="count",
    count_as_overdensity=False,
    mass_as_overdensity=False,
    vel_normalize=False,
    vel_scale=1000.0,
    target_n_halos=None,
    seed=42,
    verbose=True,
):
    sim_path = os.path.join(input_dir, str(sim_id))

    fof = readfof.FoF_catalog(
        sim_path,
        snapnum,
        long_ids=False,
        swap=False,
        SFR=False,
        read_IDs=False,
    )

    # Quijote units:
    # positions: kpc/h -> Mpc/h
    # masses: 1e10 Msun/h -> Msun/h
    # velocities: GroupVel -> physical peculiar velocity in km/s
    pos = np.asarray(fof.GroupPos, dtype=np.float32) / 1e3
    mass = np.asarray(fof.GroupMass, dtype=np.float32) * 1e10
    vel = (
        np.asarray(fof.GroupVel, dtype=np.float32)
        * (1.0 + redshift)
    )

    if not (
        np.isfinite(pos).all()
        and np.isfinite(mass).all()
        and np.isfinite(vel).all()
    ):
        raise ValueError("Catalog contains NaN or Inf.")

    mask = mass >= mass_cut
    pos = pos[mask]
    mass = mass[mask]
    vel = vel[mask]

    n_post_cut = len(pos)
    if n_post_cut == 0:
        raise ValueError("No halos remain after the mass cut.")

    # Same selected indices for positions, velocities, and masses.
    pos, vel, mass = select_halos(
        pos, vel, mass,
        target_n_halos=target_n_halos,
        seed=seed,
        sim_id=sim_id,
    )
    n_used = len(pos)

    pos = np.ascontiguousarray(
        np.mod(pos, box_size), dtype=np.float32
    )
    vel = np.ascontiguousarray(vel, dtype=np.float32)
    mass = np.ascontiguousarray(mass, dtype=np.float32)

    if use_redshift_space:
        # vel already includes the (1 + z) conversion.
        RSL.pos_redshift_space(
            pos,
            vel,
            box_size,
            hubble,
            redshift,
            rsd_axis,
        )
        pos = np.ascontiguousarray(
            np.mod(pos, box_size), dtype=np.float32
        )

    shape = (grid, grid, grid)

    def deposit(weights=None):
        field = np.zeros(shape, dtype=np.float32)
        if weights is not None:
            weights = np.ascontiguousarray(
                weights, dtype=np.float32
            )
        MASL.MA(
            pos,
            field,
            box_size,
            "CIC",
            W=weights,
            verbose=False,
        )
        return field

    count_grid = deposit()
    mass_grid = deposit(mass)

    # Keep the unnormalized denominator for velocity averaging.
    if vel_weight_mode == "count":
        vel_weights = np.ones(n_used, dtype=np.float32)
        vel_den = count_grid
    elif vel_weight_mode == "mass":
        vel_weights = mass
        vel_den = mass_grid
    else:
        raise ValueError(
            "vel_weight_mode must be 'count' or 'mass'."
        )

    occupied = vel_den > 0.0
    velocity_grids = []

    for component in range(3):
        numerator = deposit(
            vel_weights * vel[:, component]
        )
        mean_velocity = np.zeros(shape, dtype=np.float32)

        np.divide(
            numerator,
            vel_den,
            out=mean_velocity,
            where=occupied,
        )

        if vel_normalize:
            mean_velocity /= vel_scale

        velocity_grids.append(mean_velocity)

    count_mean = float(
        np.mean(count_grid, dtype=np.float64)
    )
    mass_mean = float(
        np.mean(mass_grid, dtype=np.float64)
    )

    if count_mean <= 0.0 or mass_mean <= 0.0:
        raise ValueError("Non-positive count or mass mean.")

    if count_as_overdensity:
        count_grid = count_grid / count_mean - 1.0

    if mass_as_overdensity:
        mass_grid = mass_grid / mass_mean - 1.0

    out = np.stack(
        [count_grid, mass_grid] + velocity_grids,
        axis=0,
    ).astype(np.float32)

    if not np.isfinite(out).all():
        raise ValueError("Generated grid contains NaN or Inf.")

    os.makedirs(output_dir, exist_ok=True)

    # Retained for compatibility with the existing loader.
    stem = f"halo_lh_5ch_{sim_id:04d}"
    out_path = os.path.join(output_dir, stem + ".npy")
    np.save(out_path, out)

    metadata = {
        "sim_id": int(sim_id),
        "input_dir": os.path.abspath(input_dir),
        "shape": list(out.shape),
        "channels": [
            "count_overdensity"
            if count_as_overdensity else "count",
            "mass_overdensity"
            if mass_as_overdensity else "mass_sum",
            "mean_vx",
            "mean_vy",
            "mean_vz",
        ],
        "assignment": "CIC",
        "grid": int(grid),
        "snapnum": int(snapnum),
        "box_size_Mpc_h": float(box_size),
        "redshift": float(redshift),
        "mass_cut_Msun_h": float(mass_cut),
        "n_post_mass_cut": int(n_post_cut),
        "n_used": int(n_used),
        "target_n_halos": (
            None if target_n_halos is None
            else int(target_n_halos)
        ),
        "thinning_seed": int(seed + sim_id),
        "apply_rsd": bool(use_redshift_space),
        "rsd_axis": int(rsd_axis),
        "hubble": float(hubble),
        "velocity_weighting": vel_weight_mode,
        "velocity_definition": "GroupVel * (1 + redshift)",
        "velocity_scaled": bool(vel_normalize),
        "velocity_scale_km_s": (
            float(vel_scale) if vel_normalize else None
        ),
        "empty_cell_velocity": 0.0,
        "mean_count_before_normalization": count_mean,
        "mean_mass_before_normalization": mass_mean,
    }

    with open(
        os.path.join(output_dir, stem + ".json"),
        "w",
    ) as handle:
        json.dump(metadata, handle, indent=2)

    if verbose:
        print(
            f"[saved] sim={sim_id} "
            f"N_after_cut={n_post_cut:,} "
            f"N_used={n_used:,}"
        )
        print(f"        {out_path}")
        print(f"        shape={out.shape}")

    return out_path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate five-channel CIC halo grids "
            "for LH, BSQ, or Fiducial catalogs."
        )
    )

    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sim_ids", type=int, nargs="+")
    group.add_argument("--sim_start", type=int)
    parser.add_argument("--sim_end", type=int)

    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--snapnum", type=int, default=4)
    parser.add_argument("--box_size", type=float, default=1000.0)
    parser.add_argument("--hubble", type=float, default=100.0)
    parser.add_argument("--redshift", type=float, default=0.0)
    parser.add_argument("--mass_cut", type=float, default=1.32e13)

    parser.add_argument(
        "--use_redshift_space", action="store_true"
    )
    parser.add_argument(
        "--rsd_axis", "--axis",
        dest="rsd_axis",
        type=int,
        choices=[0, 1, 2],
        default=2,
    )
    parser.add_argument(
        "--vel_weight_mode",
        choices=["count", "mass"],
        default="count",
    )
    parser.add_argument(
        "--count_as_overdensity", action="store_true"
    )
    parser.add_argument(
        "--mass_as_overdensity", action="store_true"
    )
    parser.add_argument(
        "--vel_normalize", action="store_true"
    )
    parser.add_argument(
        "--vel_scale", type=float, default=1000.0
    )
    parser.add_argument(
        "--target_n_halos", type=int, default=None
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.sim_ids is not None:
        if args.sim_end is not None:
            parser.error(
                "--sim_end cannot be combined with --sim_ids."
            )
        if len(set(args.sim_ids)) != len(args.sim_ids):
            parser.error("Simulation IDs must not repeat.")
    else:
        if args.sim_end is None:
            parser.error("--sim_start requires --sim_end.")
        if args.sim_end < args.sim_start:
            parser.error("--sim_end must be >= --sim_start.")

    for name in ("box_size", "hubble", "vel_scale"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name} must be finite and positive.")

    if args.grid <= 0:
        parser.error("--grid must be positive.")
    if not np.isfinite(args.mass_cut) or args.mass_cut < 0:
        parser.error("--mass_cut must be finite and non-negative.")
    if not np.isfinite(args.redshift) or args.redshift < 0:
        parser.error("--redshift must be finite and non-negative.")
    if args.target_n_halos is not None and args.target_n_halos <= 0:
        parser.error("--target_n_halos must be positive.")
    if args.seed < 0:
        parser.error("--seed must be non-negative.")

    return args


def main():
    args = parse_args()

    sim_ids = (
        args.sim_ids
        if args.sim_ids is not None
        else list(range(args.sim_start, args.sim_end + 1))
    )
    if any(sim_id < 0 for sim_id in sim_ids):
        raise ValueError("Simulation IDs must be non-negative.")

    failures = []

    for sim_id in sim_ids:
        try:
            generate_halo_grid_5feature_one_sim(
                sim_id=sim_id,
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                grid=args.grid,
                snapnum=args.snapnum,
                box_size=args.box_size,
                hubble=args.hubble,
                redshift=args.redshift,
                mass_cut=args.mass_cut,
                use_redshift_space=args.use_redshift_space,
                rsd_axis=args.rsd_axis,
                vel_weight_mode=args.vel_weight_mode,
                count_as_overdensity=args.count_as_overdensity,
                mass_as_overdensity=args.mass_as_overdensity,
                vel_normalize=args.vel_normalize,
                vel_scale=args.vel_scale,
                target_n_halos=args.target_n_halos,
                seed=args.seed,
            )
        except Exception as exc:
            failures.append(sim_id)
            print(f"[failed] sim {sim_id}: {exc}")

    if failures:
        raise RuntimeError(
            f"Failed simulations: {failures}"
        )

    print("Done generating five-channel CIC grids.")


if __name__ == "__main__":
    main()