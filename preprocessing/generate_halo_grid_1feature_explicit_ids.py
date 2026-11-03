#!/usr/bin/env python3
"""Generate 1-channel CIC halo grids for contiguous or explicit simulation IDs.

For a fair Big-Sobol (BSQ) comparison, pass --target-n-halos equal to the
mean post-mass-cut halo count of the Latin-hypercube training set.  The script
then deterministically down-samples only catalogs with more halos than this
target, before redshift-space distortion and CIC deposition.
"""

import argparse
import os
import numpy as np

from readfof import FoF_catalog
import MAS_library as MASL
import redshift_space_library as RSL


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate 1-channel CIC halo overdensity grids from FoF catalogs."
    )
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)

    id_group = parser.add_mutually_exclusive_group(required=True)
    id_group.add_argument(
        "--sim_ids", type=int, nargs="+",
        help="Explicit simulation IDs, e.g. 9631 5023 32671.",
    )
    id_group.add_argument("--sim_start", type=int, help="First simulation ID in a range.")
    parser.add_argument("--sim_end", type=int, help="Last simulation ID in a range (inclusive).")

    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--box_size", type=float, default=1000.0)
    parser.add_argument("--hubble", type=float, default=100.0)
    parser.add_argument("--redshift", type=float, default=0.0)
    parser.add_argument("--snapnum", type=int, required=True)
    parser.add_argument("--mass_cut", type=float, default=1.32e13)
    parser.add_argument("--axis", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument(
        "--target_n_halos", type=int, default=None,
        help=("Optional BSQ sparsity target. Catalogs above this post-cut halo "
              "count are down-sampled without replacement."),
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base seed; thinning uses seed + sim_id for reproducibility.",
    )
    return parser.parse_args()


def get_sim_ids(args):
    if args.sim_ids is not None:
        return args.sim_ids
    if args.sim_end is None:
        raise ValueError("--sim_end is required when using --sim_start.")
    if args.sim_end < args.sim_start:
        raise ValueError("--sim_end must be greater than or equal to --sim_start.")
    return list(range(args.sim_start, args.sim_end + 1))


def select_halos(pos, vel, target_n_halos, seed, sim_id):
    """Return a deterministic sparse subset, if a target is requested."""
    n_before = len(pos)
    if target_n_halos is None:
        return pos, vel, n_before, n_before
    if target_n_halos <= 0:
        raise ValueError("--target_n_halos must be positive.")
    if n_before <= target_n_halos:
        print(
            f"  Sparse target={target_n_halos}; keeping all {n_before} halos "
            "(catalog is already no denser than target)."
        )
        return pos, vel, n_before, n_before

    rng = np.random.default_rng(seed + sim_id)
    keep = rng.choice(n_before, size=target_n_halos, replace=False)
    return pos[keep], vel[keep], n_before, target_n_halos


def main():
    args = parse_args()
    sim_ids = get_sim_ids(args)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Simulations: {sim_ids}")
    print(f"snapnum={args.snapnum}, grid={args.grid}, mass_cut={args.mass_cut:.4e}")
    print(f"target_n_halos={args.target_n_halos}")

    failures = []
    for sim_id in sim_ids:
        print(f"Processing sim {sim_id}...")
        try:
            snapdir = os.path.join(args.input_dir, str(sim_id))
            fof = FoF_catalog(
                snapdir, args.snapnum, long_ids=False, swap=False,
                SFR=False, read_IDs=False,
            )

            pos = fof.GroupPos / 1e3       # kpc/h -> Mpc/h
            vel = fof.GroupVel * (1.0 + args.redshift)
            mass = fof.GroupMass * 1e10    # -> Msun/h

            mask = mass >= args.mass_cut
            pos = pos[mask]
            vel = vel[mask]
            if len(pos) == 0:
                raise ValueError("No halos remain after the mass cut.")

            # BSQ thinning belongs here: before RSD and before CIC deposition.
            pos, vel, n_post_cut, n_used = select_halos(
                pos, vel, args.target_n_halos, args.seed, sim_id
            )

            RSL.pos_redshift_space(
                pos, vel, args.box_size, args.hubble, args.redshift, args.axis
            )

            density = np.zeros((args.grid, args.grid, args.grid), dtype=np.float32)
            MASL.MA(pos, density, args.box_size, "CIC", verbose=False)
            mean_density = np.mean(density, dtype=np.float64)
            if mean_density <= 0:
                raise ValueError("Mean CIC density is non-positive.")

            delta = (density / mean_density - 1.0).astype(np.float32)
            out_path = os.path.join(args.output_dir, f"halo_lh_{sim_id:04d}.npy")
            np.save(out_path, delta)
            print(
                f"Saved: {out_path} | N_after_mass_cut={n_post_cut} "
                f"| N_used={n_used}"
            )
        except Exception as exc:
            failures.append(sim_id)
            print(f"Failed on sim {sim_id}: {exc}")

    if failures:
        raise RuntimeError(f"Failed simulations: {failures}")
    print("Done generating CIC grids.")


if __name__ == "__main__":
    main()
