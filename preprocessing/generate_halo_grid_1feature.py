#!/usr/bin/env python3
import os
import argparse
import numpy as np
from readfof import FoF_catalog
import MAS_library as MASL
import redshift_space_library as RSL


def generate_halo_grid_1feature(
    input_dir,
    output_dir,
    sim_start,
    sim_end,
    box_size=1000.0,
    grid=128,
    hubble=100.0,
    redshift=0.0,
    snapnum=4,
    mass_cut=1.32e13,
    axis=2,
):
    os.makedirs(output_dir, exist_ok=True)

    for sim_id in range(sim_start, sim_end + 1):
        print(f"Processing sim {sim_id}...")

        try:
            snapdir = os.path.join(input_dir, str(sim_id))

            fof = FoF_catalog(
                snapdir,
                snapnum,
                long_ids=False,
                swap=False,
                SFR=False,
                read_IDs=False,
            )

            pos = fof.GroupPos / 1e3      # kpc/h -> Mpc/h
            vel = fof.GroupVel * (1 + redshift)
            mass = fof.GroupMass * 1e10   # -> Msun/h

            mask = mass >= mass_cut
            pos = pos[mask]
            vel = vel[mask]

            RSL.pos_redshift_space(
                pos,
                vel,
                box_size,
                hubble,
                redshift,
                axis,
            )

            delta = np.zeros((grid, grid, grid), dtype=np.float32)
            MASL.MA(pos, delta, box_size, "CIC", verbose=False)

            mean_delta = np.mean(delta, dtype=np.float32)
            if mean_delta <= 0:
                raise ValueError(f"Mean halo grid is non-positive for sim {sim_id}")

            delta = delta / mean_delta - 1.0
            delta = delta.astype(np.float32)

            out_path = os.path.join(output_dir, f"halo_lh_{sim_id:04d}.npy")
            np.save(out_path, delta)

            print(f"Saved: {out_path} | N_halos={pos.shape[0]}")

        except Exception as e:
            print(f"Failed on sim {sim_id}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 1-feature CIC halo overdensity grids from Quijote FoF halo catalogs."
    )

    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./data/halo_LH_1channel")
    parser.add_argument("--sim_start", type=int, required=True)
    parser.add_argument("--sim_end", type=int, required=True)

    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--box_size", type=float, default=1000.0)
    parser.add_argument("--hubble", type=float, default=100.0)
    parser.add_argument("--redshift", type=float, default=0.0)
    parser.add_argument("--snapnum", type=int, default=4)
    parser.add_argument("--mass_cut", type=float, default=1.32e13)
    parser.add_argument("--axis", type=int, default=2)

    args = parser.parse_args()

    generate_halo_grid_1feature(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        sim_start=args.sim_start,
        sim_end=args.sim_end,
        box_size=args.box_size,
        grid=args.grid,
        hubble=args.hubble,
        redshift=args.redshift,
        snapnum=args.snapnum,
        mass_cut=args.mass_cut,
        axis=args.axis,
    )