#!/usr/bin/env python3
from mpi4py import MPI
import argparse
import os
import numpy as np
import readgadget
import MAS_library as MASL


def compute_density_field(snapshot, ptypes, grid, output_path):
    if not os.path.exists(snapshot + ".0.hdf5"):
        print(f"Snapshot not found: {snapshot}.0.hdf5")
        return

    df = MASL.density_field_gadget(
        snapshot,
        ptypes,
        grid,
        MAS="CIC",
        do_RSD=False,
        axis=0,
        verbose=True,
    )

    mean_df = np.mean(df, dtype=np.float64)
    if mean_df <= 0:
        raise ValueError(f"Mean density is non-positive for snapshot: {snapshot}")

    df = df / mean_df - 1.0
    df = df.astype(np.float32)

    np.save(output_path, df)
    print(f"Saved density field: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate z=127 initial-condition density fields from Quijote IC snapshots."
    )

    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
   # parser.add_argument("--sim_start", type=int, required=True)
   # parser.add_argument("--sim_end", type=int, required=True)
    parser.add_argument("--sim_ids", type=int, nargs="+", required=True)

    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--redshift", type=int, default=127)
    parser.add_argument("--ptypes", type=int, nargs="+", default=[1])

    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    nprocs = comm.Get_size()
    rank = comm.Get_rank()

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    comm.Barrier()

    #sim_ids = list(range(args.sim_start, args.sim_end + 1))
    sim_ids = args.sim_ids
    my_ids = sim_ids[rank::nprocs]

    for sim_id in my_ids:
        snapshot = os.path.join(args.input_dir, str(sim_id), "ICs", "ics")
        output_path = os.path.join(
            args.output_dir,
            f"df_m_z={args.redshift}_sim{sim_id}.npy",
        )

        print(f"[rank {rank}] Processing sim {sim_id}")
        compute_density_field(
            snapshot=snapshot,
            ptypes=args.ptypes,
            grid=args.grid,
            output_path=output_path,
        )

    comm.Barrier()

    if rank == 0:
        print("Done generating IC density fields.")


if __name__ == "__main__":
    main()