#!/usr/bin/env python3
import argparse
import os
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stack CIC/grid-based halo fields and z=127 IC density fields."
    )
    parser.add_argument("--channels", type=int, choices=[1, 5], required=True)
    parser.add_argument("--halo_dir", type=str, required=True)
    parser.add_argument("--z127_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--num_sims", type=int, default=770)
    parser.add_argument("--start_sim", type=int, default=0)
    return parser.parse_args()


def load_field(path):
    arr = np.load(path).astype(np.float32)

    # Convert (1, D, H, W) -> (D, H, W)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]

    return arr


def main():
    args = parse_args()

    halo_list = []
    z127_list = []
    missing = []

    sim_ids = range(args.start_sim, args.start_sim + args.num_sims)

    for sim in sim_ids:
        sim_str = f"{sim:04d}"

        if args.channels == 1:
            halo_file = os.path.join(args.halo_dir, f"halo_lh_{sim_str}.npy")
        else:
            halo_file = os.path.join(args.halo_dir, f"halo_lh_5ch_{sim_str}.npy")

        z127_file = os.path.join(args.z127_dir, f"df_m_z=127_sim{sim}.npy")

        ok_halo = os.path.exists(halo_file)
        ok_z127 = os.path.exists(z127_file)

        if not (ok_halo and ok_z127):
            print(f"[Missing] sim {sim_str}: halo={ok_halo}, z127={ok_z127}")
            if not ok_halo:
                print(f"  expected halo: {halo_file}")
            if not ok_z127:
                print(f"  expected z127: {z127_file}")
            missing.append(sim)
            continue

        halo = load_field(halo_file)
        z127 = load_field(z127_file)

        if args.channels == 1:
            if halo.ndim != 3:
                raise ValueError(
                    f"sim {sim_str}: expected halo shape (D,H,W), got {halo.shape}"
                )
            if z127.ndim != 3:
                raise ValueError(
                    f"sim {sim_str}: expected z127 shape (D,H,W), got {z127.shape}"
                )
            if halo.shape != z127.shape:
                raise ValueError(
                    f"sim {sim_str}: shape mismatch halo {halo.shape} vs z127 {z127.shape}"
                )

        else:
            if halo.ndim != 4:
                raise ValueError(
                    f"sim {sim_str}: expected halo shape (5,D,H,W), got {halo.shape}"
                )
            if halo.shape[0] != 5:
                raise ValueError(
                    f"sim {sim_str}: expected 5 channels, got {halo.shape[0]}"
                )
            if z127.ndim != 3:
                raise ValueError(
                    f"sim {sim_str}: expected z127 shape (D,H,W), got {z127.shape}"
                )
            if halo.shape[1:] != z127.shape:
                raise ValueError(
                    f"sim {sim_str}: spatial mismatch halo {halo.shape[1:]} vs z127 {z127.shape}"
                )

        halo_list.append(halo)
        z127_list.append(z127)

    print(f"Loaded pairs: {len(halo_list)}")
    print(f"Missing sims: {missing}")

    if len(halo_list) == 0:
        raise RuntimeError("No valid simulation pairs found. Please check paths and file names.")

    halo_stack = np.stack(halo_list, axis=0).astype(np.float32)
    z127_stack = np.stack(z127_list, axis=0).astype(np.float32)

    print("Final halo shape:", halo_stack.shape)
    print("Final z127 shape:", z127_stack.shape)

    os.makedirs(args.out_dir, exist_ok=True)

    halo_out = os.path.join(
        args.out_dir,
        f"quijote128_halo_{args.channels}ch_train_{halo_stack.shape[0]}.npy",
    )
    z127_out = os.path.join(
        args.out_dir,
        f"quijote128_z127_train_{z127_stack.shape[0]}.npy",
    )

    np.save(halo_out, halo_stack)
    np.save(z127_out, z127_stack)

    halo_check = np.load(halo_out, mmap_mode="r")
    z127_check = np.load(z127_out, mmap_mode="r")

    print("Saved:")
    print(f"  {halo_out} -> {halo_check.shape}, {halo_check.dtype}")
    print(f"  {z127_out} -> {z127_check.shape}, {z127_check.dtype}")


if __name__ == "__main__":
    main()