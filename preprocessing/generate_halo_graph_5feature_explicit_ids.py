#!/usr/bin/env python3
"""Generate mass-and-velocity halo kNN graphs for range or explicit IDs."""

import argparse
import json
import os
import numpy as np
import torch


def build_halo_point_cloud_from_fof(
    sim_path, snapnum=4, Lbox=None, min_len=100, mass_cut=None, topn=None,
    apply_rsd=False, boxsize_rsd=1000.0, hubble=100.0, redshift=0.0,
    axis=2, eps=1e-12,
):
    import readfof
    import redshift_space_library as RSL

    fof = readfof.FoF_catalog(sim_path, snapnum, read_IDs=False)
    pos = np.asarray(fof.GroupPos, dtype=np.float32)
    glen = np.asarray(fof.GroupLen, dtype=np.int32)
    if not hasattr(fof, "GroupMass") or not hasattr(fof, "GroupVel"):
        raise ValueError("GroupMass and GroupVel are required for this dataset.")

    gmass = np.asarray(fof.GroupMass, dtype=np.float32)
    vel = np.asarray(fof.GroupVel, dtype=np.float32)
    n_before = int(pos.shape[0])

    if Lbox is None:
        Lbox = float(fof.BoxSize) if hasattr(fof, "BoxSize") else (
            1e6 if float(np.max(pos)) > 2e5 else 1000.0
        )
    # Quijote FoF positions and BoxSize are usually in kpc/h.
    if Lbox > 2e5:
        pos = pos / 1e3
        Lbox = Lbox / 1e3

    if mass_cut is not None:
        mask = (gmass * 1e10) >= float(mass_cut)
    else:
        mask = glen >= int(min_len)
    pos, glen, gmass, vel = pos[mask], glen[mask], gmass[mask], vel[mask]

    if topn is not None and pos.shape[0] > int(topn):
        order = np.argsort(gmass)[::-1][:int(topn)]
        pos, glen, gmass, vel = pos[order], glen[order], gmass[order], vel[order]
    if pos.shape[0] == 0:
        raise ValueError("No halos remain after mass-cut/top-N selection.")

    if apply_rsd:
        # This updates pos in-place; at z=0, vel_rsd equals vel.
        vel_rsd = vel * (1.0 + float(redshift))
        RSL.pos_redshift_space(pos, vel_rsd, boxsize_rsd, hubble, redshift, axis)

    pos = np.mod(pos, Lbox)
    mass_msunh = gmass * 1e10
    return {
        "pos": torch.from_numpy((pos / Lbox).astype(np.float32)),
        "x_scalar": torch.from_numpy(
            np.log10(mass_msunh.astype(np.float32) + eps)[:, None].astype(np.float32)
        ),
        "x_vector": torch.from_numpy(vel.astype(np.float32)),
        "meta": {
            "Lbox": float(Lbox), "min_len": int(min_len),
            "mass_cut": None if mass_cut is None else float(mass_cut),
            "topn": None if topn is None else int(topn),
            "N_before": n_before, "N_after": int(pos.shape[0]),
            "apply_rsd": bool(apply_rsd), "rsd_axis": int(axis),
            "rsd_redshift": float(redshift), "rsd_hubble": float(hubble),
            "rsd_boxsize": float(boxsize_rsd),
        },
    }


@torch.no_grad()
def add_knn_edges_periodic_min_image(pos, k=8, max_r=None, chunk=1024):
    """Build directed kNN edges using periodic minimum-image distances."""
    pos = pos.to(torch.float32).contiguous()
    n = int(pos.shape[0])
    if n <= int(k):
        raise ValueError(f"k={k} must be smaller than the number of halos ({n}).")
    src_parts, dst_parts = [], []
    for start in range(0, n, int(chunk)):
        end = min(start + int(chunk), n)
        centers = pos[start:end]
        displacement = centers[:, None, :] - pos[None, :, :]
        displacement = (displacement + 0.5) % 1.0 - 0.5
        distance2 = (displacement * displacement).sum(dim=-1)
        local = torch.arange(end - start, device=pos.device)
        global_index = torch.arange(start, end, device=pos.device)
        distance2[local, global_index] = float("inf")
        neighbors = torch.topk(distance2, k=int(k), largest=False).indices
        src_parts.append(global_index[:, None].expand(-1, int(k)).reshape(-1))
        dst_parts.append(neighbors.reshape(-1))

    center, neighbor = torch.cat(src_parts), torch.cat(dst_parts)
    edge_vec = pos[neighbor] - pos[center]
    edge_vec = (edge_vec + 0.5) % 1.0 - 0.5
    edge_len = torch.sqrt((edge_vec * edge_vec).sum(dim=1) + 1e-12)[:, None]
    if max_r is not None:
        keep = edge_len[:, 0] <= float(max_r)
        center, neighbor = center[keep], neighbor[keep]
        edge_vec, edge_len = edge_vec[keep], edge_len[keep]
    return (
        torch.stack([center.to(torch.long), neighbor.to(torch.long)]),
        edge_vec.to(torch.float32), edge_len.to(torch.float32),
    )


@torch.no_grad()
def update_stats(sum_, sumsq_, count_, value):
    value = value.to(torch.float64)
    return sum_ + value.sum(0), sumsq_ + (value * value).sum(0), count_ + value.shape[0]


def final_stats(sum_, sumsq_, count_, eps=1e-12):
    mean = sum_ / max(count_, 1)
    var = sumsq_ / max(count_, 1) - mean * mean
    return mean.cpu().numpy(), np.sqrt(np.maximum(var.cpu().numpy(), eps))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate halo graphs with log halo mass and 3D velocity features."
    )
    id_group = parser.add_mutually_exclusive_group(required=True)
    id_group.add_argument("--sim_ids", type=int, nargs="+",
                          help="Explicit IDs, for example: 9631 5023 32671")
    id_group.add_argument("--sim_start", type=int,
                          help="First ID in a consecutive range.")
    parser.add_argument("--sim_end", type=int, default=None,
                        help="Last ID in a consecutive range (inclusive).")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--snapnum", type=int, required=True)
    parser.add_argument("--Lbox", type=float, default=None)
    parser.add_argument("--min_len", type=int, default=200)
    parser.add_argument("--mass_cut", type=float, default=None)
    parser.add_argument("--topn", type=int, default=-1)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max_r", type=float, default=None)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--apply_rsd", action="store_true")
    parser.add_argument("--boxsize_rsd", type=float, default=1000.0)
    parser.add_argument("--hubble", type=float, default=100.0)
    parser.add_argument("--redshift", type=float, default=0.0)
    parser.add_argument("--axis", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--compute_global_stats", action="store_true")
    parser.add_argument("--empty_cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.sim_ids is not None:
        sim_ids = args.sim_ids
    else:
        if args.sim_end is None or args.sim_end < args.sim_start:
            raise ValueError("With --sim_start, provide --sim_end >= --sim_start.")
        sim_ids = list(range(args.sim_start, args.sim_end + 1))

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    topn = None if args.topn < 0 else args.topn
    print(f"[device] using {device}")
    print(f"[sim_ids] {sim_ids}")
    scalar_sum = scalar_sumsq = scalar_count = None
    vector_sum = vector_sumsq = vector_count = None

    for sim_id in sim_ids:
        out_path = os.path.join(args.output_dir, f"sim{sim_id:04d}.pt")
        if os.path.exists(out_path) and not args.compute_global_stats:
            print(f"[skip] sim {sim_id:04d}")
            continue
        try:
            data = build_halo_point_cloud_from_fof(
                sim_path=os.path.join(args.input_dir, str(sim_id)),
                snapnum=args.snapnum, Lbox=args.Lbox, min_len=args.min_len,
                mass_cut=args.mass_cut, topn=topn, apply_rsd=args.apply_rsd,
                boxsize_rsd=args.boxsize_rsd, hubble=args.hubble,
                redshift=args.redshift, axis=args.axis,
            )
            pos_gpu = data["pos"].to(device, non_blocking=True)
            edge_index, edge_vec, edge_len = add_knn_edges_periodic_min_image(
                pos_gpu, k=args.k, max_r=args.max_r, chunk=args.chunk
            )
            out = {
                "pos": pos_gpu.cpu(), "x_scalar": data["x_scalar"].cpu(),
                "x_vector": data["x_vector"].cpu(), "edge_index": edge_index.cpu(),
                "edge_vec": edge_vec.cpu(), "edge_len": edge_len.cpu(),
                "meta": {
                    **data["meta"], "k": int(args.k),
                    "max_r": None if args.max_r is None else float(args.max_r),
                    "periodic_edges": True, "graph_type": "knn_min_image",
                    "features": {
                        "x_scalar_cols": ["log10(GroupMass_Msunh)"],
                        "x_vector": "GroupVel",
                    },
                    "notes": "RSD positions, log10 halo mass in Msun/h, and 3D peculiar velocity.",
                },
            }
            torch.save(out, out_path)

            if args.compute_global_stats:
                xs, xv = out["x_scalar"], out["x_vector"]
                if scalar_sum is None:
                    scalar_sum = torch.zeros(xs.shape[1], dtype=torch.float64)
                    scalar_sumsq = torch.zeros(xs.shape[1], dtype=torch.float64)
                    scalar_count = 0
                    vector_sum = torch.zeros(xv.shape[1], dtype=torch.float64)
                    vector_sumsq = torch.zeros(xv.shape[1], dtype=torch.float64)
                    vector_count = 0
                scalar_sum, scalar_sumsq, scalar_count = update_stats(scalar_sum, scalar_sumsq, scalar_count, xs)
                vector_sum, vector_sumsq, vector_count = update_stats(vector_sum, vector_sumsq, vector_count, xv)

            nodes, edges = out["pos"].shape[0], out["edge_index"].shape[1]
            print(f"[ok] sim {sim_id:04d} nodes={nodes} edges={edges} avg_deg={edges / nodes:.2f}")
            del data, pos_gpu, edge_index, edge_vec, edge_len, out
            if args.empty_cache and device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[failed] sim {sim_id}: {exc}")
            raise

    if args.compute_global_stats and scalar_sum is not None:
        scalar_mean, scalar_std = final_stats(scalar_sum, scalar_sumsq, scalar_count)
        vector_mean, vector_std = final_stats(vector_sum, vector_sumsq, vector_count)
        stats = {
            "x_scalar": {"mean": scalar_mean.tolist(), "std": scalar_std.tolist(), "count_nodes": int(scalar_count)},
            "x_vector": {"mean": vector_mean.tolist(), "std": vector_std.tolist(), "count_nodes": int(vector_count)},
        }
        stats_path = os.path.join(args.output_dir, "stats.json")
        with open(stats_path, "w") as stream:
            json.dump(stats, stream, indent=2)
        print(f"[stats] wrote {stats_path}")


if __name__ == "__main__":
    main()
