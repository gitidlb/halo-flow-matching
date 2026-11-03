#!/usr/bin/env python3
import os
import json
import argparse
import numpy as np
import torch


def build_halo_point_cloud_from_fof(
    sim_path,
    snapnum=4,
    Lbox=None,
    min_len=100,
    mass_cut=None,
    topn=None,
    use_vel=True,
    use_mass=True,
    eps=1e-12,
    apply_rsd=False,
    boxsize_rsd=1000.0,
    hubble=100.0,
    redshift=0.0,
    axis=2,
):
    import readfof
    import redshift_space_library as RSL

    fof = readfof.FoF_catalog(sim_path, snapnum, read_IDs=False)

    pos = np.asarray(fof.GroupPos, dtype=np.float32)
    glen = np.asarray(fof.GroupLen, dtype=np.int32)

    gmass = None
    if use_mass and hasattr(fof, "GroupMass"):
        gmass = np.asarray(fof.GroupMass, dtype=np.float32)

    vel = None
    if use_vel and hasattr(fof, "GroupVel"):
        vel = np.asarray(fof.GroupVel, dtype=np.float32)

    N_before = int(glen.shape[0])

    if Lbox is None:
        if hasattr(fof, "BoxSize"):
            Lbox = float(fof.BoxSize)
        else:
            maxpos = float(np.max(pos))
            Lbox = 1e6 if maxpos > 2e5 else 1000.0

    if Lbox > 2e5:
        pos = pos / 1e3
        Lbox = Lbox / 1e3

    if mass_cut is not None:
        if gmass is None:
            raise ValueError("mass_cut was provided but GroupMass is not available.")
        mass_msunh = gmass * 1e10
        mask = mass_msunh >= float(mass_cut)
    else:
        mask = glen >= int(min_len)

    pos = pos[mask]
    glen = glen[mask]

    if gmass is not None:
        gmass = gmass[mask]

    if vel is not None:
        vel = vel[mask]

    if topn is not None:
        topn = int(topn)
        if pos.shape[0] > topn:
            if gmass is not None:
                order = np.argsort(gmass)[::-1]
            else:
                order = np.argsort(glen)[::-1]

            sel = order[:topn]
            pos = pos[sel]
            glen = glen[sel]

            if gmass is not None:
                gmass = gmass[sel]

            if vel is not None:
                vel = vel[sel]

    if apply_rsd:
        if vel is None:
            raise ValueError("apply_rsd=True requires velocities. Please run with --use_vel.")

        vel_rsd = vel * (1.0 + redshift)
        RSL.pos_redshift_space(
            pos,
            vel_rsd,
            boxsize_rsd,
            hubble,
            redshift,
            axis,
        )

    pos = np.mod(pos, Lbox)

    N_after = int(glen.shape[0])

    pos_norm = (pos / Lbox).astype(np.float32)

    # 1-feature / fair graph feature:
    # only log10(GroupLen), no mass or velocity exposed to the model.
    loglen = np.log10(glen.astype(np.float32) + eps)[:, None]
    x_scalar = loglen.astype(np.float32)

    return {
        "pos": torch.from_numpy(pos_norm),
        "x_scalar": torch.from_numpy(x_scalar),
        "x_vector": None,
        "Lbox": float(Lbox),
        "min_len": int(min_len),
        "mass_cut": None if mass_cut is None else float(mass_cut),
        "topn": None if topn is None else int(topn),
        "N_before": N_before,
        "N_after": N_after,
        "has_mass_loaded": gmass is not None,
        "has_vel_loaded": vel is not None,
        "apply_rsd": bool(apply_rsd),
        "rsd_axis": int(axis),
        "rsd_redshift": float(redshift),
        "rsd_hubble": float(hubble),
        "rsd_boxsize": float(boxsize_rsd),
    }


@torch.no_grad()
def add_knn_edges_periodic_min_image(
    pos,
    k=32,
    max_r=None,
    loop=False,
    chunk=1024,
):
    pos = pos.to(torch.float32).contiguous()
    device = pos.device
    N = int(pos.size(0))

    if N == 0:
        raise ValueError("No halos left after filtering; check mass_cut/topn.")
    if k >= N and not loop:
        raise ValueError(f"k={k} must be < N={N} when loop=False.")

    edge_src, edge_dst = [], []

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        centers = pos[start:end]
        B = end - start

        d = centers[:, None, :] - pos[None, :, :]
        d = (d + 0.5) % 1.0 - 0.5
        dist2 = (d * d).sum(dim=-1)

        if not loop:
            idx = torch.arange(start, end, device=device)
            dist2[torch.arange(B, device=device), idx] = float("inf")

        nn = torch.topk(dist2, k=int(k), largest=False).indices

        src = torch.arange(start, end, device=device)[:, None].repeat(1, k)
        edge_src.append(src.reshape(-1))
        edge_dst.append(nn.reshape(-1))

    center = torch.cat(edge_src, dim=0)
    nbr = torch.cat(edge_dst, dim=0)

    edge_vec = pos[nbr] - pos[center]
    edge_vec = (edge_vec + 0.5) % 1.0 - 0.5
    edge_len = torch.sqrt((edge_vec * edge_vec).sum(dim=1) + 1e-12)[:, None]

    if max_r is not None:
        m = edge_len[:, 0] <= float(max_r)
        center = center[m]
        nbr = nbr[m]
        edge_vec = edge_vec[m]
        edge_len = edge_len[m]

    edge_index = torch.stack([center.to(torch.long), nbr.to(torch.long)], dim=0)

    return edge_index, edge_vec.to(torch.float32), edge_len.to(torch.float32)


@torch.no_grad()
def update_running_stats(sum_, sumsq_, count_, x):
    x = x.to(torch.float64)
    sum_ += x.sum(dim=0)
    sumsq_ += (x * x).sum(dim=0)
    count_ += x.shape[0]
    return sum_, sumsq_, count_


def finalize_stats(sum_, sumsq_, count_, eps=1e-12):
    mean = (sum_ / max(count_, 1)).cpu().numpy()
    var = sumsq_ / max(count_, 1) - mean**2
    std = np.sqrt(np.maximum(var, eps))
    return mean, std


def main():
    parser = argparse.ArgumentParser(
        description="Generate 1-feature halo graph representation from Quijote FoF catalogs."
    )

    parser.add_argument("--sim_start", type=int, required=True)
    parser.add_argument("--sim_end", type=int, required=True)

    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./data/halo_point_based_1feature")

    parser.add_argument("--snapnum", type=int, default=4)
    parser.add_argument("--Lbox", type=float, default=None)

    parser.add_argument("--min_len", type=int, default=200)
    parser.add_argument("--mass_cut", type=float, default=None)
    parser.add_argument("--topn", type=int, default=-1)

    parser.add_argument("--use_vel", action="store_true")
    parser.add_argument("--use_mass", action="store_true")

    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--max_r", type=float, default=None)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--apply_rsd", action="store_true")
    parser.add_argument("--boxsize_rsd", type=float, default=1000.0)
    parser.add_argument("--hubble", type=float, default=100.0)
    parser.add_argument("--redshift", type=float, default=0.0)
    parser.add_argument("--axis", type=int, default=2)

    parser.add_argument("--compute_global_stats", action="store_true")
    parser.add_argument("--empty_cache", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")

    print(f"[device] using {device}")

    if args.apply_rsd and not args.use_vel:
        raise ValueError("When using --apply_rsd, you must also pass --use_vel.")

    if args.mass_cut is not None and not args.use_mass:
        raise ValueError("When using --mass_cut, you must also pass --use_mass.")

    topn = None if int(args.topn) < 0 else int(args.topn)

    scalar_sum = scalar_sumsq = scalar_count = None

    for sim_id in range(args.sim_start, args.sim_end + 1):
        sim_path = os.path.join(args.input_dir, str(sim_id))
        out_path = os.path.join(args.output_dir, f"sim{sim_id:04d}.pt")

        if os.path.exists(out_path) and not args.compute_global_stats:
            print(f"[skip] sim {sim_id:04d}")
            continue

        data = build_halo_point_cloud_from_fof(
            sim_path=sim_path,
            snapnum=args.snapnum,
            Lbox=args.Lbox,
            min_len=args.min_len,
            mass_cut=args.mass_cut,
            topn=topn,
            use_vel=args.use_vel,
            use_mass=args.use_mass,
            apply_rsd=args.apply_rsd,
            boxsize_rsd=args.boxsize_rsd,
            hubble=args.hubble,
            redshift=args.redshift,
            axis=args.axis,
        )

        pos_gpu = data["pos"].to(device, non_blocking=True)
        N = int(pos_gpu.shape[0])

        edge_index, edge_vec, edge_len = add_knn_edges_periodic_min_image(
            pos=pos_gpu,
            k=args.k,
            max_r=args.max_r,
            loop=False,
            chunk=args.chunk,
        )

        out = {
            "pos": pos_gpu.detach().cpu(),
            "x_scalar": data["x_scalar"].cpu(),
            "x_vector": None,
            "edge_index": edge_index.detach().cpu(),
            "edge_vec": edge_vec.detach().cpu(),
            "edge_len": edge_len.detach().cpu(),
            "meta": {
                "Lbox": data["Lbox"],
                "min_len": data["min_len"],
                "mass_cut": data["mass_cut"],
                "topn": data["topn"],
                "N_before": data["N_before"],
                "N_after": data["N_after"],
                "k": int(args.k),
                "max_r": None if args.max_r is None else float(args.max_r),
                "periodic_edges": True,
                "graph_type": "knn_min_image",
                "features": {
                    "x_scalar_cols": ["log10(GroupLen)"],
                    "x_vector": None,
                },
                "loaded_raw_properties": {
                    "mass": bool(data["has_mass_loaded"]),
                    "vel": bool(data["has_vel_loaded"]),
                },
                "apply_rsd": bool(args.apply_rsd),
                "rsd_axis": int(args.axis),
                "rsd_redshift": float(args.redshift),
                "rsd_hubble": float(args.hubble),
                "rsd_boxsize": float(args.boxsize_rsd),
                "notes": "1-feature fair graph: only log10(GroupLen) is exposed to the model.",
            },
        }

        torch.save(out, out_path)

        if args.compute_global_stats:
            xs = out["x_scalar"]
            if scalar_sum is None:
                scalar_sum = torch.zeros(xs.shape[1], dtype=torch.float64)
                scalar_sumsq = torch.zeros(xs.shape[1], dtype=torch.float64)
                scalar_count = 0

            scalar_sum, scalar_sumsq, scalar_count = update_running_stats(
                scalar_sum,
                scalar_sumsq,
                scalar_count,
                xs,
            )

        E = out["edge_index"].shape[1]
        print(f"[ok] sim {sim_id:04d} nodes={N} edges={E} avg_deg~{E / max(N, 1):.2f}")

        del pos_gpu, edge_index, edge_vec, edge_len, out, data

        if device.type == "cuda" and args.empty_cache:
            torch.cuda.empty_cache()

    if args.compute_global_stats:
        stats = {"x_scalar": {}, "x_vector": None}

        if scalar_sum is not None:
            mean, std = finalize_stats(scalar_sum, scalar_sumsq, scalar_count)
            stats["x_scalar"]["mean"] = mean.tolist()
            stats["x_scalar"]["std"] = std.tolist()
            stats["x_scalar"]["count_nodes"] = int(scalar_count)

        stats_path = os.path.join(args.output_dir, "stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        print(f"[stats] wrote {stats_path}")


if __name__ == "__main__":
    main()