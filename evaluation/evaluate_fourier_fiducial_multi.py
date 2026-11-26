#!/usr/bin/env python3
"""Nonzero Fourier-component diagnostics up to but excluding Nyquist.

Python >=3.8; NumPy and Matplotlib only, CPU, streaming sample0.npy.
Truth: (truth-mean)/(std+eps). Generated fields are not renormalized.
All grid modes with 0<k<k_Nyquist are selected geometrically, retaining only
the member of each conjugate pair whose first nonzero integer component
is positive. Real and imaginary coefficients are assessed individually.
Modes are nonredundant, NOT assumed statistically independent.
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

MODELS = ("CIC", "MLP", "GNN")
COLORS = {"CIC": "#0072B2", "MLP": "#E69F00", "GNN": "#009E73"}
LEVELS = (("68", 0.683), ("95", 0.95))
EXAMPLES = ((1, 0, 0), (0, 1, 0), (0, 0, 1),
            (1, 1, 0), (1, 0, 1), (0, 1, 1))


def select_modes(n, box, kmax):
    # Cartesian modes strictly inside the Nyquist sphere.  There are no
    # self-conjugate Nyquist-plane modes in this set.
    axis = np.arange(-(n // 2 - 1), n // 2, dtype=np.int32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    canonical = (x > 0) | ((x == 0) & (y > 0)) | ((x == 0) & (y == 0) & (z > 0))
    fundamental = 2.0 * np.pi / box
    kmag = fundamental * np.sqrt(x.astype(np.float64)**2 + y.astype(np.float64)**2 + z.astype(np.float64)**2)
    take = canonical & (kmag > 0) & (kmag < kmax)
    modes = np.column_stack((x[take], y[take], z[take]))
    kvals = kmag[take]
    order = np.lexsort((modes[:, 2], modes[:, 1], modes[:, 0], kvals))
    return modes[order], kvals[order]


def coefficients(field, integer_modes):
    # Explicit forward normalization: FFT / number of voxels.
    # A constant field offset affects only index (0,0,0), which is not selected.
    transformed = np.fft.fftn(field) / field.size
    indices = tuple((integer_modes % field.shape[0]).T)
    return transformed[indices]


def assess(draws, truth):
    # Axes: samples x modes x components (real, imaginary).
    values = np.stack((draws.real, draws.imag), axis=-1)
    target = np.stack((truth.real, truth.imag), axis=-1)
    mean = values.mean(axis=0)
    variance = values.var(axis=0, ddof=1)
    result = dict(mean=mean, variance=variance, std=np.sqrt(variance),
                  truth=target, error=mean - target)
    for name, level in LEVELS:
        q = (1 - level) / 2
        lo, hi = np.quantile(values, (q, 1 - q), axis=0)
        result["lo" + name], result["hi" + name] = lo, hi
        result["covered" + name] = (target >= lo) & (target <= hi)
    return result


def band_summary(result, mask):
    if not mask.any():
        raise ValueError("Empty k band")
    error = result["error"][mask]
    mse = float(np.mean(error ** 2))
    variance = float(np.mean(result["variance"][mask]))
    row = dict(n_modes=int(mask.sum()), n_components=int(2 * mask.sum()),
               component_rmse=float(np.sqrt(mse)), mean_component_variance=variance,
               mse_to_variance=mse / variance if variance > 0 else None)
    for label, _ in LEVELS:
        covered = result["covered" + label][mask]
        row["coverage" + label] = float(covered.mean())
        row["covered_count" + label] = int(covered.sum())
        row["mean_width" + label] = float(np.mean(
            result["hi" + label][mask] - result["lo" + label][mask]))
    return row


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(out, summaries, details, integer_modes, edges):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})

    def save(fig, name):
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / (name + "." + ext), dpi=200, bbox_inches="tight")
        plt.close(fig)

    labels = ["{:g}–{:g}".format(a, b) for a, b in zip(edges[:-1], edges[1:])]
    for metric, ylabel, name in (
        ("coverage", "Fraction of Fourier components covered", "fourier_component_coverage"),
        ("mean_width", "Mean interval width (Fourier coefficient units)",
         "fourier_component_interval_width"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, (level_name, level) in zip(axes, LEVELS):
            for model in MODELS:
                rows = [r for r in summaries if r["model"] == model]
                ax.plot(range(len(rows)), [r[metric + level_name] for r in rows],
                        "o-", linewidth=1.4, color=COLORS[model], label=model + "-CFM")
            if metric == "coverage":
                ax.axhline(level, linestyle="--", color="0.4", linewidth=1)
                ax.set_ylim(-0.02, 1.04)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=20)
            ax.set_xlabel(r"Wavenumber band ($h\,\mathrm{Mpc}^{-1}$)")
            ax.set_ylabel(ylabel)
            ax.set_title("{:.1f}% empirical intervals".format(100 * level))
            ax.legend(fontsize=8)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    for model in MODELS:
        rows = [r for r in summaries if r["model"] == model]
        y = [r["mse_to_variance"] if r["mse_to_variance"] is not None else np.nan
             for r in rows]
        ax.plot(range(len(y)), y, "o-", color=COLORS[model], label=model + "-CFM")
    ax.axhline(1, linestyle="--", color="0.4", linewidth=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_xlabel(r"Wavenumber band ($h\,\mathrm{Mpc}^{-1}$)")
    ax.set_ylabel("Component MSE / mean sample variance")
    ax.legend(fontsize=8)
    save(fig, "fourier_component_error_variance")

    lookup = {tuple(int(x) for x in mode): i for i, mode in enumerate(integer_modes)}
    examples = [mode for mode in EXAMPLES if mode in lookup]
    for component, title in enumerate(("real", "imaginary")):
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), squeeze=False)
        for ax, mode in zip(axes.flat, examples):
            i = lookup[mode]
            target = details[MODELS[0]]["truth"][i, component]
            for j, model in enumerate(MODELS):
                r = details[model]
                ax.vlines(j, r["lo95"][i, component], r["hi95"][i, component],
                          color=COLORS[model], linewidth=1.4)
                ax.vlines(j, r["lo68"][i, component], r["hi68"][i, component],
                          color=COLORS[model], linewidth=5)
                ax.plot(j, r["mean"][i, component], "o", color=COLORS[model], markersize=4)
            ax.axhline(target, linestyle="--", color="black", linewidth=1, label="Truth")
            ax.set_xlim(-.5, 2.5)
            ax.set_xticks(range(3))
            ax.set_xticklabels(MODELS)
            ax.set_title("Mode ({}, {}, {})".format(*mode))
            ax.set_ylabel(title.capitalize() + " coefficient")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useOffset=False)
        for ax in list(axes.flat)[len(examples):]:
            ax.set_visible(False)
        if examples:
            axes.flat[0].legend(fontsize=8)
        save(fig, "fourier_examples_" + title)
    return examples


def evaluate_one(args):
    p = argparse.ArgumentParser()
    n = args.grid_size
    if n < 4 or n % 2 or args.box_size <= 0 or args.n_samples < 2 or args.truth_eps < 0 or args.chunk_modes < 1:
        p.error("Invalid grid, box, sample count, epsilon or chunk size")
    nyq = np.pi * n / args.box_size
    try:
        edges = np.array([nyq if s.lower() == 'nyquist' else float(s) for s in args.k_edges])
    except ValueError:
        p.error("Invalid k edge")
    if len(edges) < 2 or edges[0] != 0 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
        p.error("k edges must start at zero and be strictly increasing")
    if not np.isclose(edges[-1], nyq, rtol=1e-12, atol=0):
        p.error("The last k edge must be nyquist")
    edges[-1] = nyq
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        p.error("Output directory is not empty; select a new output or use --overwrite")
    folders = args.folders
    for folder in folders.values():
        if not (folder / "sample0.npy").is_file():
            raise FileNotFoundError(folder / "sample0.npy")
    raw = np.asarray(np.load(args.truth, allow_pickle=False), dtype=np.float64)
    if raw.shape == (1, n, n, n):
        raw = raw[0]
    if raw.shape != (n, n, n) or not np.isfinite(raw).all():
        raise ValueError("Truth must be a finite cubic array")
    mean, sd = float(raw.mean()), float(raw.std(ddof=0))
    if sd <= 0:
        raise ValueError("Truth must have positive standard deviation")
    modes, kvals = select_modes(n, args.box_size, nyq)
    truth = coefficients((raw - mean) / (sd + args.truth_eps), modes)
    del raw
    # Left-open, right-closed bins; the final endpoint is excluded by mode selection.
    band_index = np.searchsorted(edges[1:], kvals, side="left")
    counts = np.bincount(band_index, minlength=len(edges)-1)
    if np.any(counts == 0):
        p.error("At least one k band is empty")
    print("Nyquist:", nyq, "| selected modes:", len(modes), "| components:", 2 * len(modes), flush=True)
    for b, count in enumerate(counts):
        print("Band {} ({:.6g}, {:.6g}{}: {} modes".format(b, edges[b], edges[b+1], ')' if b == len(counts)-1 else ']', count), flush=True)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    low = kvals <= min(.05, np.nextafter(nyq, 0))
    lowmodes = modes[low]
    # Keep low-k coefficients compatible with the earlier correlation script.
    lowedges = np.unique(np.array([0., min(.01, nyq/4), min(.02, nyq/2), min(.03, 3*nyq/4), min(.05, np.nextafter(nyq, 0))]))
    payload = dict(integer_modes=lowmodes, k=kvals[low], k_edges=lowedges, truth_coefficients=truth[low])
    summaries, details, provenance = [], {}, {}
    columns = ["model", "nx", "ny", "nz", "k", "component", "truth", "sample_mean", "sample_std", "error", "lo68", "hi68", "covered68", "lo95", "hi95", "covered95"]
    component_stream = (out / "fourier_per_component.csv").open("w", newline="") if args.write_components else None
    writer = csv.DictWriter(component_stream, fieldnames=columns) if component_stream else None
    if writer:
        writer.writeheader()
    try:
        with tempfile.TemporaryDirectory(prefix="fourier_tmp_", dir=str(out)) as tmp:
            temp_path = Path(tmp) / "draws.dat"
            for model, folder in folders.items():
                arr = np.load(folder / "sample0.npy", mmap_mode="r", allow_pickle=False)
                fields, metadata = select_observation(folder, args.sim_id, n, args.n_samples)
                provenance[model] = dict(samples=str((folder / "sample0.npy").resolve()), metadata=metadata)
                draws = np.memmap(temp_path, dtype=np.complex128, mode="w+", shape=(args.n_samples, len(modes)))
                print("{}: temporary disk array {:.2f} GiB".format(model, draws.nbytes / 1024**3), flush=True)
                global_means = np.empty(args.n_samples)
                for i in range(args.n_samples):
                    field = np.asarray(fields[i], dtype=np.float64)
                    if not np.isfinite(field).all():
                        raise ValueError("Nonfinite sample {} index {}".format(model, i))
                    global_means[i] = field.mean()
                    draws[i] = coefficients(field, modes)
                    if (i+1) % 20 == 0 or i+1 == args.n_samples:
                        print("{}: Fourier transform {}/{}".format(model, i+1, args.n_samples), flush=True)
                draws.flush()
                payload[model + "_coefficients"] = np.array(draws[:, low])
                payload[model + "_global_means"] = global_means
                details[model] = assess(payload[model + "_coefficients"], truth[low])
                stats = [dict(n=0, sum_sq=0., sum_var=0., count68=0, count95=0, width68=0., width95=0.) for _ in counts]
                for start in range(0, len(modes), args.chunk_modes):
                    end = min(start + args.chunk_modes, len(modes))
                    r = assess(np.array(draws[:, start:end]), truth[start:end])
                    chunk_bands = band_index[start:end]
                    for b in np.unique(chunk_bands):
                        mask = chunk_bands == b
                        s = stats[int(b)]
                        s['n'] += int(2 * mask.sum())
                        s['sum_sq'] += float(np.sum(r['error'][mask] ** 2))
                        s['sum_var'] += float(np.sum(r['variance'][mask]))
                        for label, _ in LEVELS:
                            s['count'+label] += int(np.sum(r['covered'+label][mask]))
                            s['width'+label] += float(np.sum(r['hi'+label][mask] - r['lo'+label][mask]))
                    if writer:
                        for j in range(end-start):
                            for c, part in enumerate(('real', 'imaginary')):
                                ix = start+j
                                row = dict(model=model, nx=int(modes[ix,0]), ny=int(modes[ix,1]), nz=int(modes[ix,2]), k=float(kvals[ix]), component=part,
                                           truth=float(r['truth'][j,c]), sample_mean=float(r['mean'][j,c]), sample_std=float(r['std'][j,c]), error=float(r['error'][j,c]))
                                for label, _ in LEVELS:
                                    for key in ('lo','hi','covered'):
                                        val=r[key+label][j,c]
                                        row[key+label] = bool(val) if key == 'covered' else float(val)
                                writer.writerow(row)
                for b, s in enumerate(stats):
                    denom = s['n']
                    if denom != 2 * counts[b]:
                        raise RuntimeError('Unexpected component count')
                    mse, variance = s['sum_sq']/denom, s['sum_var']/denom
                    row = dict(model=model, k_min=float(edges[b]), k_max=float(edges[b+1]), n_modes=int(counts[b]), n_components=int(denom),
                               component_rmse=float(np.sqrt(mse)), mean_component_variance=float(variance),
                               mse_to_variance=float(mse/variance) if variance > 0 else None)
                    for label, _ in LEVELS:
                        row['coverage'+label] = s['count'+label]/denom
                        row['covered_count'+label] = s['count'+label]
                        row['mean_width'+label] = s['width'+label]/denom
                    summaries.append(row)
                    print('{} band {}: C68={:.4f}, C95={:.4f}, MSE/var={}'.format(model, b, row['coverage68'], row['coverage95'], row['mse_to_variance']), flush=True)
                del draws, fields, arr, r
                temp_path.unlink()
    finally:
        if component_stream:
            component_stream.close()
    write_csv(out / "fourier_band_summary.csv", summaries)
    np.savez_compressed(out / "fourier_mode_draws_lowk.npz", **payload)
    examples = make_plots(out, summaries, details, lowmodes, edges)
    report = dict(observation="Fiducial simulation {}".format(args.sim_id), n_samples=args.n_samples,
                  grid_size=n, box_size_mpc_h=args.box_size, nyquist=float(nyq),
                  selection="0<k<Nyquist sphere; one conjugate representative, first nonzero integer component positive",
                  k_edges=edges.tolist(), bin_rule="(lower,upper] except final upper Nyquist excluded",
                  n_modes=len(modes), interval_method="empirical equal-tailed 68.3% and 95% quantiles, linear interpolation",
                  fft="numpy.fft.fftn(field)/field.size", variance_ddof=1,
                  truth=str(args.truth.resolve()), truth_mean=mean, truth_std=sd, truth_eps=args.truth_eps,
                  truth_normalization="(truth-mean)/(std+eps)", generated_field_normalization="none",
                  component_csv_written=args.write_components, retained_draws_kmax=float(lowedges[-1]),
                  examples=[list(x) for x in examples], summary=summaries, inputs=provenance,
                  limitations=["Single observation: descriptive coverage, no full calibration claim.",
                    "Nonredundant modes are not necessarily statistically independent.",
                    "Real/imaginary marginal intervals are not joint complex intervals.",
                    "Truth and model fields are in standardized target space.",
                    "Bin summaries weight Fourier components equally, not spherical k bins equally.",
                    "The zero and exact Nyquist modes are excluded."])
    (out / "fourier_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print("\nDone. Saved in:", out.resolve(), flush=True)
    return summaries


def select_observation(folder, sim_id, n, requested):
    with (folder / 'posterior_meta0.json').open() as f:
        meta = json.load(f)
    ids = [int(v) for v in meta['obs_ids']]
    per_obs = int(meta['samples_per_obs'])
    if len(ids) != len(set(ids)) or sim_id not in ids:
        raise ValueError('Missing or duplicate observation IDs in ' + str(folder))
    if requested < 2 or requested > per_obs:
        raise ValueError('Invalid requested samples per observation')
    arr = np.load(folder / 'sample0.npy', mmap_mode='r', allow_pickle=False)
    total = len(ids)*per_obs
    allowed = ((total,1,n,n,n),(total,n,n,n),(len(ids),per_obs,1,n,n,n),(len(ids),per_obs,n,n,n))
    if arr.shape not in allowed:
        raise ValueError('Shape does not match metadata: ' + str(arr.shape))
    start = ids.index(sim_id)*per_obs
    return arr.reshape(total,n,n,n)[start:start+requested], meta


def aggregate(rows, out, edges):
    metrics = ('coverage68','coverage95','mean_width68','mean_width95',
               'component_rmse','mean_component_variance','mse_to_variance')
    result=[]
    for model in MODELS:
        for lo,hi in zip(edges[:-1],edges[1:]):
            selected=[r for r in rows if r['model']==model and np.isclose(r['k_min'],lo) and np.isclose(r['k_max'],hi)]
            row=dict(model=model,k_min=lo,k_max=hi,n_observations=len(selected),n_modes_per_observation=selected[0]['n_modes'])
            for metric in metrics:
                vals=np.array([r[metric] if r[metric] is not None else np.nan for r in selected])
                row[metric+'_mean']=float(vals.mean())
                row[metric+'_std']=float(vals.std(ddof=1)) if len(vals)>1 else float('nan')
            result.append(row)
    write_csv(out/'fourier_band_mean_std_across_observations.csv',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['{:g}–{:.3g}'.format(a,b) for a,b in zip(edges[:-1],edges[1:])]
    for metric,ylabel,ref in (
        ('coverage68','Fourier-component coverage (68.3% intervals)',.683),
        ('coverage95','Fourier-component coverage (95% intervals)',.95),
        ('mean_width68','Mean 68.3% interval width (coefficient units)',None),
        ('mean_width95','Mean 95% interval width (coefficient units)',None),
        ('mse_to_variance','Component MSE / mean sample variance',1.0)):
        fig,ax=plt.subplots(figsize=(7,4.4))
        for model in MODELS:
            rr=[r for r in result if r['model']==model]
            ax.plot(range(len(rr)),[r[metric+'_mean'] for r in rr],'o-',color=COLORS[model],label=model+'-CFM')
        if ref is not None: ax.axhline(ref,color='black',linestyle='--',label='Reference')
        if metric.startswith('coverage'): ax.set_ylim(0,1.04)
        ax.set_xticks(range(len(labels)));ax.set_xticklabels(labels,rotation=25)
        ax.set_xlabel(r'Wavenumber band ($h\,\mathrm{Mpc}^{-1}$)');ax.set_ylabel(ylabel)
        ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout()
        for ext in ('pdf','png'):fig.savefig(out/('fourier_all_observations_'+metric+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)


def main():
    p=argparse.ArgumentParser(description='Fourier-component diagnostics separately for each Fiducial observation, followed by equal-weight aggregation.')
    for m in MODELS:p.add_argument('--'+m.lower()+'-dir',type=Path,required=True)
    p.add_argument('--truth-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--sim-start',type=int,default=0)
    p.add_argument('--sim-end',type=int,default=9)
    p.add_argument('--grid-size',type=int,default=128)
    p.add_argument('--box-size',type=float,default=1000)
    p.add_argument('--n-samples',type=int,default=100)
    p.add_argument('--k-edges',nargs='+',default=['0','.01','.02','.03','.05','.1','.2','.3','nyquist'])
    p.add_argument('--chunk-modes',type=int,default=4096)
    p.add_argument('--truth-eps',type=float,default=0,help='Default 0 matches the latest voxel evaluator.')
    p.add_argument('--write-components',action='store_true')
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    if not 0<=args.sim_start<=args.sim_end<=9:p.error('Select Fiducial IDs within 0–9')
    if args.grid_size<4 or args.grid_size%2 or args.box_size<=0 or args.n_samples<2 or args.chunk_modes<1 or args.truth_eps<0:p.error('Invalid numerical settings')
    folders={m:getattr(args,m.lower()+'_dir') for m in MODELS}
    ids=list(range(args.sim_start,args.sim_end+1))
    # Validate all block selections and truth paths before expensive transforms.
    for sim in ids:
        truth=args.truth_dir/('df_m_z=127_sim{}.npy'.format(sim))
        if not truth.is_file():raise FileNotFoundError(truth)
        for model,folder in folders.items():
            fields,meta=select_observation(folder,sim,args.grid_size,args.n_samples)
            print('[OK] {} sim{}: {} reconstructions'.format(model,sim,len(fields)),flush=True)
            del fields
    if args.check_only:
        print('All requested observation blocks and truth files are available.');return
    nyq=np.pi*args.grid_size/args.box_size
    edges=np.array([nyq if x.lower()=='nyquist' else float(x) for x in args.k_edges])
    if len(edges)<2 or edges[0]!=0 or not np.isfinite(edges).all() or np.any(np.diff(edges)<=0) or not np.isclose(edges[-1],nyq,rtol=1e-12,atol=0):p.error('Increasing edges must start at zero and end at Nyquist')
    # Fail before computation if prior outputs could be overwritten.
    for sim in ids:
        dest=args.out_dir/('sim{:04d}'.format(sim))
        if dest.exists() and any(dest.iterdir()) and not args.overwrite:p.error('Existing observation results: '+str(dest)+'; choose another directory or --overwrite')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for sim in ids:
        settings=argparse.Namespace(**vars(args))
        settings.folders=folders;settings.sim_id=sim
        settings.truth=args.truth_dir/('df_m_z=127_sim{}.npy'.format(sim))
        settings.out_dir=args.out_dir/('sim{:04d}'.format(sim))
        print('\nEvaluating observation',sim,flush=True)
        summaries=evaluate_one(settings)
        rows.extend([dict(sim_id=sim,**r) for r in summaries])
        write_csv(args.out_dir/'fourier_band_per_observation.csv',rows)
    aggregate(rows,args.out_dir,edges)
    (args.out_dir/'aggregation_settings.json').write_text(json.dumps(dict(sim_ids=ids,n_samples_per_observation=args.n_samples,total_reconstructions_per_model=len(ids)*args.n_samples,aggregation='Equal-weight mean of observation-level metrics; sample SD across observation IDs, ddof=1. Components are not independent observations.',truth_normalization='(truth-mean)/(std+eps)',truth_eps=args.truth_eps),indent=2)+'\n')
    print('Completed all observations:',args.out_dir,flush=True)


if __name__=='__main__':main()
