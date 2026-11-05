#!/usr/bin/env python3
"""Generate only fourier_band_per_observation.csv for error/spread plots.

Requires Python >=3.8 and NumPy. CPU only. No nbodykit or Matplotlib.
Truth is standardized per field (population standard deviation); generated
fields are unchanged. FFT = fftn(field)/field.size. Select 0<k<Nyquist,
one conjugate representative; assess real/imaginary components separately.
Sample variance uses ddof=1. Bands are (lower,upper], excluding Nyquist.
Temporary Fourier arrays are disk-backed and removed after each model.
"""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
import numpy as np

MODELS = ("CIC", "MLP", "GNN")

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

def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_draws(draws, truth, bands, counts, edges, chunk_modes, model, sim):
    stats = [dict(n=0, sum_sq=0., sum_var=0.) for _ in counts]
    for start in range(0, len(truth), chunk_modes):
        end = min(start + chunk_modes, len(truth))
        block = np.array(draws[:, start:end])
        values = np.stack((block.real, block.imag), axis=-1)
        target = np.stack((truth[start:end].real, truth[start:end].imag), axis=-1)
        error = values.mean(axis=0) - target
        variance = values.var(axis=0, ddof=1)
        for b in np.unique(bands[start:end]):
            mask = bands[start:end] == b
            s = stats[int(b)]
            s['n'] += int(2 * mask.sum())
            s['sum_sq'] += float(np.sum(error[mask] ** 2))
            s['sum_var'] += float(np.sum(variance[mask]))
    rows = []
    for b, s in enumerate(stats):
        if s['n'] != 2 * counts[b] or s['n'] == 0:
            raise ValueError('Empty band or unexpected component count')
        rows.append(dict(sim_id=sim, model=model, k_min=float(edges[b]),
            k_max=float(edges[b+1]), n_modes=int(counts[b]), n_components=s['n'],
            component_rmse=float(np.sqrt(s['sum_sq']/s['n'])),
            mean_component_variance=float(s['sum_var']/s['n'])))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for model in MODELS:
        p.add_argument('--'+model.lower()+'-dir', type=Path, required=True)
    p.add_argument('--truth-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--sim-start', type=int, default=0)
    p.add_argument('--sim-end', type=int, default=9)
    p.add_argument('--grid-size', type=int, default=128)
    p.add_argument('--box-size', type=float, default=1000.)
    p.add_argument('--n-samples', type=int, default=100)
    p.add_argument('--k-edges', nargs='+', default=['0','.01','.02','.03','.05','.1','.2','.3','nyquist'])
    p.add_argument('--chunk-modes', type=int, default=4096)
    p.add_argument('--truth-eps', type=float, default=0.)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    n = args.grid_size
    if not 0 <= args.sim_start <= args.sim_end <= 9:
        p.error('Select Fiducial IDs within 0–9')
    if (n < 4 or n % 2 or not np.isfinite(args.box_size) or args.box_size <= 0
        or args.n_samples < 2 or args.chunk_modes < 1
        or not np.isfinite(args.truth_eps) or args.truth_eps < 0):
        p.error('Invalid numerical settings')
    nyq = np.pi*n/args.box_size
    try:
        edges = np.array([nyq if x.lower()=='nyquist' else float(x) for x in args.k_edges])
    except ValueError:
        p.error('Invalid k edges')
    if (len(edges)<2 or edges[0]!=0 or not np.isfinite(edges).all()
        or np.any(np.diff(edges)<=0) or not np.isclose(edges[-1],nyq,rtol=1e-12,atol=0)):
        p.error('Increasing k edges must start at zero and end at Nyquist')
    edges[-1] = nyq
    folders = {m:getattr(args,m.lower()+'_dir') for m in MODELS}
    ids = range(args.sim_start,args.sim_end+1)
    destination = args.out_dir/'fourier_band_per_observation.csv'
    if destination.exists() and not args.overwrite and not args.check_only:
        p.error('CSV exists; choose another output directory or use --overwrite')
    for sim in ids:
        path = args.truth_dir/('df_m_z=127_sim{}.npy'.format(sim))
        if not path.is_file():
            raise FileNotFoundError(path)
        for model,folder in folders.items():
            fields,_ = select_observation(folder,sim,n,args.n_samples)
            print('[OK] {} sim{}: {} reconstructions'.format(model,sim,len(fields)),flush=True)
            del fields
    if args.check_only:
        print('All observation blocks and truth paths are available. No CSV computed.')
        return
    modes,kvals = select_modes(n,args.box_size,nyq)
    bands = np.searchsorted(edges[1:],kvals,side='left')
    counts = np.bincount(bands,minlength=len(edges)-1)
    if np.any(counts==0):
        p.error('At least one k band is empty')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rows = []
    for sim in ids:
        raw = np.asarray(np.load(args.truth_dir/('df_m_z=127_sim{}.npy'.format(sim)),allow_pickle=False),dtype=np.float64)
        if raw.shape == (1,n,n,n):
            raw = raw[0]
        if raw.shape != (n,n,n) or not np.isfinite(raw).all():
            raise ValueError('Truth must be a finite cubic array')
        mean,sd = float(raw.mean()),float(raw.std(ddof=0))
        if sd<=0:
            raise ValueError('Truth must have positive standard deviation')
        truth = coefficients((raw-mean)/(sd+args.truth_eps),modes)
        del raw
        for model,folder in folders.items():
            fields,_ = select_observation(folder,sim,n,args.n_samples)
            with tempfile.TemporaryDirectory(prefix='fourier_tmp_',dir=str(args.out_dir)) as tmp:
                draws = np.memmap(Path(tmp)/'draws.dat',dtype=np.complex128,mode='w+',shape=(args.n_samples,len(modes)))
                try:
                    print('sim{} {}: temporary disk {:.2f} GiB'.format(sim,model,draws.nbytes/1024**3),flush=True)
                    for i in range(args.n_samples):
                        field = np.asarray(fields[i],dtype=np.float64)
                        if not np.isfinite(field).all():
                            raise ValueError('Nonfinite sample: {} sim{} index{}'.format(model,sim,i))
                        draws[i] = coefficients(field,modes)
                        if (i+1)%20==0 or i+1==args.n_samples:
                            print('FFT {}/{}'.format(i+1,args.n_samples),flush=True)
                    draws.flush()
                    rows.extend(summarize_draws(draws,truth,bands,counts,edges,args.chunk_modes,model,sim))
                finally:
                    del draws
            del fields
    # Publish a complete CSV only after all observations/models succeed.
    fd,temp = tempfile.mkstemp(prefix='fourier_csv_',suffix='.tmp',dir=str(args.out_dir))
    os.close(fd)
    try:
        write_csv(Path(temp),rows)
        os.replace(temp,destination)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    print('Saved:',destination,flush=True)
    print('Observations: {} | Models: 3 | Rows: {}'.format(len(ids),len(rows)))


if __name__ == '__main__':
    main()
