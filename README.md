# HaloFM: cosmological initial-condition reconstruction

Code accompanying **“Reconstructing the Early Universe from Sparse Tracers with Point-Cloud Flow Matching”**, by **Giti Doolabi and Geoffrey Fox**.

HaloFM uses conditional flow matching to reconstruct cosmological initial density fields from redshift-space halo catalogs. The paper compares a cloud-in-cell (CIC) grid baseline with learned per-halo MLP and GNN encoders coupled to a 3D U-Net. The released models operate on a 128³ grid in a 1,000 h⁻¹ Mpc box; evaluation is performed in standardized target space.

## Environment

Run all commands from the repository root. The environment targets **Linux x86_64**, **Python 3.8.20**, and **PyTorch 2.4.1 with CUDA 12.1**. GPU execution requires a compatible NVIDIA driver.

```bash
conda env create -f environment.yml
conda activate halofm
python -m pip check
```

`environment.yml` installs both Conda and pip dependencies, including `nbodykit`. `requirements.txt` records only the pip-managed packages; it is not a standalone substitute for the Conda environment. Do not install it again after creating the environment.

The final environment passed a fresh installation, dependency/import checks and a GPU calculation. Short training runs, one-observation sampling and spectral evaluation for CIC, MLP and GNN were checked in this environment using the repository entry points. The three preprocessing scripts reproduced the original sim1991 arrays and graph tensors exactly in the corresponding Pylians environment. Earlier one-epoch training checks were also completed. These are execution checks, not independent retraining to the paper's accuracy.

## Repository structure

```text
.
├── configs/          # CIC, MLP and GNN configurations
├── models/           # 3D U-Net, layers and halo encoders
├── preprocessing/   # IC fields, five-channel CIC grids and halo graphs
├── train/            # Training entry points for the three models
├── sample/           # Reconstruction sampling entry points
├── evaluation/       # Metrics, summary tables and statistical plots
├── figures/          # 2D reconstructions and signed/absolute error maps
├── results/
│   ├── tables/       # Numerical reference results and plotting inputs
│   └── figures/      # Reference PDF and PNG figures
├── environment.yml
└── requirements.txt
```

## Data and pretrained models

The simulations originate from [Quijote](https://quijote-simulations.readthedocs.io/). Raw simulations can be converted with the three scripts in `preprocessing/` (see below).

For the local example, place the following files in the repository:

```text
checkpoints/
├── cic/checkpoint_best.pth
├── mlp/checkpoint_best.pth
└── gnn/checkpoint_best.pth
example_data/sim1991/
├── halo_lh_5ch_1991.npy
├── halo_lh_5ch_1991.json
├── sim1991.pt
└── df_m_z=127_sim1991.npy
```

The lightweight source archive excludes these large files. Download locations are not yet specified; the example commands require the files above to be available locally. Additional position-only checkpoints, if retained, are outside the tested three-model example and require their matching model code and configurations.

Set `data.path` in each configuration to your local prepared-data directory. Expected layout:

```text
data/
├── quijote128_z127_train_1900.npy
├── Train_z127_128/                     # df_m_z=127_sim<ID>.npy
├── halo_graphs_mass_velocity_k8/       # sim<ID:04d>.pt
├── halo_LH_CIC_5ch/                    # halo_lh_5ch_<ID:04d>.npy
├── halo_LH_CIC_1ch_2000/               # Observation grid for 2D display
└── Fiducial_IC_128/                    # Fiducial truth fields
```

The graph inputs contain positions, log10 halo mass and three velocity components, with k=8 neighbors. Historical filenames containing `5feature` are retained; the graph attributes are one scalar plus three velocity components, with positions stored separately. CIC conditioning has five grid channels. Fiducial evaluations additionally require the corresponding sampled Fiducial reconstructions.

Training IDs are 0–1709, validation IDs 1710–1899, and held-out LH test IDs 1900–1999. The main LH evaluation uses 10 reconstructions per observation; Fiducial diagnostics use 100 reconstructions for each of IDs 0–9.

## Training and sampling

The released configurations default to **100 epochs**. This is a runnable default, not a statement that all published checkpoints were selected at epoch 100. Paper checkpoints were selected by lowest validation loss; exact reproduction requires their original training provenance and checkpoints. Batch size may need reducing to 1 on a 24 GB GPU.

```bash
HALOFM_CONFIG="$PWD/configs/mlp.json" WANDB_MODE=disabled \
  torchrun --standalone --nproc_per_node=1 train/train_mlp_5feature.py

HALOFM_CONFIG="$PWD/configs/gnn.json" WANDB_MODE=disabled \
  torchrun --standalone --nproc_per_node=1 train/train_gnn_5feature.py \
  --config configs/gnn.json --batch-size 1 --num-workers 0

HALOFM_CONFIG="$PWD/configs/cic_5ch.json" WANDB_MODE=disabled \
  torchrun --standalone --nproc_per_node=1 train/train_cic_5ch.py \
  --config configs/cic_5ch.json
```

MLP currently uses eight loader workers per process. `HALOFM_CONFIG` overrides the configuration path, including an explicit `--config`; set it deliberately for each run.

### Local example: all three models, sim1991

Run these commands sequentially after installing the environment and placing the files as above. Each model generates one reconstruction with 100 Euler steps:

```bash
HALOFM_CONFIG="$PWD/configs/mlp.json" \
python sample/sample_mlp_5feature.py \
  0 example_data/sim1991 outputs/example1991/mlp \
  checkpoints/mlp/checkpoint_best.pth euler 100 1991 1

HALOFM_CONFIG="$PWD/configs/gnn.json" \
python sample/sample_gnn_5feature.py \
  0 example_data/sim1991 outputs/example1991/gnn \
  checkpoints/gnn/checkpoint_best.pth euler 100 1991 1

HALOFM_CONFIG="$PWD/configs/cic_5ch.json" \
python sample/sample_cic_5ch.py \
  0 example_data/sim1991 outputs/example1991/cic \
  checkpoints/cic/checkpoint_best.pth euler 100 1991 1 \
  --config configs/cic_5ch.json

for model in mlp gnn cic; do
  python evaluation/evaluate_samplewise_spectra.py \
    "outputs/example1991/${model}" example_data/sim1991 \
    "outputs/example1991/${model}/evaluation" || break
done
```

In the samplers, `1900:1999 10` selects all 100 LH test observations with 10 reconstructions each, when the corresponding inputs are available. MLP/GNN samplers use positional arguments and do not implement `--help`.

The one-observation example checks the pipeline; it does **not** reproduce statistics across 100 observations. Independent draws and hardware differences may change sampled numerical results.

## Preprocessing

The scripts require Pylians 0.12, included in the environment. The examples below use sim1991; substitute your raw-data roots. Halo catalogs must follow `<halo_root>/<ID>/` in the format read by `readfof.FoF_catalog`.

```bash
# Five-channel CIC: count/mass overdensity and count-weighted mean velocities.
python preprocessing/generate_halo_grid_5feature.py \
  --input_dir /path/to/LatinHypercube_Halos \
  --output_dir data/halo_LH_CIC_5ch --sim_ids 1991 \
  --grid 128 --snapnum 4 --box_size 1000 --hubble 100 --redshift 0 \
  --mass_cut 1.32e13 --use_redshift_space --rsd_axis 2 \
  --vel_weight_mode count --count_as_overdensity --mass_as_overdensity \
  --vel_normalize --vel_scale 1000

# Mass/velocity graph: leave --Lbox unset for the tested Quijote unit conversion.
python preprocessing/generate_halo_graph_5feature.py \
  --sim_start 1991 --sim_end 1991 \
  --input_dir /path/to/LatinHypercube_Halos \
  --output_dir data/halo_graphs_mass_velocity_k8 \
  --snapnum 4 --mass_cut 1.32e13 --apply_rsd --axis 2 \
  --redshift 0 --boxsize_rsd 1000 --hubble 100 --k 8 --device cuda:0
```

For IC generation, the current script expects `<ic_root>/<ID>/ICs/ics.0.hdf5` and its remaining snapshot parts. If files are directly under `<raw_ic_root>/1991/`, a symbolic link supplies the expected layout without moving data:

```bash
mkdir -p outputs/raw_ic_layout/1991
ln -s /path/to/Quijote_ICs/1991 outputs/raw_ic_layout/1991/ICs

python preprocessing/generate_ic_density.py \
  --input_dir "$PWD/outputs/raw_ic_layout" \
  --output_dir data/Train_z127_128 --sim_ids 1991 \
  --grid 128 --redshift 127 --ptypes 1
```

IC generation uses CIC assignment without RSD and saves `density/mean(density)-1` as float32. `--redshift` labels the output filename; use actual z=127 IC snapshots. Missing snapshots are reported and skipped, so confirm the output file exists. For sim1991, the IC field, all five halo-grid channels, and graph positions/features/edges matched the paper's stored inputs exactly.

These scripts generate per-simulation inputs. The training scripts additionally expect `quijote128_z127_train_1900.npy`, ordered by simulation ID, as shown above. The release does not include a script for assembling that training array or a generator for the optional single-channel visualization grid.

## Reproducing figures and numerical results

Saved CSVs allow several plots to be regenerated without running inference:

```bash
python evaluation/plot_lh_paired_improvement.py \
  --csv results/tables/paired_metrics_LH100.csv --out-dir outputs/paired --seed 42

python evaluation/plot_lh100_halo_abundance.py \
  --csv results/tables/paired_metrics_LH100_with_halo_counts.csv \
  --out-dir outputs/halo_abundance --n-bootstrap 5000 --seed 42

python evaluation/plot_lh100_cosmology_dependence.py \
  --csv results/tables/paired_metrics_halos_cosmology.csv --out-dir outputs/cosmology

python evaluation/plot_fourier_error_spread_allk.py \
  --csv results/tables/fourier_band_per_observation.csv \
  --out-dir outputs/fourier_error --sim-start 0 --sim-end 9 \
  --grid-size 128 --box-size 1000 --x-max 0.5
```

| Result | Code | Required input |
|---|---|---|
| Samplewise spectral metrics | `evaluation/evaluate_samplewise_spectra.py` | Reconstructions, observation metadata and matching truth |
| Mean P(k), T(k), C(k) | `evaluation/plot_lh100_mean_spectra.py` | Per-observation spectral outputs for all three models |
| Paired LH improvements | `evaluation/create_lh_paired_metrics.py`, `evaluation/plot_lh_paired_improvement.py` | Three model summaries, then paired CSV |
| Halo abundance dependence | `evaluation/add_halo_counts_lh100.py`, `evaluation/plot_lh100_halo_abundance.py` | Paired CSV and halo graphs, then enriched CSV |
| Cosmology dependence | `evaluation/plot_lh100_cosmology_dependence.py` | Provided CSV with matched cosmological parameters |
| Fiducial voxel uncertainty/diversity | `evaluation/evaluate_posterior_fiducial_multi.py` | Three Fiducial sample folders, metadata and matching truth |
| Fourier error and spread | `evaluation/generate_fourier_error_csv.py`, `evaluation/plot_fourier_error_spread_allk.py` | Fiducial samples and truth, then generated CSV |
| Qualitative 2D comparison | `figures/plot_qualitative_3models.py` | Three sample folders with metadata, truth and halo observation grid |

These evaluation/plotting entry points provide `--help` for their full arguments. Fourier CSV generation was checked against all 240 rows of the original error/spread reference results. It keeps nonredundant modes with 0 < k < k_Nyquist, evaluates real and imaginary components separately, and uses sample variance with ddof=1.

The qualitative script selects simulations from each model's metadata and defaults to averaging 10 reconstructions and projecting the first eight cells along axis 2. `--error-mode both` writes signed and absolute projected errors in separate subfolders; the absolute error is computed **after** projection. Automatic zoom is not included. The supplied example maps use LH simulation 1994.

Reference outputs are in `results/tables/` and `results/figures/`. Plotting saved summaries reproduces their visualization; independently recomputing those summaries requires the original simulation inputs and sampled reconstructions. Cosmological parameter enrichment is provided as a CSV, rather than as a released data-preparation script. Voxel and Fourier marginal diagnostics do not establish full joint posterior calibration.

## Citation and contact

Please cite the accompanying paper when using this code or reference results. Contact: **Giti Doolabi**, [dye7jx@virginia.edu](mailto:dye7jx@virginia.edu).
