# HaloFM: cosmological initial-condition reconstruction

Code accompanying **“Reconstructing the Early Universe from Sparse Tracers with Point-Cloud Flow Matching”**, by **Giti Doolabi and Geoffrey Fox**.

HaloFM uses conditional flow matching to reconstruct cosmological initial density fields from redshift-space halo catalogs. The paper compares a cloud-in-cell (CIC) grid baseline with learned per-halo MLP and GNN encoders coupled to a 3D U-Net. The released models operate on a 128³ grid in a 1,000 h⁻¹ Mpc box; evaluation is performed in standardized target space.



## Environment

Requires Linux x86_64 and a compatible NVIDIA driver.
The environment uses Python 3.8.20 and PyTorch 2.4.1 (CUDA 12.1).

```bash
conda env create -f environment.yml
conda activate halofm
```

All dependencies are included. `requirements.txt` is for reference only.



## Repository structure

```text
.
├── checkpoints/      # Model checkpoints for each conditioning variant
├── configs/          # Configuration files for CIC, MLP, and GNN models
├── models/           # 3D U-Net, layers, and halo encoders
├── preprocessing/    # Scripts for preparing IC fields, five-channel CIC grids, and halo graphs
├── train/            # Training scripts for CIC, MLP, and GNN models
├── sample/           # Scripts for sampling reconstructions
├── evaluation/       # Scripts for computing metrics and generating summary tables and plots
├── figures/          # Scripts for plotting 2D reconstructions and signed and absolute error maps
├── results/
│   ├── tables/       # Numerical reference results and data used to generate plots
│   └── figures/      # Reference figures in PDF and PNG formats
├── environment.yml
└── requirements.txt
```


## Downloading pretrained checkpoints

Pretrained checkpoints are stored using Git LFS.
Install Git LFS, then run the following commands inside the cloned repository:

```bash
git lfs install
git lfs pull
```

Use Git LFS to obtain the actual model weights. Depending on the repository's
archive settings, a downloaded ZIP may contain small LFS pointer files
instead of the checkpoint contents.

### Pretrained checkpoints

The following checkpoints correspond to the conditioning variants
in the component ablation study (Table 4).

| Method | Halo information | Checkpoint |
|---|---|---|
| CIC–CFM | Positions, mass and velocity | `checkpoints/checkpoint_cic_5ch.pth` |
| CIC–CFM (Fair16) | Positions, mass and velocity | `checkpoints/checkpoint_cic_fair16.pth` |
| CIC–CFM | Positions and mass | `checkpoints/checkpoint_cic_massonly.pth` |
| CIC–CFM | Positions only | `checkpoints/checkpoint_cic_1ch.pth` |
| MLP–CFM | Positions, mass and velocity | `checkpoints/checkpoint_mlp_5feature.pth` |
| MLP–CFM | Positions and mass | `checkpoints/checkpoint_mlp_massonly.pth` |
| MLP–CFM | Positions only | `checkpoints/checkpoint_mlp_1feature.pth` |
| GNN–CFM | Positions, mass and velocity | `checkpoints/checkpoint_gnn_5feature.pth` |
| GNN–CFM | Positions and mass | `checkpoints/checkpoint_gnn_massonly.pth` |
| GNN–CFM | Positions only | `checkpoints/checkpoint_gnn_1feature.pth` |



## Dataset

We use [Quijote](https://quijote-simulations.readthedocs.io/) simulations
to reconstruct initial density fields at z=127 from redshift-space halo
catalogs at z=0. All fields use a 128³ grid in a 1000 h⁻¹ Mpc box. The scripts in `preprocessing/` generate CIC halo grids,
halo graphs shared by MLP/GNN, and initial density fields.
Halos are selected with mass ≥ 1.32 × 10¹³ h⁻¹ M☉ and shifted
to redshift space along axis 2. IC fields use CIC assignment
on a 128³ grid without RSD.

| Simulation set | Training | Validation | Test |
|---|---:|---:|---:|
| Latin Hypercube (LH) | 1,710 | 190 | 100 |
| Big Sobol Sequence (BSQ) | — | — | 10 |
| Fiducial | — | — | 10 |

LH simulation IDs are 0–1709 for training, 1710–1899 for validation,
and 1900–1999 for testing. The same split is used for all three models.

| Model | Halo representation |
|---|---|
| CIC–CFM | Five grid channels: count and mass overdensity, and three mean velocity components |
| MLP–CFM | Per-halo log mass and three velocity components, with positions used for grid deposition |
| GNN–CFM | The same halo features, with a periodic k-nearest-neighbor graph (k=8) |


### Preprocessing settings

Both representations use halos with mass
M ≥ 1.32 × 10¹³ h⁻¹ M☉ and redshift-space positions along axis 2
at z=0, in a 1000 h⁻¹ Mpc periodic box.

For halo graphs (`preprocessing/generate_halo_graph_5feature.py`),
specify:
`--mass_cut 1.32e13 --apply_rsd --axis 2 --k 8`.
An explicit `--mass_cut` overrides the particle-count selection
controlled by `--min_len`. Node attributes are log10 halo mass
in h⁻¹ M☉ and the three GroupVel components. Graph edges use
periodic minimum-image geometry.

For five-channel CIC grids
(`preprocessing/generate_halo_grid_5feature.py`), specify:
`--mass_cut 1.32e13 --use_redshift_space --rsd_axis 2 --grid 128
--count_as_overdensity --mass_as_overdensity
--vel_weight_mode count --vel_normalize --vel_scale 1000`.

The CIC channels are count overdensity, mass overdensity, and
three count-weighted mean velocity components divided by
1000 km s⁻¹. Empty-cell velocities are set to zero.
Graph velocity attributes retain the GroupVel values without
this CIC velocity scaling.

Redshift-space conversion is disabled by default in both
preprocessing scripts and must be enabled explicitly.
## Training and sampling

The halo encoder and 3D U-Net are trained jointly using conditional
flow matching, with CIC, per-halo MLP, or GNN conditioning.
Training settings are defined in `configs/`, and training scripts
are provided in `train/`. Models are selected by lowest validation loss.

```bash
HALOFM_CONFIG="/path/to/config.json" WANDB_MODE=disabled \
torchrun --standalone --nproc_per_node=<NUM_GPUS> \
  train/<training_script>.py
```

Sampling generates initial density fields from Gaussian noise
conditioned on a halo catalog, using Euler integration with
100 steps. Sampling scripts are provided in `sample/`.

```bash
HALOFM_CONFIG="/path/to/config.json" \
python sample/<sampling_script>.py \
  <TASK_ID> <INPUT_DIR> <OUTPUT_DIR> <CHECKPOINT_PATH> \
  euler <STEPS> <SIM_IDS> <SAMPLES_PER_OBSERVATION>
```


## Evaluation and paper results

The following scripts compute reconstruction metrics, evaluate predictive
uncertainty, and generate figures. Reference tables and figures are stored
in `results/`. Additional diagnostic scripts are also provided; not all
diagnostics are included in the manuscript.

### Running evaluation scripts

Run evaluation scripts directly from the repository root,
with the project dependencies installed. All scripts support `--help`:

```bash
python evaluation/<script_name>.py --help
```

Most scripts use named arguments. The samplewise spectral
evaluator retains its positional interface:

```bash
python evaluation/evaluate_samplewise_spectra.py \
  <sampling_dir> <truth_dir> [output_dir]
```

If `output_dir` is omitted, results are saved to
`<sampling_dir>/evaluation_samplewise`.

`evaluate_lh_posterior_mean.py`, `evaluate_lh_fourier_wedges.py`,
and `evaluate_lh_ranks_crps.py` import a sibling module.
Run them directly using `python evaluation/<script_name>.py`
rather than `python -m evaluation.<script_name>`.

Relative input and output paths are resolved from the current
working directory.

### Evaluation scripts

| Result or diagnostic | Code | Required input |
|---|---|---|
| Samplewise spectral metrics | `evaluation/evaluate_samplewise_spectra.py` | Reconstructions, metadata and truth |
| Mean P(k), T(k), C(k) | `evaluation/plot_lh100_mean_spectra.py` | Spectral outputs for all three models |
| Mean cross-correlation comparison | `evaluation/plot_lh100_mean_ck.py` | Model spectral evaluation outputs |
| Paired LH improvements and bootstrap confidence intervals | `evaluation/create_lh_paired_metrics.py`, `evaluation/plot_lh_paired_improvement.py` | Model evaluation summaries, then paired CSV |
| Halo abundance dependence | `evaluation/add_halo_counts_lh100.py`, `evaluation/plot_lh100_halo_abundance.py` | Paired CSV and halo graphs |
| Cosmology dependence | `evaluation/plot_lh100_cosmology_dependence.py` | Paired metrics with cosmological parameters |
| Posterior-mean reconstruction accuracy | `evaluation/evaluate_lh_posterior_mean.py` | Conditional reconstruction ensembles, metadata and truth |
| Parallel and transverse Fourier metrics | `evaluation/evaluate_lh_fourier_wedges.py` | Reconstructions, metadata and truth |
| Fiducial voxel uncertainty and diversity | `evaluation/evaluate_posterior_fiducial_multi.py` | Fiducial reconstruction ensembles, metadata and truth |
| Finite-sample calibration references | `evaluation/update_fiducial_reference_table.py` | Fiducial calibration summaries |
| Fiducial Fourier uncertainty diagnostics | `evaluation/evaluate_fourier_fiducial_multi.py` | Fiducial reconstruction ensembles, metadata and truth |
| Fourier error and spread | `evaluation/generate_fourier_error_csv.py`, `evaluation/plot_fourier_error_spread_allk.py` | Fiducial reconstructions and truth, then CSV |
| Qualitative 2D comparison | `figures/plot_qualitative_3models.py` | Reconstructions, metadata, truth and halo grid |



## Acknowledgments

This research was supported by the National Science Foundation
under Award No. 2346173. Computational resources were provided
by University of Virginia Research Computing.

<p>
  <img src="logo/nsf-logo.png" alt="National Science Foundation" height="80">
  &nbsp;&nbsp;
  <img src="logo/uva-logo.png" alt="University of Virginia" height="80">
</p>
