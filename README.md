# HaloFM

Code for **Reconstructing the Early Universe from Sparse Tracers with Point-Cloud Flow Matching**, Giti Doolabi and Geoffrey Fox.

This release contains the main CIC-, MLP-, and GNN-conditioned flow-matching models, their training and sampling scripts, and the tested spectral evaluation script. Preprocessing, position-only ablations, posterior diagnostics, and other plotting scripts are not included.

## Installation

Linux with an NVIDIA GPU and a compatible CUDA driver:

```bash
conda env create -f environment.yml
conda activate halofm
python -m pip check
```

The environment uses Python 3.8.20, PyTorch 2.4.1 with CUDA 12.1, and PyG 2.6.1. Alternatively install requirements.txt in a fresh Python 3.8.20 environment. W&B is not required when logging is disabled.

## Data and checkpoints

Simulation data and trained checkpoints are not bundled. Obtain Quijote data from https://quijote-simulations.readthedocs.io/ . This release requires already prepared inputs; raw-data preprocessing is outside this release. Public checkpoint download instructions are not yet provided.

Run all commands from the repository root. Configure data.path and model.workdir in the JSON files for your machine. The default layout is:

```text
data/
  quijote128_z127_train_1900.npy
  halo_graphs_mass_velocity_k8/
    sim0000.pt ... sim1899.pt
  halo_LH_CIC_5ch/
    halo_lh_5ch_0000.npy ... halo_lh_5ch_1899.npy
```

The IC stack must have shape (1900,128,128,128), with row i corresponding to simulation i. Graph dictionaries contain pos, x_scalar, x_vector, edge_index and periodic edge information. The main point-cloud models use four halo attributes: log10 mass and three velocity components. Positions are separate. The historical filename suffix `5feature` is retained for compatibility; it does not indicate five raw graph attributes. These models produce 16 learned conditioning channels, giving 17 U-Net inputs including the evolving field. CIC supplies five gridded channels (count, mass, three velocities), giving six U-Net inputs.

The supplied trainers use LH IDs 0–1709 for training and 1710–1899 for validation. Prepare the corresponding held-out inputs separately for test IDs 1900–1999. Ground-truth files for evaluation are named df_m_z=127_sim<ID>.npy (truth_sim<ID>.npy is also supported). Keep different simulation sets in separate folders.

## Training

All three main configs specify **100 epochs** and batch size 2 per GPU. This is the intended release setting, not a claim that all published checkpoints were trained for exactly 100 epochs. Select the best validation checkpoint. Actual convergence depends on the run.

For four allocated GPUs:

```bash
WANDB_MODE=disabled torchrun --standalone --nproc_per_node=4 train/train_mlp_5feature.py
WANDB_MODE=disabled torchrun --standalone --nproc_per_node=4 train/train_gnn_5feature.py --config configs/gnn.json --batch-size 2 --num-workers 0 --wandb-mode disabled
WANDB_MODE=disabled torchrun --standalone --nproc_per_node=4 train/train_cic_5ch.py --config configs/cic_5ch.json --wandb-mode disabled
```

Run these separately. Match nproc_per_node to allocated GPUs. Training requires CUDA; use torchrun even with one GPU. The one-epoch checks used batch size 1. MLP batch size 2 exceeded a 24GB GPU's memory; larger GPUs or smaller batches are needed. Multiple DDP GPUs do not pool their memory. MLP currently hardcodes eight loader workers per rank; allocate CPUs accordingly. GNN supports --num-workers; CIC uses training.num_workers.

For alternate config selection use HALOFM_CONFIG=/absolute/path/config.json. This environment variable takes precedence over the file passed to get_config, including explicit --config paths. Leave it unset for the commands above. Training outputs include best/latest checkpoints under model.workdir; inspect the printed output paths because naming differs across trainers.

## Sampling

Use a checkpoint matching the model and config. Replace CHECKPOINT_*.pth below with real paths. Prepare test inputs in the indicated folders first.

```bash
python sample/sample_mlp_5feature.py 0 data/halo_graphs_lh_test outputs/mlp CHECKPOINT_MLP.pth euler 100 1991 1
python sample/sample_gnn_5feature.py 0 data/halo_graphs_lh_test outputs/gnn CHECKPOINT_GNN.pth euler 100 1991 1
python sample/sample_cic_5ch.py 0 data/halo_cic_lh_test outputs/cic CHECKPOINT_CIC.pth euler 100 1991 1 --config configs/cic_5ch.json
```

Arguments specify output task ID, input folder, output folder, checkpoint, solver, steps, observation selector, and samples per observation. These examples generate one sample for observation 1991 with 100 Euler steps. Always provide explicit IDs to avoid historical dataset-name/default selection behavior. Graph filenames for explicit IDs must be zero-padded, e.g. sim1991.pt; CIC defaults to halo_lh_5ch_1991.npy.

For all 100 LH test observations and 10 samples each, replace `1991 1` with `1900:1999 10`. The range is inclusive. The full ensemble requires substantially more memory/storage than the one-observation check. Output files include posterior_bundle0.npz and observation IDs. Separate output directories prevent overwriting previous runs.

## Evaluation

```bash
python evaluation/evaluate_samplewise_spectra.py outputs/mlp data/ic_lh_test outputs/mlp/evaluation
```

Repeat with the CIC or GNN output directory. This entry point reads posterior_bundle0.npz, compares samples to matching truth files and writes spectra, plots and metric summaries. It reports C(k), P(k) and T(k) errors, and VRMSE. It evaluates whichever observations are present in the bundle, rather than automatically selecting 100 test observations.

Targets are standardized per simulation during training. The evaluator's default is normalized space with per-truth standardization of the ground truth; generated samples are already normalized. Spectral agreement in this space does not establish physical amplitude recovery. Across-observation standard deviations from one observation are not uncertainty estimates. With a single sample, saved posterior standard deviation is zero.

## Validation scope

User-provided Rivanna logs confirm checkpoint sampling and main spectral evaluation for all three main models on LH simulation 1991. Newly saved one-epoch checkpoints were also reloaded for sampling in the original environment. The user reports successful one-epoch training checks for all three models in the fresh halofm environment. The fresh environment passed imports, pip check and CUDA execution on an RTX 3090. These are execution checks, not full reproduction of all paper tables or posterior reliability results. The complete 100-epoch release configurations have not been retrained as part of these checks.

No pretrained weights, data preparation scripts, untested ablation scripts or generated test outputs are included. A source-code license has not yet been selected; the authors should confirm licensing and attribution before public release.
