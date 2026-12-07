# Kidney cancer slicing simulation

This repository evaluates how the number of evenly spaced histopathology slices affects estimation of percent residual viable tumour (%RVT) and pathological response category in kidney tumours. Simulations use voxelized reconstructions of 322 real CT-segmented kidney tumours and compare scattered, multi-focal, and compact patterns of residual viable tumour.

The central simulation entry point is [`run_sims_real_tumour.sh`](run_sims_real_tumour.sh). It runs the experiment matrix through [`slice_position_simulation_ppln_real_tumour.py`](slice_position_simulation_ppln_real_tumour.py). The two `simulation_results_processing_ppln_real_uniform_*.ipynb` notebooks listed below are downstream result-summary and presentation notebooks.

## Method overview

For a set of sampled tumour slices, %RVT is estimated as

```text
       sum of viable area across all sampled slices
%RVT = --------------------------------------------- × 100
        sum of total area across all sampled slices
```

Because %RVT is relative to tumour size, using a fixed number of evenly spaced slices keeps sampling density approximately comparable across tumours of different sizes. A fixed absolute spacing would instead sample a larger proportion of a large tumour than a small tumour and could give different levels of accuracy and representativeness.

The simulation proceeds as follows:

1. Reconstruct irregular 3D tumour volumes from CT segmentation masks for 322 real kidney tumours.
2. Voxelize each tumour so its longest CT axis contains either 50 voxels (the main analysis) or 100 voxels (the resolution sensitivity analysis).
3. Draw the true viable fraction uniformly between 0 and 1 and grow viable tissue from a random seed voxel.
4. Repeat each compactness scenario 20 times per tumour with matched random seeds, giving 6,440 tumour-shape, viable-pattern, and true-%RVT combinations per scenario.
5. Estimate %RVT from 1, 3, 5, 10, and 20 evenly spaced slices along the longest axis.
6. Compare estimated and true %RVT values and their derived response categories.

The three viable-tissue patterns are controlled by focal growth and `cluster_strength`:

| Pattern | Simulation arguments | Interpretation |
| --- | --- | --- |
| Scattered | `--no-focal` | Unweighted growth and seeding, representing isolated cells or small loose groups |
| Multi-focal | `--focal --cluster_strength 0.2` | Moderately clustered viable regions |
| Compact volume | `--focal --cluster_strength 1` | A single viable mass |

## Repository workflow

```text
CT-derived voxelized tumour CSVs
              │
              ▼
run_sims_real_tumour.sh
              │
              ▼
slice_position_simulation_ppln_real_tumour.py
              │
              ▼
        outputs/*.csv
              │
              ├── simulation_results_processing_ppln_real_uniform_compactness_effect.ipynb
              └── simulation_results_processing_ppln_real_uniform_recall_precision.ipynb
                              │
                              ▼
                     figures and summary tables
```

## Requirements and environment setup

The supplied environment targets Python 3.10 and includes NumPy, pandas, Matplotlib, seaborn, scikit-learn, Plotly, SimpleITK, nibabel, scikit-image, Open3D, and statsmodels. A conda installation is required.

Create the environment from the repository root:

```bash
cd env_spec
bash create_env.sh env_kidney_tumour
cd ..
```

The name `env_kidney_tumour` is used because that is the environment activated by the central run script. Register it as a Jupyter kernel if needed:

```bash
conda activate env_kidney_tumour
python -m ipykernel install --user --name env_kidney_tumour
```

## Input data

The simulation expects one CSV per voxelized tumour in each directory:

```text
real_tumour_vol/
├── tumour_voxelized_scaleless_dfs_maxdim50/
│   ├── <tumour_id>.csv
│   └── ...
└── tumour_voxelized_scaleless_dfs_maxdim100/
    ├── <tumour_id>.csv
    └── ...
```

These data are not tracked by Git (only `real_tumour_vol/.gitignore` is included), so they must be staged locally. Run commands from the repository root because input and output paths are relative to it.

## Run the simulations

Ensure the output directory exists (it is represented in Git by `outputs/.gitignore`) and run:

```bash
bash run_sims_real_tumour.sh
```

The script launches two resolutions in parallel within each compactness condition. In total it runs six experiments:

| Longest-axis resolution | Scattered | Multi-focal (`0.2`) | Compact (`1`) |
| --- | ---: | ---: | ---: |
| 50 voxels | yes | yes | yes |
| 100 voxels | yes | yes | yes |

Standard output and errors are redirected to `outputs/log_*.log`. Results are written to files such as:

```text
outputs/df_sim_results_voxel_6440_samples_uniform_real_maxdim50.csv
outputs/df_sim_results_voxel_6440_samples_uniform_real_focal_maxdim50_clst0dot2.csv
outputs/df_sim_results_voxel_6440_samples_uniform_real_focal_maxdim50_clst1.csv
```

Equivalent files are produced for `maxdim100`. Each result row records the tumour ID, random seed, true viable fraction (`truth`), slice-based estimate (`pred`), and number of sampled slices (`n_slices`). Each simulated viable volume contributes five rows, one for each slice count.

For a smaller or custom run, invoke the Python program directly. For example:

```bash
conda activate env_kidney_tumour
python slice_position_simulation_ppln_real_tumour.py \
  --max_dim 50 \
  --n_growth_per_tumour 1 \
  --no-focal \
  --display_pbar
```

Use `--focal --cluster_strength <value>` for focal growth. The central shell workflow uses 20 growth simulations per tumour and a uniform true-%RVT distribution.

## Summarize and present the results

After all expected CSV files have been generated, run these notebooks from the repository root with the `env_kidney_tumour` kernel:

- [`simulation_results_processing_ppln_real_uniform_compactness_effect.ipynb`](simulation_results_processing_ppln_real_uniform_compactness_effect.ipynb) compares estimation error across scattered, multi-focal, and compact viable-tissue patterns and voxel resolutions.
- [`simulation_results_processing_ppln_real_uniform_recall_precision.ipynb`](simulation_results_processing_ppln_real_uniform_recall_precision.ipynb) summarizes pathological-response category recall and precision for different numbers of slices and population assumptions.

The notebooks read `outputs/df_sim_results_*.csv` files and write presentation figures and summary CSVs under `figures/`.

## Response categories, recall, and precision

The main pathological response categories are:

| Category | True viable fraction |
| --- | --- |
| pCR | 0 |
| near pCR | >0 to 10% |
| pPR | >10% to 50% |
| pNR | >50% to 100% |

For true category `k` and predicted category `i`, the simulations estimate `P(predicted category = i | true category = k)`. When `i = k`, this is per-category recall: given a tumour's true category, how often is that category recovered by the sampling approach?

Per-category precision answers the reverse question: given a predicted category, how likely is it to be correct? For category `k` and the complete set of mutually exclusive categories `C`:

```text
                                  P(pred = k | true = k) P(true = k)
P(true = k | pred = k) = ------------------------------------------------------
                            Σ P(pred = k | true = i) P(true = i)
                           i∈C
```

Precision therefore depends on the category distribution in the target population. The analysis considers four piecewise-uniform population scenarios:

| Population | pCR | near pCR | pPR | pNR |
| --- | ---: | ---: | ---: | ---: |
| Optimistic | 50.0% | 25.0% | 12.5% | 12.5% |
| Pessimistic | 12.5% | 12.5% | 25.0% | 50.0% |
| Polarized | 39.7% | 11.1% | 14.3% | 34.9% |
| Moderate | 11.1% | 39.7% | 34.9% | 14.3% |

Results are summarized for pCR, near pCR, pPR, and pNR, as well as for %RVT grouped into 10-percentage-point categories.
