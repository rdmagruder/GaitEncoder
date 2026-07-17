# GaitEncoder

**A foundation model of gait kinematics for diverse clinical applications and pathologies.**

GaitEncoder is a generative foundation model that distills full-body walking kinematics
(32 joints over 24 stride-normalized time points) into a 16-dimensional latent representation.
It is a weakly-supervised variational autoencoder (VAE) — the latent space is guided by gait speed
rather than diagnostic labels — trained on an aggregated dataset of **657 individuals (ages 8–86)
spanning seven movement-related pathologies** from eight studies and both marker-based and
smartphone (OpenCap) motion capture. From this compact latent space, the model supports a range of
downstream clinical tasks and an interpretable scalar impairment score, generalizing to pathologies
and capture modalities both seen and unseen during training.

## Preprint

> **GaitEncoder: A Foundation Model of Gait Kinematics for Diverse Clinical Applications and Pathologies.**
> R. Daniel Magruder, Selim Gilon, Antoine Falisse, Scott D. Uhlrich. *medRxiv* (2026).
>
> **Read it here: https://www.medrxiv.org/content/10.64898/2026.07.07.26357479v1**

## Interactive project page

An interactive, generative rendering of gait from the latent space is hosted here:

**https://huggingface.co/spaces/rdmagruder/gaitencoderprojectpage**

Start there for a visual, hands-on intuition of what the model represents before diving into the code.

## What the model does

Each stride is encoded into a 16-dimensional latent vector, which supports:

- **Reconstruction** of whole-body gait kinematics (all joint angles + pelvis translations over a
  normalized gait cycle; mean absolute error ≈ 3.5° across joints).
- **A holistic impairment score — the Deviation from Mean Unimpaired (DMU).** DMU is a scalar
  computed as the (normalized) Mahalanobis distance of a person's latent representation from a
  high-performing unimpaired reference cohort; higher values indicate greater deviation from typical
  unimpaired gait. It extends the idea behind the Gait Deviation Index to whole-body kinematics with a
  nonlinear model.

The latent representation and DMU are demonstrated in the paper across **four downstream clinical
tasks**, used zero-shot, after fine-tuning, or as a low-dimensional input to a small task-specific
model:

1. **Classifying unseen neuromuscular disorders** (myotonic dystrophy, FSHD) from controls.
2. **Predicting Parkinson's disease severity** (UPDRS-II / UPDRS-III) — a condition held out of training.
3. **Tracking subacute post-stroke recovery** via the longitudinal DMU trajectory.
4. **Generating patient-specific post-surgical kinematics** after total hip arthroplasty, using the
   decoder together with a small surgical-effect predictor.

---

## The final model

This is the **final GaitEncoder model trained on all participants (n=657, seven pathologies)** — the
version the paper recommends for future applications and that powers the automatically-computed DMU on
the [OpenCap](https://www.opencap.ai/) platform. The model and everything needed to reproduce its
figures live in three scripts and the `saved_models_final/` folder. These are the files to read first.

| Script | What it does |
| --- | --- |
| **`train_final_model.py`** | Trains the final VAE on **all** datasets (no held-out split, fixed number of epochs), then saves the model, normalization stats, and the healthy DMU reference. Also produces the DMU distribution KDE, the OpenCap stroke longitudinal DMU trajectory, and the 5-fold condition/neuromuscular classifiers. Run with `--skip-train` to reload the saved model instead of retraining. |
| **`evaluate_final_model.py`** | Loads the trained final VAE and reports per-participant reconstruction error (MAE, translations in cm and joint angles in degrees) summarized across the All / Unimpaired / Impaired cohorts. Results are printed and written to `saved_models_final/reconstruction_error_summary.xlsx`. (Paper: final-model MAE ≈ 2.9° joints, 2.2 cm translations.) |
| **`umap_svm_4class_final_model.py`** | Loads the trained final VAE, builds per-patient averaged latents for Control / Stroke / Parkinson's (OFF) / hip-OA (pre-THR), and produces a 3D UMAP plus a 5-fold SVM classifier. This is the paper's clinical-meaningfulness check on the final latent space (4-class balanced accuracy = 84.8%, chance = 25%). |

Typical order of operations:

```bash
# 1. Train (or retrain) the final model and generate reference artifacts
python train_final_model.py

# ...or reuse the checkpoint already in saved_models_final/
python train_final_model.py --skip-train

# 2. Report reconstruction accuracy per participant/cohort
python evaluate_final_model.py

# 3. 3D UMAP + 4-class SVM on the final latents
python umap_svm_4class_final_model.py
```

### Saved artifacts (`saved_models_final/`)

- `vae_final.pth` — trained final VAE weights
- `mean_final.npy` / `std_final.npy` — input normalization used by the model
- `healthy_mean_mu.npy`, `healthy_cov_matrix.npy`, `healthy_mu_values.npy` — the healthy latent
  reference cloud used to compute DMU
- classifier prediction CSVs, confusion-matrix / UMAP / DMU SVGs, and the reconstruction-error summary

The paper also makes **multiple versions of the model** available: the base model used for the
held-out evaluations (trained on a four-pathology subset, `Final_model_VAE/`), the final all-data
model (`saved_models_final/`), and versions fine-tuned for FSHD and for myotonic dystrophy
(`models/neuromuscular/`). See the model table below.

---

## `test.py` — the research/analysis script

`test.py` is the original exploratory research script. It is **how the model was developed,
trained, and evaluated across the full range of analyses** in the project, and it implements the
four downstream clinical tasks from the paper: neuromuscular-disease classification, Parkinson's
severity regression, post-stroke recovery tracking (DMU trajectory), and the total-hip-arthroplasty
surgical-effect prediction, along with the DMU experiments and kinematic reconstructions.
The training block is intentionally **commented out** — the script is meant to be run section by
section (it is organized with `# %%` cells) to reproduce individual analyses against saved models.

Think of `test.py` as the lab notebook, and the `*_final_model.py` scripts above as the cleaned,
reproducible pipeline distilled from it for the final, all-data model.

---

## Repository layout

### Core library (`utils/`)

The utility modules live in the `utils/` folder. The runnable scripts add this folder to
`sys.path` at startup (a two-line bootstrap at the top of each), so the flat imports
(`import utilsModels`, `from utilsTraining import ...`) work when a script is run from the
repository root — no package installation required. If you add your own scripts, either copy that
bootstrap or mark `utils/` as a Sources Root in your IDE.

| Module | Responsibility |
| --- | --- |
| `utils/utilsModels.py` | Model definitions: the `VariationalAutoEncoder` (encoder/decoder, optional gait-speed regressor head) and small classifier heads. |
| `utils/utilsTraining.py` | Training loop, latent extraction, the healthy reference cloud, and the DMU (`get_normalized_mahalanobis_distance`) computation. |
| `utils/utilsUniversalDatasets.py` | Dataset classes and loaders (`makeDataset*`, normalization with subtalar override, custom collate). |
| `utils/utilsIO.py` | Low-level helpers, including OpenSim `.mot`/`.sto` storage writers and stride utilities (formerly `utils.py`). |
| `utils/utilsNeuroMuscular.py` | Neuromuscular (FSHD / myotonic dystrophy) analyses and classifiers. |
| `utils/utilsParkinsonsDisease.py` | Parkinson's disease analyses (UPDRS, ON/OFF medication, LOSO regressions). |
| `utils/utilsSurgery.py` | Surgical-effect analyses in latent space (e.g. hip-OA / THR). |
| `utils/utilsGDI.py` | Gait Deviation Index utilities. |
| `ASB_plotting.py` | Figure/plotting helpers for combined kinematic and UPDRS figures (kept at the repo root). |

### Models (`models/`, `Final_model_VAE/`, `saved_models_final/`)

| Location | Contents |
| --- | --- |
| `saved_models_final/` | The **final all-data model (n=657, seven pathologies)** and its artifacts (`vae_final.pth`, normalization, DMU reference, classifier/figure outputs). Recommended for future use; powers the OpenCap DMU. |
| `Final_model_VAE/` | The **base VAE used for the paper's held-out evaluations** (trained on the four-pathology subset, `vae_model_mu16.pth`, `mean_v01.npy`, `std_v01.npy`), loaded by the analysis scripts, plus bundled neuromuscular fold checkpoints. |
| `models/neuromuscular/` | GaitEncoder **fine-tuned for FSHD and for myotonic dystrophy** (`NM_finetune_Healthy_*` FINAL + LOSO folds), used for the neuromuscular classification task. |
| `models/legacy/` | Older, unreferenced checkpoints kept for provenance (`vae.pt`). |

### `archive/` — retired development code

Older Weights & Biases sweeps, model-comparison scripts, and one-off testing/plotting utilities
that predate the final pipeline are kept in `archive/` for reference (e.g. `runGS_VAE.py`,
`runClassifiers.py`, `compareModels.py`, `compareGS_Models.py`, `testWandB*.py`, `testGDI.py`,
`donuts.py`, `testing_gVAE.ipynb`, and their exclusive helpers `utilsWandB.py`, `utilsDatasets.py`,
`utilsClassifiers.py`). Nothing in the active pipeline imports these; some expect to be run from the
repository root.

---

## Data

The model is trained on eight harmonized gait datasets (n=657, seven pathologies), all processed to
the Rajagopal musculoskeletal model. Each stride is time-normalized to 24 timepoints across 32
channels (`time`, pelvis translations/rotations, bilateral hip/knee/ankle/subtalar, lumbar, and arms).
The processed kinematics used for training and evaluation are publicly available on SimTK:
**https://simtk.org/projects/gaitencoderdata**

Locally, the scripts expect the datasets under a `CleanedStrides` root (see the `DATA_ROOT` path near
the top of `train_final_model.py`); point `DATA_ROOT` (and the dataset paths in `test.py`) at your
copy. Because the raw and derived datasets are not redistributed inside this repository, most
validation, personal, and exploratory outputs are intentionally **left untracked** in the working
tree — only the curated set of scripts and model artifacts is committed.

---

## Environment

Python 3.10+ with, at minimum:

```
torch
numpy
pandas
scipy
scikit-learn
umap-learn
matplotlib
seaborn
statsmodels
joblib
openpyxl
```

A CUDA-capable GPU is used automatically if available; everything falls back to CPU otherwise.

---

## Links & citation

- **Preprint:** https://www.medrxiv.org/content/10.64898/2026.07.07.26357479v1
- **Interactive project page:** https://huggingface.co/spaces/rdmagruder/gaitencoderprojectpage
- **Dataset (SimTK):** https://simtk.org/projects/gaitencoderdata
- **OpenCap platform (automated DMU):** https://www.opencap.ai/ · [opencap-processing](https://github.com/opencap-org/opencap-processing)

If you use GaitEncoder in your work, please cite:

```
Magruder RD, Gilon S, Falisse A, Uhlrich SD.
GaitEncoder: A Foundation Model of Gait Kinematics for Diverse Clinical Applications and Pathologies.
medRxiv (2026). https://www.medrxiv.org/content/10.64898/2026.07.07.26357479v1
```

Released under CC BY-NC 4.0 (see the preprint for details).
