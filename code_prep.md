## Code preparation plan for releasing fast fMRI analysis and preprocessing code

This document consolidates all code needed to reproduce the paper’s analyses from the released BIDS datasets, while pruning exploratory and redundant content. It merges code currently spread across:
- The BIDS trees: `initial_experiment_BIDS/code` and `main_experiment_BIDS/code`
- The monorepo: `/home/jroth/fast_fMRI`

Outcome: a single public repository (e.g., `fast-fmri-analysis`) that contains preprocessing (optional), single-trial estimation (LSS), ROI/localizer, decoding, RSA/encoding, simulations, and plotting notebooks tied to the released derivatives. Dataset `code/` folders will be replaced with a small README linking to this repo.

### Goals
- Keep only code required to regenerate paper results from the released derivatives (no heavy pipelines mandatory); include preprocessing as optional.
- Use clear CLI scripts with paths configured via environment variables and/or CLI arguments.
- Use `pathlib` for paths, `joblib` for parallelism, and `tqdm` for progress.

## 1) Target repository layout

```
fast-fmri-analysis/
  README.md
  LICENSE
  CITATION.cff
  environment.yml  # or requirements.txt
  pyproject.toml    # or setup.py; package name: fastfmri
  src/fastfmri/
    __init__.py
    constants.py
    utils.py
    design.py
    design_efficiency.py
    simulation.py
    glm.py
    glm_oli.py
    glm_oli_v2.py
    preprocess.py            # optional
    decoding.py
    evaluate.py
    visualize.py
    floc.py
    data.py
    resources/               # minimal required resources only
  scripts/
    preprocessing/
      basic_preproc.py      # wraps basic_preproc_v2 (optional)
    analysis/
      compute_lss_betas.py
      run_localizer.py
      run_rsa_searchlight.py
      decoding_category.py
      decoding_pairwise.py
      encode_animacy.py
    plotting/
      figure_noiseceilings.ipynb
      figure_decoding.ipynb
      figure_rsa.ipynb
      figure_encoding.ipynb
      helpers.py
  configs/
    paths.example.yaml      # example with FASTFMRI_* env expansion
  tests/                    # optional unit/smoke tests
  data/
    metadata/
      objectProperties_mean.tsv  # from main experiment code
```

## 2) What to keep (and from where)

Keep these components and migrate them into the structure above. When migrating, harmonize imports to `from fastfmri import ...` and ensure path usage is via `pathlib.Path`.

### 2.1 From `/home/jroth/fast_fMRI/src` (core library)
- Keep: `constants.py`, `data.py`, `decoding.py`, `design.py`, `design_efficiency.py`, `evaluate.py`, `experiments.py` (if used), `floc.py`, `glm.py`, `glm_oli.py`, `glm_oli_v2.py`, `preprocess.py` (optional), `simulation.py`, `stats.py`, `utils.py`, `visualize.py`, and necessary `resources/`.
- Rationale: These are the reusable primitives used across analyses.

### 2.2 From `/home/jroth/fast_fMRI/experiments/analysis`
- Keep minimal, non-duplicative scripts:
  - `single_trial_betas/` (LSS estimation) – map into `scripts/analysis/compute_lss_betas.py` and supporting functions in `src/fastfmri/glm_oli*.py`.
  - `localizer/` – map into `scripts/analysis/run_localizer.py` (NiLearn contrasts, ROI masks/zmaps).
  - `decoding/` – map into `scripts/analysis/decoding_category.py` and `decoding_pairwise.py` (SVC-based 4-way and pairwise decoding).
  - `glmsingle/` (optional; paper notes it was tested but not used). Move to `extras/` or document as optional.
- Discard or move to `extras/`: `archive/` and any exploratory code not referenced by the paper notebooks.

### 2.3 From `/home/jroth/fast_fMRI/experiments/evaluation`
- Keep submodules used by plotting (noise ceilings, RSA, pairwise classification summaries). Consolidate into functions under `src/fastfmri/evaluate.py` and/or `scripts/analysis/*` entry points.
- Prune evaluation tasks not used in the paper figures.

### 2.4 From `/home/jroth/fast_fMRI/experiments/preprocessing`
- Keep only what’s necessary to produce `basic_preproc_v2` outputs (mask + optional T1w-space preproc BOLD). Map to `scripts/preprocessing/basic_preproc.py`. Keep `stimulus_timeseries/` helpers if used by GLM generation.
- Discard: `compare_preprocs/`, `snr/`, `temporal_smoothing/`, `run_ICA_aroma.py`, `execute_nordic.py` unless used in the final pipeline.

### 2.5 From `/home/jroth/fast_fMRI/experiments/simulations`
- Keep `simulate_bold.py`, `simulate_bold_parallel.py`, and any helpers to reproduce Fig. 2 (design efficiency). Move to `src/fastfmri/simulation.py` plus `scripts` or notebooks under `scripts/plotting/`.
- Keep `README.md`; move figures/outputs to repo `scripts/plotting/` or `results/` as appropriate.

### 2.6 From BIDS dataset code trees
- `initial_experiment_BIDS/code/analysis/*` and `main_experiment_BIDS/code/analysis/*`:
  - Migrate: 
    - `single_trial_estimates/*` → `scripts/analysis/compute_lss_betas.py`
    - `localizer/*` → `scripts/analysis/run_localizer.py`
    - `decoding/*` → `scripts/analysis/decoding_category.py`, `decoding_pairwise.py`
    - `spose_correlation/*` → `scripts/analysis/run_rsa_searchlight.py`
    - `animacy_encoding/encode_single_trial_responses.py` → `scripts/analysis/encode_animacy.py`; move `objectProperties_mean.tsv` to `data/metadata/`.
- `initial_experiment_BIDS/code/plotting/*` and `main_experiment_BIDS/code/plotting/*`:
  - Keep notebooks that generate paper figures: move to `scripts/plotting/` as `figure_*.ipynb`.
  - Keep `noiseceilings.py` helpers; move to `scripts/plotting/helpers.py` or into `src/fastfmri/evaluate.py`.
- After migration, replace dataset-level `code/` with a README linking to the repo (see `data_prep.md`).

## 3) What to prune
- In `/home/jroth/fast_fMRI`:
  - `experiments/archive/**`, `notebooks/archive/**`, early pilots, ad-hoc playground notebooks.
  - Preprocessing variants not producing `basic_preproc_v2` used in the paper.
  - Large output or cache directories inside the repo (keep outputs under datasets, not inside code repo).
- In BIDS trees:
  - Remove code folders entirely post-migration; keep only a README with a link.

## 4) Environment and reproducibility
- Provide `environment.yml` with exact versions (pin `nilearn`, `nibabel`, `numpy`, `scipy`, `scikit-learn`, `rsatoolbox`, `joblib`, `tqdm`, `pandas`, `matplotlib`, `seaborn`, `fslpy` if used). Include OS notes for FSL/FSLeyes if needed.
- Use environment variables for dataset paths:
  - `FASTFMRI_BIDS_INITIAL`, `FASTFMRI_BIDS_MAIN`, or `FASTFMRI_BIDS_DIR` per run.
- Scripts accept `--bids-dir` and `--derivatives-dir` overrides; default to env variables.
- Keep notebooks path-agnostic via a small cell resolving these env vars.

## 5) Migration commands (skeleton)

```bash
mkdir -p /home/jroth/fast_fMRI_repo/fast-fmri-analysis/{src/fastfmri,scripts/{preprocessing,analysis,plotting},configs,data/metadata,tests}

# Copy core library
rsync -a /home/jroth/fast_fMRI/src/ /home/jroth/fast_fMRI_repo/fast-fmri-analysis/src/fastfmri/ \
  --exclude 'fastfMRI.egg-info' --exclude '__pycache__' --exclude '*.pyc'

# Copy analysis scripts from BIDS code trees (adjust as needed)
rsync -a /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/code/analysis/single_trial_estimates/ \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/analysis/
rsync -a /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/code/analysis/localizer/ \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/analysis/
rsync -a /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/code/analysis/decoding/ \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/analysis/
rsync -a /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/code/analysis/spose_correlation/ \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/analysis/

# Copy initial experiment decoding if separate
rsync -a /BULK/jroth/fast_fMRI_data/initial_experiment_BIDS/code/analysis/decoding*/ \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/analysis/ || true

# Copy plotting notebooks (rename later to figure_*.ipynb)
rsync -a /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/code/plotting/*.ipynb \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/plotting/
rsync -a /BULK/jroth/fast_fMRI_data/initial_experiment_BIDS/code/plotting/*.ipynb \
  /home/jroth/fast_fMRI_repo/fast-fmri-analysis/scripts/plotting/

# Metadata needed for encoding
cp /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/code/analysis/animacy_encoding/objectProperties_mean.tsv \
   /home/jroth/fast_fMRI_repo/fast-fmri-analysis/data/metadata/

# Create minimal env and repo files
cat > /home/jroth/fast_fMRI_repo/fast-fmri-analysis/README.md << 'MD'
See scripts/plotting for paper figures; configure BIDS paths via env vars FASTFMRI_BIDS_INITIAL and FASTFMRI_BIDS_MAIN.
MD
touch /home/jroth/fast_fMRI_repo/fast-fmri-analysis/{LICENSE,CITATION.cff,environment.yml}
```

Then, reduce duplication: convert ad-hoc scripts into the canonical `scripts/analysis/*.py` names; update imports to use the `fastfmri` package. Remove unused copies.

## 6) Script entry points and usage

- `compute_lss_betas.py`: produce `derivatives/single_trial_betas/basic_preproc_v2/sub-*/soa-*/{betas.nii.gz,noiseceiling.nii.gz,attributes.json,trial_labels.npy}`.
- `run_localizer.py`: produce `derivatives/localizer/basic_preproc_v2/sub-*/sub-*_..._zmap.nii.gz`.
- `run_rsa_searchlight.py`: produce `derivatives/spose_rsa_sl/basic_preproc_v2/sub-*/soa-*-rsa_corrs.nii.gz`.
- `decoding_category.py`: produce `derivatives/decoding/sub-*/category_accs_soa-*.nii.gz`.
- `decoding_pairwise.py`: produce pairwise decoding maps for object experiment.
- `encode_animacy.py`: produce `animacy_encoding/{coefs.nii.gz, perf_true.nii.gz}` inside each LSS folder.

All scripts:
- Use `pathlib.Path` for filesystem operations.
- Accept `--bids-dir`, `--derivatives-dir`, `--subject`, `--soa`, etc.
- Use `joblib.Parallel` and `tqdm` where beneficial.

## 7) Plotting notebooks

Rename and standardize notebooks:
- `figure_noiseceilings.ipynb` (initial + main)
- `figure_decoding.ipynb` (initial)
- `figure_rsa.ipynb` (main + initial if applicable)
- `figure_encoding.ipynb` (main)

Notebook first cell:
- Resolve `BIDS_DIR`/`DERIV_DIR` from env vars; assert required files exist; import helpers.
- Only import missing packages; keep notebooks concise.

## 8) Finalize and link from datasets

- Remove `code/` from both datasets and replace with a README linking to the repo (see `data_prep.md`).
- Tag a release matching the paper version; pin `environment.yml` versions.

## 9) Quick checklist

- Core library consolidated under `src/fastfmri/` with needed modules only.
- Analysis scripts present in `scripts/analysis/` (LSS, localizer, RSA, decoding, encoding).
- Plotting notebooks in `scripts/plotting/` with path-agnostic setup.
- Optional preprocessing script retained (documented as optional).
- Metadata file (`objectProperties_mean.tsv`) included under `data/metadata/`.
- Environment file and README in place.
- Dataset `code/` dirs replaced with README links.


