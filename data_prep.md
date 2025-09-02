## Data preparation plan for releasing fast fMRI datasets and code

This document inventories the two BIDS datasets, defines a minimal-but-sufficient set of files to reproduce the paper’s analyses, lists what can be discarded, calls out missing metadata to add, and gives step-by-step commands to build a clean, shareable copy of the datasets together with an external analysis repository.

Datasets:
- Initial/category experiment: `/BULK/jroth/fast_fMRI_data/initial_experiment_BIDS`
- Main/object experiment: `/BULK/jroth/fast_fMRI_data/main_experiment_BIDS`

### Goals
- Keep everything needed to regenerate all figures in `code/plotting` for both datasets without rerunning heavy pipelines.
- Remove large unneeded derivatives (e.g., `fmriprep`, `mriqc`, exploratory derivatives) to reduce size.
- Ensure BIDS validity and add required derivative metadata.
- Point to a separate code repository for preprocessing/analysis.

## 1) Inventory and dependencies

### 1.1 Core BIDS raw (keep)
- `dataset_description.json`, `README.md`, `participants.tsv`: present in both.
- Raw data: `sub-*/anat`, `sub-*/fmap`, `sub-*/func` with `*_bold.nii.gz`, `*_bold.json`, `*_events.tsv`: present in both.
- Task JSONs: `task-fixation_bold.json`, `task-wbref_bold.json` (+ `task-floc_bold.json` in main): present.

### 1.2 Derivatives required by figures (keep)
- Single-trial betas and noise ceilings used by plotting:
  - `derivatives/single_trial_betas/basic_preproc_v2/sub-*/soa-*/{betas.nii.gz,noiseceiling.nii.gz,attributes.json,trial_labels.npy}` (both datasets; main also contains `animacy_encoding/*`).
- Localizer ROIs/z-maps used for ROI selection and masking in plotting:
  - `derivatives/localizer/basic_preproc_v2/sub-*/sub-*_visual-all_zmap.nii.gz` (main)
  - `derivatives/localizer/basic_preproc_v2/sub-*/sub-*_faces-objects_all_zmap.nii.gz`, `...objects-scrambled_all_zmap.nii.gz`, `...scenes-objects_all_zmap.nii.gz`, `...visual-scrambled_all_zmap.nii.gz` (initial). Minimum needed by plotting notebooks are the `*_all_zmap.nii.gz` variants.
- Minimal preproc outputs used by plotting (for masks):
  - `derivatives/basic_preproc_v2/sub-*/func/sub-*_task-fixation_run-*_space-T1w_desc-preproc_bold_mask.nii.gz` (both datasets). The plotting uses these masks. The full `desc-preproc_bold.nii.gz` files are not needed for figure regeneration if betas are kept, but are useful if someone wants to recompute betas; keep optional (see Section 2.2).
- Decoding outputs used in initial experiment plotting:
  - `derivatives/decoding/sub-*/*.nii.gz` and/or `derivatives/decoding_linear/sub-*/*.nii.gz` (initial).
- RSA searchlight outputs used in plotting:
  - `derivatives/spose_rsa_sl/basic_preproc_v2/sub-*/soa-*-rsa_corrs.nii.gz` (main)
  - `derivatives/spose_rsa/sub-*/...` (initial; keep full RSA outputs used by plots).
- Atlases/masks used in analyses/plots:
  - `derivatives/atlases/sub-*/sub-*_objects_neurosynth_T1w.nii.gz` (main RSA notebook expects this)
  - `derivatives/atlases/*_association-*.nii.gz` and subject folders as present (initial; for category ROIs)
  - `derivatives/atlases/julian_object_parcels/*` (main; object parcels used in some analyses).

### 1.3 Derivatives not required by figures (discard)
- Heavy third-party or exploratory pipelines not referenced by plotting code:
  - `derivatives/fmriprep` (both) – large, not used by plots.
  - `derivatives/mriqc` and `mriqc_wf` (both) – QC only.
  - `derivatives/recon_all` (initial) – FreeSurfer structural surfaces not used by plots.
  - `derivatives/tsnr` (initial) – QC only.
  - `derivatives/base_preproc`, `derivatives/improved_base_preproc`, `derivatives/base_preproc_v?` (both) – superseded by `basic_preproc_v2`.
  - Subset/test-only directories (`localizer_subset`, `decoding_subset`, `spose_rsa_subset`, `decoding-fair` unless a figure uses them).
- Redundant or intermediate preproc artifacts in `basic_preproc_v2` (if betas are provided):
  - `*_space-MNI*.nii.gz`, `*_desc-preproc_bold.tsv`, `*.par`, and transform `.mat` files – not needed by plotting.

### 1.4 Code within BIDS datasets
- `code/plotting` in both datasets contains the exact notebooks/scripts that generated the paper figures. Keep these or move them to the external repo and leave a `code/README.md` linking to it.
- `code/analysis` and `code/preprocessing` contain scripts to generate betas and ROIs from raw or from `basic_preproc_v2`. For the data release, prefer moving all code to an external analysis repo and leaving only a short `code/README.md` that points to it.

## 2) Gaps to address before release

1) Missing derivative dataset descriptions: add a `dataset_description.json` under each kept derivative root to comply with BIDS Derivatives.
   - For at least these roots:
     - `derivatives/basic_preproc_v2`
     - `derivatives/single_trial_betas`
     - `derivatives/localizer`
     - `derivatives/spose_rsa_sl` (main), `derivatives/spose_rsa` (initial)
     - `derivatives/decoding` and `derivatives/decoding_linear` (initial)
     - `derivatives/atlases`

2) Ensure minimal localizer files exist:
   - Initial: keep `*_all_zmap.nii.gz` per contrast listed above.
   - Main: keep `sub-*_visual-all_zmap.nii.gz` (and any `objects-faces` if plots use them).

3) Ensure all subjects and SOAs have LSS betas and noiseceilings in `derivatives/single_trial_betas/basic_preproc_v2/sub-*/soa-*/` (check for missing ones and regenerate if needed).

4) Ensure masks exist for all subjects: `derivatives/basic_preproc_v2/sub-*/func/*_space-T1w_desc-preproc_bold_mask.nii.gz`.

5) Metadata touch-ups:
   - Update top-level `dataset_description.json` fields: `Name`, `BIDSVersion`, `DatasetType`, `License`, `Funding`, `ReferencesAndLinks`, and later `DatasetDOI` when minted (Zenodo/OSF).
   - Add `derivatives/*/dataset_description.json` `GeneratedBy` entries with software name/version (`nilearn`, FSL, custom scripts), and `SourceDatasets` linking to the raw dataset.
   - Add `LICENSE` (e.g., CC-BY 4.0 for data; code will use a permissive license in the analysis repo).
   - Add `CITATION.cff` at dataset root.

6) Optional: add `task-fixation_events.json` that describes columns in events TSVs if not already present.

## 3) Build a clean, shareable copy (non-destructive)

Create pruned copies in a new location to avoid modifying originals, using include lists.

### 3.1 Prepare destination dirs
```bash
mkdir -p /BULK/jroth/fast_fMRI_data_release/{initial_experiment_BIDS,main_experiment_BIDS}
```

### 3.2 Rsync raw BIDS (all subjects)
```bash
# Initial
rsync -a --info=stats2 \
  --exclude 'derivatives/' \
  /BULK/jroth/fast_fMRI_data/initial_experiment_BIDS/ \
  /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/

# Main
rsync -a --info=stats2 \
  --exclude 'derivatives/' \
  /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/ \
  /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/
```

### 3.3 Rsync only needed derivatives

Use rsync include rules to copy specific derivative trees and files.

```bash
# Helper: write include lists
cat > /tmp/deriv_includes_initial.txt << 'EOF'
+ derivatives/
#+ Atlases
+ derivatives/atlases/***
#+ Localizer (initial): keep all *_all_zmap and corresponding PNGs
+ derivatives/localizer/
+ derivatives/localizer/basic_preproc_v2/
+ derivatives/localizer/basic_preproc_v2/sub-*/
+ derivatives/localizer/basic_preproc_v2/sub-/*_all_zmap.nii.gz
+ derivatives/localizer/basic_preproc_v2/sub-/*_all_zmap.png
#+ Single-trial betas (initial)
+ derivatives/single_trial_betas/***
#+ Decoding outputs used by plots
+ derivatives/decoding/***
+ derivatives/decoding_linear/***
#+ RSA outputs
+ derivatives/spose_rsa/***
+ derivatives/spose_rsa_subset/***
#+ Minimal preproc masks
+ derivatives/basic_preproc_v2/
+ derivatives/basic_preproc_v2/sub-*/
+ derivatives/basic_preproc_v2/sub-*/func/
+ derivatives/basic_preproc_v2/sub-*/func/*_space-T1w_desc-preproc_bold_mask.nii.gz
# default deny
- *
EOF

cat > /tmp/deriv_includes_main.txt << 'EOF'
+ derivatives/
#+ Atlases
+ derivatives/atlases/***
#+ Localizer (main): keep visual-all and objects-faces if present
+ derivatives/localizer/
+ derivatives/localizer/basic_preproc_v2/
## keep all zmap files; plotting uses at least visual-all
+ derivatives/localizer/basic_preproc_v2/sub-/*_zmap.nii.gz
+ derivatives/localizer/basic_preproc_v2/sub-/*_zmap.png
#+ Single-trial betas (main)
+ derivatives/single_trial_betas/***
#+ RSA outputs (main)
+ derivatives/spose_rsa_sl/***
#+ Decoding (if any used by plots)
+ derivatives/decoding/***
+ derivatives/decoding-fair/***
#+ Minimal preproc masks
+ derivatives/basic_preproc_v2/
+ derivatives/basic_preproc_v2/sub-*/
+ derivatives/basic_preproc_v2/sub-*/func/
+ derivatives/basic_preproc_v2/sub-*/func/*_space-T1w_desc-preproc_bold_mask.nii.gz
# default deny
- *
EOF

# Copy derivatives according to includes
rsync -a --info=stats2 --prune-empty-dirs --delete-missing-args \
  --filter='merge /tmp/deriv_includes_initial.txt' \
  /BULK/jroth/fast_fMRI_data/initial_experiment_BIDS/ \
  /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/

rsync -a --info=stats2 --prune-empty-dirs --delete-missing-args \
  --filter='merge /tmp/deriv_includes_main.txt' \
  /BULK/jroth/fast_fMRI_data/main_experiment_BIDS/ \
  /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/
```

Notes:
- This excludes `derivatives/fmriprep`, `derivatives/mriqc`, and other large trees by default.
- If you prefer to include preproc BOLD (T1w) as well, add this pattern to both include files:
  `++ derivatives/basic_preproc_v2/sub-*/func/*_space-T1w_desc-preproc_bold.nii.gz`

### 3.4 Add derivative dataset descriptions

Create minimal `dataset_description.json` in each kept derivative root (edit values as appropriate).

```bash
make_desc() {
  local root="$1"; shift
  mkdir -p "$root"
  cat > "$root/dataset_description.json" << 'JSON'
{
  "Name": "fast-fMRI derived data",
  "BIDSVersion": "1.9.0",
  "DatasetType": "derivative",
  "GeneratedBy": [
    {"Name": "custom_pipeline", "Version": "2025-01", "CodeURL": "https://github.com/<your-org>/fast-fmri-analysis"}
  ],
  "HowToAcknowledge": "Please cite Roth et al., <paper DOI>"
}
JSON
}

# Initial
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/basic_preproc_v2
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/single_trial_betas
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/localizer
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/decoding
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/decoding_linear
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/spose_rsa
make_desc /BULK/jroth/fast_fMRI_data_release/initial_experiment_BIDS/derivatives/atlases

# Main
make_desc /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/derivatives/basic_preproc_v2
make_desc /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/derivatives/single_trial_betas
make_desc /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/derivatives/localizer
make_desc /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/derivatives/spose_rsa_sl
make_desc /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/derivatives/decoding
make_desc /BULK/jroth/fast_fMRI_data_release/main_experiment_BIDS/derivatives/atlases
```

You can extend each file’s `GeneratedBy` array with specific tools (FSL version, nilearn version) and add `SourceDatasets` referencing the raw dataset.

### 3.5 Minimal in-dataset code pointers

Replace the current `code/` folders with a simple README that links to the external analysis repository (see Section 4). Example:

```bash
for d in /BULK/jroth/fast_fMRI_data_release/*/code; do
  rm -rf "$d" && mkdir -p "$d"
  cat > "$d/README.md" << 'MD'
The code used to generate these derivatives and figures is hosted at:
https://github.com/<your-org>/fast-fmri-analysis

This dataset only retains plotting-ready derivatives and minimal metadata.
MD
done
```

### 3.6 Validate with BIDS Validator

Use either Docker or Node.js validator. Example with Docker:

```bash
docker run --rm -ti -v /BULK/jroth/fast_fMRI_data_release:/data:ro bids/validator:latest \
  /data/initial_experiment_BIDS

docker run --rm -ti -v /BULK/jroth/fast_fMRI_data_release:/data:ro bids/validator:latest \
  /data/main_experiment_BIDS
```

Fix any warnings about missing derivative descriptions or events metadata by updating JSONs as needed.

## 4) External analysis repository (code)

Create a new repo (e.g., `fast-fmri-analysis`) that contains:
- `README.md`: how to reproduce results from the released datasets, expected directory layout, figure generation commands.
- `environment.yml` (conda) or `requirements.txt` with exact versions (nilearn, nibabel, numpy, scipy, scikit-learn, rsatoolbox, joblib, tqdm, fslpy if used).
- `scripts/` with minimal entry points:
  - `compute_lss_betas.py` (reads `basic_preproc_v2` NIfTIs + events; writes into `derivatives/single_trial_betas/basic_preproc_v2/...`).
  - `run_localizer.py` (writes `derivatives/localizer/basic_preproc_v2/...`).
  - `searchlight_rsa.py` (writes `derivatives/spose_rsa_sl/basic_preproc_v2/...`).
  - `decoding_category.py` and `decoding_pairwise.py` (writes into `derivatives/decoding*`).
- `plotting/` notebooks that replicate paper figures, defaulting to the released derivatives.
- `LICENSE` (permissive) and `CITATION.cff`.

Notes:
- Keep dataset paths configurable via environment variable (e.g., `FASTFMRI_BIDS_DIR`).
- Preserve exactly the file patterns used by the current plotting notebooks (already standardized in your existing code).

## 5) Optional pruning inside basic_preproc_v2

If disk size is a concern and you are not shipping preproc BOLD images, you can prune extra files while keeping masks (the plots only need masks if betas are provided):

```bash
find /BULK/jroth/fast_fMRI_data_release -path '*/derivatives/basic_preproc_v2/*/func/*' \
  -type f \( -name '*_space-MNI*.nii.gz' -o -name '*.par' -o -name '*_desc-preproc_bold.tsv' -o -name '*_from-*.mat' \) -delete
```

## 6) Final packaging and upload

- Mint DOIs for each dataset on Zenodo/OSF (`main_experiment_BIDS`, `initial_experiment_BIDS`).
- Update each root `dataset_description.json` with `DatasetDOI` and repository links in `ReferencesAndLinks`.
- Upload the external analysis repo to GitHub (public) and create a tagged release matching the paper.
- In the paper’s Data and Code Availability section, link to both DOIs and the GitHub repo.

## 7) Quick checklist

- Raw BIDS present and valid (both datasets)
- Kept derivatives:
  - `single_trial_betas/basic_preproc_v2` complete (all subs, SOAs)
  - `localizer/basic_preproc_v2` minimal z-maps
  - `basic_preproc_v2` masks present
  - `spose_rsa_sl` (main) and `spose_rsa` (initial) present
  - `decoding`/`decoding_linear` (initial) present if used by plots
  - `atlases` present (subject LOC masks/neurosynth/parcels)
- Removed large unneeded derivatives (`fmriprep`, `mriqc`, `recon_all`, `tsnr`, exploratory subsets)
- Derivative `dataset_description.json` added for all kept roots
- Top-level metadata updated (`dataset_description.json`, `LICENSE`, `CITATION.cff`)
- External analysis repo created and linked from dataset `code/README.md`
- BIDS Validator clean or only benign warnings acknowledged

## 8) Notes on reproducibility scope

- With the kept derivatives, all figures in `code/plotting` can be regenerated without rerunning GLMs. If you want full from-raw reproducibility, keep `*_space-T1w_desc-preproc_bold.nii.gz` in `basic_preproc_v2` and include the preprocessing scripts in the external repo.
- Stimuli are not required to regenerate figures since events files encode timing/labels; ensure any behavioral dimension files (e.g., `objectProperties_mean.tsv`) used by encoding analyses are included in the code repo (already present under `main_experiment_BIDS/code/analysis/animacy_encoding/`).


