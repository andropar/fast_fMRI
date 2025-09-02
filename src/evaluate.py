import numpy as np
from scipy.stats import zscore
from nilearn.glm import threshold_stats_img
from nilearn.reporting import get_clusters_table
from nilearn.maskers import NiftiSpheresMasker
from nilearn import plotting
import matplotlib.pyplot as plt
import pandas as pd
import glob
import nibabel as nib
import tqdm
import json
from nilearn.image import mean_img, new_img_like
from nilearn.plotting import plot_stat_map, find_xyz_cut_coords
from src.visualize import plot_slices_from_cube
from src.utils import makedir
import os
from itertools import combinations


def tsnr(func_fp: str):
    img = nib.load(func_fp)
    data = img.get_fdata()
    mean = np.nanmean(data, axis=-1)
    std = np.nanstd(data, axis=-1)
    tsnr = mean / std
    return tsnr


def get_repeated_trial_betas(betas, labels):
    """
    Get betas for repeated trials.

    Parameters:
        betas: np.ndarray, Shape (n_trials, n_voxels)
        labels: np.ndarray, Shape (n_trials)

    Returns:
        repeated_trials: np.ndarray, Shape (n_trials, n_repetitions, n_voxels)
        n_repetitions: list, Shape (n_labels)
    """

    # get unique labels
    unique_labels = np.unique(labels)

    repeated_trials = {label: [] for label in unique_labels}
    for i, label in enumerate(labels):
        repeated_trials[label].append(betas[i])

    n_repetitions = [len(repeated_trials[label]) for label in unique_labels]

    repeated_trials = [
        np.nan_to_num(np.array(repeated_trials[label])) for label in unique_labels
    ]  # (n_trials, n_repetitions, n_voxels)

    return repeated_trials, n_repetitions


def reliability(betas, labels):
    """
    Calculate test-retest reliabilty based on GLMsingle paper.

    Parameters:
        betas: np.ndarray, Shape (n_trials, n_voxels)
        labels: np.ndarray, Shape (n_trials)
    Returns:
        reliability: float, Shape (n_voxels)
    """
    repeated_trials, n_repetitions_from_data = get_repeated_trial_betas(betas, labels)

    min_repeated_trials = min([len(trials) for trials in repeated_trials]) + 2

    repeated_trials = [
        trials
        for trials in repeated_trials
        if len(trials)
        >= (
            max(n_repetitions_from_data) - min_repeated_trials
        )  # will ignore trials that are not in test set, if test set exists
    ]
    min_test_repeated_trials = np.min([len(trials) for trials in repeated_trials])
    repeated_trials = [trials[:min_test_repeated_trials] for trials in repeated_trials]
    repeated_trials = np.stack(repeated_trials)

    halfs = list(
        combinations(range(len(repeated_trials[0])), len(repeated_trials[0]) // 2)
    )
    half_pairs = list(combinations(halfs, 2))

    reliability_scores = []

    for half_pair in tqdm.tqdm(half_pairs):
        data1 = repeated_trials[:, half_pair[0]].mean(axis=1)
        data2 = repeated_trials[:, half_pair[1]].mean(axis=1)
        correlations = [
            np.corrcoef(data1[:, i], data2[:, i])[0, 1] for i in range(data1.shape[-1])
        ]
        reliability_scores.append(correlations)

    reliability_scores = np.array(reliability_scores)

    return reliability_scores.mean(axis=0)


def noiseceiling(betas, labels, n_repetitions=None, only_test_set=False):
    """
    Calculate noise ceiling based on NSD paper.
    Note:
    - any NaNs in the betas will be ignored.
    - any kind of beta normalization has to be done beforehand

    Parameters:
        betas: np.ndarray, Shape (n_trials, n_voxels)
        labels: np.ndarray, Shape (n_trials)
    Returns:
        noiseceiling: float, Shape (n_voxels)
    """
    repeated_trials, n_repetitions_from_data = get_repeated_trial_betas(betas, labels)

    if n_repetitions is None:
        n_repetitions = n_repetitions_from_data

    if only_test_set:
        test_set_repetitions = max(n_repetitions_from_data)

        min_repeated_trials = min([len(trials) for trials in repeated_trials]) + 2

        repeated_trials = [
            trials
            for trials in repeated_trials
            if len(trials)
            >= (
                test_set_repetitions - min_repeated_trials
            )  # will ignore trials that are not in test set, if test set exists
        ]
    
    # ignore trials with only < 2 repetitions
    repeated_trials = [
        trials
        for trials in repeated_trials
        if len(trials) >= 2
    ]

    sigma_noise = np.sqrt(
        np.nanmean(
            np.array(
                [
                    np.nanvar(repeated_trials[i], axis=0, ddof=1)
                    for i in range(len(repeated_trials))
                ]
            ),
            axis=0,
        )
    )  # (n_voxels)

    sigma_signal = np.sqrt(np.clip(1 - sigma_noise**2, 0.0, None))
    snr = sigma_signal / sigma_noise

    if isinstance(n_repetitions, list):
        unique_reps, counts = np.unique(n_repetitions, return_counts=True)
        norm = sum([count / reps for (count, reps) in zip(counts, unique_reps)]) / sum(
            counts
        )
    else:
        norm = 1 / n_repetitions

    nc = 100 * ((snr**2) / ((snr**2) + norm))

    return nc


##############################################################################
# ARCHIVE - NOT USED
##############################################################################


def plot_clusters(zmap, out_dir, fmri_glm, nii_fps, mean_image):
    con_img_thr, used_threshold = threshold_stats_img(
        zmap,
        height_control="fdr",
        alpha=0.01,
        cluster_threshold=10,
        two_sided=False,
    )
    table = get_clusters_table(
        con_img_thr, stat_threshold=used_threshold, cluster_threshold=10
    ).set_index("Cluster ID", drop=True)
    table.head()
    coords = table.loc[range(1, 3), ["X", "Y", "Z"]].values

    masker = NiftiSpheresMasker(coords)
    glm_input = masker.fit_transform(nii_fps[0])
    predicted_bold = masker.fit_transform(fmri_glm.predicted[0])

    def standardize(x):
        return (x - x.mean()) / x.std()

    # colors for each of the clusters
    colors = ["blue", "navy", "purple", "magenta", "olive", "teal"]
    # plot the time series and corresponding locations
    fig1, axs1 = plt.subplots(2, 6)
    for i in range(0, 6):
        # plotting time series
        axs1[0, i].set_title("Cluster peak {}\n".format(coords[i]))
        axs1[0, i].plot(standardize(glm_input[:, i]), c=colors[i], lw=2)
        axs1[0, i].plot(predicted_bold[:, i], c="r", ls="--", lw=2)
        axs1[0, i].set_xlabel("Time")
        axs1[0, i].set_ylabel("Signal intensity", labelpad=0)
        # plotting image below the time series
        roi_img = plotting.plot_stat_map(
            con_img_thr,
            cut_coords=[coords[i][2]],
            threshold=3.1,
            figure=fig1,
            axes=axs1[1, i],
            display_mode="z",
            colorbar=False,
            bg_img=mean_image,
        )
        roi_img.add_markers([coords[i]], colors[i], 300)
    fig1.set_size_inches(24, 14)

    plt.savefig(os.path.join(out_dir, "clusters_scenes_others.png"))


def kknc(data: np.ndarray, n: int or None = None, ignore_nans=False):
    """
    Calculate the noise ceiling reported in the NSD paper (Allen et al., 2021)

    Arguments:
        data: np.ndarray
            Should be shape (ntargets, nrepetitions, nobservations)
        n: int or None
            Number of trials averaged to calculate the noise ceiling. If None, n will be the number of repetitions.
        ignore_nans: bool
            If True, ignore nans in data normalization and variance calculation.
    returns:
        nc: np.ndarray of shape (ntargets)
            Noise ceiling without considering trial averaging.
        ncav: np.ndarray of shape (ntargets)
            Noise ceiling considering all trials were averaged.
    """
    if not n:
        n = data.shape[-2]
    nanpol = "omit" if ignore_nans else "propagate"
    normalized = zscore(data, axis=-1, nan_policy=nanpol)
    if ignore_nans:
        normalized = np.nan_to_num(normalized)
        noisesd = np.sqrt(np.nanmean(np.nanvar(normalized, axis=-2, ddof=1), axis=-1))
    else:
        noisesd = np.sqrt(np.mean(np.var(normalized, axis=-2, ddof=1), axis=-1))
    sigsd = np.sqrt(np.clip(1 - noisesd**2, 0.0, None))
    ncsnr = sigsd / noisesd
    nc = 100 * ((ncsnr**2) / ((ncsnr**2) + (1 / n)))
    return nc


def calculate_noiseceiling(beta_fps, event_fps, trials_per_run, n_repetitions):
    events = np.concatenate(
        [pd.read_csv(open(fp), delimiter="\t")["trial_name"].values for fp in event_fps]
    )
    original_beta_shape = (128, 128, 40)

    betas = np.concatenate(
        [nib.load(fp).get_fdata().flatten()[np.newaxis, :] for fp in beta_fps], axis=0
    )

    for i in range(len(event_fps)):
        betas[i * trials_per_run : (i + 1) * trials_per_run, :] = zscore(
            betas[i * trials_per_run : (i + 1) * trials_per_run, :], axis=0
        )

    repeated_trials = {
        trial_name.replace(".", ""): [] for trial_name in np.unique(events)
    }
    for i, beta in enumerate(betas):
        trial_name = os.path.basename(beta_fps[i]).split(".nii.gz")[0].split("_")[-2]
        repeated_trials[trial_name].append(beta)
    repeated_trials = [
        np.nan_to_num(np.concatenate([beta[np.newaxis, :] for beta in betas]))
        for betas in repeated_trials.values()
    ]

    sigma_noise = np.sqrt(
        np.nanmean(
            np.array(
                [
                    np.nanvar(repeated_trial, axis=0, ddof=1)
                    for repeated_trial in repeated_trials
                ]
            ),
            axis=0,
        )
    )
    sigma_signal = np.sqrt(np.clip(1 - sigma_noise**2, 0.0, None))
    ncsnr = sigma_signal / sigma_noise

    nc = 100 * ((ncsnr**2) / ((ncsnr**2) + (1 / n_repetitions)))
    reshaped_nc = nc.reshape(original_beta_shape)

    return reshaped_nc


def evaluate_from_dir(glm_dir, out_dir):
    json_fp = glob.glob(os.path.join(glm_dir, "*.json"))[0]
    with open(json_fp) as f:
        json_data = json.load(f)
    nii_glob = json_data["nii_glob"]
    nii_fp = glob.glob(nii_glob)[0]
    mean_image = mean_img(nii_fp)

    for subdir in [
        d for d in os.listdir(glm_dir) if ("result" not in d and "args" not in d)
    ]:
        subdir_path = os.path.join(glm_dir, subdir)
        sub_out_dir = os.path.join(out_dir, subdir)
        makedir(sub_out_dir)

        if "single_trial" in subdir:
            # calculate and plot noise ceilings
            selected_runs = [0, 3, 4, 7, 8] if "04s" in subdir else [1, 2, 5, 6, 9]
            event_fps = sorted(
                glob.glob(
                    "/home/jroth/fast_fMRI_data/38515.33/220624_084243_BIDS/sub-01/func/sub-01_task-fixation_run-*_events.tsv"
                )
            )
            event_fps = [event_fps[i] for i in selected_runs]

            beta_fps = sorted(glob.glob(os.path.join(subdir_path, "*betas*.nii.gz")))

            trials_per_run = 100 if "4s" in subdir else 800
            n_repetitions = 4 if "4s" in subdir else 20
            nc = calculate_noiseceiling(
                beta_fps, event_fps, trials_per_run, n_repetitions
            )
            nc = new_img_like(beta_fps[0], nc)

            plot_stat_map(
                nc,
                bg_img=mean_image,
                threshold=1,
                cut_coords=(0, 0, 0),
                title="Noise ceiling {}".format(subdir),
                output_file=os.path.join(sub_out_dir, subdir + "_nc.png"),
            )
            nc.to_filename(os.path.join(sub_out_dir, subdir + "_nc.nii.gz"))

            # calculate and plot reliability estimates
        else:
            # plot r2 values as histograms
            r2_fps = glob.glob(os.path.join(subdir_path, "r2*.nii.gz"))

            avg_r2s = mean_img(r2_fps)

            avg_r2s_np = avg_r2s.get_fdata().flatten()

            plt.hist(avg_r2s_np[avg_r2s_np > 0], bins=100)
            plt.savefig(os.path.join(sub_out_dir, "r2s.jpg"))
            plt.close()

            # plot z-maps as stat maps
            zmap_fps = [
                fp
                for fp in glob.glob(os.path.join(subdir_path, "*.nii.gz"))
                if ("thresholded" not in fp and "r2" not in fp)
            ]

            for fp in zmap_fps:
                # threshold zmap using FDR and bonferroni correction
                z_map = nib.load(fp)

                for height_control, alpha in zip(["fdr", "bonferroni"], [0.01, 0.01]):
                    z_map_thr, used_thr = threshold_stats_img(
                        z_map,
                        height_control="fdr",
                        alpha=alpha,
                        cluster_threshold=10,
                    )

                    plot_stat_map(
                        z_map_thr,
                        bg_img=mean_image,
                        black_bg=True,
                        cut_coords=find_xyz_cut_coords(
                            z_map_thr, activation_threshold=used_thr
                        ),
                        title=os.path.basename(fp),
                        threshold=used_thr,
                        output_file=os.path.join(
                            sub_out_dir,
                            "{}_{}_{}_alpha_{}_thresh_{}.png".format(
                                subdir,
                                os.path.basename(fp),
                                height_control,
                                alpha,
                                used_thr,
                            ),
                        ),
                    )
                    nib.loadsave.save(
                        z_map_thr,
                        os.path.join(
                            sub_out_dir,
                            "{}_{}_alpha_{}_thresh_{}.nii.gz".format(
                                os.path.basename(fp), height_control, alpha, used_thr
                            ),
                        ),
                    )
