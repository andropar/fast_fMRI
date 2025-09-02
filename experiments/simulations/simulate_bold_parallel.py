import os
import pickle
import numpy as np
from datetime import datetime as dt
from scipy.signal import convolve
from src.simulation import delayed_gain_normalization
from nilearn.glm.first_level import glover_hrf
from src.glm import design_variance, create_contrasts
import concurrent.futures
from tqdm import tqdm

import os
os.environ["OMP_NUM_THREADS"] = "1"  # OpenMP
os.environ["MKL_NUM_THREADS"] = "1"  # MKL
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # OpenBLAS
os.environ["BLAS_NUM_THREADS"] = "1"  # BLAS
os.environ["NUMEXPR_NUM_THREADS"] = "1"  # NumExpr

def generate_stimuli(tr, n_conditions, n_run_trs, soa, stim_dur, undersample=1):
    if stim_dur is None:
        stim_dur = min(soa * 0.7, 10)

    imgs_per_run = int((n_run_trs * tr) // soa)
    conditions = range(n_conditions)
    stimuli_ms = np.zeros((int(n_run_trs * tr * 1000), n_conditions))
    condition_order = np.concatenate(
        (
            conditions,
            np.random.choice(conditions, imgs_per_run - len(conditions), replace=True),
        )
    )
    np.random.shuffle(condition_order)

    for i, condition in enumerate(condition_order):
        start = int(i * soa * 1000)
        end = start + int(stim_dur * 1000)
        stimuli_ms[start:end, condition] = 1

    return stimuli_ms[::undersample]


def simulate_bold_from_stimuli(
    stimuli, n_conditions, tau_1, tau_2, sigma, n, w, hrf_range, tr, undersample=1
):
    # Process each condition, but use array operations where possible
    neural_activity = np.array([
        delayed_gain_normalization(
            stimuli[:, i], tau_1, tau_2, sigma, n, w, hrf_range
        )
        for i in range(n_conditions)
    ]).T
    
    neural_activity[np.abs(neural_activity) < 1e-7] = 0

    # Pre-compute HRF once
    hrf = glover_hrf(0.001 * undersample, oversampling=1, time_length=32)
    
    # Vectorized convolution for all conditions
    bold_from_neural_activity = np.array([
        convolve(hrf, na / neural_activity.max())[: neural_activity.shape[0]]
        for na in neural_activity.T
    ]).T
    
    bold_from_stimuli = np.array([
        convolve(hrf, s)[: stimuli.shape[0]]
        for s in stimuli.T
    ]).T

    # Resample
    tr_samples = int(tr * (1000 / undersample))
    bold_from_neural_activity_resampled = bold_from_neural_activity[::tr_samples]
    bold_from_stimuli_resampled = bold_from_stimuli[::tr_samples]

    return bold_from_neural_activity_resampled, bold_from_stimuli_resampled


def compute_efficiency_for_repeat(params):
    (
        tr,
        n_conditions,
        n_run_trs,
        stim_dur,
        tau_1,
        tau_2,
        sigma,
        n,
        w,
        hrf_range,
        undersample,
        max_soa,
        repeat,
        contrasts,
        contrast_names,
    ) = params
    efficiencies_ = {contrast_name: [] for contrast_name in contrast_names}
    for soa in np.arange(0.3, max_soa, 0.1):
        stimuli = generate_stimuli(
            tr, n_conditions, n_run_trs, soa, stim_dur, undersample=undersample
        )
        bold_from_neural_activity, bold_from_stimuli = simulate_bold_from_stimuli(
            stimuli,
            n_conditions,
            tau_1,
            tau_2,
            sigma,
            n,
            w,
            hrf_range,
            tr,
            undersample=undersample,
        )
        for i, c in enumerate(contrasts):
            efficiencies_[contrast_names[i]].append(
                [
                    1 / design_variance(bold_from_neural_activity, c),
                    1 / design_variance(bold_from_stimuli, c),
                ]
            )
    return efficiencies_


def get_efficiencies(
    tr,
    n_conditions,
    n_run_trs,
    stim_dur,
    tau_1,
    tau_2,
    sigma,
    n,
    w,
    hrf_range,
    max_soa=8,
    n_repeats=100,
    undersample=1,
):
    basic_contrasts = create_contrasts(n_conditions, range(n_conditions))

    # All base contrasts (each condition vs baseline)
    base_contrasts = list(basic_contrasts.values())  # already contains all individual condition contrasts

    # All pairwise contrasts
    one_v_one_contrasts = []
    for i in range(n_conditions):
        for j in range(i + 1, n_conditions):
            # Create contrast vector comparing condition i vs condition j
            contrast = basic_contrasts[i] - basic_contrasts[j]
            one_v_one_contrasts.append(contrast)

    # Combine all contrasts and create corresponding names
    contrasts = base_contrasts + one_v_one_contrasts
    contrast_names = [f"base{i+1}" for i in range(n_conditions)] + \
                    [f"{i+1}v{j+1}" for i in range(n_conditions) for j in range(i+1, n_conditions)]

    params_list = [
        (
            tr,
            n_conditions,
            n_run_trs,
            stim_dur,
            tau_1,
            tau_2,
            sigma,
            n,
            w,
            hrf_range,
            undersample,
            max_soa,
            repeat,
            contrasts,
            contrast_names,
        )
        for repeat in range(n_repeats)
    ]

    efficiencies = {contrast_name: [] for contrast_name in contrast_names}
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
        # Submit all tasks and create a dictionary to map futures to their corresponding task identifiers or parameters for easier identification
        future_to_param = {
            executor.submit(compute_efficiency_for_repeat, param): param
            for param in params_list
        }

        completed_tasks = 0
        total_tasks = len(params_list)
        for future in concurrent.futures.as_completed(future_to_param):
            try:
                result = future.result()
                for contrast_name in contrast_names:
                    efficiencies[contrast_name].append(result[contrast_name])
            except Exception as exc:
                print(f"Generated an exception: {exc}")
            else:
                completed_tasks += 1
                if completed_tasks % 100 == 0:
                    print(f"{n_conditions} {stim_dur} progress: {completed_tasks}/{total_tasks} tasks completed.")

    return efficiencies


if __name__ == "__main__":
    out_dir = os.path.join(
        "/home/jroth/fast_fMRI/experiments/simulations/outputs",
        dt.now().strftime("%Y-%m-%d_%H-%M-%S") + "_allcontrasts",
    )
    os.makedirs(out_dir, exist_ok=True)

    tr = 0.5
    n_run_trs = 1980
    undersample = 10
    tau_1 = 0.1
    tau_2 = 0.15
    sigma = 0.1
    n = 2
    w = 0.0
    hrf_range = np.linspace(0, 1, 1000 // undersample)
    n_repeats = 10000
    max_soa = 8

    for stim_dur in [0.3]:
        for n_conditions in [4, 16, 48]:
            efficiencies = get_efficiencies(
                tr,
                n_conditions,
                n_run_trs,
                stim_dur,
                tau_1,
                tau_2,
                sigma,
                n,
                w,
                hrf_range,
                n_repeats=n_repeats,
                undersample=undersample,
                max_soa=max_soa,
            )

            with open(os.path.join(out_dir, f"n_conditions-{n_conditions}_stim_dur-{stim_dur}_sims.pkl"), "wb") as f:
                pickle.dump(efficiencies, f)
