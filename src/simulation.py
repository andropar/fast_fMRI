import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve
from typing import Dict, Any
from nilearn.glm.first_level import (
    glover_dispersion_derivative,
    glover_hrf,
    glover_time_derivative,
    spm_dispersion_derivative,
    spm_hrf,
    spm_time_derivative,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Gamma
from torch.nn.functional import interpolate, conv1d



def simplified_gamma(t, tau):
    res = t * np.exp(-t / tau)
    return res / np.sum(res)


def h1(t, tau_1, w=0):
    return simplified_gamma(t, tau_1) - w * simplified_gamma(t, tau_1 * 1.5)


def h2(t, tau_2):
    hrf = np.exp(-t / tau_2)
    return hrf / np.sum(hrf)


def exponential_rectification(R_L, n):
    return np.abs(R_L) ** n


def delayed_gain_normalization(
    T_input, tau_1, tau_2, sigma, n, w, hrf_range, debug=False
):
    R = convolve(
        T_input,
        h1(hrf_range, tau_1, w),
    )[: T_input.shape[0]]
    R_L = exponential_rectification(R, n)
    denom = sigma**n + exponential_rectification(
        convolve(R, h2(hrf_range, tau_2))[: T_input.shape[0]], n
    )
    R_DN = R_L / denom

    if debug:
        return R_DN, R_L, denom
    else:
        return R_DN


class NonLinearHRF:
    def __init__(self, dn_params: Dict = None, hrf_type: str = "glover") -> None:
        """
        Parameters
        ----------
        dn_params : dict
            Dictionary of parameters for the Delayed Gain Normalization model.
            See the documentation for the Delayed Gain Normalization model for
            more details.
        hrf_type : str
            Type of HRF to use. Options are "glover" and "spm".
        """
        self.dn_params = (
            dn_params
            if dn_params is not None
            else {
                "tau_1": 0.05,
                "tau_2": 0.11,
                "sigma": 0.042,
                "n": 1,
                "w": 0.21,
                "hrf_range": np.linspace(0, 1, 1000),
            }
        )
        self.hrf_type = hrf_type

    def __call__(
        self,
        onsets,
        conditions,
        condition_labels,
        run_length,
        tr,
        stim_dur,
        resampled=True,
    ):
        """
        Create HRF, dispersion and time derivatives for a given set of onsets and conditions,
        based on the neural activity simulated using the Delayed Gain Normalization model.

        Parameters
        ----------
        onsets : np.ndarray
            Array of onsets in seconds.
        conditions : np.ndarray
            Array of conditions.
        condition_labels : np.ndarray
            Array of condition labels.
        run_length : int
            Length of the run in number of TRs.
        tr : float
            TR in seconds.
        resampled : bool
            Whether to resample the onsets to the TR.

        Returns
        -------
        hrf: np.ndarray
            HRF for given onsets and conditions.
        dispersion_derivative: np.ndarray
            Dispersion derivative for given onsets and conditions.
        time_derivative: np.ndarray
            Time derivative for given onsets and conditions
        """
        scans_per_second = 1 / tr
        n_conditions = len(condition_labels)
        tr_ms = int(tr * 1000)
        stim_dur_ms = int(stim_dur * 1000)

        # Create ms scale matrix of stimulus onsets
        combined_onsets = np.zeros((run_length, n_conditions))
        for i, condition in enumerate(condition_labels):
            combined_onsets[
                (
                    onsets[np.where(conditions == condition)[0]] * scans_per_second
                ).astype(int),
                i,
            ] = 1
        onsets_ms = np.zeros((int(run_length // scans_per_second * 1000), n_conditions))
        for i in range(n_conditions):
            for onset_s in np.nonzero(combined_onsets[:, i])[0] / scans_per_second:
                onsets_ms[
                    int(onset_s * 1000) : int(onset_s * 1000) + stim_dur_ms, i
                ] = 1

        neural_activity = np.zeros((onsets_ms.shape[0], n_conditions))
        for i in range(n_conditions):
            neural_activity[:, i] = delayed_gain_normalization(
                onsets_ms[:, i], **self.dn_params
            )
        neural_activity[np.abs(neural_activity) < 1e-7] = 0
        neural_activity = neural_activity / neural_activity.max()

        hrf = np.zeros((neural_activity.shape[0], n_conditions))
        disp_der = np.zeros((neural_activity.shape[0], n_conditions))
        time_der = np.zeros((neural_activity.shape[0], n_conditions))

        hrf_func = spm_hrf if self.hrf_type == "spm" else glover_hrf
        disp_der_func = (
            spm_dispersion_derivative
            if self.hrf_type == "spm"
            else glover_dispersion_derivative
        )
        time_der_func = (
            spm_time_derivative if self.hrf_type == "spm" else glover_time_derivative
        )

        for i in range(n_conditions):
            hrf[:, i] = convolve(
                hrf_func(0.001, oversampling=1, time_length=32), neural_activity[:, i]
            )[: neural_activity.shape[0]]

            disp_der[:, i] = convolve(
                disp_der_func(0.001, oversampling=1, time_length=32),
                neural_activity[:, i],
            )[: neural_activity.shape[0]]

            time_der[:, i] = convolve(
                time_der_func(0.001, oversampling=1, time_length=32),
                neural_activity[:, i],
            )[: neural_activity.shape[0]]

        if resampled:
            hrf = hrf[::tr_ms, :]
            disp_der = disp_der[::tr_ms, :]
            time_der = time_der[::tr_ms, :]

        return np.nan_to_num(hrf), np.nan_to_num(disp_der), np.nan_to_num(time_der)
