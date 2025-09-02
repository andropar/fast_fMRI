import numpy as np
from sklearn.linear_model import Ridge
from statsmodels.tsa.ar_model import AutoReg
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
import logging
import nibabel as nib
import nilearn.image as nimg
from typing import List, Union
import pandas as pd
from src.design import DesignMatrixHelper
from src.preprocess import standardize_to_psc, butter_highpass
from fracridge import fracridge
from dataclasses import dataclass
from src.visualize import plot_slices_from_cube
from scipy.signal import filtfilt
from scipy.stats import zscore
from src.evaluate import noiseceiling
from scipy.stats import zscore
import os
import json
from nilearn.image import resample_to_img
from scipy.ndimage import gaussian_filter1d


def load_results(result_dir: str):
    results = SingleTrialResult()
    results.load_results(result_dir)

    return results


@dataclass
class SingleTrialResult:
    """
    Dataclass to store the results of the SingleTrialBetaEstimator.

    Attributes
    ----------
    ridge : bool
        Whether ridge regression was used.
    fit_hrf : bool
        Whether the HRF was fit.
    smooth_fwhm : float
        FWHM of the smoothing kernel.
    standardize : bool
        Whether the data was standardized to percent signal change.
    confounds : List[np.ndarray]
        List of confounds used.
    func_fps : List[str]
        List of paths to functional files.
    event_fps : List[str]
        List of paths to event files.
    glm_type : str
        Type of GLM used (LSS or LSA).
    betas : np.ndarray
        Betas for all runs. 4D array of shape (n_trials, x, y, z). Not normalized.
    best_hrfs : np.ndarray, optional
        Best HRFs for all runs. 3D array of shape (x, y, z).
    best_fracs : np.ndarray, optional
        Best fracs for all runs. 3D array of shape (x, y, z).

    """

    glm_type: str = None
    betas: np.ndarray = None
    trial_labels: List[str] = None
    ridge: bool = False
    fit_hrf: bool = False
    smooth_fwhm: float = None
    standardize: bool = False
    confounds: List[np.ndarray] = None
    func_fps: List[str] = None
    event_fps: List[str] = None
    best_hrfs: np.ndarray = None
    best_fracs: np.ndarray = None

    def plot_results(self, output_dir: str):
        if self.best_fracs is not None:
            plot_slices_from_cube(
                self.best_fracs,
                output_dir=output_dir,
                title="Best fracridge fraction values per voxel",
                every_nth_slice=4,
                cmap="viridis",
            )
        if self.best_hrfs is not None:
            plot_slices_from_cube(
                self.best_hrfs,
                output_dir=output_dir,
                title="Best HRFs per voxel",
                every_nth_slice=4,
                cmap="viridis",
            )

        betas = self.betas
        func_fps = self.func_fps
        betas_flat = betas.reshape(-1, betas.shape[-1]).T
        n_trials_per_run = betas_flat.shape[0] // len(func_fps)
        betas_z = np.concatenate(
            [
                zscore(
                    betas_flat[i * n_trials_per_run : (i + 1) * n_trials_per_run],
                    axis=0,
                )
                for i in range(len(func_fps))
            ],
        )
        nc = noiseceiling(betas_z, self.trial_labels)
        nc = nc.reshape(betas.shape[:3])
        nib.save(
            nib.Nifti1Image(nc, nib.load(func_fps[0]).affine),
            os.path.join(output_dir, "noiseceiling.nii.gz"),
        )
        plot_slices_from_cube(
            nc, "Noiseceiling", output_dir=output_dir, every_nth_slice=4
        )

    def save_results(self, output_dir: str):
        example_func = nib.load(self.func_fps[0])
        if self.best_fracs is not None:
            # store as compressed nifti
            nifti = nib.Nifti1Image(self.best_fracs, example_func.affine)
            nifti.to_filename(os.path.join(output_dir, "best_fracs.nii.gz"))
        if self.best_hrfs is not None:
            # store as compressed nifti
            nifti = nib.Nifti1Image(self.best_hrfs, example_func.affine)
            nifti.to_filename(os.path.join(output_dir, "best_hrfs.nii.gz"))
        nifti = nib.Nifti1Image(self.betas, example_func.affine)
        nifti.to_filename(os.path.join(output_dir, "betas.nii.gz"))
        np.save(os.path.join(output_dir, "trial_labels.npy"), self.trial_labels)
        with open(
            os.path.join(output_dir, "attributes.json"), "w", encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(
                    {
                        "glm_type": self.glm_type,
                        "ridge": self.ridge,
                        "fit_hrf": self.fit_hrf,
                        "smooth_fwhm": self.smooth_fwhm,
                        "standardize": self.standardize,
                        "func_fps": self.func_fps,
                        "event_fps": self.event_fps,
                    }
                )
            )

    def load_results(self, output_dir: str):
        if os.path.exists(os.path.join(output_dir, "best_fracs.nii.gz")):
            self.best_fracs = nib.load(
                os.path.join(output_dir, "best_fracs.nii.gz")
            ).get_fdata()
        if os.path.exists(os.path.join(output_dir, "best_hrfs.nii.gz")):
            self.best_hrfs = nib.load(
                os.path.join(output_dir, "best_hrfs.nii.gz")
            ).get_fdata()
        self.betas = nib.load(os.path.join(output_dir, "betas.nii.gz")).get_fdata()
        self.trial_labels = np.load(
            os.path.join(output_dir, "trial_labels.npy"), allow_pickle=True
        )
        with open(
            os.path.join(output_dir, "attributes.json"), "r", encoding="utf-8"
        ) as f:
            attributes = json.loads(f.read())
        self.glm_type = attributes["glm_type"]
        self.ridge = attributes["ridge"]
        self.fit_hrf = attributes["fit_hrf"]
        self.smooth_fwhm = attributes["smooth_fwhm"]
        self.standardize = attributes["standardize"]
        self.event_fps = attributes["event_fps"]
        self.func_fps = attributes["func_fps"]

        betas_flat = self.betas.reshape(-1, self.betas.shape[-1]).T
        n_trials_per_run = betas_flat.shape[0] // len(self.func_fps)
        self.betas_z = np.concatenate(
            [
                zscore(
                    betas_flat[i * n_trials_per_run : (i + 1) * n_trials_per_run],
                    axis=0,
                )
                for i in range(len(self.func_fps))
            ],
        ).T.reshape(self.betas.shape)


class SingleTrialBetaEstimator:
    """
    A class for estimating single-trial beta values from fMRI data using General Linear Model (GLM) approaches.

    The class supports two types of single-trial estimators: Least Squares Separate (LSS) and Least Squares All (LSA, fracridge-based).
    It provides functionality for preprocessing functional data, fitting the GLM, and returning beta values for the trials.

    Attributes
    ----------
    func_fps : List[str]
        List of paths to functional files. Assumes that functional files are already
        preprocessed!
    event_fps : List[str]
        List of paths to event files, following the standard event file format from
        BIDS.
    tr : float
        TR of the functional files.
    n_scans : int
        Number of scans in the functional files.
    confound_fps : List[str], optional
        List of paths to confound files, following the standard confound file format
        from BIDS. Default=None. Mutually exclusive with confounds.
    confounds : List[np.ndarray], optional
        List of confounds. Default=None. Mutually exclusive with confound_fps.
    n_jobs : int, optional
        Number of jobs to run in parallel when using LSS. Default=1.
    glm_type : str, optional
        Type of single trial estimator to use. Default="LSS". Options are "LSS" and
        "LSA". LSS is least squares - separate, while LSA is (fracridge based) least
        squares - all.
    ridge : bool, optional
        Whether to use ridge regression. Default=False.
    fit_hrf : bool, optional
        Whether to fit the HRF. Default=False.
    trial_labels : List[List[str]]
        List of lists of trial labels. Each list of trial labels corresponds to a
        run. Used for cross-validation in fracridge based LSA. Default=None. Required
        if type="LSA" and ridge=True.
    smooth_fwhm : float, optional
        FWHM of the Gaussian kernel to use for smoothing. Default=0 (no smoothing)
    standardize : bool, optional
        Whether to standardize the data to percent signal change. Default=False.
    mask: np.ndarray, optional
        Mask to use for the analysis. GLM will be run only on voxels where mask is
        True. Default=None (no mask). Return will contain betas for all voxels in the
        mask and NaN for the rest.

    Methods
    -------
    get_betas() -> Union[LSSResult, LSAResult]
        Fit GLM and return betas.
    """

    def __init__(
        self,
        func_fps: List[str],
        event_fps: List[str],
        tr: float,
        n_scans: int,
        confound_fps: List[str] = None,
        confounds: List[np.ndarray] = None,
        n_jobs: int = 1,
        glm_type: str = "LSS",
        ridge: bool = False,
        fit_hrf: bool = False,
        trial_labels: List[List[str]] = None,
        smooth_fwhm: float = 0,
        standardize: bool = False,
        zscore: bool = False,
        mask: np.ndarray = None,
        temporal_smooth_fwhm: float = 0,
        high_pass: bool = False,
        limit_to_n_scans: int = None,
    ):
        self.func_fps = func_fps
        self.event_fps = event_fps
        self.trial_labels = trial_labels
        self.tr = tr
        self.n_scans = n_scans
        self.confound_fps = confound_fps
        self.confounds = confounds
        self.n_jobs = n_jobs
        self.type = glm_type
        self.ridge = ridge
        self.fit_hrf = fit_hrf
        self.smooth_fwhm = smooth_fwhm
        self.standardize = standardize
        self.zscore = zscore
        self.mask = mask
        self.temporal_smooth_fwhm = temporal_smooth_fwhm
        self.fracs = np.arange(0.1, 1.1, 0.1)
        self.regularized_fracs = self.fracs[:-1]
        self.high_pass = high_pass
        self.limit_to_n_scans = limit_to_n_scans

        self._attribute_checks()
        self.original_shape = nib.load(self.func_fps[0]).shape

        if mask:
            mask = nib.load(mask)
            if mask.shape[:3] != self.original_shape[:3]:
                logging.warning(
                    "Mask shape ({}) does not match functional shape ({}). Will be resampled to match functional shape.".format(
                        mask.shape, self.original_shape
                    )
                )
                mask = resample_to_img(mask, self.func_fps[0], interpolation="nearest")
            self.mask = mask.get_fdata().astype(bool)

    def _attribute_checks(self):
        if len(self.func_fps) != len(self.event_fps):
            raise ValueError("Unequal number of func and event files")
        if self.confound_fps is not None and self.confounds is not None:
            raise ValueError("confound_fps and confounds cannot both be provided")
        if self.type not in ["LSS", "LSA"]:
            raise ValueError("Invalid type, must be LSS or LSA")
        if self.type == "LSA":
            if not self.standardize:
                logging.warning(
                    "LSA is typically used with standardization. "
                    "Consider setting standardize=True."
                )
            if self.trial_labels is None:
                raise ValueError("trial_labels must be provided for LSA")
        if self.standardize and self.zscore:
            raise ValueError("standardize and zscore cannot both be True")

    def _preprocess_data(self, func_fp: str) -> np.ndarray:
        """
        Preprocess functional data.

        Parameters
        ----------
        func_fp : str
            Path to functional file.

        Returns
        -------
        y : np.ndarray
            Preprocessed functional data.
        """
        logging.info(f"Preprocessing {func_fp}...")
        y = nib.load(func_fp)
        if self.smooth_fwhm > 0:
            logging.info(f"Smoothing with FWHM={self.smooth_fwhm}...")
            y = nimg.smooth_img(y, fwhm=self.smooth_fwhm)

        y = y.get_fdata()  # (x, y, z, n_scans)

        if self.high_pass:
            logging.info(f"High-pass filtering with cutoff={self.high_pass}...")
            y = butter_highpass(y, cutoff=0.01, fs=1 / self.tr)

        if self.temporal_smooth_fwhm > 0:
            logging.info(f"Smoothing in time with FWHM={self.temporal_smooth_fwhm}...")
            y = gaussian_filter1d(y, self.temporal_smooth_fwhm, axis=-1)

        if self.mask is not None:
            logging.info("Masking...")
            y = y[self.mask]  # (n_voxels_in_mask, n_scans)
        else:
            y = y.reshape(-1, y.shape[-1])  # flatten to (n_voxels, n_scans)

        if self.standardize:
            logging.info("Standardizing to percent signal change...")
            y = standardize_to_psc(y)
        elif self.zscore:
            logging.info("Z-scoring...")
            y = zscore(y, axis=-1)

        y = y.T  # transpose to (n_scans, n_voxels) for GLM

        return y

    def _reshape_to_orig_shape(self, data):
        new_shape = (
            self.original_shape[:-1] + (data.shape[0],)
            if len(data.shape) > 1
            else self.original_shape[:-1]
        )
        if self.mask is not None:
            reshaped_data = np.full(new_shape, np.nan)
            reshaped_data[self.mask] = data.T
        else:
            reshaped_data = data.T.reshape(new_shape)
        return reshaped_data

    def _get_design_matrix_helper(self, run_i: int) -> DesignMatrixHelper:
        logging.info(f"Creating design matrix helper for run {run_i}...")
        design_matrix_helper = DesignMatrixHelper(
            design_fp=self.event_fps[run_i],
            confounds_fp=self.confound_fps[run_i]
            if self.confound_fps is not None
            else None,
            confounds=self.confounds[run_i] if self.confounds is not None else None,
        )
        return design_matrix_helper

    def log_attributes(self):
        for attr in self.__dict__:
            if not isinstance(self.__dict__[attr], (list, np.ndarray)):
                logging.info(f"{attr}: {self.__dict__[attr]}")

    def get_betas(self) -> SingleTrialResult:
        """
        Fit GLM and return betas.

        Returns
        -------
        betas : SingleTrialResult
            Betas from GLM. Betas from all runs are concatenated along the first axis.
            Betas are NOT normalized.
        """
        logging.info("Starting beta estimation with parameters: ")
        self.log_attributes()

        best_hrfs = None
        if self.fit_hrf:
            logging.info("Fitting HRFs")
            best_hrfs = self._find_best_hrf()

        betas = []
        best_fracs = None
        for run_i in range(len(self.func_fps)):
            logging.info(f"Running GLM for run {run_i}...")
            design_matrix_helper = self._get_design_matrix_helper(run_i)
            y = self._preprocess_data(self.func_fps[run_i])

            if self.fit_hrf:
                betas.append(self._fit_best_hrf(design_matrix_helper, y, best_hrfs))
            else:
                betas.append(self._fit(design_matrix_helper, y))

        if self.ridge and self.type == "LSA":
            logging.info("Cross-validating ridge alphas")
            betas, best_fracs = self._cross_validate_ridge(betas)
        else:
            betas = np.concatenate(betas, axis=0)

        betas = self._reshape_to_orig_shape(betas)
        best_hrfs = (
            self._reshape_to_orig_shape(best_hrfs) if best_hrfs is not None else None
        )
        best_fracs = (
            self._reshape_to_orig_shape(best_fracs) if best_fracs is not None else None
        )
        trial_labels = np.concatenate(self.trial_labels) if self.trial_labels else None

        result = SingleTrialResult(
            glm_type=self.type,
            ridge=self.ridge,
            fit_hrf=self.fit_hrf,
            smooth_fwhm=self.smooth_fwhm,
            standardize=self.standardize,
            confounds=self.confounds,
            func_fps=self.func_fps,
            event_fps=self.event_fps,
            betas=betas,
            best_fracs=best_fracs,
            best_hrfs=best_hrfs,
            trial_labels=trial_labels,
        )

        return result

    def _fit(self, design_matrix_helper, y):
        design_matrices = design_matrix_helper.get_design_matrix(
            tr=self.tr,
            n_scans=self.n_scans,
            single_trial=self.type,
            hrf_model="glover",
            condition_rich=True,
        )
        return (
            self._fit_lsa(design_matrices, y)
            if self.type == "LSA"
            else self._fit_lss(design_matrices, y)
        )

    def _fit_best_hrf(self, design_matrix_helper, y, best_hrfs):
        hrf_betas = []
        hrf_masks = []

        design_matrices = design_matrix_helper.get_design_matrix(
            tr=self.tr,
            n_scans=self.n_scans,
            single_trial=self.type,
            hrf_model="hrflib",
            condition_rich=True,
        )
        for hrf_i in np.unique(best_hrfs):
            logging.info(f"Processing HRF {hrf_i}")
            hrf_i_mask = best_hrfs == hrf_i
            y_hrf = y[:, hrf_i_mask]
            design_matrix_hrf = (
                design_matrices[hrf_i]
                if self.type == "LSA"
                else [design_matrix[hrf_i] for design_matrix in design_matrices]
            )
            betas = (
                self._fit_lsa(design_matrix_hrf, y_hrf)
                if self.type == "LSA"
                else self._fit_lss(design_matrix_hrf, y_hrf)
            )
            hrf_betas.append(betas)
            hrf_masks.append(hrf_i_mask)

        if self.ridge and self.type == "LSA":
            best_hrf_betas_shape = (
                len(self.trial_labels[0]),
                len(self.fracs),
                y.shape[1],
            )
        else:
            best_hrf_betas_shape = (len(self.trial_labels[0]), y.shape[1])

        best_hrf_betas = np.full(best_hrf_betas_shape, np.nan)
        for hrf_i, hrf_betas_i in enumerate(hrf_betas):
            best_hrf_betas[..., hrf_masks[hrf_i]] = hrf_betas_i

        return best_hrf_betas

    def _fit_lss(
        self, design_matrices: List[pd.DataFrame], y: np.ndarray
    ) -> np.ndarray:
        if self.limit_to_n_scans:
            y = y[: self.limit_to_n_scans]
            design_matrix_values = [
                design_matrix.values[: self.limit_to_n_scans]
                for design_matrix in design_matrices
            ]
            for i in range(len(design_matrix_values)):
                design_matrix_values[i][int(self.limit_to_n_scans - 10) :] = 0
            design_matrices = [
                pd.DataFrame(design_matrix_values[i], columns=design_matrix.columns)
                for i, design_matrix in enumerate(design_matrices)
            ]
            design_matrices = [
                design_matrix
                for design_matrix in design_matrices
                if design_matrix["target"].sum() > 0
            ]

        def _fit_GLM(design_matrix):
            target_col = design_matrix.columns.get_loc("target")
            X = design_matrix.values
            betas = fit_GLM(X, y)

            return betas[target_col, :]

        with Parallel(n_jobs=self.n_jobs) as parallel:
            run_betas = parallel(
                delayed(_fit_GLM)(design_matrix) for design_matrix in design_matrices
            )

        return np.array(run_betas)

    def _fit_lsa(self, design_matrix: pd.DataFrame, y) -> np.ndarray:
        X = design_matrix.values
        if self.ridge:
            betas_, _ = fracridge(X, y, self.fracs)
        else:
            betas_ = fit_GLM(X, y)

        return betas_[: len(self.trial_labels[0])]

    def _find_best_hrf(self) -> np.ndarray:
        run_r2s = []
        for run_i in range(len(self.func_fps)):
            logging.info(f"Processing run {run_i}")
            design_matrix_helper = self._get_design_matrix_helper(run_i)
            design_matrices = design_matrix_helper.get_design_matrix(
                tr=self.tr,
                n_scans=self.n_scans,
                single_trial="LSA",
                hrf_model="hrflib",
            )

            y = self._preprocess_data(self.func_fps[run_i])

            r2s = []
            for design_matrix in design_matrices:
                X = design_matrix.values
                betas = fit_GLM(X, y)
                y_hat = X @ betas
                r2 = r_squared(y, y_hat)
                r2s.append(r2)

            run_r2s.append(r2s)

        run_r2s = np.array(run_r2s)
        avg_r2s = np.mean(run_r2s, axis=0)  # (n_hrfs, n_voxels)
        best_hrfs = avg_r2s.argmax(axis=0)  # (n_voxels,)

        return best_hrfs

    def _cross_validate_ridge(self, betas):
        n_runs = len(betas)
        val_fracs = {frac: [] for frac in self.regularized_fracs}
        for val_run_i in range(n_runs):
            # one run is left out for validation set (unregularized)
            val_run_trial_labels = self.trial_labels[val_run_i]
            # last betas are unregularized
            val_run_betas = betas[val_run_i][:, -1]

            # remaining runs are used as "regularized training set"
            train_run_trial_labels = np.concatenate(
                np.delete(self.trial_labels, val_run_i, axis=0), axis=0
            )
            # last betas are unregularized, leave out
            train_run_betas = np.concatenate(
                np.delete(betas, val_run_i, axis=0), axis=0
            )[:, :-1]

            # get labels that are in both train and val runs
            labels_in_both = train_run_trial_labels[
                np.isin(train_run_trial_labels, val_run_trial_labels)
            ]

            # average betas for each label in both train and val runs
            trial_betas = {label: {} for label in labels_in_both}
            for label in labels_in_both:
                trial_betas[label]["train"] = np.nanmean(
                    train_run_betas[train_run_trial_labels == label], axis=0
                )
                trial_betas[label]["val"] = np.nanmean(
                    val_run_betas[val_run_trial_labels == label], axis=0
                )

            # compute squared error for each different frac value
            squared_errors = {frac: [] for frac in self.regularized_fracs}
            for frac_i, frac in enumerate(self.regularized_fracs):
                for label in labels_in_both:
                    squared_error = (
                        trial_betas[label]["train"][frac_i] - trial_betas[label]["val"]
                    ) ** 2
                    squared_errors[frac].append(squared_error)

            # compute mean squared error for each frac value
            for frac in self.regularized_fracs:
                val_fracs[frac].append(np.nanmean(squared_errors[frac], axis=0))

        # compute mean squared error across runs for each voxel
        val_fracs = {
            frac: np.nanmean(val_fracs[frac], axis=0) for frac in self.regularized_fracs
        }
        val_fracs = np.array(list(val_fracs.values()))

        # choose best frac value
        best_frac_index = np.argmin(val_fracs, axis=0)

        # get betas for best frac value
        best_betas = np.concatenate(betas, axis=0)[
            :, best_frac_index, np.arange(best_frac_index.shape[0])
        ]

        return best_betas, best_frac_index


def mean_scaling(Y, axis=0):
    """
    Scaling of the data to have percent of baseline change along the specified axis.

    Parameters
    ----------
    Y : array of shape (n_time_points, n_voxels)
       The input data.
    axis : int, optional
        Axis along which the scaling mean should be calculated. Default=0.

    Returns
    -------
    Y : array of shape (n_time_points, n_voxels),
       The data after mean-scaling, de-meaning and multiplication by 100.
    """
    mean = Y.mean(axis=axis)
    mean = np.maximum(mean, 1)
    Y = 100 * (Y / mean - 1)
    return Y


def fit_ARP(voxel_residuals, lags):
    """
    Fits an AR model to the residuals of a voxel and returns the coefficients.

    Parameters:
    -----------
    voxel_residuals : numpy array
        Array of shape (n_time_points,)
    lags : int
        Number of lags to use in the AR model.

    Returns:
    --------
    coefs : numpy array
        Array of shape (lags,)
    """
    model = AutoReg(voxel_residuals, lags=lags)
    model_fit = model.fit()

    return model_fit.params[1:]


def whiten(X, coefs):
    """
    Whitens X using coefs (as in NiLearn).

    Parameters:
    -----------
    X : numpy array
        Array of shape (N, P)
    coefs : numpy array
        Array of shape (P,)
    Returns:
    --------
    X : numpy array
        Array of shape (N, P)
    """

    X = np.asarray(X, np.float64)
    whitened_X = X.copy()
    for i in range(len(coefs)):
        whitened_X[(i + 1) :] = whitened_X[(i + 1) :] - coefs[i] * X[0 : -(i + 1)]
    return whitened_X


def cluster_coefs(coefs, max_bins, bins=100):
    """
    Clusters AR coefficients.

    Parameters:
    -----------
    coefs : numpy array
        Array of shape (n_voxels, n_lags)
    max_bins : int
        Maximum number of bins to use in clustering.
    bins : int
        Number of bins to use in clustering.

    Returns:
    --------
    clusters : numpy array
        Array of shape (bins,)
    """

    if coefs.shape[1] == 1:
        # Simply rounds coefs to integer values and bins them into max_bins bins
        for idx in range(len(coefs)):
            coefs[idx] = (coefs[idx] * bins).astype(int) * 1.0 / bins
        clusters = np.array([str(val) for val in coefs])
    else:
        n_clusters = np.min([bins, max_bins])
        kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(coefs)
        coefs = kmeans.cluster_centers_[kmeans.labels_]

        # Create a set of rounded values for the labels with _ between
        # each coefficient
        cluster_labels = kmeans.cluster_centers_.copy()
        cluster_labels = np.array(
            ["_".join(map(str, np.round(a, 2))) for a in cluster_labels]
        )
        # Create labels and coef per voxel
        clusters = np.array([cluster_labels[i] for i in kmeans.labels_])

    return clusters


def fit_GLM(X, y, ar_p=0, n_jobs=1, coefs=None, coef_cluster_bins=100):
    """Fits a GLM to data.

    Parameters
    ----------
    X : design matrix, numpy array
        Array of shape (N, P)
    y : voxel time course data, numpy array
        Array of shape (N, V)
    ar_p : int
        Order of the AR model to use for whitening.
    n_jobs : int
        Number of jobs to use for parallelization.
    coefs : numpy array
        Array of shape (V, ar_p), if provided, will be used for whitening.
    coef_cluster_bins : int
        Number of bins to use for clustering the AR coefficients.

    Returns
    -------
    betas : numpy array
        Array of shape (P, V)
    """

    if coefs is not None:
        X = whiten(X, coefs)
        y = whiten(y, coefs)

    # fit GLM
    betas = np.linalg.inv(X.T @ X) @ X.T @ y

    if ar_p > 0:
        residuals = y - X @ betas

        with Parallel(n_jobs=n_jobs, verbose=2) as parallel:
            # fit AR model
            logging.info("Fitting AR models ...")
            ar_coefs = parallel(
                delayed(fit_ARP)(residuals[:, voxel_i], ar_p)
                for voxel_i in range(residuals.shape[1])
            )
            ar_coefs = np.array(ar_coefs)

            logging.info("Clustering AR coefficients ...")
            clusters = cluster_coefs(
                ar_coefs, max_bins=y.shape[1], bins=coef_cluster_bins
            )
            unique_clusters = np.unique(clusters)

            logging.info("Fitting whitened GLMs ...")
            cluster_betas = parallel(
                delayed(fit_GLM)(
                    X,
                    y[:, clusters == cluster],
                    coefs=ar_coefs[clusters == cluster, :].mean(axis=0),
                )
                for cluster in unique_clusters
            )

        cluster_indices = np.array(
            [np.where(clusters == cluster)[0] for cluster in unique_clusters]
        )
        betas = np.zeros((cluster_betas[0].shape[0], y.shape[1]))
        for cluster_i, cluster_betas_ in enumerate(cluster_betas):
            betas[:, cluster_indices[cluster_i]] = cluster_betas_

    return betas


import numpy as np

def design_variance(X, which_predictor=None):
    """Returns the design variance for a predictor, contrast, or full estimator.

    Parameters
    ----------
    X : numpy array
        Design matrix of shape (N, P)
    which_predictor : int, array-like, or None
        - If int: index of predictor
        - If array: contrast vector
        - If None: returns trace-based variance across all parameters

    Returns
    -------
    des_var : float
        Design variance (or trace-based variance for full estimator)
    """
    XtX_inv = np.linalg.inv(X.T @ X)

    if which_predictor is None:
        # Return total estimator variance (sum of variances of all parameters)
        return np.trace(XtX_inv)

    if isinstance(which_predictor, int):
        c = np.zeros(X.shape[1])
        c[which_predictor] = 1
    else:
        c = np.asarray(which_predictor)

    return c @ XtX_inv @ c.T

def design_efficiency(X, which_predictor=None):
    """Returns the design efficiency for a predictor, contrast, or full estimator.
    
    Efficiency is defined as the inverse of the design variance.
    """
    var = design_variance(X, which_predictor)
    return 1 / var if var != 0 else 0


def betas_to_ts(X, y, betas, contrasts):
    """Returns the t-values of one or more contrasts.

    Parameters
    ----------
    X : design matrix, numpy array
        Array of shape (N, P)
    y : voxel time course data, numpy array
        Array of shape (N,)
    betas : numpy array
        Array of shape (P,)
    contrast : numpy array or list of numpy arrays
        Array of shape (P,) or list of arrays of shape (P,)

    Returns
    -------
    t_vals : numpy array
        Array of shape (N,)
    """

    contrasts = contrasts if isinstance(contrasts, list) else [contrasts]

    y_hat = X @ betas
    sigma_hat = np.sum((y - y_hat) ** 2, axis=0) / (y.shape[0] - X.shape[-1])

    t_vals = []
    for contrast in contrasts:
        contrast_beta = contrast.dot(betas)
        t_vals.append(contrast_beta / np.sqrt(sigma_hat * design_variance(X, contrast)))

    return t_vals


def r_squared(y, y_hat):
    """Returns the R^2 value of the model.

    Parameters
    ----------
    y : numpy array
        Array of shape (N,)
    y_hat : numpy array
        Array of shape (N,)

    Returns
    -------
    r_squared : float
        R^2 value of the model.
    """
    mean = np.mean(y, axis=0)

    r_squared = 1 - (np.sum((y - y_hat) ** 2, axis=0) / np.sum((y - mean) ** 2, axis=0))
    return r_squared


def create_contrasts(n_predictors, column_names):
    """
    Creates a dictionary of contrast vectors.

    Parameters:
    -----------
    n_predictors : int
        Number of predictors in the design matrix.
    column_names : list
        List of strings containing the names of the predictors.

    Returns:
    --------
    contrasts : dict
        Dictionary of contrast vectors.
    """
    contrast_matrix = np.eye(n_predictors)
    contrasts = dict(
        [(column, contrast_matrix[i]) for i, column in enumerate(column_names)]
    )

    return contrasts
