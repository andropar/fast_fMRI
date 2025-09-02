from math import comb
from re import L
import numpy as np
import pandas as pd
from nilearn.glm.first_level import make_first_level_design_matrix
from src.simulation import NonLinearHRF
from src.utils import df_from_url
from typing import Union, List


class DesignMatrixHelper:
    """
    Helper class for creating design matrices.

    Attributes
    ----------
    design_fp : str
        Path to the design matrix tsv file (BIDS style).
    confounds_fp : str, optional
        Text file of confounds to use in the design matrix 
        or Array of confounds to use in the design matrix
        or None (default) if no confounds are to be used.
        Mutually exclusive with confounds.
    confounds : np.ndarray, optional
        Array of confounds to use in the design matrix, by default None.
        Mutually exclusive with confounds_fp.
    """

    def __init__(self, design_fp: str, confounds_fp: str = None, confounds: np.ndarray = None):
        assert (confounds_fp is None) or (confounds is None), "confounds_fp and confounds are mutually exclusive!"

        self.design = pd.read_csv(design_fp, delimiter="\t")
        self.confounds = np.loadtxt(confounds_fp) if isinstance(confounds_fp, str) else confounds
        self.hrflib = self.get_hrflib()

    @staticmethod
    def get_hrflib(
        hrflib_url: str = "https://raw.githubusercontent.com/kendrickkay/GLMdenoise/master/utilities/getcanonicalhrflibrary.tsv",
        rescale_amplitude: bool = True,
        resample_to_tr: bool = False,
        tr: float = 1.5,
        dtype=np.single,
    ) -> np.ndarray:
        """
        Get HRF library from Kendrick Kay's github repository.
        optionally rescale amplitudes of all HRFs to 1 (recommended) and resample to a specific TR (not recommended).
        """
        hrflib = np.array(df_from_url(hrflib_url, sep="\t", header=None))
        if resample_to_tr:  # resample to our TR
            sampleinds = np.arange(0, hrflib.shape[0], tr * 10, dtype=np.int16)
            hrflib = hrflib[sampleinds, :]
        if rescale_amplitude:  # rescale all HRFs to a peak amplitude of 1
            hrflib = hrflib / np.max(hrflib, axis=0)
        return hrflib.astype(dtype)

    @staticmethod
    def df_to_boxcar_design(
        design_df: pd.DataFrame, frametimes_microseconds: np.ndarray, constant: bool = False
    ) -> pd.DataFrame:
        """
        Make boxcar design matrix from data frame with one regressor for each trial_type (and no constant).
        CAVEAT: nilearn sorts the conditions alphabetically, not by onset.
        """
        dropcols = [] if constant else ["constant"]
        return make_first_level_design_matrix(
            frame_times=frametimes_microseconds,
            events=design_df,
            hrf_model=None,
            drift_model=None,
            high_pass=None,
            drift_order=None,
            oversampling=1,
        ).drop(columns=dropcols)

    @staticmethod
    def create_nonlinear_design_matrix(
        design_matrix: pd.DataFrame,
        hrf_model: str,
        onsets: pd.Series,
        conditions: pd.Series,
        n_scans: int,
        tr: float,
        stim_dur: float
    ):
        """
        Turns a linear design matrix into a non-linear design matrix, by using neural  
        activity time courses from the Delayed Gain Normalization model as the basis 
        for convolution with the HRF (instead of a boxcar stimulus train).
        """
        unique_conditions = conditions.unique()
        if "dispersion" in hrf_model and "derivative" in hrf_model:
            condition_labels = design_matrix.columns[0::3][: len(unique_conditions)]
        elif "dispersion" in hrf_model or "derivative" in hrf_model:
            condition_labels = design_matrix.columns[0::2][: len(unique_conditions)]
        else:
            condition_labels = design_matrix.columns[0::1][: len(unique_conditions)]

        hrf, disp, time_der = NonLinearHRF()(
            onsets, conditions, condition_labels, n_scans, tr, stim_dur
        )
        tmp_design_matrix = design_matrix.values
        for i in range(len(unique_conditions)):
            if "dispersion" in hrf_model and "derivative" in hrf_model:
                tmp_design_matrix[:, 3 * i] = hrf[:, i]
                tmp_design_matrix[:, 3 * i + 2] = disp[:, i]
                tmp_design_matrix[:, 3 * i + 1] = time_der[:, i]
            elif "dispersion" in hrf_model:
                tmp_design_matrix[:, 2 * i] = hrf[:, i]
                tmp_design_matrix[:, 2 * i + 1] = disp[:, i]
            elif "derivative" in hrf_model:
                tmp_design_matrix[:, 2 * i] = hrf[:, i]
                tmp_design_matrix[:, 2 * i + 1] = time_der[:, i]
            else:
                tmp_design_matrix[:, i] = hrf[:, i]
        design_matrix = pd.DataFrame(
            tmp_design_matrix, columns=design_matrix.columns, index=design_matrix.index
        )

        return design_matrix

    def convolve_designmat(self, design_matrix, n_hrfs, n_trs, microtime_factor, rescale_hrflib_amplitude=True):
        """
        Convolve a boxcar design matrix with each hrf in self.hrflib.
        Returns array of shape (nhrfs, ntrs, ntrials)
        """
        convolved_ups = np.zeros(shape=(n_hrfs, n_trs * microtime_factor, design_matrix.shape[1]))
        for hrf_i in range(n_hrfs):
            conv_thishrf_ups = np.apply_along_axis(
                lambda m: np.convolve(m, self.hrflib[:, hrf_i], mode="full"),
                arr=design_matrix,
                axis=0,
            )[: n_trs * microtime_factor, :]
            if rescale_hrflib_amplitude:
                conv_thishrf_ups = conv_thishrf_ups / conv_thishrf_ups.max(axis=0)
            convolved_ups[hrf_i] = conv_thishrf_ups
        convolved_designmat = convolved_ups[:, ::microtime_factor, :]
        return convolved_designmat

    def add_interaction(self, design_matrix, onsets, conditions, n_scans, tr, stim_dur):
        """
        Add interaction term for LSS analysis, i.e. how does the target trial interact with its surrounding trial.
        Interaction is modeled for the previous 2 trials and the next 4 trials. The regressor represents the difference 
        in signal if there would be an interaction with the surrounding trials. 

        Only works with LSS!
        """
        # find target condition

        # find surrounding conditions

        # create zero filled interaction regressor

        # add target condition regressor to non-target regressor to get (convolved) baseline

        # compute neural activity time course for target, if surrounding conditions interact

        # convolve neural activity time course with HRF

        # subtract baseline from convolved neural activity time course

        # add interaction regressor to design matrix

        # hrf, disp, time_der = NonLinearHRF()(
        #     onsets, conditions, condition_labels, n_scans, tr, stim_dur
        # )
        # tmp_design_matrix = design_matrix.values
        # for i in range(len(unique_conditions)):
        #     tmp_design_matrix[:, i] = hrf[:, i]
        # design_matrix = pd.DataFrame(
        #     tmp_design_matrix, columns=design_matrix.columns, index=design_matrix.index
        # )

        pass

    def create_design_matrix(
        self,
        design_df: pd.DataFrame,
        condition_col_name: str,
        frame_times: np.array,
        hrf_model: str,
        n_scans: int,
        tr: float,
        non_linear: bool,
        add_interaction: bool = False
    ):
        conditions = design_df[condition_col_name]
        duration = design_df["duration"]
        onsets = design_df["onset"]
        events = pd.DataFrame(
            {"onset": onsets, "duration": duration, "trial_type": conditions}
        ) 

        result = None
        if hrf_model == 'hrflib':
            boxcar = self.df_to_boxcar_design(events, np.arange(0, n_scans * tr, 0.1))
            hrf_desmats = self.convolve_designmat(boxcar, self.hrflib.shape[1], n_scans, int(tr / 0.1))
            basic_desmat = make_first_level_design_matrix(
                frame_times,
                events,
                drift_model='cosine',
                hrf_model='glover',
                add_regs=self.confounds
            )
            # add cosine drifts and confounds to each hrf design matrix
            result = []
            for desmat in hrf_desmats:
                new_df_cols = list(boxcar.columns) + list(basic_desmat.columns[desmat.shape[-1]:])
                new_desmat = np.concatenate(
                    (desmat, basic_desmat.values[:, desmat.shape[-1]:]), axis=1
                )
                new_desmat = pd.DataFrame(new_desmat, columns=new_df_cols, index=basic_desmat.index)
                result.append(new_desmat)
        else:   
            result = make_first_level_design_matrix(
                frame_times,
                events,
                drift_model="cosine",
                hrf_model=hrf_model,
                add_regs=self.confounds,
            )

        if non_linear:
            if isinstance(result, list):
                result = [self.create_nonlinear_design_matrix(d, hrf_model, onsets, conditions, n_scans, tr, duration[0]) for d in result]
            else:
                result = self.create_nonlinear_design_matrix(result, hrf_model, onsets, conditions, n_scans, tr, duration[0])
    
        if add_interaction:
            if isinstance(result, list):
                result = [self.add_interaction(d, onsets, conditions, n_scans, tr, duration[0]) for d in result]
            else:
                result = self.add_interaction(result, onsets, conditions, n_scans, tr, duration[0])

        return result

    def get_design_matrix(
        self,
        tr: float,
        n_scans: int,
        non_linear: bool = False,
        single_trial: str = None,
        on_off: bool = False,
        hrf_model: str = "glover",
        condition_rich: bool = False,
        add_interaction: bool = False,
    ) -> Union[pd.DataFrame, List[pd.DataFrame]]:
        """
        Creates design matrix with given conditions.

        Parameters
        ----------
        non_linear : bool
            Whether to use simulated neural activity as the basis for HRF regressors.
        single_trial: bool
            One of [LSS, LSA] or None.
        condition_col_name: str
            Name of the column in the design tsv that contains the condition labels.
        hrf_model: str
            Name of HRF model to use ("spm" or "glover", with "+ derivative" and "+ dispersion" optionally),
            or 'hrflib' for getting design matrices for every HRF in the HRF library used in GLMsingle,
            or None for just the stimulus train. 

        Returns
        -------
        design_matrix : pd.DataFrame or list of pd.DataFrame, depending on whether single_trial is True
        """
        assert single_trial in [None, "LSS", "LSA", "LSS-runavg"]

        frame_times = np.arange(n_scans) * tr
        result = None

        if single_trial == "LSS":
            single_trial_designs = []

            for row_i in range(len(self.design)):
                single_trial_df = self.design.copy()
                if condition_rich:
                    single_trial_df.at[row_i, "trial_name"] = "target"
                    single_trial_df.loc[single_trial_df.index != row_i, "trial_name"] = "non-target"
                    design_matrix = self.create_design_matrix(single_trial_df, 'trial_name', frame_times, hrf_model, n_scans, tr, non_linear, add_interaction)
                else:
                    single_trial_df.at[row_i, "trial_category"] = "target"
                    design_matrix = self.create_design_matrix(single_trial_df, 'trial_category', frame_times, hrf_model, n_scans, tr, non_linear, add_interaction)
                single_trial_designs.append(design_matrix)

            result = single_trial_designs
        elif single_trial == "LSA":
            single_trial_df = self.design.copy()
            for row_i in range(len(self.design)):
                single_trial_df.at[row_i, "trial_name"] = single_trial_df['trial_name'].iloc[row_i] + '_' + str(row_i)
            design_matrix = self.create_design_matrix(single_trial_df, 'trial_name', frame_times, hrf_model, n_scans, tr, non_linear)
            result = design_matrix
        elif single_trial == "LSS-runavg":
            single_trial_designs = []

            for trial_name in np.unique(self.design['trial_name']):
                single_trial_df = self.design.copy()
                single_trial_df.loc[single_trial_df['trial_name'] == trial_name, 'trial_category'] = 'target'
                design_matrix = self.create_design_matrix(single_trial_df, 'trial_category', frame_times, hrf_model, n_scans, tr, non_linear)
                single_trial_designs.append(design_matrix)
            
            result = single_trial_designs
        else:
            if on_off:
                design_df = self.design.copy()
                design_df['trial_category'] = 'target'
                design_matrix = self.create_design_matrix(design_df, 'trial_category', frame_times, hrf_model, n_scans, tr, non_linear)
                result = design_matrix
            else:                
                design_matrix = self.create_design_matrix(self.design, 'trial_category', frame_times, hrf_model, n_scans, tr, non_linear)
                result = design_matrix

        return result


def combine_design_matrices(
    design_matrices: List[pd.DataFrame],
    n_regressors: int = 12,
    n_confounds: int = 6,
    n_drifts: int = 8,
    n_constants: int = 1
) -> pd.DataFrame:
    """
    Combines multiple design matrices into a single large one.
    """

    desmat_shape = design_matrices[0].values.shape
    n_runs = len(design_matrices)

    combined_design_matrix = np.zeros(
        (
            desmat_shape[0] * n_runs,
            n_regressors + n_confounds * n_runs + n_drifts * n_runs + n_constants * n_runs,
        )
    )
    for i, design_matrix in enumerate(design_matrices):
        design_matrix = design_matrix.values

        combined_design_matrix[
            i * desmat_shape[0] : (i + 1) * desmat_shape[0], :n_regressors
        ] = design_matrix[:, :n_regressors]

        combined_design_matrix[
            i * desmat_shape[0] : (i + 1) * desmat_shape[0],
            n_regressors + i * n_confounds : n_regressors + (i + 1) * n_confounds,
        ] = design_matrix[:, n_regressors : n_regressors + n_confounds]

        combined_design_matrix[
            i * desmat_shape[0] : (i + 1) * desmat_shape[0],
            n_regressors
            + n_confounds * n_runs
            + i * n_drifts : n_regressors
            + n_confounds * n_runs
            + (i + 1) * n_drifts,
        ] = design_matrix[
            :, n_regressors + n_confounds : n_regressors + n_confounds + n_drifts
        ]

        combined_design_matrix[
            i * desmat_shape[0] : (i + 1) * desmat_shape[0],
            n_regressors
            + n_confounds * n_runs
            + n_drifts * n_runs
            + i * n_constants : n_regressors
            + n_confounds * n_runs
            + n_drifts * n_runs
            + (i + 1) * n_constants,
        ] = design_matrix[
            :,
            n_regressors
            + n_confounds
            + n_drifts : n_regressors
            + n_confounds
            + n_drifts
            + n_constants,
        ]

    design_cols = design_matrices[0].columns

    combined_design_matrix_df = pd.DataFrame(
        combined_design_matrix,
        columns=[col for col in design_cols[:n_regressors]] + [
            "{}_{}".format(col, i)
            for i in range(n_runs)
            for col in design_cols[n_regressors : n_regressors + n_confounds]
        ] + [
            "{}_{}".format(col, i)
            for i in range(n_runs)
            for col in design_cols[n_regressors + n_confounds : n_regressors + n_confounds + n_drifts]
        ] + [
            "{}_{}".format(col, i)
            for i in range(n_runs)
            for col in design_cols[n_regressors + n_confounds + n_drifts : n_regressors + n_confounds + n_drifts + n_constants]
        ]
    )

    return combined_design_matrix_df

    