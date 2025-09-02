import nilearn.image as nimg
import numpy as np
import pandas as pd
import nibabel as nib
from bids import BIDSLayout

class FastFMRIDataHelperBIDS:
    def __init__(self, bids_dir):
        self.bids = BIDSLayout(bids_dir, derivatives=True)

    def get_subjects(self):
        return self.bids.get_subjects()

    def get_tr(self, subject):
        """
        Get the TR for a subject.
        """
        return self.get_metadata(subject)[0]["RepetitionTime"]

    def get_n_scans(self, subject):
        return nib.load(self.get_func(subject)[0]).shape[-1]

    def get_metadata(self, subject):
        func_files = self.get_func(subject)
        func_metadata = [self.bids.get_metadata(f) for f in func_files]

        return func_metadata

    def get_anat(self, subject, fmriprep: bool = True):
        return self.bids.get(
            subject=subject,
            scope="derivatives" if fmriprep else 'raw',
            suffix="T1w",
            extension="nii.gz",
            return_type="file",
        )[0]
    
    def get_wbref(self, subject):
        return self.bids.get(
            subject=subject,
            scope='raw',
            task='wbref',
            suffix='bold',
            extension='nii.gz',
            return_type='file'
        )

    def get_fmriprep_brain_mask(self, subject, space='T1w', return_type="np"):
        """
        Get the brain mask for a subject. Additional kwargs are passed to the bids.get method.

        Parameters
        ----------
        subject : str
            The subject to get the brain mask for.
        space : str
            The space to get the brain mask for.
        return_type : str
            The return type (either 'fp' for a file path or 'np' for a numpy array).
        """
        if return_type not in ["fp", "np"]:
            raise ValueError("return_type must be either 'fp' or 'np'.")

        fps = self.bids.get(
            subject=subject,
            scope="derivatives",
            suffix="mask",
            extension="nii.gz",
            return_type="file",
            space=space,
        )
        fp = fps[0] if space == "T1w" else fps[1]

        if return_type == "np":
            func_fp = self.get_fmriprep_preprocessed_func(subject, space=space)[0].replace(
                "_desc-preproc_bold", "_boldref"
            )
            resampled_mask = nimg.resample_to_img(fp, func_fp, interpolation="nearest")
            return resampled_mask.get_fdata().astype(bool)
        elif return_type == "fp":
            return fp

    def get_soas(self, subject):
        """
        Get the SOAs available for a subject.
        """
        func_metadata = self.get_metadata(subject)
        soas = [m["SOA"] for m in func_metadata if m["SOA"] is not None]

        return np.unique(soas)

    def get_runs_for_soa(self, subject, soa):
        """
        Get the runs for a given SOA.
        """
        func_metadata = self.get_metadata(subject)
        runs = [run_i for run_i, m in enumerate(func_metadata) if m["SOA"] == soa]

        return runs

    def get_func(self, subject, task="fixation", **kwargs):
        """
        Get the functional data for a subject and task. Additional kwargs are passed to the bids.get method.

        Parameters
        ----------
        subject : str
            The subject to get the trial labels for.
        task : str, optional
            The task to get the trial labels for, by default "fixation"
        SOA : str, optional
            The SOA to get the trial labels for, by default None. If None, will return data to
            all SOAs.
        """
        return self.bids.get(
            subject=subject,
            task=task,
            scope="raw",
            suffix="bold",
            extension="nii.gz",
            return_type="file",
            **kwargs,
        )

    def get_fmriprep_preprocessed_func(
        self, subject, task="fixation", space="T1w", **kwargs
    ):
        """
        Get the fmriprep-preprocessed functional data for a subject and task.
        Additional kwargs are passed to the bids.get method. Will return data
        for all SOAs, unless SOA is specified in kwargs!
        """
        fps = self.bids.get(
            subject=subject,
            task=task,
            scope="derivatives",
            space=space,
            suffix="bold",
            extension="nii.gz",
            return_type="file",
        )

        if "SOA" in kwargs:
            soa = kwargs["SOA"]
            runs = self.get_runs_for_soa(subject, soa)
            fps = [fps[i] for i in runs]

        return fps

    def get_events(self, subject, task="fixation", **kwargs):
        """
        Get the events for a subject and task. Additional kwargs are passed to the bids.get method.

        Parameters
        ----------
        subject : str
            The subject to get the trial labels for.
        task : str, optional
            The task to get the trial labels for, by default "fixation"
        SOA : str, optional
            The SOA to get the trial labels for, by default None. If None, will return data to
            all SOAs.
        """
        func_fps = self.get_func(subject, task=task, **kwargs)
        event_fps = [
            func_fp.replace("bold.nii.gz", "events.tsv") for func_fp in func_fps
        ]

        return event_fps

    def get_trial_labels(
        self,
        subject,
        task="fixation",
        column="trial_name",
        concat: bool = False,
        **kwargs,
    ):
        """
        Get the trial labels for a subject and task. Additional kwargs are passed to the bids.get method.

        Parameters
        ----------
        subject : str
            The subject to get the trial labels for.
        task : str, optional
            The task to get the trial labels for, by default "fixation"
        column : str, optional
            The column to get the trial labels from, by default "trial_name". Depends on the
            events.tsv file you are using.
        concat : bool, optional
            Whether to concatenate the trial labels across runs, by default False.
        SOA : str, optional
            The SOA to get the trial labels for, by default None. If None, will return data to
            all SOAs.
        """
        event_fps = self.get_events(subject, task=task, **kwargs)
        trial_labels = [pd.read_csv(fp, sep="\t")[column].values for fp in event_fps]
        if concat:
            trial_labels = np.concatenate(trial_labels)

        return trial_labels

    def get_fmriprep_confounds(
        self, subject, task="fixation", return_type="fp", **kwargs
    ):
        """
        Get the fmriprep confounds for a subject and task. Additional kwargs are passed to the bids.get method.

        Parameters
        ----------
        subject : str
            The subject to get the trial labels for.
        task : str, optional
            The task to get the trial labels for, by default "fixation"
        return_type : str, optional
            The return type, by default 'fp'. Can be 'fp' for filepaths or 'df' for dataframes.
        SOA : str, optional
            The SOA to get the trial labels for, by default None. If None, will return data to
            all SOAs.
        """
        if return_type not in ["fp", "df"]:
            raise ValueError(f"return_type must be 'fp' or 'df', not {return_type}")

        fps = self.bids.get(
            subject=subject,
            task=task,
            scope="derivatives",
            extension=".tsv",
            return_type="file",
        )

        if "SOA" in kwargs:
            soa = kwargs["SOA"]
            runs_for_soa = self.get_runs_for_soa(subject, soa)
            fps = [fps[i] for i in runs_for_soa]

        if return_type == "fp":
            return fps
        elif return_type == "df":
            return [pd.read_csv(fp, sep="\t") for fp in fps]


