import os
from datetime import datetime

import numpy as np
from nipype import DataGrabber, DataSink, MapNode, Node, SelectFiles, Workflow
from nipype.algorithms.confounds import TSNR
from nipype.algorithms.rapidart import ArtifactDetect
from nipype.interfaces import fsl, io, utility
from nipype.interfaces.fsl import (
    BET,
    FLIRT,
    MCFLIRT,
    SUSAN,
    ApplyMask,
    ExtractROI,
    FSLCommand,
    ImageMaths,
    PlotMotionParams,
    Split,
    Threshold,
)
from nipype.interfaces.spm import NewSegment, SPMCommand
from nipype.pipeline import Node, Workflow
# from niworkflows.func.util import init_bold_reference_wf
from niworkflows.interfaces.itk import MCFLIRT2ITK
from scipy import ndimage
from scipy.signal import butter, filtfilt
from sdcflows.utils.wrangler import find_estimators
from sdcflows.workflows.apply.correction import init_unwarp_wf  
from sdcflows.workflows.apply.registration import init_coeff2epi_wf


def get_basic_preprocessing_workflow(
    subject,
    func_fps,
    anat_fp,
    out_dir,
    wbref_fp=None,
    fmap_fps=None,
    encoding_file="/data/fast_fMRI_data/workdirs/basic_preproc_test/acq_params.txt",
    workdir=None,
    debug=False,
):
    wf = Workflow(
        name=f"preprocessing_{subject}",
        base_dir="/data/fast_fMRI_data/workdirs/nipype/{}".format(
            datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        if workdir is None
        else workdir,
    )

    os.makedirs(out_dir, exist_ok=True)

    sink = Node(
        io.DataSink(
            base_directory=out_dir,
            container=f"sub-{subject}",
        ),
        name="sink",
    )

    if wbref_fp:
        align_wbref_to_anat = Node(
            fsl.EpiReg(
                epi=wbref_fp[0],
                t1_head=anat_fp,
                t1_brain=anat_fp,
                out_base="wbref_aligned",
            ),
            name="align_wbref",
        )
        wf.add_nodes([align_wbref_to_anat])

    align_anat_to_std = Node(
        fsl.FLIRT(
            in_file=anat_fp,
            reference=fsl.Info.standard_image("MNI152_T1_2mm_brain.nii.gz"),
            out_file="anat_aligned_to_std.nii.gz",
            out_matrix_file=f"sub-{subject}_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.mat",
            dof=12,
            interp="trilinear",
        ),
        name="align_anat_to_std",
    )
    wf.add_nodes([align_anat_to_std])
    wf.connect(align_anat_to_std, "out_file", sink, "anat.@anat_aligned_to_std")
    wf.connect(align_anat_to_std, "out_matrix_file", sink, "anat.@anat_to_std_xfm")

    invert_anat_to_std_xfm = Node(
        fsl.ConvertXFM(
            out_file=f"sub-{subject}_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.mat",
            invert_xfm=True,
        ),
        name="invert_anat_to_std_xfm",
    )
    wf.add_nodes([invert_anat_to_std_xfm])
    wf.connect(align_anat_to_std, "out_matrix_file", invert_anat_to_std_xfm, "in_file")
    wf.connect(
        invert_anat_to_std_xfm, "out_file", sink, "anat.@std_aligned_to_anat_xfm"
    )

    if debug:
        func_fps = func_fps[:1]

    for run_i, func_fp in enumerate(func_fps):
        run_id = str(run_i + 1).zfill(2)

        mcflirt = Node(
            fsl.MCFLIRT(
                in_file=func_fp,
                out_file=f"sub-{subject}_task-fixation_run-{run_id}_desc-preproc_bold.nii.gz",
                ref_vol=0,
                save_mats=True,
                save_plots=True,
            ),
            name=f"mcflirt_{run_id}",
        )
        wf.connect(mcflirt, "par_file", sink, f"func.@par_file_{run_id}")

        func_firstvol = Node(
            fsl.ExtractROI(
                t_min=0,
                t_size=1,
                roi_file=f"sub-{subject}_task-fixation_run-{run_id}_boldref.nii.gz",
            ),
            name=f"func_first_vol_{run_id}",
        )
        wf.connect(mcflirt, "out_file", func_firstvol, "in_file")

        fmap_fp = (
            func_fp.replace("func", "fmap")
            .replace("task-fixation", "dir-PA")
            .replace("bold", "epi")
            if fmap_fps is None
            else fmap_fps[run_i]
        )
        fmap_firstvol = Node(
            fsl.ExtractROI(
                t_min=0,
                t_size=1,
                in_file=fmap_fp,
                roi_file=f"fmap_first_vol_{run_id}.nii.gz",
            ),
            name=f"fmap_first_vol_{run_id}",
        )

        merge = Node(
            fsl.Merge(dimension="t", merged_file=f"merged_{run_id}.nii.gz"),
            name=f"merge_{run_id}",
        )

        merge_fmap_func_outputs = Node(
            utility.Merge(2), name=f"merge_fmap_func_outputs_{run_id}"
        )
        wf.connect(
            func_firstvol,
            "roi_file",
            merge_fmap_func_outputs,
            "in1",
        )
        wf.connect(fmap_firstvol, "roi_file", merge_fmap_func_outputs, "in2")
        wf.connect(merge_fmap_func_outputs, "out", merge, "in_files")

        topup = Node(
            fsl.TOPUP(
                encoding_file=encoding_file,
            ),
            name=f"topup_{run_id}",
        )

        wf.connect(merge, "merged_file", topup, "in_file")

        applytopup = Node(
            fsl.ApplyTOPUP(
                encoding_file=encoding_file,
                method="jac",
                out_corrected=f"sub-{subject}_task-fixation_run-{run_id}_desc-preproc_bold.nii.gz",
            ),
            name=f"applytopup_{run_id}",
        )
        wf.connect(mcflirt, "out_file", applytopup, "in_files")
        wf.connect(topup, "out_fieldcoef", applytopup, "in_topup_fieldcoef")
        wf.connect(topup, "out_movpar", applytopup, "in_topup_movpar")

        distcorr_firstvol_nonskullstripped = Node(
            fsl.ExtractROI(
                t_min=0,
                t_size=1,
                roi_file=f"sub-{subject}_task-fixation_run-{run_id}_boldref_nonskull.nii.gz",
            ),
            name=f"distcorr_firstvol_nonskull_{run_id}",
        )
        wf.connect(
            applytopup,
            "out_corrected",
            distcorr_firstvol_nonskullstripped,
            "in_file",
        )

        bet_mask = Node(
            fsl.BET(
                frac=0.15,
                padding=True,
                mask=True,
            ),
            name=f"bet_{run_id}",
        )
        wf.connect(distcorr_firstvol_nonskullstripped, "roi_file", bet_mask, "in_file")
        wf.connect(bet_mask, "mask_file", sink, f"func.@mask_file_{run_id}")

        skullstrip = Node(
            fsl.ApplyMask(),
            out_file=f"sub-{subject}_task-fixation_run-{run_id}_desc-preproc_bold.nii.gz",
            name=f"skullstrip_{run_id}",
        )
        wf.connect(applytopup, "out_corrected", skullstrip, "in_file")
        wf.connect(bet_mask, "mask_file", skullstrip, "mask_file")

        # align to anatomical
        if wbref_fp:
            distcorr_firstvol = Node(
                fsl.ExtractROI(
                    t_min=0,
                    t_size=1,
                    roi_file=f"distcorr_firstvol_{run_id}.nii.gz",
                ),
                name=f"distcorr_firstvol_{run_id}",
            )
            wf.connect(skullstrip, "out_file", distcorr_firstvol, "in_file")

            align_func_to_wbref = Node(
                fsl.FLIRT(
                    reference=wbref_fp[0],
                    out_file=f"example_func_aligned_to_wbref_{run_id}.nii.gz",
                    out_matrix_file=f"example_func_aligned_to_wbref_{run_id}.mat",
                    interp="trilinear",
                    cost="corratio",
                    searchr_x=[-90, 90],
                    searchr_y=[-90, 90],
                    searchr_z=[-90, 90],
                    dof=6,
                ),
                name=f"align_func_to_wbref_{run_id}",
            )
            wf.add_nodes([align_func_to_wbref])
            wf.connect(distcorr_firstvol, "roi_file", align_func_to_wbref, "in_file")

            concat_xfm = Node(
                fsl.ConvertXFM(
                    concat_xfm=True,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-T1w_to-bold_mode-image_xfm.mat",
                ),
                name=f"concat_xfm_{run_id}",
            )
            wf.connect(align_func_to_wbref, "out_matrix_file", concat_xfm, "in_file")
            wf.connect(align_wbref_to_anat, "epi2str_mat", concat_xfm, "in_file2")
            wf.connect(
                concat_xfm,
                "out_file",
                sink,
                f"func.@func_aligned_to_anat_xfm_{run_id}",
            )

            invert_func_to_anat = Node(
                fsl.ConvertXFM(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-T1w_to-bold_mode-image_xfm.mat",
                    invert_xfm=True,
                ),
                name=f"invert_func_to_anat_{run_id}",
            )
            wf.connect(
                concat_xfm,
                "out_file",
                invert_func_to_anat,
                "in_file",
            )
            wf.connect(
                invert_func_to_anat,
                "out_file",
                sink,
                f"func.@ana_aligned_to_func_xfm_{run_id}",
            )

            align_func_to_anat = Node(
                fsl.FLIRT(
                    reference=anat_fp,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold_highres.nii.gz",
                    apply_xfm=True,
                    interp="trilinear",
                ),
                name=f"align_func_to_anat_{run_id}",
            )
            wf.connect(concat_xfm, "out_file", align_func_to_anat, "in_matrix_file")
            wf.connect(skullstrip, "out_file", align_func_to_anat, "in_file")

            downsample_registered_func = Node(
                fsl.FLIRT(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold.nii.gz",
                    apply_isoxfm=1.8,
                    no_search=True,
                ),
                name=f"downsample_func_to_anat_{run_id}",
            )
            wf.connect(
                align_func_to_anat,
                "out_file",
                downsample_registered_func,
                "in_file",
            )
            wf.connect(
                align_func_to_anat,
                "out_file",
                downsample_registered_func,
                "reference",
            )

            mask_to_anat = Node(
                fsl.FLIRT(
                    reference=anat_fp,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold_highres_mask.nii.gz",
                    apply_xfm=True,
                    interp="trilinear",
                ),
                name=f"mask_to_anat_{run_id}",
            )
            wf.connect(
                concat_xfm,
                "out_file",
                mask_to_anat,
                "in_matrix_file",
            )
            wf.connect(bet_mask, "mask_file", mask_to_anat, "in_file")

            downsample_registered_func_masked = Node(
                fsl.FLIRT(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold_mask.nii.gz",
                    apply_isoxfm=1.8,
                    no_search=True,
                ),
                name=f"downsample_func_to_anat_masked_{run_id}",
            )
            wf.connect(
                mask_to_anat,
                "out_file",
                downsample_registered_func_masked,
                "in_file",
            )
            wf.connect(
                mask_to_anat,
                "out_file",
                downsample_registered_func_masked,
                "reference",
            )
            wf.connect(
                downsample_registered_func_masked,
                "out_file",
                sink,
                f"func.@func_aligned_to_anat_mask_{run_id}",
            )

            concat_func_to_std_xfm = Node(
                fsl.ConvertXFM(
                    concat_xfm=True,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-bold_to-MNI152NLin2009cAsym_mode-image_xfm.mat",
                ),
                name=f"concat_func_to_std_xfm_{run_id}",
            )
            wf.connect(
                align_func_to_anat,
                "out_matrix_file",
                concat_func_to_std_xfm,
                "in_file",
            )
            wf.connect(
                align_anat_to_std,
                "out_matrix_file",
                concat_func_to_std_xfm,
                "in_file2",
            )
            wf.connect(
                concat_func_to_std_xfm,
                "out_file",
                sink,
                f"func.@func_aligned_to_std_xfm_{run_id}",
            )

            invert_func_to_std_xfm = Node(
                fsl.ConvertXFM(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-MNI152NLin2009cAsym_to-bold_mode-image_xfm.mat",
                    invert_xfm=True,
                ),
                name=f"invert_func_to_std_xfm_{run_id}",
            )
            wf.connect(
                concat_func_to_std_xfm,
                "out_file",
                invert_func_to_std_xfm,
                "in_file",
            )
            wf.connect(
                invert_func_to_std_xfm,
                "out_file",
                sink,
                f"func.@std_aligned_to_func_xfm_{run_id}",
            )

            align_func_to_std = Node(
                fsl.FLIRT(
                    reference=fsl.Info.standard_image("MNI152_T1_2mm_brain.nii.gz"),
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
                    apply_xfm=True,
                    interp="trilinear",
                ),
                name=f"align_func_to_std_{run_id}",
            )
            wf.connect(
                concat_func_to_std_xfm,
                "out_file",
                align_func_to_std,
                "in_matrix_file",
            )
            wf.connect(skullstrip, "out_file", align_func_to_std, "in_file")

        else:
            distcorr_firstvol = Node(
                fsl.ExtractROI(
                    t_min=0,
                    t_size=1,
                    roi_file=f"distcorr_firstvol_{run_id}.nii.gz",
                ),
                name=f"distcorr_firstvol_{run_id}",
            )
            wf.connect(skullstrip, "out_file", distcorr_firstvol, "in_file")

            align_func_to_anat_firstvol = Node(
                fsl.FLIRT(
                    reference=anat_fp,
                    out_file=f"example_func_aligned_to_anat_{run_id}.nii.gz",
                    out_matrix_file=f"example_func_aligned_to_anat_{run_id}.mat",
                    interp="trilinear",
                    cost="corratio",
                    searchr_x=[-90, 90],
                    searchr_y=[-90, 90],
                    searchr_z=[-90, 90],
                    dof=6,
                ),
                name=f"align_func_to_anat_firstvol_{run_id}",
            )
            wf.add_nodes([align_func_to_anat_firstvol])
            wf.connect(
                distcorr_firstvol,
                "roi_file",
                align_func_to_anat_firstvol,
                "in_file",
            )

            invert_func_to_anat = Node(
                fsl.ConvertXFM(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-T1w_to-bold_mode-image_xfm.mat",
                    invert_xfm=True,
                ),
                name=f"invert_func_to_anat_{run_id}",
            )
            wf.connect(
                align_func_to_anat_firstvol,
                "out_matrix_file",
                invert_func_to_anat,
                "in_file",
            )
            wf.connect(
                invert_func_to_anat,
                "out_file",
                sink,
                f"func.@ana_aligned_to_func_xfm_{run_id}",
            )

            align_func_to_anat = Node(
                fsl.FLIRT(
                    reference=anat_fp,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold_highres.nii.gz",
                    apply_xfm=True,
                    interp="trilinear",
                ),
                name=f"align_func_to_anat_{run_id}",
            )
            wf.connect(
                align_func_to_anat_firstvol,
                "out_matrix_file",
                align_func_to_anat,
                "in_matrix_file",
            )
            wf.connect(skullstrip, "out_file", align_func_to_anat, "in_file")

            downsample_registered_func = Node(
                fsl.FLIRT(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold.nii.gz",
                    apply_isoxfm=1.8,
                    no_search=True,
                ),
                name=f"downsample_func_to_anat_{run_id}",
            )
            wf.connect(
                align_func_to_anat,
                "out_file",
                downsample_registered_func,
                "in_file",
            )
            wf.connect(
                align_func_to_anat,
                "out_file",
                downsample_registered_func,
                "reference",
            )

            mask_to_anat = Node(
                fsl.FLIRT(
                    reference=anat_fp,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold_highres_mask.nii.gz",
                    apply_xfm=True,
                    interp="trilinear",
                ),
                name=f"mask_to_anat_{run_id}",
            )
            wf.connect(
                align_func_to_anat_firstvol,
                "out_matrix_file",
                mask_to_anat,
                "in_matrix_file",
            )
            wf.connect(bet_mask, "mask_file", mask_to_anat, "in_file")

            downsample_registered_func_masked = Node(
                fsl.FLIRT(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-T1w_desc-preproc_bold_mask.nii.gz",
                    apply_isoxfm=1.8,
                    no_search=True,
                ),
                name=f"downsample_func_to_anat_masked_{run_id}",
            )
            wf.connect(
                mask_to_anat,
                "out_file",
                downsample_registered_func_masked,
                "in_file",
            )
            wf.connect(
                mask_to_anat,
                "out_file",
                downsample_registered_func_masked,
                "reference",
            )
            wf.connect(
                downsample_registered_func_masked,
                "out_file",
                sink,
                f"func.@func_aligned_to_anat_mask_{run_id}",
            )

            concat_func_to_std_xfm = Node(
                fsl.ConvertXFM(
                    concat_xfm=True,
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-bold_to-MNI152NLin2009cAsym_mode-image_xfm.mat",
                ),
                name=f"concat_func_to_std_xfm_{run_id}",
            )
            wf.connect(
                align_func_to_anat,
                "out_matrix_file",
                concat_func_to_std_xfm,
                "in_file",
            )
            wf.connect(
                align_anat_to_std,
                "out_matrix_file",
                concat_func_to_std_xfm,
                "in_file2",
            )
            wf.connect(
                concat_func_to_std_xfm,
                "out_file",
                sink,
                f"func.@func_aligned_to_std_xfm_{run_id}",
            )

            invert_func_to_std_xfm = Node(
                fsl.ConvertXFM(
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_from-MNI152NLin2009cAsym_to-bold_mode-image_xfm.mat",
                    invert_xfm=True,
                ),
                name=f"invert_func_to_std_xfm_{run_id}",
            )
            wf.connect(
                concat_func_to_std_xfm,
                "out_file",
                invert_func_to_std_xfm,
                "in_file",
            )
            wf.connect(
                invert_func_to_std_xfm,
                "out_file",
                sink,
                f"func.@std_aligned_to_func_xfm_{run_id}",
            )

            align_func_to_std = Node(
                fsl.FLIRT(
                    reference=fsl.Info.standard_image("MNI152_T1_2mm_brain.nii.gz"),
                    out_file=f"sub-{subject}_task-fixation_run-{run_id}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
                    apply_xfm=True,
                    interp="trilinear",
                ),
                name=f"align_func_to_std_{run_id}",
            )
            wf.connect(
                concat_func_to_std_xfm,
                "out_file",
                align_func_to_std,
                "in_matrix_file",
            )
            wf.connect(skullstrip, "out_file", align_func_to_std, "in_file")

        wf.connect(skullstrip, "out_file", sink, f"func.@func_skullstripped_{run_id}")

        wf.connect(
            downsample_registered_func,
            "out_file",
            sink,
            f"func.@func_aligned_to_anat_{run_id}",
        )
        wf.connect(
            align_func_to_std,
            "out_file",
            sink,
            f"func.@func_aligned_to_std_{run_id}",
        )

    return wf


def get_feat_floc_template_from_BIDS(
    bids_dir: str, localizer_task: str = "floc", output_dir: str = None
):
    pass


def despike_4d(data, threshold=3.0, size=3):
    """
    Function to despike a 4D fMRI dataset.

    Parameters:
    data: ndarray
        4D input data.
    threshold: float, optional
        Threshold for despiking (default is 3.0).
    size: int, optional
        Size of the median filter (default is 3).

    Returns:
    ndarray:
        Despiked 4D dataset.
    """
    # Calculate mean and standard deviation along the time axis
    mean = np.mean(data, axis=-1)
    std = np.std(data, axis=-1)

    # Identify spikes
    spikes = np.abs(data - mean[..., np.newaxis]) > threshold * std[..., np.newaxis]

    # Replace spikes with median of neighboring temporal points
    data_despiked = data.copy()
    data_despiked[spikes] = ndimage.median_filter(data, size=[1, 1, 1, size])[spikes]

    return data_despiked


# Define high pass filter function
def butter_highpass(y, cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    y = filtfilt(b, a, y)
    return y


def standardize_to_psc(data, force: bool = False):
    """
    Standardize data to percent signal change (PSC) by dividing by the mean and multiplying by 100.

    Parameters
    ----------
    data : array_like
        Data to be standardized. Assumed shape: (n_voxels, n_timepoints)
        Last dimension is assumed to be time and will be used for mean
        calculation.
    force : bool
        If True, will not check for large time dimension. This is useful if
        you are sure that your data is not in the wrong shape.

    Returns
    -------
    standardized_data : array_like
        Data standardized to PSC.
    """
    if data.shape[-1] > 100000 and not force:
        raise ValueError(
            "Time dimension is very large! You probably need to transpose your data. If everything is fine, use `force=True`."
        )

    return ((data / np.nanmean(data, axis=-1, keepdims=True)) - 1) * 100


def setup_wf_requisites():
    # set default FSL output to compressed nifti
    FSLCommand.set_default_output_type("NIFTI_GZ")

    # enable nipype to use SPM standalone version
    matlab_cmd = "/cvmfs/neurodesk.ardc.edu.au/containers/spm12_r7771_20211206/spm12_r7771_20211206.simg/opt/spm12/run_spm12.sh /cvmfs/neurodesk.ardc.edu.au/containers/spm12_r7771_20211206/spm12_r7771_20211206.simg/opt/mcr/v97 script"
    SPMCommand.set_mlab_paths(matlab_cmd=matlab_cmd, use_mcr=True)


def init_base_preproc_wf(
    bids_layout,
    base_dir,
    wf_suffix="",
    from_nordic=False,
    debug=False,
    topup=False,
    **kwargs,
):
    setup_wf_requisites()

    # Custom preprocessing nipype workflow
    preproc_wf = Workflow(name="base_wf", base_dir=base_dir)

    ## Motion correction
    mcflirt_node = Node(
        MCFLIRT(mean_vol=True, save_plots=True, save_mats=True, output_type="NIFTI_GZ"),
        name="mcflirt",
    )
    mcflirt2itk_node = Node(MCFLIRT2ITK(), name="mcflirt2itk")
    plot_motpars_node = Node(
        interface=PlotMotionParams(in_source="fsl"),
        name="plot_motion",
    )
    plot_motpars_node.iterables = ("plot_type", ["rotations", "translations"])

    ## Reference for TOPUP
    ref_wf = init_bold_reference_wf(name="ref_wf", omp_nthreads=24)

    ## TOPUP
    def get_jsons_from_list(file_list):
        import json

        return [json.load(open(fp)) for fp in file_list]

    dist_correction_est = find_estimators(layout=bids_layout, subject="01")[0]
    fmap_est_wf = dist_correction_est.get_workflow()
    fmap_est_wf.inputs.topup.output_type = "NIFTI_GZ"
    coeff2epi_wf = init_coeff2epi_wf(omp_nthreads=24, write_coeff=True)

    def get_json(json_fp):
        import json

        return json.load(open(json_fp))

    unwarp_wf = init_unwarp_wf(omp_nthreads=1)
    bold_split_node = Node(
        Split(dimension="t", output_type="NIFTI_GZ"), name="bold_split"
    )

    ## Artifact detection
    art_det_node = Node(
        ArtifactDetect(
            norm_threshold=2,
            zintensity_threshold=2,
            mask_type="spm_global",
            parameter_source="FSL",
            use_differences=[True, False],
            plot_type="svg",
        ),
        name="art_det",
    )

    ## Segmentation
    tpm_img = "/cvmfs/neurodesk.ardc.edu.au/containers/spm12_r7771_20211206/spm12_r7771_20211206.simg/opt/spm12/spm12_mcr/spm12/spm12/tpm/TPM.nii"
    tissue1 = ((tpm_img, 1), 1, (True, False), (False, False))
    tissue2 = ((tpm_img, 2), 1, (True, False), (False, False))
    tissue3 = ((tpm_img, 3), 2, (True, False), (False, False))
    tissue4 = ((tpm_img, 4), 3, (False, False), (False, False))
    tissue5 = ((tpm_img, 5), 4, (False, False), (False, False))
    tissue6 = ((tpm_img, 6), 2, (False, False), (False, False))
    tissues = [tissue1, tissue2, tissue3, tissue4, tissue5, tissue6]
    segment_node = Node(NewSegment(tissues=tissues), name="segment")

    ## Compute coregistration matrix
    coreg_node = Node(
        FLIRT(
            dof=6,
            cost="bbr",  # cost='mutualinfo', # cost='bbr',
            schedule="/cvmfs/neurodesk.ardc.edu.au/containers/fsl_6.0.5.1_20220120/fsl_6.0.5.1_20220120.simg/opt/fsl-6.0.5.1/etc/flirtsch/bbr.sch",
            output_type="NIFTI_GZ",
        ),
        name="coreg",
    )
    threshold_WM_node = Node(
        Threshold(thresh=0.5, args="-bin", output_type="NIFTI_GZ"), name="threshold_WM"
    )

    def get_wm(files):
        return files[1][0]

    desired_voxel_iso = 1.6
    applywarp_node = Node(
        FLIRT(interp="spline", apply_isoxfm=desired_voxel_iso, output_type="NIFTI_GZ"),
        name="applywarp",
    )

    mask_func_node = Node(ApplyMask(output_type="NIFTI_GZ"), name="mask_func")

    ## Detrending
    detrend_node = Node(TSNR(regress_poly=3), name="detrend")

    susan_node = Node(
        SUSAN(fwhm=5, output_type="NIFTI_GZ"), name="susan", overwrite=True
    )

    func_path = (
        "sub-{subject_id}/func/sub-{subject_id}_task-fixation_run-{run_id}_bold_NORDIC_denoised.nii"
        if from_nordic
        else "sub-{subject_id}/func/sub-{subject_id}_task-fixation_run-{run_id}_bold.nii"
    )

    ## Specify input
    templates = {
        "anat": "sub-{subject_id}/anat/" "sub-{subject_id}_T1w.nii",
        "func": func_path,
        "func_metadata": "sub-{subject_id}/func/"
        "sub-{subject_id}_task-fixation_run-{run_id}_bold.json",
        "fmap": "sub-{subject_id}/fmap/" "sub-{subject_id}_dir-*_run-{run_id}_epi.nii*",
        "fmap_metadata": "sub-{subject_id}/fmap/"
        "sub-{subject_id}_dir-*_run-{run_id}_epi.json",
    }
    sf_node = Node(
        SelectFiles(
            templates,
            base_directory="/data/fast_fMRI_data/38515.33/220624_084243_BIDS",
            sort_filelist=True,
        ),
        name="select_files",
    )
    sf_node.inputs.subject_id = "01"
    if debug:
        sf_node.inputs.run_id = "01"
    else:
        run_id_list = [str(i + 1).zfill(2) for i in range(10)]
        sf_node.iterables = [("run_id", run_id_list)]

    ## Specify output
    datasink_node = Node(
        DataSink(base_directory=base_dir, container="output"), name="datasink"
    )

    ## Connect nodes into workflow
    preproc_wf.connect(
        [
            # file inputs
            (sf_node, coreg_node, [("anat", "reference")]),
            (sf_node, applywarp_node, [("anat", "reference")]),
            # reference BOLD image
            (sf_node, ref_wf, [("func", "inputnode.bold_file")]),
            # motion correction
            (ref_wf, mcflirt_node, [("outputnode.bold_file", "in_file")]),
            (ref_wf, mcflirt_node, [("outputnode.raw_ref_image", "ref_file")]),
            # plot motion correction for each run
            (mcflirt_node, plot_motpars_node, [("par_file", "in_file")]),
            # mcflirt to itk
            (mcflirt_node, mcflirt2itk_node, [("mat_file", "in_files")]),
            (ref_wf, mcflirt2itk_node, [("outputnode.raw_ref_image", "in_reference")]),
            (ref_wf, mcflirt2itk_node, [("outputnode.raw_ref_image", "in_source")]),
            # artifact detection
            (
                mcflirt_node,
                art_det_node,
                [
                    ("out_file", "realigned_files"),
                    ("par_file", "realignment_parameters"),
                ],
            ),
            # WM / GM / CSF segmentation
            (sf_node, segment_node, [("anat", "channel_files")]),
            # coregistration
            (
                segment_node,
                threshold_WM_node,
                [(("native_class_images", get_wm), "in_file")],
            ),
            (mask_func_node, coreg_node, [("out_file", "in_file")]),
            (threshold_WM_node, coreg_node, [("out_file", "wm_seg")]),
            # warp func to anat
            (mask_func_node, applywarp_node, [("out_file", "in_file")]),
            (coreg_node, applywarp_node, [("out_matrix_file", "in_matrix_file")]),
            # detrend
            (mask_func_node, detrend_node, [("out_file", "in_file")]),
            # susan
            (detrend_node, susan_node, [("detrended_file", "in_file")]),
            # store output files in separate directory
            (
                detrend_node,
                datasink_node,
                [("detrended_file", "base_preproc.@masked_detrended")],
            ),
            (
                susan_node,
                datasink_node,
                [("smoothed_file", "base_preproc.@masked_detrended_smoothed")],
            ),
            (
                mcflirt_node,
                datasink_node,
                [("par_file", "base_preproc.@par")],
            ),
            (
                mask_func_node,
                datasink_node,
                [("out_file", "base_preproc.@masked")],
            ),
        ]
    )

    if topup:
        preproc_wf.connect(
            [
                # topup
                (sf_node, fmap_est_wf, [("fmap", "inputnode.in_data")]),
                (
                    sf_node,
                    fmap_est_wf,
                    [(("fmap_metadata", get_jsons_from_list), "inputnode.metadata")],
                ),
                # topup registration to EPI
                (
                    fmap_est_wf,
                    coeff2epi_wf,
                    [("outputnode.fmap_ref", "inputnode.fmap_ref")],
                ),
                (
                    fmap_est_wf,
                    coeff2epi_wf,
                    [("outputnode.fmap_coeff", "inputnode.fmap_coeff")],
                ),
                (
                    fmap_est_wf,
                    coeff2epi_wf,
                    [("outputnode.fmap_mask", "inputnode.fmap_mask")],
                ),
                (
                    ref_wf,
                    coeff2epi_wf,
                    [
                        ("outputnode.ref_image", "inputnode.target_ref"),
                        ("outputnode.bold_mask", "inputnode.target_mask"),
                    ],
                ),
                # split bold file
                (mcflirt_node, bold_split_node, [("out_file", "in_file")]),
                # apply topup
                (
                    coeff2epi_wf,
                    unwarp_wf,
                    [("outputnode.fmap_coeff", "inputnode.fmap_coeff")],
                ),
                (bold_split_node, unwarp_wf, [("out_files", "inputnode.distorted")]),
                (mcflirt2itk_node, unwarp_wf, [("out_file", "inputnode.hmc_xforms")]),
                (
                    sf_node,
                    unwarp_wf,
                    [(("func_metadata", get_json), "inputnode.metadata")],
                ),
                # binary mask unwarped image
                (fmap_est_wf, mask_func_node, [("outputnode.fmap_mask", "mask_file")]),
                (unwarp_wf, mask_func_node, [("outputnode.corrected", "in_file")]),
            ]
        )
    else:
        func_bet_node = Node(
            BET(frac=0.15, output_type="NIFTI_GZ", mask=True, args="-Z"), name="bet"
        )
        meanfunc_node = Node(
            interface=ImageMaths(op_string="-Tmean", suffix="_mean"), name="meanfunc"
        )
        preproc_wf.connect(
            [
                (mcflirt_node, meanfunc_node, [("out_file", "in_file")]),
                (meanfunc_node, func_bet_node, [("out_file", "in_file")]),
                (func_bet_node, mask_func_node, [("mask_file", "mask_file")]),
                (mcflirt_node, mask_func_node, [("out_file", "in_file")]),
            ]
        )

    preproc_wf.write_graph(graph2use="colored", format="png", simple_form=True)

    return preproc_wf


def init_alignment_wf(base_dir):
    setup_wf_requisites()

    alignment_wf = Workflow(name="alignment_wf", base_dir=base_dir)

    def pickfirst(files):
        if isinstance(files, list):
            return files[0]
        else:
            return files

    extract_ref = Node(interface=ExtractROI(t_size=1), name="extractref")

    def getmiddlevolume(func):
        from nibabel import load

        funcfile = func
        if isinstance(func, list):
            funcfile = func[0]
        _, _, _, timepoints = load(funcfile).shape
        return int(timepoints / 2) - 1

    mcflirt_firstfunc_node = MapNode(
        interface=MCFLIRT(save_mats=True, save_plots=True),
        name="realign",
        iterfield=["in_file"],
    )

    ## Specify input
    datagrabber = Node(DataGrabber(), name="datagrabber")
    datagrabber.inputs.base_directory = base_dir
    datagrabber.inputs.template = "output/base_preproc/_run_id_*/detrend.nii.gz"
    datagrabber.inputs.sort_filelist = True

    datasink_node = Node(
        DataSink(base_directory=base_dir, container="output"), name="datasink"
    )

    alignment_wf.connect(
        [
            (datagrabber, extract_ref, [(("outfiles", pickfirst), "in_file")]),
            (datagrabber, extract_ref, [(("outfiles", getmiddlevolume), "t_min")]),
            (extract_ref, mcflirt_firstfunc_node, [("roi_file", "ref_file")]),
            (datagrabber, mcflirt_firstfunc_node, [("outfiles", "in_file")]),
            (
                mcflirt_firstfunc_node,
                datasink_node,
                [("par_file", "realign.@par")],
            ),
            (
                mcflirt_firstfunc_node,
                datasink_node,
                [("out_file", "realign.@realigned")],
            ),
        ]
    )

    alignment_wf.write_graph(graph2use="colored", format="png", simple_form=True)

    return alignment_wf
