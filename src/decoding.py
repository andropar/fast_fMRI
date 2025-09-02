from functools import partial
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import SVC
import itertools
from joblib import Parallel, delayed
import rsatoolbox as rsa
import logging
import tqdm
from numba import jit
from sklearn.metrics import pairwise_distances


def random_oversampling(data, labels):
    target_indices = np.where(labels == 1)[0]
    n_new_labels = len(labels) - len(target_indices) * 2
    new_data_points_indices = np.random.choice(
        target_indices, size=n_new_labels, replace=True
    )

    data = np.concatenate(
        (
            data,
            [data[i] for i in new_data_points_indices],
        ),
        axis=0,
    )
    labels = np.concatenate((labels, [1] * n_new_labels))

    return data, labels


def fit_rsa(data, compare_rdms, method="corr"):
    """
    Returns correlation between data and compare_rdm for a single voxel.
    """

    # Compute correlation between data and compare_rdm
    correlations = []
    data = np.nan_to_num(data)
    for compare_rdm in compare_rdms:
        try:
            data_rdm = rsa.rdm.calc_rdm(rsa.data.Dataset(data), method="correlation")
            correlation = rsa.rdm.compare(data_rdm, compare_rdm, method=method)
            correlations.append(correlation)
        except Exception as e:
            correlations.append(np.nan)

    return np.array(correlations).squeeze()


def get_split_half_reliability(data, labels):
    """
    Returns split-half reliability for a single voxel.
    """
    unique_labels = np.unique(labels)
    trial_indices = []
    for label in unique_labels:
        trial_indices.append(np.where(labels == label)[0])

    correlations = []
    for indices in trial_indices:
        trial_betas = data[indices]
        if len(trial_betas) == 2:
            correlations.append(np.corrcoef(trial_betas)[0, 1])
        elif len(trial_betas) > 2:
            set1 = itertools.combinations(indices, int(np.ceil(len(indices) / 2)))
            set2 = [np.setdiff1d(indices, set1_) for set1_ in set1]

            for indices1, indices2 in zip(set1, set2):
                correlation = np.corrcoef(trial_betas[indices1], trial_betas[indices2])[
                    0, 1
                ]
                correlations.append(correlation)
        else:
            continue

    return np.mean(correlations)


def fit_clf(data, labels, clf=SVC(), pairwise_indices=None):
    """
    Returns classification accuracy for a single voxel (cross-validated). Labels can either be
    a numpy array or a list of numpy arrays (in which case the classification accuracies for every
    label array in the list is returned).
    """

    data = np.nan_to_num(data)

    labels = labels if isinstance(labels, list) else [labels]
    labels = [np.array(labels_) for labels_ in labels]

    accuracies = []

    for labels_ in labels:
        if np.isnan(data).any():
            accuracies.append(np.nan)
        elif pairwise_indices is None:
            clf_data = data

            # balance data points by randomly sampling from the minority class
            if len(np.unique(labels_)) == 2:
                clf_data, labels_ = random_oversampling(clf_data, labels_)

            cv_accuracies = cross_val_score(
                clf, clf_data, labels_, cv=5, n_jobs=1, scoring="accuracy"
            )
            accuracies.append(np.mean(cv_accuracies))
        else:
            for indices in pairwise_indices:
                clf_data = data[indices]
                clf_labels = labels_[indices]

                # only do CV with enough data points
                if len(indices) < 4:
                    accuracies.append(np.nan)
                else:
                    cv_accuracies = cross_val_score(
                        clf, clf_data, clf_labels, cv=2, n_jobs=3, scoring="accuracy"
                    )
                    accuracies.append(np.mean(cv_accuracies))

    return np.array(accuracies)


def average_betas_by_trial(betas, labels, trial_labels, trials_per_run=None):
    trials_per_run = trials_per_run if trials_per_run is not None else len(trial_labels)

    new_betas = []
    new_labels = []
    for run in range(len(trial_labels) // trials_per_run):
        repeated_trial_indices = [
            np.where(
                trial_labels[run * trials_per_run : (run + 1) * trials_per_run] == label
            )[0]
            for label in np.unique(
                trial_labels[run * trials_per_run : (run + 1) * trials_per_run]
            )
        ]
        run_average_single_trial_betas = np.array(
            [
                np.mean(betas[..., indices], axis=-1)
                for indices in repeated_trial_indices
            ]
        )
        run_betas = np.moveaxis(run_average_single_trial_betas, 0, -1)

        new_betas.append(run_betas)

        if isinstance(labels, list):
            run_labels = [
                np.array([labels_[indices[0]] for indices in repeated_trial_indices])
                for labels_ in labels
            ]
        else:
            run_labels = np.array(
                [labels[indices[0]] for indices in repeated_trial_indices]
            )
        new_labels.append(run_labels)

        new_labels_ = [[] for _ in range(len(new_labels[0]))]
        for run_labels_ in new_labels:
            for i, label in enumerate(run_labels_):
                new_labels_[i].extend(label)

    return np.concatenate(new_betas, axis=-1), new_labels_


@jit(nopython=True, cache=True)
def get_searchlight_data(data, coords):
    """
    Returns data in a sphere with radius self.radius at position x, y, z
    """
    # Get coordinates of all voxels in sphere
    out = np.zeros((len(coords), len(coords[0]), data.shape[1]))
    for i, sphere_coords in enumerate(coords):
        for j, coord in enumerate(sphere_coords):
            out[i, j] = data[coord]

    return out


class SearchLight:
    """
    SearchLight analysis with cross-validation and specified classifier.
    """

    def __init__(self, radius, data, sl_fn, mask=None):
        """
        Parameters
        ----------
        radius : int
            Radius of searchlight in voxels.
        data : numpy.ndarray
            4D array with data.
        sl_fn : function
            Function that takes data and returns a single value for each voxel.
        """

        self.radius = radius
        self.original_data_shape = data.shape
        self.data = data.reshape(-1, data.shape[-1])
        self.sl_fn = sl_fn
        self.mask = mask

        # pre-compile get_searchlight_data
        _ = get_searchlight_data(self.data, np.array([self.get_sphere_coords(0, 0, 0)]))

    def fit(self, coords=None, output_size=1, n_jobs=1, n_chunks=1):
        """
        Returns a 3D array with the classification accuracy for each voxel.
        """
        x_shape, y_shape, z_shape = self.original_data_shape[:3]

        if coords is not None:
            coords = np.array(coords)
        elif self.mask is not None:
            logging.info("Using mask to determine searchlight coordinates")
            coords = list(zip(*np.nonzero(self.mask)))
        else:
            logging.warning("Neither mask nor coordinates specified, using all voxels")
            coords = itertools.product(range(x_shape), range(y_shape), range(z_shape))

        results = np.zeros((x_shape, y_shape, z_shape, output_size))

        # split data into chunks for data preloading
        coord_results = []

        print("Loading sphere indices")
        sphere_coords = Parallel(n_jobs=n_jobs, verbose=2)(
            delayed(self.get_sphere_coords)(*coords_) for coords_ in coords
        )
        chunks = np.array_split(list(sphere_coords), n_chunks)

        for chunk_i, chunk in enumerate(chunks):
            print(f"Chunk {chunk_i+1}/{len(chunks)}")
            print("Loading chunk data")
            data = np.moveaxis(get_searchlight_data(self.data, chunk), 1, -1)
            print("Running searchlight")
            if n_jobs == 1:
                for data_ in tqdm.tqdm(data):
                    coord_results.append(self.sl_fn(data_))
            else:
                coord_results.extend(
                    Parallel(n_jobs=n_jobs, verbose=5)(
                        delayed(self.sl_fn)(data_) for data_ in data
                    )
                )

        for i, index in enumerate(coords):
            results[index] = coord_results[i]

        return results

    def get_sphere_coords(self, x, y, z):
        """
        Returns coordinates of all voxels in a sphere with radius self.radius
        at position x, y, z
        """
        # Get coordinates of all voxels in cube with side length 2*self.radius+1
        x_coords, y_coords, z_coords = np.mgrid[
            x - self.radius : x + self.radius + 1,
            y - self.radius : y + self.radius + 1,
            z - self.radius : z + self.radius + 1,
        ]
        # Get coordinates of all voxels in sphere
        sphere_coords = np.sqrt(
            (x_coords - x) ** 2 + (y_coords - y) ** 2 + (z_coords - z) ** 2
        )
        x_coords = x_coords[sphere_coords <= self.radius]
        y_coords = y_coords[sphere_coords <= self.radius]
        z_coords = z_coords[sphere_coords <= self.radius]

        coords = list(zip(x_coords, y_coords, z_coords))

        coords = np.ravel_multi_index(
            np.array(coords).T, self.original_data_shape[:3], mode="clip"
        )

        return coords
