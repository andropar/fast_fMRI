import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
import os
import seaborn as sns
# import ptitprince as pt
import pandas as pd
from scipy import stats



def plot_differences_as_raincloud(data, comparekey='soa-4s', saveto=None):
    # Assumes data is a dictionary like:
    # {'group1': {'values1': [], 'values2': []}, 'group2': {'values1': [], 'values2': []}}
    # - values 2 always needs to be the same key
    # - values 1 are compared against values 2 within each group
    # each group is plotted as a raincloud in a shared plot, connected by a line,
    # ordered alphabetically

    relative_diffs = {}
    for group in data:
        group_data = data[group]
        other_key = [key for key in group_data.keys() if key != comparekey][0]
        other_soa_ncs = group_data[other_key]
        soa4s_ncs = group_data[comparekey]
        good_indices = soa4s_ncs > 0
        relative_diff = ((other_soa_ncs[good_indices] / soa4s_ncs[good_indices])  - 1)  * 100
        relative_diff = relative_diff[relative_diff < 1000]
        print(f"Discarded {len(soa4s_ncs) - len(relative_diff)} NaN values (of {len(soa4s_ncs)})")
        p_value = stats.permutation_test(
            (relative_diff, np.zeros_like(relative_diff)),
            statistic=lambda x, y: np.mean(x) - np.mean(y),
        ).pvalue
        relative_diffs[group] = {"diffs": relative_diff, "pval": p_value}

    soas = sorted(list(relative_diffs.keys()))

    # Setup the figure and subplots
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1)

    # Convert to a format compatible with RainCloud
    soa_data = []
    for soa in soas:
        for value in relative_diffs[soa]["diffs"]:
            soa_data.append({"SOA": soa, "Relative Difference (in %)": value})
    soa_df = pd.DataFrame(soa_data)

    # RainCloud plot
    pt.RainCloud(
        x="SOA",
        y="Relative Difference (in %)",
        data=soa_df,
        width_viol=0.3,
        width_box=0.2,
        ax=ax,
        orient="v",
        pointplot=True,
        box_fliersize=0,
    )

    plt.title(
        "Relative difference in effect sizes in PPA, FFA, and LOC compared to 4s SOA"
    )
    plt.xticks(range(len(soas)), soas)

    # Stripe line at 1
    plt.axhline(0, color="black", linestyle="--")

    ylim = ax.get_ylim()
    for i, soa in enumerate(soas):
        if relative_diffs[soa]["pval"] < 0.05:
            ax.text(
                i,
                ylim[1] * 0.95,
                "*",
                ha="center",
                va="bottom",
                color="red",
                fontsize=14,
            )

    sns.despine()
    plt.tight_layout()

    if saveto:
        plt.savefig(saveto + '.png')
        plt.savefig(saveto + '.svg')
    else:
        plt.show()


        
def plot_slices_from_cube(
    data_cube,
    title="",
    axis=-1,
    every_nth_slice=1,
    output_dir: str = None,
    cmap="viridis",
):
    """
    Plots a 3D data cube as a grid of 2D slices.
    """

    fig = plt.figure(figsize=(10, 10))
    fig.suptitle(title)

    n_slices = data_cube.shape[axis] // every_nth_slice
    n_cols = 4
    n_rows = n_slices // n_cols + 1

    data_cube = np.nan_to_num(data_cube, neginf=0)
    vmin = data_cube.min()
    vmax = data_cube.max()

    for i in range(n_slices):
        ax = fig.add_subplot(n_rows, n_cols, i + 1)
        img = data_cube[:, :, i * every_nth_slice]
        img = ax.imshow(img, vmin=vmin, vmax=vmax, cmap=cmap)

        ax.set_title(f"Slice {i * every_nth_slice}")

    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
    fig.colorbar(img, cax=cbar_ax)

    if output_dir is not None:
        plt_fp = os.path.join(
            output_dir, f"{title.strip().lower().replace(' ', '_')}.png"
        )
        plt.savefig(plt_fp, dpi=300)

    plt.show()


##############################################################################
# ARCHIVE - NOT USED
##############################################################################


def plot_cube_with_slider(data_cube, title="", axis=-1):
    """
    Plots a 3D data cube with a slider to scroll through the third dimension (for Jupyter notebooks).
    """

    fig = plt.figure()
    ax = fig.add_subplot(111)

    ax.set_title(title)

    max_slice_val = data_cube.shape[-1]
    initial_slice = max_slice_val // 2

    img = ax.imshow(data_cube[:, :, initial_slice])

    cb = plt.colorbar(img)

    ax_slider = plt.axes([0.20, 0.01, 0.65, 0.03])
    slider = Slider(
        ax_slider, "Slice", 0, max_slice_val, valinit=initial_slice, valstep=1
    )

    def update(val):
        ax.clear()

        img = ax.imshow(data_cube[:, :, int(val)])
        cb.update_normal(img)

        plt.draw()

    slider.on_changed(update)

    plt.show()
