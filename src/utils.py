import os
import requests
import numpy as np
import io
import pandas as pd
import logging
import tracemalloc
import linecache

def display_top(snapshot, key_type='lineno', limit=3):
    snapshot = snapshot.filter_traces((
        tracemalloc.Filter(False, "<frozen importlib._bootstrap>"),
        tracemalloc.Filter(False, "<unknown>"),
    ))
    top_stats = snapshot.statistics(key_type)

    print("Top %s lines" % limit)
    for index, stat in enumerate(top_stats[:limit], 1):
        frame = stat.traceback[0]
        # replace "/path/to/module/file.py" with "module/file.py"
        filename = os.sep.join(frame.filename.split(os.sep)[-2:])
        print("#%s: %s:%s: %.1f KiB"
              % (index, filename, frame.lineno, stat.size / 1024))
        line = linecache.getline(frame.filename, frame.lineno).strip()
        if line:
            print('    %s' % line)

    other = top_stats[limit:]
    if other:
        size = sum(stat.size for stat in other)
        print("%s other: %.1f KiB" % (len(other), size / 1024))
    total = sum(stat.size for stat in top_stats)
    print("Total allocated size: %.1f KiB" % (total / 1024))


def resample_nilearn(in_file, reference):
    from nilearn.image import resample_to_img
    import os

    res_img = resample_to_img(in_file, reference, interpolation="nearest")
    
    return res_img


class FileSwitchingHandler(logging.FileHandler):
    def __init__(self, log_file):
        self.log_file = log_file
        super().__init__(log_file)

    def switch_log_file(self, new_file):
        self.close()
        self.baseFilename = new_file
        self.stream = open(self.baseFilename, 'a', encoding=self.encoding)

def setup_logger(log_file):
    logging.basicConfig(level=logging.INFO)

    # Set up the root logger to log to stdout
    root_logger = logging.getLogger()
    stdout_handler = logging.StreamHandler()
    stdout_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    stdout_handler.setFormatter(formatter)
    root_logger.addHandler(stdout_handler)

    # Set up the file handler for logging to a file using the FileSwitchingHandler
    file_handler = FileSwitchingHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    return file_handler


def makedir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def df_from_url(url: str, sep: str, header):
    s = requests.get(url).content
    return pd.read_csv(io.StringIO(s.decode("utf-8")), sep=sep, header=header)


def format_event_tsv_for_feat(event_fps, output_dir, category_column="category"):
    """
    Formats event TSV files for FSL FEAT analysis.

    This function takes event TSV files, extracts events by category, and creates
    separate FSL timing files for each unique event category.

    Parameters
    ----------
    event_fps : list of str
        List of file paths to event TSV files.
    output_dir : str
        Directory where the FSL timing files will be saved.
    category_column : str, optional
        Column name in the TSV file that contains event categories, by default "category".

    Returns
    -------
    None
    """

    for event_fp in event_fps:
        events = pd.read_csv(event_fp, sep="\t")
        for category in events[category_column].unique():
            if isinstance(category, float) and np.isnan(category):
                continue

            run_id = event_fp.split("run-")[-1].split("_")[0]
            fsl_event_fp = os.path.join(
                output_dir, f"run-{run_id}_timings.{category}.txt"
            )
            category_events = events[events[category_column] == category]
            fsl_event_txt = "\n".join(
                f"{event['onset']} {event['duration']} 1.0"
                for _, event in category_events.iterrows()
            )

            with open(fsl_event_fp, "w", encoding="utf-8") as f:
                f.write(fsl_event_txt)
