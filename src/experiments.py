from dataclasses import dataclass
import yaml
import argparse
import os


@dataclass
class ExperimentConfigBase:
    yaml_file: str = None

    def __post_init__(self):
        self.forbidden_keys = ["yaml_file", "output_dir", "forbidden_keys"]
        if self.yaml_file is not None:
            self.from_yaml(self.yaml_file)

    def from_yaml(self, yaml_file):
        with open(yaml_file, "r") as f:
            config = yaml.safe_load(f)
        self.__dict__.update(config)

    def to_yaml(self, yaml_file):
        with open(yaml_file, "w") as f:
            yaml.dump(self.__dict__, f)

    def to_single_line_str(self):
        out = ""
        for key, value in self.__dict__.items():
            if key not in self.forbidden_keys:
                out += f"{key}={value}_"
        return out[:-1] if out.endswith("_") else out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d", "--dir", type=str
    )
    parser.add_argument("-n", "--name", type=str)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    experiment_dir = os.path.join(args.dir, args.name)
    os.makedirs(experiment_dir, exist_ok=True)

    with open(os.path.join(experiment_dir, "experiment.py"), "w") as f:
        f.write(
            open("/home/jroth/fast_fMRI/src/resources/sample_experiment.py", "r").read()
        )
