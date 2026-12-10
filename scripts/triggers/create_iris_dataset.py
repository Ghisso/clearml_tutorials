"""Create, or add a new version of, the "iris" dataset used by the triggers lesson.

Run it once before train_model.py so there is a dataset to train on.
Run it again after starting dataset_trigger.py: publishing a new version is the
event the dataset trigger reacts to.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from clearml import Dataset
from sklearn.datasets import load_iris

DATASET_PROJECT = "ClearmlStudySessions"
DATASET_NAME = "iris"

# Use the latest version (if any) as parent, so each run creates a new version
try:
    parent_ids = [
        Dataset.get(dataset_project=DATASET_PROJECT, dataset_name=DATASET_NAME).id
    ]
except ValueError:
    parent_ids = []  # first version

dataset = Dataset.create(
    dataset_name=DATASET_NAME,
    dataset_project=DATASET_PROJECT,
    parent_datasets=parent_ids,
)

# Shuffle the rows so every version yields a different train/test split
df = load_iris(as_frame=True).frame.sample(frac=1.0)

with TemporaryDirectory() as tmpdir:
    csv_path = Path(tmpdir) / "iris.csv"
    df.to_csv(csv_path, index=False)
    dataset.add_files(path=csv_path)
    dataset.upload()
    dataset.finalize()

# The dataset trigger uses trigger_on_publish=True, so the version must be published
dataset.publish()
print(f"Published dataset '{DATASET_NAME}' version {dataset.version}: {dataset.id}")
