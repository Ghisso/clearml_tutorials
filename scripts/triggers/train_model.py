from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from clearml import Dataset, Model, Task
from joblib import dump
from sklearn import svm
from sklearn.model_selection import train_test_split

# Init Clearml Task for tracking
print("Init")
task = Task.init(
    project_name="ClearmlStudySessions",
    task_name="Iris training",
    tags=["basic", "svm"],
    output_uri=True,
)

# Set up params and connect them to Clearml server
params = {
    "dataset_id": "1c08843d9a18474788a4c05a0a7808d0",
    "C": 1.0,
    "kernel": "rbf",
    "gamma": "scale",
    "random_state": 2023,
    "test_size": 0.5,
}
task.connect(params)
task.add_tags(params["dataset_id"])

# Download dataset using its dataset ID from Clearml
print("Downloading dataset")
dataset_path = Path(Dataset.get(dataset_id=params["dataset_id"]).get_local_copy())

print("Preparing data")
# Read data and prepare train/test splits
df = pd.read_csv(dataset_path / "iris.csv")
X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params["test_size"], random_state=params["random_state"]
)

# Training
print("Training")
clf = svm.SVC(C=params["C"], kernel=params["kernel"], gamma=params["gamma"])
clf.fit(X_train, y_train)

# Evaluation
print("Evaluating")
training_accuracy = clf.score(X_train, y_train)
test_accuracy = clf.score(X_test, y_test)

# Saving model
print("Saving model")
with TemporaryDirectory() as tmpdir:
    dump(clf, Path(tmpdir) / "iris_svm.joblib")


# Report metrics to task and model
print("Reporting")
model = task.models["output"][0]
task.get_logger().report_single_value(name="training accuracy", value=training_accuracy)
task.get_logger().report_single_value(name="test accuracy", value=test_accuracy)

model.report_single_value(name="training accuracy", value=training_accuracy)
model.report_single_value(name="test accuracy", value=test_accuracy)
