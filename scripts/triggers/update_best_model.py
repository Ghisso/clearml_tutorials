from pathlib import Path

import pandas as pd
from clearml import Dataset, Model, Task
from joblib import load
from sklearn.model_selection import train_test_split


def update_best_model(model_id: str):
    print("Init")
    task = Task.init(
        project_name="ClearmlStudySessions/triggers_and_schedules",
        task_name="update best model",
    )
    params = {"model_id": model_id}
    task.connect(params)
    # Check if there is a better model, if not tag this model as best
    print(f"Checking best model against model {params['model_id']}")
    model = Model(params["model_id"])
    # The model trigger also fires when an existing model is updated, e.g. when this
    # script changes its tags: skip models that were already compared
    if {"best", "previous best"} & set(model.tags):
        print(f"Model {model.id} was already compared, nothing to do")
        return
    best_model = Model.query_models(
        project_name="ClearmlStudySessions",
        model_name="Iris training - iris_svm",
        tags=["best"],
    )

    if len(best_model) == 0:  # No model tagged best as of yet
        model.tags = model.tags + ["best"]  # set the current model as best
    else:
        # First get the dataset with which the new model was trained on along with the other params
        print("Getting base task and downloading dataset")
        model_task = Task.get_task(task_id=model.task)
        dataset_id = model_task.get_parameter("General/dataset_id")
        if not dataset_id:  # e.g. a model from the notebook of lesson 2
            print(f"Model {model.id} was not trained by train_model.py, skipping")
            return
        random_state = model_task.get_parameter(
            "General/random_state", cast=True
        )  # need to cast to get the int value
        test_size = model_task.get_parameter(
            "General/test_size", cast=True
        )  # need to cast to get the float value
        dataset_path = Path(Dataset.get(dataset_id).get_local_copy())

        print("Preparing data")
        # Read data and prepare train/test splits
        df = pd.read_csv(dataset_path / "iris.csv")
        X = df.drop("target", axis=1)
        y = df["target"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        print("Downloading current model and best model")
        best_model = best_model[0]
        print(f"Current model id : {model.id}")
        print(f"Current best model id : {best_model.id}")
        model_path = model.get_local_copy()
        best_model_path = best_model.get_local_copy()
        print(model_path)
        print(best_model_path)
        svm = load(model_path)
        best_svm = load(best_model_path)

        print("Comparing current model and best model accuracy")
        test_accuracy = svm.score(X_test, y_test)
        best_test_accuracy = best_svm.score(X_test, y_test)
        print(f"Current model test accuracy : {test_accuracy}")
        print(f"Best model test accuracy : {best_test_accuracy}")
        if (
            test_accuracy > best_test_accuracy
        ):  # The current model has better accuracy than the best
            print("Current model is better, updating best tag on model")
            # Replace the "best" tag of the previous best model. Build a new list
            # (list.remove() returns None) and keep it non-empty: ClearML ignores an
            # empty tag list when updating a model.
            best_model.tags = [t for t in best_model.tags if t != "best"] + [
                "previous best"
            ]
            model.tags = model.tags + ["best"]  # Add best tag to current model


if __name__ == "__main__":
    # Default value for a local run; the model trigger overrides General/model_id
    models = Model.query_models(
        project_name="ClearmlStudySessions", model_name="Iris training - iris_svm"
    )
    if not models:
        raise SystemExit("No model found: run scripts/triggers/train_model.py first")
    update_best_model(models[0].id)
