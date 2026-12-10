import hydra
from config import TrainingConfig
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def run_train(cfg: DictConfig) -> str:
    """
    This function wraps the train function in order to get the Hydra config and pass it to train function.
    Returns:
        task_id: Id of the clearml training task
    """
    training_config = TrainingConfig(**OmegaConf.to_container(cfg.training))
    task_id = train(training_config=training_config)
    return task_id


def train(training_config: TrainingConfig) -> str:
    """
    This function actually starts the training process.
    Returns:
        id: Id of the experiment
    """

    import os
    import tempfile

    from clearml import Logger, Task
    from tensorflow.keras import utils as np_utils
    from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.layers import Activation, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import RMSprop

    # Connecting ClearML with the current process,
    # from here on everything is logged automatically
    task = Task.init(
        project_name=training_config.project_name, task_name=training_config.task_name
    )
    task.connect(training_config)
    task.execute_remotely(queue_name=training_config.execution_queue)

    # the data, shuffled and split between train and test sets
    nb_classes = 10
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train = X_train.reshape(60000, 784).astype("float32") / 255.0
    X_test = X_test.reshape(10000, 784).astype("float32") / 255.0
    print(X_train.shape[0], "train samples")
    print(X_test.shape[0], "test samples")

    # convert class vectors to binary class matrices
    Y_train = np_utils.to_categorical(y_train, nb_classes)
    Y_test = np_utils.to_categorical(y_test, nb_classes)

    # Create model
    model = Sequential()
    model.add(Input(shape=(784,)))
    model.add(Dense(training_config.layer_1))
    model.add(Activation("relu"))
    model.add(Dropout(0.2))
    model.add(Dense(training_config.layer_2))
    model.add(Activation("relu"))
    model.add(Dropout(0.2))
    model.add(Dense(training_config.layer_3))
    model.add(Activation("softmax"))

    model.summary()

    model.compile(
        loss="categorical_crossentropy",
        optimizer=RMSprop(learning_rate=training_config.lr),
        metrics=["accuracy"],
    )

    # Setting model class enumeration
    labels = dict((f"digit_{i}", i) for i in range(10))
    task.set_model_label_enumeration(labels)

    # Callbacks
    # A fresh folder per run: concurrent runs on one machine (e.g. HPO trials on
    # several agents) would otherwise share the same checkpoint and TensorBoard files
    output_folder = tempfile.mkdtemp(prefix="keras_example_")
    # Keras 3 requires weights-only checkpoints to end with ".weights.h5"
    weights_path = os.path.join(output_folder, "weight.weights.h5")

    board = TensorBoard(log_dir=output_folder, write_images=False)
    model_store = ModelCheckpoint(
        filepath=weights_path,
        save_best_only=True,
        monitor="val_loss",
        mode="min",
        save_weights_only=True,
    )

    # Training
    model.fit(
        X_train,
        Y_train,
        batch_size=training_config.batch_size,
        epochs=training_config.epochs,
        callbacks=[board, model_store],
        validation_data=(X_test, Y_test),
    )

    # Evaluation
    model.load_weights(weights_path)

    score = model.evaluate(X_test, Y_test, verbose=0)
    print("Test score:", score[0])
    print("Test accuracy:", score[1])
    Logger.current_logger().report_scalar(
        title="evaluate",
        series="score",
        value=score[0],
        iteration=training_config.epochs,
    )
    Logger.current_logger().report_scalar(
        title="evaluate",
        series="accuracy",
        value=score[1],
        iteration=training_config.epochs,
    )

    # Saving
    model.save(os.path.join(output_folder, "model.keras"))

    return Task.current_task().id


if __name__ == "__main__":
    run_train()  # pylint: disable=no-value-for-parameter
