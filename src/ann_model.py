import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorflow import keras
from tensorflow.keras import layers

from nn_common import prepare_data, set_seed, train_and_evaluate


def build_ann(input_dim, num_classes):
    return keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="ann",
    )


def run(data=None):
    set_seed()
    data = data or prepare_data("tfidf")
    model = build_ann(data["input_dim"], data["num_classes"])
    model.summary()
    return train_and_evaluate("ANN", model, data)


if __name__ == "__main__":
    run()
