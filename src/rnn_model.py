import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tensorflow import keras
from tensorflow.keras import layers

from nn_common import EMBED_DIM, MAX_LEN, prepare_data, set_seed, train_and_evaluate


def build_rnn(vocab_size, num_classes):
    return keras.Sequential(
        [
            layers.Input(shape=(MAX_LEN,)),
            layers.Embedding(vocab_size, EMBED_DIM),
            layers.SimpleRNN(64),
            layers.Dropout(0.4),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="rnn",
    )


def run(data=None):
    set_seed()
    data = data or prepare_data("sequence")
    model = build_rnn(data["vocab_size"], data["num_classes"])
    model.summary()
    return train_and_evaluate("RNN", model, data)


if __name__ == "__main__":
    run()
