from pathlib import Path
import json
import os
import random
import re

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(os.environ.get("SMARTEDU_INPUT", ROOT / "data" / "processed" / "educationq_cleaned.csv"))
OUT = ROOT / "outputs" / "assignment3"
MODELS = ROOT / "models" / "assignment3"

SEED = 42
MAX_VOCAB = 10000
MAX_LEN = 40
EMBED_DIM = 100
TFIDF_FEATURES = 5000
EPOCHS = 30
BATCH_SIZE = 32
PATIENCE = 5
LEARNING_RATE = 1e-3


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def ensure_dirs():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)


def load_corpus():
    if not INPUT.exists():
        raise FileNotFoundError(
            f"Missing cleaned corpus: {INPUT}\n"
            "Run python src/download_data.py and python src/preprocess.py first."
        )
    df = pd.read_csv(INPUT).dropna(subset=["cleaned_text", "category"]).copy()
    df["cleaned_text"] = df["cleaned_text"].astype(str)
    df["category"] = df["category"].astype(str)
    df = df[df["cleaned_text"].str.strip().ne("")].reset_index(drop=True)
    if df.empty:
        raise ValueError("The cleaned corpus is empty.")
    return df


def tokenize(text):
    return re.findall(r"\b[\w']+\b", str(text).lower(), flags=re.UNICODE)


def split_data(texts, labels):
    counts = pd.Series(labels).value_counts()
    strat = labels if counts.min() >= 3 else None
    x_train, x_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, random_state=SEED, stratify=strat
    )
    counts_temp = pd.Series(y_temp).value_counts()
    strat_temp = y_temp if (strat is not None and counts_temp.min() >= 2) else None
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=SEED, stratify=strat_temp
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


class SequenceEncoder:
    def __init__(self, max_vocab=MAX_VOCAB, max_len=MAX_LEN):
        self.max_vocab = max_vocab
        self.max_len = max_len
        self.word_index = {}

    def fit(self, texts):
        freq = {}
        for text in texts:
            for tok in tokenize(text):
                freq[tok] = freq.get(tok, 0) + 1
        ordered = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        ordered = ordered[: self.max_vocab - 2]
        self.word_index = {w: i + 2 for i, (w, _) in enumerate(ordered)}
        return self

    @property
    def vocab_size(self):
        return len(self.word_index) + 2

    def transform(self, texts):
        seqs = [[self.word_index.get(t, 1) for t in tokenize(x)] for x in texts]
        return pad_sequences(seqs, maxlen=self.max_len, padding="pre", truncating="post", value=0)


def prepare_data(kind):
    if kind not in ("tfidf", "sequence"):
        raise ValueError("kind must be tfidf or sequence")
    ensure_dirs()
    df = load_corpus()
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["category"])
    class_names = [str(c) for c in label_encoder.classes_]
    x_train_t, x_val_t, x_test_t, y_train, y_val, y_test = split_data(df["cleaned_text"].tolist(), y)
    joblib.dump(label_encoder, MODELS / "label_encoder.joblib")

    data = {
        "kind": kind,
        "class_names": class_names,
        "num_classes": len(class_names),
        "documents": int(len(df)),
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "sizes": {"train": len(x_train_t), "validation": len(x_val_t), "test": len(x_test_t)},
    }

    if kind == "tfidf":
        tfidf = TfidfVectorizer(max_features=TFIDF_FEATURES, token_pattern=r"(?u)\b\w+\b")
        data["x_train"] = tfidf.fit_transform(x_train_t).toarray().astype("float32")
        data["x_val"] = tfidf.transform(x_val_t).toarray().astype("float32")
        data["x_test"] = tfidf.transform(x_test_t).toarray().astype("float32")
        data["input_dim"] = int(data["x_train"].shape[1])
        joblib.dump(tfidf, MODELS / "ann_tfidf_vectorizer.joblib")
    else:
        encoder = SequenceEncoder().fit(x_train_t)
        data["x_train"] = encoder.transform(x_train_t)
        data["x_val"] = encoder.transform(x_val_t)
        data["x_test"] = encoder.transform(x_test_t)
        data["vocab_size"] = int(encoder.vocab_size)
        (MODELS / "word_index.json").write_text(json.dumps(encoder.word_index), encoding="utf-8")
    return data


def plot_history(name, history):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["loss"], label="train")
    axes[0].plot(history["val_loss"], label="validation")
    axes[0].set_title(f"{name} loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(history["accuracy"], label="train")
    axes[1].plot(history["val_accuracy"], label="validation")
    axes[1].set_title(f"{name} accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{name.lower()}_training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion(name, matrix, class_names):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{name} confusion matrix (test set)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"{name.lower()}_confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_and_evaluate(name, model, data):
    set_seed()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    stopper = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True
    )
    history = model.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[stopper],
        verbose=2,
    )
    probs = model.predict(data["x_test"], verbose=0)
    preds = np.argmax(probs, axis=1)
    class_names = data["class_names"]
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(data["y_test"], preds, labels=labels)
    report = classification_report(
        data["y_test"], preds, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    result = {
        "model": name,
        "parameters": int(model.count_params()),
        "epochs_run": len(hist["loss"]),
        "best_val_loss": float(min(hist["val_loss"])),
        "train_accuracy_last_epoch": hist["accuracy"][-1],
        "val_accuracy_last_epoch": hist["val_accuracy"][-1],
        "test_accuracy": float(accuracy_score(data["y_test"], preds)),
        "test_macro_f1": float(f1_score(data["y_test"], preds, average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(data["y_test"], preds, average="weighted", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "history": hist,
    }
    ensure_dirs()
    model.save(MODELS / f"{name.lower()}_model.keras")
    (OUT / f"{name.lower()}_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_history(name, hist)
    plot_confusion(name, matrix, class_names)
    print(
        f"{name}: test_accuracy={result['test_accuracy']:.4f} "
        f"macro_f1={result['test_macro_f1']:.4f} parameters={result['parameters']}"
    )
    return result


def predict_category(raw_text, model_name="lstm"):
    name = model_name.lower()
    if name not in ("ann", "rnn", "lstm"):
        raise ValueError("model_name must be ann, rnn, or lstm")
    model = keras.models.load_model(MODELS / f"{name}_model.keras")
    label_encoder = joblib.load(MODELS / "label_encoder.joblib")
    if name == "ann":
        vec = joblib.load(MODELS / "ann_tfidf_vectorizer.joblib")
        features = vec.transform([raw_text]).toarray().astype("float32")
    else:
        enc = SequenceEncoder()
        enc.word_index = json.loads((MODELS / "word_index.json").read_text(encoding="utf-8"))
        features = enc.transform([raw_text])
    probs = model.predict(features, verbose=0)[0]
    idx = int(np.argmax(probs))
    return str(label_encoder.classes_[idx]), float(probs[idx])
