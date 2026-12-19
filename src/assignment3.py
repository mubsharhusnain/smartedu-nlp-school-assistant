import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import pandas as pd

import ann_model
import lstm_model
import rnn_model
from nn_common import (
    BATCH_SIZE,
    EMBED_DIM,
    EPOCHS,
    LEARNING_RATE,
    MAX_LEN,
    MAX_VOCAB,
    OUT,
    PATIENCE,
    SEED,
    TFIDF_FEATURES,
    ensure_dirs,
    predict_category,
    prepare_data,
)


def main():
    ensure_dirs()
    tfidf_data = prepare_data("tfidf")
    seq_data = prepare_data("sequence")

    results = {
        "ANN": ann_model.run(tfidf_data),
        "RNN": rnn_model.run(seq_data),
        "LSTM": lstm_model.run(seq_data),
    }

    comparison = pd.DataFrame(
        [
            {
                "model": name,
                "parameters": r["parameters"],
                "epochs_run": r["epochs_run"],
                "best_val_loss": round(r["best_val_loss"], 4),
                "test_accuracy": round(r["test_accuracy"], 4),
                "test_macro_f1": round(r["test_macro_f1"], 4),
                "test_weighted_f1": round(r["test_weighted_f1"], 4),
            }
            for name, r in results.items()
        ]
    )
    comparison.to_csv(OUT / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    positions = range(len(comparison))
    ax.bar([p - 0.2 for p in positions], comparison["test_accuracy"], width=0.4, label="accuracy")
    ax.bar([p + 0.2 for p in positions], comparison["test_macro_f1"], width=0.4, label="macro F1")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(comparison["model"])
    ax.set_ylim(0, 1)
    ax.set_title("ANN vs RNN vs LSTM (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "dataset": {
            "source_file": "data/processed/educationq_cleaned.csv",
            "documents": tfidf_data["documents"],
            "classes": tfidf_data["class_names"],
            "split_sizes": tfidf_data["sizes"],
        },
        "configuration": {
            "seed": SEED,
            "tfidf_features_for_ann": TFIDF_FEATURES,
            "max_vocab": MAX_VOCAB,
            "max_sequence_length": MAX_LEN,
            "embedding_dim": EMBED_DIM,
            "max_epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "early_stopping_patience": PATIENCE,
            "optimizer": f"Adam(lr={LEARNING_RATE})",
            "loss": "sparse_categorical_crossentropy",
        },
        "comparison": comparison.to_dict(orient="records"),
        "results": results,
    }
    (OUT / "assignment3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + comparison.to_string(index=False))
    print(f"\nSaved summary to {OUT / 'assignment3_summary.json'}")


if __name__ == "__main__":
    main()
