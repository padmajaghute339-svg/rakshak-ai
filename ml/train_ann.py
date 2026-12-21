"""Deep Learning tabular ANN (TensorFlow / Keras) for accident severity classification."""
from __future__ import annotations

import json
import os
import time
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

from ml.config import (
    ALL_MODEL_FEATURES,
    ANN_HISTORY_JSON,
    ANN_MODEL_PATH,
    CLEAN_DATA_CSV,
    FIGURES_DIR,
    MODEL_COMPARISON_JSON,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    SEVERITY_TO_INT,
)
from ml.train_models import _selection_score, compute_metrics


def train_keras_ann(sample_size: int = 30000, epochs: int = 35) -> dict[str, Any]:
    """Train tabular ANN with BatchNorm, ReLU, Dropout, Softmax, Adam, and EarlyStopping."""
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_DATA_CSV)
    if len(df) > sample_size:
        df_model, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["accident_severity"],
            random_state=RANDOM_STATE,
        )
        df_model = df_model.reset_index(drop=True)
    else:
        df_model = df.copy()

    X = df_model[ALL_MODEL_FEATURES].copy()
    y = df_model["accident_severity"].map(SEVERITY_TO_INT).to_numpy()
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X_train = preprocessor.transform(X_train_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    # Balanced class weights (mildly dampened so Softmax stays well-behaved)
    classes, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    class_weight = {
        int(c): float(np.sqrt(total / (len(classes) * cnt)))
        for c, cnt in zip(classes, counts)
    }

    input_dim = X_train.shape[1]
    model = keras.Sequential([
        layers.Input(shape=(input_dim,), name="tabular_input"),
        layers.Dense(192, activation="relu", name="dense_1"),
        layers.BatchNormalization(name="bn_1"),
        layers.Dropout(0.35, name="dropout_1"),
        layers.Dense(96, activation="relu", name="dense_2"),
        layers.BatchNormalization(name="bn_2"),
        layers.Dropout(0.25, name="dropout_2"),
        layers.Dense(48, activation="relu", name="dense_3"),
        layers.Dropout(0.15, name="dropout_3"),
        layers.Dense(3, activation="softmax", name="severity_softmax"),
    ], name="RAKSHAK_Tabular_ANN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
    )

    t0 = time.time()
    print(f"Training Keras Tabular ANN (input_dim={input_dim}, epochs={epochs}) ...")
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.20,
        epochs=epochs,
        batch_size=256,
        class_weight=class_weight,
        callbacks=[early_stop, reduce_lr],
        verbose=0,
    )
    elapsed = round(time.time() - t0, 2)

    y_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_proba, axis=1)
    metrics = compute_metrics(y_test, y_pred, y_proba)

    model.save(ANN_MODEL_PATH)

    hist_dict = {
        "architecture": {
            "framework": "TensorFlow / Keras",
            "layers": [
                f"Input ({input_dim})",
                "Dense(192, ReLU) -> BatchNorm -> Dropout(0.35)",
                "Dense(96, ReLU) -> BatchNorm -> Dropout(0.25)",
                "Dense(48, ReLU) -> Dropout(0.15)",
                "Dense(3, Softmax)",
            ],
            "optimizer": "Adam (lr=0.001)",
            "loss": "Sparse Categorical Crossentropy",
            "early_stopping": "val_loss, patience=5, restore_best_weights=True",
            "total_params": int(model.count_params()),
        },
        "epochs_run": int(len(history.history["loss"])),
        "train_time_sec": elapsed,
        "loss": [round(float(v), 4) for v in history.history["loss"]],
        "val_loss": [round(float(v), 4) for v in history.history["val_loss"]],
        "accuracy": [round(float(v), 4) for v in history.history["accuracy"]],
        "val_accuracy": [round(float(v), 4) for v in history.history["val_accuracy"]],
        "test_metrics": metrics,
    }
    ANN_HISTORY_JSON.write_text(json.dumps(hist_dict, indent=2), encoding="utf-8")

    # Save training curve figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ep = range(1, hist_dict["epochs_run"] + 1)
    axes[0].plot(ep, hist_dict["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(ep, hist_dict["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Keras ANN Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(ep, hist_dict["accuracy"], label="Train Acc", linewidth=2)
    axes[1].plot(ep, hist_dict["val_accuracy"], label="Val Acc", linewidth=2)
    axes[1].set_title("Keras ANN Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ann_training_curves.png", dpi=140)
    plt.close(fig)

    # Append ANN into model_comparison.json honestly
    if MODEL_COMPARISON_JSON.exists():
        comp = json.loads(MODEL_COMPARISON_JSON.read_text(encoding="utf-8"))
        # Remove previous ANN row if re-running
        comp["models"] = [m for m in comp["models"] if m["model_name"] != "Tabular ANN (Keras)"]
        ann_row = {
            "model_name": "Tabular ANN (Keras)",
            "model_family": "Deep Learning",
            "imbalance_strategy": "sqrt_class_weight",
            "cv_macro_f1_mean": None,
            "cv_macro_f1_std": None,
            "train_time_sec": elapsed,
            **metrics,
            "selection_score": round(_selection_score(metrics), 4),
        }
        comp["models"].append(ann_row)
        comp["models"].sort(key=lambda r: r["selection_score"], reverse=True)
        # Keep honest comparison note: do not claim DL is superior unless score wins
        best_classical = next((m for m in comp["models"] if m["model_family"] != "Deep Learning"), None)
        dl_is_better = bool(best_classical and ann_row["selection_score"] > best_classical["selection_score"])
        comp["deep_learning_comparison"] = {
            "ann_selection_score": ann_row["selection_score"],
            "ann_macro_f1": ann_row["macro_f1"],
            "best_classical_model": best_classical["model_name"] if best_classical else None,
            "best_classical_score": best_classical["selection_score"] if best_classical else None,
            "best_classical_macro_f1": best_classical["macro_f1"] if best_classical else None,
            "ann_outperforms_best_classical": dl_is_better,
            "summary": (
                "The Keras ANN outperformed the best classical ML model on the holdout selection score."
                if dl_is_better
                else "Classical gradient boosting / ensemble ML outperformed the tabular ANN on this structured STATS19 dataset — consistent with established tabular ML benchmarks."
            ),
        }
        MODEL_COMPARISON_JSON.write_text(json.dumps(comp, indent=2), encoding="utf-8")

    print(f"  -> Keras ANN: Macro-F1={metrics['macro_f1']:.4f} | Severe AUC={metrics['severe_or_fatal_roc_auc']:.4f} | Epochs={hist_dict['epochs_run']} ({elapsed}s)")
    return hist_dict


if __name__ == "__main__":
    train_keras_ann()
