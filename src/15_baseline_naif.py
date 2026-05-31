# ============================================================
# 15_baseline_naif.py
# Baseline naïf avec DummyClassifier
# Prédit toujours la classe majoritaire du train
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import utils_memoire as u

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results/baseline_naif")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_labels(split):
    df = pd.read_csv(FEATURES_DIR / f"{split}_resnet50_features.csv", low_memory=False)

    if "binary_class" in df.columns:
        y = df["binary_class"].astype(int).values
    else:
        y = df["birads"].astype(int).map(u.BINARY_MAP).values

    return y


def main():
    y_train = load_labels("train")
    y_test = load_labels("test")

    print("Répartition train :")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nRépartition test :")
    print(pd.Series(y_test).value_counts().sort_index())

    # X factice : DummyClassifier n'utilise pas les caractéristiques
    X_train = np.zeros((len(y_train), 1))
    X_test = np.zeros((len(y_test), 1))

    # Baseline : classe majoritaire observée dans le train
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    y_pred = baseline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test, y_pred)
    precision_c1 = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall_c1 = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    specificity_c0 = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # Un modèle qui prédit toujours la même classe ne sépare pas les classes
    auc = 0.5

    results = pd.DataFrame([{
        "model": "Baseline naïf - classe majoritaire",
        "split": "test",
        "accuracy": accuracy,
        "precision_c1": precision_c1,
        "recall_c1": recall_c1,
        "specificity_c0": specificity_c0,
        "f1_macro": f1_macro,
        "auc": auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "predicted_class": y_pred[0],
    }])

    results.to_csv(RESULTS_DIR / "results.csv", index=False)
    pd.DataFrame(cm, index=[0, 1], columns=[0, 1]).to_csv(
        RESULTS_DIR / "confusion_matrix_test.csv"
    )

    print("\n============================================================")
    print("Baseline naïf — DummyClassifier most_frequent")
    print("============================================================")
    print(f"Classe prédite par le baseline : {y_pred[0]}")
    print()
    print("Matrice de confusion test :")
    print(cm)
    print()
    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Précision C1   : {precision_c1:.4f}")
    print(f"Recall C1      : {recall_c1:.4f}")
    print(f"Spécificité C0 : {specificity_c0:.4f}")
    print(f"F1 macro       : {f1_macro:.4f}")
    print(f"AUC            : {auc:.4f}")


if __name__ == "__main__":
    main()