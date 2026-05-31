from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import utils_memoire as u

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results/image_binary_svm")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_features(split):
    df = pd.read_csv(FEATURES_DIR / f"{split}_resnet50_features.csv", low_memory=False)
    df["target"] = df["birads"].astype(int).map(u.BINARY_MAP)
    df = df.dropna(subset=["target"])
    feature_cols = [col for col in df.columns if col.startswith("resnet50_f")]
    X = df[feature_cols]
    y = df["target"].astype(int).values
    return X, y, df


def main():
    X_train, y_train, _ = load_features("train")
    X_val, y_val, _ = load_features("val")
    X_test, y_test, df_test = load_features("test")
    
    best_n_pca = None
    best_c_value = None
    best_model = None
    best_threshold = 0.5
    best_f1 = -1

    for n_pca in [50, 100, 160]:
        for c_value in [0.5, 1, 2, 5]:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_pca, random_state=u.RANDOM_STATE)),
                ("svm", SVC(C=c_value, kernel="rbf", probability=True,
                            class_weight="balanced", random_state=u.RANDOM_STATE)),
            ])

            model.fit(X_train, y_train)
            val_score = model.predict_proba(X_val)[:, 1]
            threshold = u.choose_binary_threshold(y_val, val_score)
            val_pred = (val_score >= threshold).astype(int)
            val_metrics = u.metrics_binary(y_val, val_pred, val_score)

            if val_metrics["f1_macro"] > best_f1:
                best_f1 = val_metrics["f1_macro"]
                best_model = model
                best_threshold = threshold
                best_n_pca = n_pca
                best_c_value = c_value

    print(f"n_pca retenu : {best_n_pca}")
    print(f"C retenu : {best_c_value}")
    print(f"Seuil retenu : {best_threshold:.2f}")

    rows = []
    for X, y, split in [(X_val, y_val, "validation"), (X_test, y_test, "test")]:
        score = best_model.predict_proba(X)[:, 1]
        pred = (score >= best_threshold).astype(int)
        metrics = u.metrics_binary(y, pred, score)
        metrics.update({"model": "ResNet50 + PCA + SVM", "split": split, "threshold": best_threshold})
        rows.append(metrics)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "results.csv", index=False)

    test_score = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_score >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    pd.DataFrame(cm, index=[0, 1], columns=[0, 1]).to_csv(RESULTS_DIR / "confusion_matrix_test.csv")

    df_test["proba_class_1"] = test_score
    df_test["pred_binary_class"] = test_pred
    df_test.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    print(results)
    print("\nMatrice de confusion test :")
    print(cm)


if __name__ == "__main__":
    main()
