from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import utils_memoire as u

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results/image_multiclass_svm")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_features(split):
    df = pd.read_csv(FEATURES_DIR / f"{split}_resnet50_features.csv", low_memory=False)
    feature_cols = [col for col in df.columns if col.startswith("resnet50_f")]
    X = df[feature_cols]
    y = df["birads"].astype(int)
    return X, y, df


def main():
    X_train, y_train, _ = load_features("train")
    X_val, y_val, _ = load_features("val")
    X_test, y_test, _ = load_features("test")

    best_model = None
    best_f1 = -1
    best_n_pca = None
    best_c_value = None

    for n_pca in [50, 100, 160]:
        for c_value in [0.5, 1, 2, 5]:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_pca, random_state=u.RANDOM_STATE)),
                ("svm", SVC(C=c_value, kernel="rbf", probability=True,
                            class_weight="balanced", random_state=u.RANDOM_STATE)),
            ])

            model.fit(X_train, y_train)
            val_metrics, _ = u.evaluate_multiclass(model, X_val, y_val, "validation")

            if val_metrics["f1_macro"] > best_f1:
                best_f1 = val_metrics["f1_macro"]
                best_model = model
                best_n_pca = n_pca
                best_c_value = c_value


    val_metrics, val_pred = u.evaluate_multiclass(best_model, X_val, y_val, "validation")
    test_metrics, test_pred = u.evaluate_multiclass(best_model, X_test, y_test, "test")

    for row in [val_metrics, test_metrics]:
        row["model"] = "ResNet50 + PCA + SVM"

    print("\nMeilleure configuration retenue :")
    print(f"n_pca retenu : {best_n_pca}")
    print(f"C retenu : {best_c_value}")
    print(f"F1-score macro validation : {best_f1:.4f}")

    results = pd.DataFrame([val_metrics, test_metrics])
    results.to_csv(RESULTS_DIR / "results.csv", index=False)

    cm = confusion_matrix(y_test, test_pred, labels=u.CLASSES_MULTICLASS)
    pd.DataFrame(cm, index=u.CLASSES_MULTICLASS, columns=u.CLASSES_MULTICLASS).to_csv(
        RESULTS_DIR / "confusion_matrix_test.csv"
    )

    print(results)
    print("\nMatrice de confusion test :")
    print(cm)


if __name__ == "__main__":
    main()
