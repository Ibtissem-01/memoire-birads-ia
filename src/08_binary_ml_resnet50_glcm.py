from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import utils_memoire as u

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results/binary_ml_resnet50_glcm")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_features(split):
    df_resnet = pd.read_csv(FEATURES_DIR / f"{split}_resnet50_features.csv", low_memory=False)
    df_glcm = pd.read_csv(FEATURES_DIR / f"{split}_glcm_features.csv", low_memory=False)

    merge_key = next(col for col in ["image_name", "image_path", "json_name"]
                     if col in df_resnet.columns and col in df_glcm.columns)
    df = pd.merge(df_resnet, df_glcm, on=merge_key, suffixes=("_resnet", "_glcm"), how="inner")

    if "binary_class" in df.columns:
        y = df["binary_class"].astype(int)
    elif "binary_class_resnet" in df.columns:
        y = df["binary_class_resnet"].astype(int)
    else:
        y = df["birads_resnet"].astype(int).map(u.BINARY_MAP)

    resnet_cols = [col for col in df.columns if col.startswith("resnet50_f")]
    glcm_cols = [col for col in df.columns if col.startswith("glcm_")]
    X = df[resnet_cols + glcm_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    return df, X, y, resnet_cols, glcm_cols


def main():
    df_train, X_train, y_train, resnet_cols, glcm_cols = load_features("train")
    df_val, X_val, y_val, _, _ = load_features("val")
    df_test, X_test, y_test, _, _ = load_features("test")

    print(f"Features utilisées : {len(resnet_cols)} ResNet50 + {len(glcm_cols)} GLCM")

    best_model = None
    best_threshold = 0.5
    best_f1 = -1
    best_n_pca = None
    best_c = None

    for n_pca in [50, 100, 200]:
        for c_value in [0.5, 1, 2, 5]:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_pca, random_state=u.RANDOM_STATE)),
                ("svm", SVC(kernel="rbf", C=c_value, probability=True,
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
                best_c = c_value

    rows = []
    for X, y, split in [(X_val, y_val, "validation"), (X_test, y_test, "test")]:
        score = best_model.predict_proba(X)[:, 1]
        pred = (score >= best_threshold).astype(int)
        metrics = u.metrics_binary(y, pred, score)
        metrics.update({
            "model": "ResNet50 + GLCM + PCA + SVM",
            "split": split,
            "threshold": best_threshold,
            "pca_components": best_n_pca,
            "c_value": best_c,
        })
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

    joblib.dump(best_model, RESULTS_DIR / "model08_pipeline.joblib")
    pd.DataFrame([{"threshold": best_threshold, "pca_components": best_n_pca}]).to_csv(
        RESULTS_DIR / "model08_config.csv", index=False
    )

    print(results)
    print(f"\nSeuil retenu : {best_threshold}")
    print(f"PCA retenue : {best_n_pca} composantes")
    print(f"C retenu : {best_c}")
    print("Matrice de confusion test :")
    print(cm)


if __name__ == "__main__":
    main()
