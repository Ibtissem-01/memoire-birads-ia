from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import utils_memoire as u

FEATURES_DIR = Path("features")
MODEL08_DIR = Path("results/binary_ml_resnet50_glcm")
RESULTS_DIR = Path("results/xai_shap_model08")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_BACKGROUND = 30
N_EXPLAIN_GROUP = 2
N_TOP_FEATURES = 20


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
    feature_cols = resnet_cols + glcm_cols
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    return df, X, y, feature_cols, glcm_cols


def load_or_train_model(X_train, y_train):
    saved_model = MODEL08_DIR / "model08_pipeline.joblib"
    if saved_model.exists():
        return joblib.load(saved_model)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=100, random_state=u.RANDOM_STATE)),
        ("svm", SVC(kernel="rbf", C=5, probability=True,
                    class_weight="balanced", random_state=u.RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    return model


def load_threshold(y_val, val_score):
    config_path = MODEL08_DIR / "model08_config.csv"
    if config_path.exists():
        config = pd.read_csv(config_path)
        return float(config.loc[0, "threshold"])
    return u.choose_binary_threshold(y_val, val_score)


def prediction_group(true_label, predicted_label):
    if true_label == 1 and predicted_label == 1:
        return "TP"
    if true_label == 0 and predicted_label == 0:
        return "TN"
    if true_label == 0 and predicted_label == 1:
        return "FP"
    return "FN"


def main():
    _, X_train, y_train, feature_cols, glcm_cols = load_features("train")
    _, X_val, y_val, _, _ = load_features("val")
    df_test, X_test, y_test, _, _ = load_features("test")

    model = load_or_train_model(X_train, y_train)

    val_score = model.predict_proba(X_val)[:, 1]
    threshold = load_threshold(y_val, val_score)

    test_score = model.predict_proba(X_test)[:, 1]
    test_pred = (test_score >= threshold).astype(int)
    metrics = u.metrics_binary(y_test, test_pred, test_score)
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR / "model08_metrics.csv", index=False)

    df_pred = df_test.copy()
    df_pred["true_binary_class"] = y_test.values
    df_pred["proba_class_1"] = test_score
    df_pred["pred_binary_class"] = test_pred
    df_pred["group"] = [prediction_group(t, p) for t, p in zip(y_test, test_pred)]
    df_pred["test_index"] = np.arange(len(df_pred))
    df_pred.to_csv(RESULTS_DIR / "test_predictions_model08.csv", index=False)

    selected_cases = []
    for group_name in ["TP", "TN", "FP", "FN"]:
        group_df = df_pred[df_pred["group"] == group_name]
        if len(group_df) == 0:
            continue
        ascending = group_name in ["TN", "FN"]
        selected_cases.append(group_df.sort_values("proba_class_1", ascending=ascending).head(N_EXPLAIN_GROUP))

    selected = pd.concat(selected_cases).reset_index(drop=True)
    selected.to_csv(RESULTS_DIR / "selected_cases_for_shap.csv", index=False)
    X_selected = X_test.iloc[selected["test_index"].values]

    background = shap.sample(X_train, N_BACKGROUND, random_state=u.RANDOM_STATE)
    explainer = shap.KernelExplainer(
        lambda data: model.predict_proba(pd.DataFrame(data, columns=feature_cols))[:, 1],
        background,
    )
    shap_values = np.array(explainer.shap_values(X_selected, nsamples=200))

    local_rows = []
    for case_number, (_, case) in enumerate(selected.iterrows(), start=1):
        values = shap_values[case_number - 1]
        top_indexes = np.argsort(np.abs(values))[::-1][:N_TOP_FEATURES]

        for rank, feature_index in enumerate(top_indexes, start=1):
            feature_name = feature_cols[feature_index]
            local_rows.append({
                "case_number": case_number,
                "image_name": case.get("image_name", f"case_{case_number}"),
                "group": case["group"],
                "true_binary_class": case["true_binary_class"],
                "pred_binary_class": case["pred_binary_class"],
                "proba_class_1": case["proba_class_1"],
                "rank": rank,
                "feature": feature_name,
                "shap_value": values[feature_index],
                "abs_shap": abs(values[feature_index]),
                "feature_type": "GLCM" if feature_name in glcm_cols else "ResNet50",
            })

        top_features = [feature_cols[i] for i in top_indexes]
        top_values = values[top_indexes]
        plt.figure(figsize=(10, 5))
        plt.barh(range(len(top_features)), top_values)
        plt.yticks(range(len(top_features)), top_features, fontsize=8)
        plt.axvline(0, linewidth=0.8)
        plt.gca().invert_yaxis()
        plt.title(f"{case['group']} | proba={case['proba_class_1']:.3f}")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"{case_number:02d}_{case['group']}_shap.png", dpi=150)
        plt.close()

    local_df = pd.DataFrame(local_rows)
    local_df.to_csv(RESULTS_DIR / "local_shap_top_features.csv", index=False)

    family_importance = local_df.groupby("feature_type")["abs_shap"].mean().reset_index()
    family_importance.to_csv(RESULTS_DIR / "shap_group_importance_resnet_vs_glcm.csv", index=False)

    print("Performance test :")
    print(pd.DataFrame([metrics]))
    print("\nImportance SHAP locale par famille :")
    print(family_importance)


if __name__ == "__main__":
    main()
