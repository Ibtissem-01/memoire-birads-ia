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
RESULTS_DIR = Path("results/xai_shap_family_model08")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_BACKGROUND = 50
N_SAMPLES = 300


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


def main():
    _, X_train, y_train, feature_cols, glcm_cols = load_features("train")
    df_test, X_test, y_test, _, _ = load_features("test")

    model = load_or_train_model(X_train, y_train)

    background = shap.sample(X_train, N_BACKGROUND, random_state=u.RANDOM_STATE)
    explainer = shap.KernelExplainer(
        lambda data: model.predict_proba(pd.DataFrame(data, columns=feature_cols))[:, 1],
        background,
    )
    shap_values = np.array(explainer.shap_values(X_test, nsamples=N_SAMPLES))

    importance = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "cumul_shap": np.abs(shap_values).sum(axis=0),
        "feature_type": ["GLCM" if feature in glcm_cols else "ResNet50" for feature in feature_cols],
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(RESULTS_DIR / "shap_feature_importance.csv", index=False)

    family = (
        importance.groupby("feature_type")
        .agg(mean_abs_shap=("mean_abs_shap", "mean"), cumul_shap=("cumul_shap", "sum"))
        .reset_index()
    )
    family.to_csv(RESULTS_DIR / "shap_family_importance.csv", index=False)

    glcm_indexes = [feature_cols.index(col) for col in glcm_cols]
    glcm_shap = shap_values[:, glcm_indexes]
    glcm_df = pd.DataFrame(glcm_shap, columns=glcm_cols)
    glcm_df["image_name"] = df_test.get("image_name", pd.Series(range(len(df_test)))).values
    glcm_df["true_binary_class"] = y_test.values

    glcm_long = glcm_df.melt(
        id_vars=["image_name", "true_binary_class"],
        var_name="glcm_feature",
        value_name="shap_value",
    )
    glcm_long["abs_shap_value"] = glcm_long["shap_value"].abs()
    glcm_long.to_csv(RESULTS_DIR / "shap_glcm_detail_by_case.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.bar(family["feature_type"], family["mean_abs_shap"])
    plt.ylabel("Importance SHAP moyenne par feature")
    plt.title("ResNet50 vs GLCM")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_importance_familles.png", dpi=150)
    plt.close()

    print("Importance SHAP par famille :")
    print(family)


if __name__ == "__main__":
    main()
