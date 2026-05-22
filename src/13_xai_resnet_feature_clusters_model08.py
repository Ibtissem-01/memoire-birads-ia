from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import utils_memoire as u

FEATURES_DIR = Path("features")
PROCESSED_DIR = Path("processed_dataset")
SHAP_GLOBAL_DIR = Path("results/xai_shap_family_model08")
SHAP_LOCAL_DIR = Path("results/xai_shap_model08")
RESULTS_DIR = Path("results/xai_resnet_feature_clusters_model08")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

N_TOP_FEATURES = 40
N_CLUSTERS = 4
N_IMAGES_PER_CLUSTER = 4


def load_test_features():
    df = pd.read_csv(FEATURES_DIR / "test_resnet50_features.csv", low_memory=False)
    resnet_cols = [col for col in df.columns if col.startswith("resnet50_f")]
    return df, resnet_cols


def load_top_resnet_features(resnet_cols):
    global_file = SHAP_GLOBAL_DIR / "shap_feature_importance.csv"
    local_file = SHAP_LOCAL_DIR / "local_shap_top_features.csv"

    if global_file.exists():
        shap_df = pd.read_csv(global_file)
        shap_df = shap_df[shap_df["feature_type"] == "ResNet50"]
        shap_df = shap_df[shap_df["feature"].isin(resnet_cols)]
        return shap_df.sort_values("mean_abs_shap", ascending=False).head(N_TOP_FEATURES)

    shap_df = pd.read_csv(local_file)
    shap_df = shap_df[shap_df["feature_type"] == "ResNet50"]
    shap_df = shap_df[shap_df["feature"].isin(resnet_cols)]
    return (
        shap_df.groupby("feature")["abs_shap"]
        .mean()
        .reset_index(name="mean_abs_shap")
        .sort_values("mean_abs_shap", ascending=False)
        .head(N_TOP_FEATURES)
    )


def find_image_path(row):
    if "image_path" in row and pd.notna(row["image_path"]) and Path(str(row["image_path"])).exists():
        return Path(str(row["image_path"]))

    if "image_name" in row and pd.notna(row["image_name"]):
        matches = list((PROCESSED_DIR / "test" / "img").rglob(str(row["image_name"])))
        if matches:
            return matches[0]

    return None


def add_cluster_activation_scores(df, top_features, cluster_id):
    cluster_features = top_features[top_features["cluster_id"] == cluster_id]["feature"].tolist()
    X_cluster = df[cluster_features].apply(pd.to_numeric, errors="coerce").fillna(0).values

    mean = X_cluster.mean(axis=0)
    std = X_cluster.std(axis=0)
    std[std == 0] = 1.0
    df[f"score_cluster_{cluster_id}"] = ((X_cluster - mean) / std).mean(axis=1)
    return cluster_features


def main():
    df, resnet_cols = load_test_features()
    top_features = load_top_resnet_features(resnet_cols).copy()
    feature_names = top_features["feature"].tolist()

    # On regroupe les features selon leur comportement sur les images du test.
    X = df[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0).values
    X_features = X.T
    mean = X_features.mean(axis=1, keepdims=True)
    std = X_features.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    X_features = (X_features - mean) / std

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=u.RANDOM_STATE, n_init=20)
    top_features["cluster_id"] = kmeans.fit_predict(X_features)
    top_features.to_csv(RESULTS_DIR / "cluster_feature_membership.csv", index=False)

    df = df.copy()
    df["resolved_path"] = [find_image_path(row) for _, row in df.iterrows()]

    summary_rows = []
    all_cluster_images = {}

    for cluster_id in range(N_CLUSTERS):
        cluster_features = add_cluster_activation_scores(df, top_features, cluster_id)
        top_images = (
            df[df["resolved_path"].notna()]
            .sort_values(f"score_cluster_{cluster_id}", ascending=False)
            .head(N_IMAGES_PER_CLUSTER)
        )
        all_cluster_images[cluster_id] = top_images

        summary_rows.append({
            "cluster_id": cluster_id,
            "n_features": len(cluster_features),
            "mean_shap": top_features[top_features["cluster_id"] == cluster_id]["mean_abs_shap"].mean(),
            "dominant_class": top_images["binary_class"].mode()[0] if "binary_class" in top_images.columns and len(top_images) else None,
            "dominant_type": top_images["abnormality_type"].mode()[0] if "abnormality_type" in top_images.columns and len(top_images) else None,
        })

        fig, axes = plt.subplots(1, N_IMAGES_PER_CLUSTER, figsize=(12, 3))
        for ax, (_, row) in zip(axes, top_images.iterrows()):
            image = cv2.imread(str(row["resolved_path"]), cv2.IMREAD_GRAYSCALE)
            ax.imshow(image, cmap="gray")
            ax.axis("off")
            ax.set_title(f"BI-RADS {row.get('birads', '?')}\n{row.get('abnormality_type', '?')}", fontsize=8)
        plt.suptitle(f"Cluster {cluster_id} — images les plus activées")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"cluster_{cluster_id}_top_images.png", dpi=150, bbox_inches="tight")
        plt.close()

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "cluster_summary.csv", index=False)

    # Figure unique pratique pour le mémoire.
    fig, axes = plt.subplots(N_CLUSTERS, N_IMAGES_PER_CLUSTER, figsize=(12, 9))
    for cluster_id in range(N_CLUSTERS):
        top_images = all_cluster_images[cluster_id]
        for ax, (_, row) in zip(axes[cluster_id], top_images.iterrows()):
            image = cv2.imread(str(row["resolved_path"]), cv2.IMREAD_GRAYSCALE)
            ax.imshow(image, cmap="gray")
            ax.axis("off")
            ax.set_title(f"C{cluster_id} | BI-RADS {row.get('birads', '?')}\n{row.get('abnormality_type', '?')}", fontsize=8)
        for ax in axes[cluster_id][len(top_images):]:
            ax.axis("off")
    plt.suptitle("Exemples d'images associées aux clusters ResNet50")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "clusters_resnet50_top_images.png", dpi=150, bbox_inches="tight")
    plt.close()

    pca = PCA(n_components=2, random_state=u.RANDOM_STATE)
    coords = pca.fit_transform(X_features)
    plt.figure(figsize=(7, 5))
    for cluster_id in range(N_CLUSTERS):
        mask = top_features["cluster_id"] == cluster_id
        plt.scatter(coords[mask, 0], coords[mask, 1], label=f"Cluster {cluster_id}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Projection PCA des features ResNet50 importantes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_clusters_pca.png", dpi=150)
    plt.close()

    print("Résumé des clusters :")
    print(pd.DataFrame(summary_rows))
    print(f"\nFichiers créés dans : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
