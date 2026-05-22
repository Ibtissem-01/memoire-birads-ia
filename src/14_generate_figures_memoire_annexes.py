# ============================================================
# 14_generate_figures_memoire_annexes.py
# Génération des figures du mémoire et des annexes
# Version finale sans expériences JSON
# ============================================================

from pathlib import Path
from datetime import datetime
import logging
import shutil

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw


# ============================================================
# Configuration générale
# ============================================================

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")
LOGS_DIR = Path("logs")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Mettre True si tu veux générer une figure Grad-CAM plus tard.
# Pour l’instant, l’explicabilité principale du mémoire reste SHAP.
RUN_GRADCAM_EXAMPLE = False


# ============================================================
# Logging : affichage console + fichier texte
# ============================================================

def setup_logger():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"14_generate_figures_{timestamp}.txt"

    logger = logging.getLogger("generate_figures")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"Fichier de log créé : {log_file}")
    return logger


logger = setup_logger()


# ============================================================
# Fonctions utilitaires
# ============================================================

def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        safe_mkdir(dst.parent)
        shutil.copy2(src, dst)
        logger.info(f"Copie effectuée : {src} -> {dst}")
        return True

    logger.warning(f"Fichier introuvable, copie ignorée : {src}")
    return False


def load_image_grayscale(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {path}")

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")

    return img


# ============================================================
# 1. Figure avant / après prétraitement
# ============================================================

def create_preprocessing_figure():
    """
    Génère la figure exemple_preprocessing_mammographie.png.

    Le script essaie d'abord les chemins définis ci-dessous.
    Si tes images changent, adapte simplement ces deux chemins.
    """

    logger.info("Génération de la figure avant/après prétraitement...")

    image_avant_candidates = [
        Path("data/train/img/Calc-Training_P_00666_LEFT_MLO_FULL_PRE.png"),
        Path("data/Train/img/Calc-Training_P_00666_LEFT_MLO_FULL_PRE.png"),
    ]

    image_apres_candidates = [
        Path("processed_dataset/train/img/P_00666_LEFT_MLO_Calc-Training_P_00666_LEFT_MLO_FULL_PRE.png"),
    ]

    image_avant = next((p for p in image_avant_candidates if p.exists()), None)
    image_apres = next((p for p in image_apres_candidates if p.exists()), None)

    if image_avant is None or image_apres is None:
        logger.warning("Images avant/après introuvables. Figure de prétraitement ignorée.")
        logger.warning("Adapte les chemins dans create_preprocessing_figure() si nécessaire.")
        return

    output_path = FIGURES_DIR / "exemple_preprocessing_mammographie.png"

    img_avant = load_image_grayscale(image_avant)
    img_apres = load_image_grayscale(image_apres)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(img_avant, cmap="gray")
    axes[0].set_title("Image originale")
    axes[0].axis("off")

    axes[1].imshow(img_apres, cmap="gray")
    axes[1].set_title("Image prétraitée\n224 x 224 avec padding")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"Figure créée : {output_path}")


# ============================================================
# 2. Montage des clusters ResNet50
# ============================================================

def create_resnet_cluster_montage():
    """
    Génère figures/clusters_resnet50_top_images.png à partir des figures
    produites par le script 13.
    """

    logger.info("Génération du montage des clusters ResNet50...")

    input_dir = RESULTS_DIR / "xai_resnet_feature_clusters_model08"
    output_path = FIGURES_DIR / "clusters_resnet50_top_images.png"

    # Si le script 13 a déjà produit la figure finale, on la copie directement.
    existing_final = input_dir / "clusters_resnet50_top_images.png"
    if existing_final.exists():
        copy_if_exists(existing_final, output_path)
        return

    cluster_files = [
        input_dir / "cluster_0_top_images.png",
        input_dir / "cluster_1_top_images.png",
        input_dir / "cluster_2_top_images.png",
        input_dir / "cluster_3_top_images.png",
    ]

    missing_files = [str(p) for p in cluster_files if not p.exists()]
    if missing_files:
        logger.warning("Figures de clusters introuvables. Montage ignoré.")
        for missing in missing_files:
            logger.warning(f"Manquant : {missing}")
        return

    images = []

    for i, path in enumerate(cluster_files):
        img = Image.open(path).convert("RGB")
        img = ImageOps.contain(img, (1000, 500))

        canvas = Image.new("RGB", (1000, 560), "white")
        canvas.paste(img, ((1000 - img.width) // 2, 50))

        draw = ImageDraw.Draw(canvas)
        draw.text((20, 15), f"Cluster {i}", fill="black")

        images.append(canvas)

    w, h = images[0].size
    montage = Image.new("RGB", (2 * w, 2 * h), "white")

    montage.paste(images[0], (0, 0))
    montage.paste(images[1], (w, 0))
    montage.paste(images[2], (0, h))
    montage.paste(images[3], (w, h))

    montage.save(output_path, quality=95)
    logger.info(f"Figure créée : {output_path}")


# ============================================================
# 3. Grad-CAM optionnel
# ============================================================

def create_gradcam_example_if_available():
    """
    Fonction gardée pour une éventuelle reprise de Grad-CAM.
    Désactivée par défaut avec RUN_GRADCAM_EXAMPLE = False.
    """

    if not RUN_GRADCAM_EXAMPLE:
        logger.info("Grad-CAM désactivé. Figure Grad-CAM ignorée.")
        return

    logger.info("Génération de la figure Grad-CAM...")

    img_originale = RESULTS_DIR / "gradcam" / "original_image.png"
    img_heatmap = RESULTS_DIR / "gradcam" / "gradcam_heatmap.png"
    img_overlay = RESULTS_DIR / "gradcam" / "gradcam_overlay.png"

    output_path = FIGURES_DIR / "gradcam_exemple_image_only.png"

    required = [img_originale, img_heatmap, img_overlay]
    if not all(p.exists() for p in required):
        logger.warning("Fichiers Grad-CAM introuvables. Figure ignorée.")
        for p in required:
            if not p.exists():
                logger.warning(f"Manquant : {p}")
        return

    images = [
        ("Image originale", Image.open(img_originale).convert("RGB")),
        ("Heatmap Grad-CAM", Image.open(img_heatmap).convert("RGB")),
        ("Superposition", Image.open(img_overlay).convert("RGB")),
    ]

    panel_width = 350
    panel_height = 350
    title_height = 40
    margin = 20

    panels = []

    for titre, img in images:
        img = ImageOps.contain(img, (panel_width, panel_height))

        canvas = Image.new("RGB", (panel_width, panel_height + title_height), "white")
        x = (panel_width - img.width) // 2
        y = title_height + (panel_height - img.height) // 2
        canvas.paste(img, (x, y))

        draw = ImageDraw.Draw(canvas)
        draw.text((10, 10), titre, fill="black")

        panels.append(canvas)

    total_width = len(panels) * panel_width + (len(panels) - 1) * margin
    total_height = panel_height + title_height

    final_img = Image.new("RGB", (total_width, total_height), "white")

    x_offset = 0
    for panel in panels:
        final_img.paste(panel, (x_offset, 0))
        x_offset += panel_width + margin

    final_img.save(output_path, quality=95)
    logger.info(f"Figure créée : {output_path}")


# ============================================================
# 4. Matrice de confusion du modèle principal
# ============================================================

def load_confusion_matrix_safely(path: Path, default_cm=None):
    """
    Charge une matrice de confusion depuis un CSV, avec fallback si besoin.
    """

    if default_cm is None:
        default_cm = np.array([[14, 32], [15, 105]])

    if not path.exists():
        logger.warning(f"Matrice de confusion introuvable : {path}")
        logger.warning("Utilisation de la matrice par défaut du mémoire.")
        return default_cm

    try:
        df = pd.read_csv(path, index_col=0)
        numeric = df.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.dropna(axis=0, how="all").dropna(axis=1, how="all")

        if numeric.shape[0] >= 2 and numeric.shape[1] >= 2:
            return numeric.iloc[:2, :2].astype(int).values

    except Exception as exc:
        logger.warning(f"Lecture avec index_col=0 impossible : {exc}")

    try:
        df = pd.read_csv(path, header=None)
        numeric = df.apply(pd.to_numeric, errors="coerce")
        numeric = numeric.dropna(axis=0, how="all").dropna(axis=1, how="all")

        if numeric.shape[0] >= 2 and numeric.shape[1] >= 2:
            return numeric.iloc[:2, :2].astype(int).values

    except Exception as exc:
        logger.warning(f"Lecture header=None impossible : {exc}")

    logger.warning("Format de matrice non reconnu. Utilisation de la matrice par défaut.")
    return default_cm


def create_main_confusion_matrix_figure():
    """
    Génère la matrice de confusion du modèle principal script 08.
    """

    logger.info("Génération de la matrice de confusion du modèle principal...")

    cm_path = RESULTS_DIR / "binary_ml_resnet50_glcm" / "confusion_matrix_test.csv"
    output_path = FIGURES_DIR / "matrice_confusion_modele_principal.png"

    cm = load_confusion_matrix_safely(cm_path)

    labels = ["BI-RADS 2/3", "BI-RADS 4/5"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion du modèle principal")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)

    fig.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"Matrice utilisée : {cm.tolist()}")
    logger.info(f"Figure créée : {output_path}")


# ============================================================
# 5. Comparaison des modèles image-only
# ============================================================

def load_test_result(result_file: Path):
    """
    Charge la ligne test d'un fichier results.csv.
    """

    if not result_file.exists():
        logger.warning(f"Fichier de résultats introuvable : {result_file}")
        return None

    df = pd.read_csv(result_file)

    if "split" not in df.columns:
        logger.warning(f"Colonne split absente dans : {result_file}")
        return None

    test_df = df[df["split"] == "test"]

    if test_df.empty:
        logger.warning(f"Aucune ligne test dans : {result_file}")
        return None

    return test_df.iloc[0].to_dict()


def get_metric(row, *possible_names, default=np.nan):
    for name in possible_names:
        if name in row and pd.notna(row[name]):
            return float(row[name])
    return default


def create_model_comparison_figure():
    """
    Génère la figure de comparaison des modèles fondés sur l'image.
    Les valeurs sont lues depuis les fichiers results.csv quand ils existent.
    """

    logger.info("Génération de la comparaison des modèles image-only...")

    experiments = [
        {
            "script": "06",
            "label": "06\nResNet50 + PCA + SVM",
            "file": RESULTS_DIR / "image_binary_svm" / "results.csv",
            "fallback": {
                "Accuracy": 0.6988,
                "Recall C1": 0.8417,
                "Spécificité C0": 0.3261,
                "F1 macro": 0.5883,
                "AUC": 0.5986,
            },
        },
        {
            "script": "08",
            "label": "08\nResNet50 + GLCM + SVM",
            "file": RESULTS_DIR / "binary_ml_resnet50_glcm" / "results.csv",
            "fallback": {
                "Accuracy": 0.7169,
                "Recall C1": 0.8750,
                "Spécificité C0": 0.3043,
                "F1 macro": 0.5952,
                "AUC": 0.6822,
            },
        },
        {
            "script": "09",
            "label": "09\nResNet50 DL image",
            "file": RESULTS_DIR / "dl_binary_resnet50_image_only" / "results.csv",
            "fallback": {
                "Accuracy": 0.6687,
                "Recall C1": 0.7583,
                "Spécificité C0": 0.4348,
                "F1 macro": 0.5945,
                "AUC": 0.6580,
            },
        },
    ]

    rows = []

    for exp in experiments:
        row = load_test_result(exp["file"])

        if row is None:
            logger.warning(f"Utilisation des valeurs fallback pour le script {exp['script']}.")
            metrics = exp["fallback"]
        else:
            metrics = {
                "Accuracy": get_metric(row, "accuracy"),
                "Recall C1": get_metric(row, "recall_class_1"),
                "Spécificité C0": get_metric(row, "specificity_class_0"),
                "F1 macro": get_metric(row, "f1_macro"),
                "AUC": get_metric(row, "auc_roc", "auc"),
            }

        metrics["Modèle"] = exp["label"]
        rows.append(metrics)

    df = pd.DataFrame(rows)

    output_path = FIGURES_DIR / "comparaison_modeles_image_only.png"

    metrics_cols = ["Accuracy", "Recall C1", "Spécificité C0", "F1 macro", "AUC"]

    ax = df.set_index("Modèle")[metrics_cols].plot(
        kind="bar",
        figsize=(11, 5),
        rot=0
    )

    ax.set_title("Comparaison des modèles binaires fondés sur l'image")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Modèle")
    ax.legend(title="Métrique", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info(f"Figure créée : {output_path}")


# ============================================================
# 6. Copie des figures SHAP locales
# ============================================================

def copy_shap_local_figures():
    logger.info("Copie des figures SHAP locales...")

    shap_dir = RESULTS_DIR / "xai_shap_model08"

    mapping = {
        "01_TP_shap.png": "01_TP_shap.png",
        "02_TP_shap.png": "02_TP_shap.png",
        "03_TN_shap.png": "03_TN_shap.png",
        "04_TN_shap.png": "04_TN_shap.png",
        "05_FP_shap.png": "05_FP_shap.png",
        "06_FP_shap.png": "06_FP_shap.png",
        "07_FN_shap.png": "07_FN_shap.png",
        "08_FN_shap.png": "08_FN_shap.png",
    }

    for src_name, dst_name in mapping.items():
        src = shap_dir / src_name
        dst = FIGURES_DIR / dst_name
        copy_if_exists(src, dst)


# ============================================================
# 7. Copie des figures XAI globales utiles
# ============================================================

def copy_global_xai_figures():
    logger.info("Copie des figures XAI globales si disponibles...")

    family_dir = RESULTS_DIR / "xai_shap_family_model08"
    humanized_dir = family_dir / "humanized_glcm"

    copy_if_exists(
        family_dir / "shap_importance_familles.png",
        FIGURES_DIR / "shap_importance_familles.png"
    )

    copy_if_exists(
        humanized_dir / "glcm_humanized_global_importance.png",
        FIGURES_DIR / "glcm_humanized_global_importance.png"
    )


# ============================================================
# Programme principal
# ============================================================

def main():
    logger.info("Début de la génération des figures du mémoire.")

    create_preprocessing_figure()
    create_resnet_cluster_montage()
    create_gradcam_example_if_available()
    create_main_confusion_matrix_figure()
    create_model_comparison_figure()
    copy_shap_local_figures()
    copy_global_xai_figures()

    logger.info("Génération des figures terminée.")


if __name__ == "__main__":
    main()