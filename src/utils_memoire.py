from pathlib import Path
import json
import numpy as np
import cv2
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
)

# Constantes communes
CLASSES_MULTICLASS = [2, 3, 4, 5]
BINARY_MAP = {2: 0, 3: 0, 4: 1, 5: 1}
RANDOM_STATE = 42
IMAGE_SIZE = (224, 224)


def clean_value(value):
    if value is None:
        return None
    value = str(value).strip()
    if value == "" or value.lower() in ["nan", "none", "null"]:
        return None
    return value


# ---------- Lecture des annotations JSON ----------
def collect_tags(json_element, tags):
    """Récupère tous les couples name/value présents dans un JSON."""
    if isinstance(json_element, dict):
        if "name" in json_element:
            tag_name = str(json_element.get("name", "")).lower().strip()
            tag_value = clean_value(json_element.get("value"))
            tags.append({"name": tag_name, "value": tag_value})

        for valeur in json_element.values():
            collect_tags(valeur, tags)

    elif isinstance(json_element, list):
        for element in json_element:
            collect_tags(element, tags)


def load_tags(json_path):
    with open(json_path, "r", encoding="utf-8") as fichier:
        contenu_json = json.load(fichier)
    tags = []
    collect_tags(contenu_json, tags)
    return tags


def tag_exists(tags, possible_names):
    possible_names = [name.lower() for name in possible_names]
    return any(tag["name"] in possible_names for tag in tags)


def tag_value(tags, possible_names):
    possible_names = [name.lower() for name in possible_names]
    for tag in tags:
        if tag["name"] in possible_names and tag["value"] is not None:
            return tag["value"]
    return None


def extract_birads(tags):
    for tag in tags:
        tag_name = tag["name"]
        tag_value = tag["value"]

        if tag_name.startswith("assessment:"):
            try:
                return int(tag_name.split(":", 1)[1])
            except ValueError:
                pass

        if tag_name in ["assessment", "birads", "bi-rads"] and tag_value is not None:
            try:
                return int(tag_value)
            except ValueError:
                pass

    return None


def extract_json_fields(json_path):
    """
    Extrait les informations utiles des annotations JSON.

    Ces informations servent à construire les labels, vérifier le dataset
    et produire des analyses descriptives. Elles ne sont pas utilisées comme
    variables d'entrée du modèle principal.
    """
    tags = load_tags(json_path)

    if tag_exists(tags, ["calcification"]):
        abnormality_type = "calcification"
    elif tag_exists(tags, ["mass"]):
        abnormality_type = "mass"
    else:
        abnormality_type = None

    if tag_exists(tags, ["left"]):
        side = "LEFT"
    elif tag_exists(tags, ["right"]):
        side = "RIGHT"
    else:
        side = None

    if tag_exists(tags, ["mlo"]):
        view = "MLO"
    elif tag_exists(tags, ["cc"]):
        view = "CC"
    else:
        view = None

    if tag_exists(tags, ["malignant"]):
        pathology = "malignant"
    elif tag_exists(tags, ["benign_without_callback"]):
        pathology = "benign_without_callback"
    elif tag_exists(tags, ["benign"]):
        pathology = "benign"
    else:
        pathology = None

    return {
        "birads": extract_birads(tags),
        "breast_density": tag_value(tags, ["breast_density"]),
        "subtlety": tag_value(tags, ["subtlety"]),
        "mass_shape": tag_value(tags, ["mass_shape"]),
        "mass_margin": tag_value(tags, ["mass_margins", "mass_margin"]),
        "calcification_type": tag_value(tags, ["calc_type", "calcification_type"]),
        "calcification_distribution": tag_value(tags, [
            "calc_distribution_list", "calc_distribution", "calcification_distribution"
        ]),
        "pathology": pathology,
        "abnormality_type": abnormality_type,
        "side": side,
        "view": view,
    }


# ---------- Prétraitement image ----------
def preprocess_mammogram(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Image illisible : {image_path}")

    image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)

    target_w, target_h = IMAGE_SIZE
    h, w = image.shape
    ratio = min(target_w / w, target_h / h)
    new_w, new_h = int(w * ratio), int(h * ratio)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    final_image = np.zeros((target_h, target_w), dtype=np.uint8)

    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    final_image[y0:y0 + new_h, x0:x0 + new_w] = resized

    return final_image


# ---------- Features GLCM ----------
def extract_glcm_features(gray_image):
    from skimage.feature import graycomatrix, graycoprops

    levels = 32
    image_reduced = np.clip(gray_image // (256 // levels), 0, levels - 1).astype(np.uint8)

    glcm = graycomatrix(
        image_reduced,
        distances=[1, 2, 4],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=levels,
        symmetric=True,
        normed=True,
    )

    features = {}
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        values = graycoprops(glcm, prop)
        features[f"glcm_{prop}_mean"] = float(values.mean())
        features[f"glcm_{prop}_std"] = float(values.std())

    return features


# ---------- Métriques ----------
def specificity_multiclass(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    specificities = []

    for i in range(len(labels)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    return float(np.mean(specificities))


def evaluate_multiclass(model, X, y_true, split_name, labels=CLASSES_MULTICLASS):
    y_pred = model.predict(X)

    row = {
        "split": split_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "specificity_macro": specificity_multiclass(y_true, y_pred, labels),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

    try:
        y_score = model.predict_proba(X)
        row["auc_roc_macro_ovr"] = roc_auc_score(
            y_true, y_score, labels=labels, multi_class="ovr", average="macro"
        )
    except Exception:
        row["auc_roc_macro_ovr"] = np.nan

    return row, y_pred


def metrics_binary(y_true, y_pred, y_score=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    row = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_class_1": precision_score(y_true, y_pred, zero_division=0),
        "recall_class_1": recall_score(y_true, y_pred, zero_division=0),
        "specificity_class_0": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1_class_1": f1_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    if y_score is not None:
        try:
            row["auc_roc"] = roc_auc_score(y_true, y_score)
        except Exception:
            row["auc_roc"] = np.nan

    return row


def choose_binary_threshold(y_true, scores, candidates=None):
    if candidates is None:
        candidates = np.arange(0.30, 0.76, 0.05)

    best_threshold = 0.5
    best_f1 = -1

    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        current_f1 = f1_score(y_true, predictions, average="macro", zero_division=0)

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)

    return best_threshold