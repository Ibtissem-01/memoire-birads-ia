from pathlib import Path
import re
import cv2
import pandas as pd
import utils_memoire as u

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SOURCE_SPLITS = ["Train", "Test"]
VALID_BIRADS = [2, 3, 4, 5]
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]


def patient_id_from_name(file_name):
    match = re.search(r"P_\d+", str(file_name), re.IGNORECASE)
    return match.group(0) if match else None


def side_from_name(file_name):
    name = str(file_name).upper()
    if "LEFT" in name:
        return "LEFT"
    if "RIGHT" in name:
        return "RIGHT"
    return None


def view_from_name(file_name):
    name = str(file_name).upper()
    if "MLO" in name:
        return "MLO"
    if "CC" in name:
        return "CC"
    return None


def abnormality_from_name(file_name):
    name = str(file_name).lower()
    if "calc" in name:
        return "calcification"
    if "mass" in name:
        return "mass"
    return None


def build_image_index(image_dir):
    image_files = []
    for image_path in image_dir.rglob("*"):
        if image_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(image_path)

    image_index = {image_path.stem.lower(): image_path for image_path in image_files}
    return image_index, image_files


def matching_image(json_path, image_index, image_files):
    json_stem = json_path.stem

    # Cas fréquent : annotation nommée image.png.json
    for extension in IMAGE_EXTENSIONS:
        if json_stem.lower().endswith(extension):
            json_stem = json_stem[:-len(extension)]

    if json_stem.lower() in image_index:
        return image_index[json_stem.lower()]

    # Sinon, on cherche avec patient + côté + vue + type d'anomalie
    patient_id = patient_id_from_name(json_path.name)
    side = side_from_name(json_path.name)
    view = view_from_name(json_path.name)
    abnormality = abnormality_from_name(json_path.name)

    if patient_id is None or side is None or view is None:
        return None

    candidates = []
    for image_path in image_files:
        image_name = image_path.name.upper()
        if patient_id.upper() in image_name and side in image_name and view in image_name and "FULL_PRE" in image_name:
            candidates.append(image_path)

    if abnormality == "calcification":
        candidates = [path for path in candidates if "CALC" in path.name.upper()]
    elif abnormality == "mass":
        candidates = [path for path in candidates if "MASS" in path.name.upper()]

    if len(candidates) == 1:
        return candidates[0]
    return None


def image_readable(image_path):
    if image_path is None:
        return False
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    return image is not None


def process_split(source_split):
    split_dir = DATA_DIR / source_split
    annotation_dir = split_dir / "ann"
    image_dir = split_dir / "img"

    image_index, image_files = build_image_index(image_dir)
    json_files = sorted(annotation_dir.rglob("*.json"))
    print(f"{source_split} : {len(json_files)} annotations, {len(image_files)} images")

    rows = []
    for json_path in json_files:
        fields = u.extract_json_fields(json_path)
        image_path = matching_image(json_path, image_index, image_files)

        rows.append({
            "json_path": str(json_path),
            "json_name": json_path.name,
            "source_split": source_split,
            "image_path": str(image_path) if image_path else None,
            "image_name": image_path.name if image_path else None,
            "patient_id": patient_id_from_name(json_path.name),
            "side": fields["side"] or side_from_name(json_path.name),
            "view": fields["view"] or view_from_name(json_path.name),
            "abnormality_type": fields["abnormality_type"] or abnormality_from_name(json_path.name),
            "birads": fields["birads"],
            "breast_density": fields["breast_density"],
            "subtlety": fields["subtlety"],
            "mass_shape": fields["mass_shape"],
            "mass_margin": fields["mass_margin"],
            "calcification_type": fields["calcification_type"],
            "calcification_distribution": fields["calcification_distribution"],
            "pathology": fields["pathology"],
            "has_image": image_path is not None,
            "image_readable": image_readable(image_path),
        })

    return rows


def main():
    print("00 - Construction metadata depuis data/ brut")

    all_rows = []
    for source_split in SOURCE_SPLITS:
        all_rows.extend(process_split(source_split))

    df = pd.DataFrame(all_rows)

    for column in ["birads", "breast_density", "subtlety"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["valid_birads"] = df["birads"].isin(VALID_BIRADS)
    df["binary_class"] = df["birads"].map(u.BINARY_MAP)

    df.to_csv(OUTPUT_DIR / "metadata_all.csv", index=False)

    birads_counts = df.groupby("birads", dropna=False).size().reset_index(name="n")
    birads_counts.to_csv(OUTPUT_DIR / "birads_counts.csv", index=False)

    df_valid = df[df["has_image"] & df["image_readable"] & df["valid_birads"]].copy()
    df_valid.to_csv(OUTPUT_DIR / "metadata_birads_2_5.csv", index=False)

    print("\nAnalyse terminée.")
    print(f"Annotations analysées : {len(df)}")
    print(f"Annotations avec BI-RADS détecté : {df['birads'].notna().sum()}")
    print(f"Images retenues BI-RADS 2-5 : {len(df_valid)}")
    print("\nRépartition BI-RADS :")
    print(birads_counts)

    print("\nFichiers créés :")
    print(OUTPUT_DIR / "metadata_all.csv")
    print(OUTPUT_DIR / "birads_counts.csv")
    print(OUTPUT_DIR / "metadata_birads_2_5.csv")


if __name__ == "__main__":
    main()
