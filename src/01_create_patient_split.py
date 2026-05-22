from pathlib import Path
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
import utils_memoire as u

METADATA_PATH = Path("outputs/metadata_all.csv")
FINAL_DIR = Path("final_dataset")
VALID_BIRADS = [2, 3, 4, 5]


def main():
    if FINAL_DIR.exists():
        shutil.rmtree(FINAL_DIR)

    df = pd.read_csv(METADATA_PATH)
    df = df[df["birads"].isin(VALID_BIRADS) & df["has_image"] & df["image_readable"]].copy()
    df = df.dropna(subset=["patient_id"])
    df["birads"] = df["birads"].astype(int)
    df["binary_class"] = df["birads"].map(u.BINARY_MAP)

    # Un patient ne doit pas être présent dans plusieurs ensembles.
    patients = (
        df.groupby("patient_id")["birads"]
        .agg(lambda x: x.value_counts().idxmax())
        .reset_index(name="patient_birads")
    )

    train_patients, temp_patients = train_test_split(
        patients,
        test_size=0.30,
        stratify=patients["patient_birads"],
        random_state=u.RANDOM_STATE,
    )

    val_patients, test_patients = train_test_split(
        temp_patients,
        test_size=2/3,
        stratify=temp_patients["patient_birads"],
        random_state=u.RANDOM_STATE,
    )

    split_by_patient = {}
    split_by_patient.update({p: "train" for p in train_patients["patient_id"]})
    split_by_patient.update({p: "val" for p in val_patients["patient_id"]})
    split_by_patient.update({p: "test" for p in test_patients["patient_id"]})
    df["split"] = df["patient_id"].map(split_by_patient)

    rows = []
    for _, row in df.iterrows():
        split = row["split"]
        image_source = Path(row["image_path"])
        json_source = Path(row["json_path"])

        image_destination_dir = FINAL_DIR / split / "img"
        json_destination_dir = FINAL_DIR / split / "ann"
        image_destination_dir.mkdir(parents=True, exist_ok=True)
        json_destination_dir.mkdir(parents=True, exist_ok=True)

        image_name = f"{row['patient_id']}_{row.get('side', 'NA')}_{row.get('view', 'NA')}_{image_source.name}"
        image_destination = image_destination_dir / image_name
        json_destination = json_destination_dir / f"{Path(image_name).stem}.json"

        shutil.copy2(image_source, image_destination)
        shutil.copy2(json_source, json_destination)

        new_row = row.to_dict()
        new_row["image_path"] = str(image_destination)
        new_row["json_path"] = str(json_destination)
        rows.append(new_row)

    final_df = pd.DataFrame(rows)

    for split in ["train", "val", "test"]:
        split_df = final_df[final_df["split"] == split]
        split_df.to_csv(FINAL_DIR / split / "metadata.csv", index=False)

    print("Répartition multiclasses :")
    print(final_df.groupby(["split", "birads"]).size().unstack(fill_value=0))

    print("\nRépartition binaire :")
    print(final_df.groupby(["split", "binary_class"]).size().unstack(fill_value=0))

    nb_patients_doublons = (final_df.groupby("patient_id")["split"].nunique() > 1).sum()
    print(f"\nPatients présents dans plusieurs splits : {nb_patients_doublons}")


if __name__ == "__main__":
    main()
