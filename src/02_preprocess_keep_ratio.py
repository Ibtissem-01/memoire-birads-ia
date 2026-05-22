from pathlib import Path
import shutil
import cv2
import pandas as pd
import utils_memoire as u

INPUT_DIR = Path("final_dataset")
OUTPUT_DIR = Path("processed_dataset")
SPLITS = ["train", "val", "test"]


def main():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split in SPLITS:
        (OUTPUT_DIR / split / "img").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / split / "ann").mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(INPUT_DIR / split / "metadata.csv")
        rows = []

        for _, row in df.iterrows():
            image_source = Path(row["image_path"])
            json_source = Path(row["json_path"])

            image_destination = OUTPUT_DIR / split / "img" / image_source.name
            json_destination = OUTPUT_DIR / split / "ann" / json_source.name

            image_processed = u.preprocess_mammogram(image_source)
            cv2.imwrite(str(image_destination), image_processed)
            shutil.copy2(json_source, json_destination)

            new_row = row.to_dict()
            new_row["original_image_path"] = row["image_path"]
            new_row["image_path"] = str(image_destination)
            new_row["json_path"] = str(json_destination)
            rows.append(new_row)

        pd.DataFrame(rows).to_csv(OUTPUT_DIR / split / "metadata.csv", index=False)
        print(f"{split} : {len(rows)} images prétraitées")


if __name__ == "__main__":
    main()
