from pathlib import Path
import cv2
import pandas as pd
import utils_memoire as u

PROCESSED_DIR = Path("processed_dataset")
FEATURES_DIR = Path("features")
FEATURES_DIR.mkdir(exist_ok=True)


def main():
    for split in ["train", "val", "test"]:
        df = pd.read_csv(PROCESSED_DIR / split / "metadata.csv")
        rows = []

        for _, row in df.iterrows():
            image = cv2.imread(str(row["image_path"]), cv2.IMREAD_GRAYSCALE)
            glcm_features = u.extract_glcm_features(image)
            rows.append({**row.to_dict(), **glcm_features})

        output = pd.DataFrame(rows)
        output.to_csv(FEATURES_DIR / f"{split}_glcm_features.csv", index=False)
        print(f"{split} : {len(output)} lignes GLCM extraites")


if __name__ == "__main__":
    main()
