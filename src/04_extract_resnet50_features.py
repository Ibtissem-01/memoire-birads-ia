from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model

PROCESSED_DIR = Path("processed_dataset")
FEATURES_DIR = Path("features")
FEATURES_DIR.mkdir(exist_ok=True)
BATCH_SIZE = 16


def build_extractor():
    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    return Model(inputs=base_model.input, outputs=GlobalAveragePooling2D()(base_model.output))


def load_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, (224, 224))
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image.astype(np.float32)


def save_batch(model, images, metadata_rows, result_rows):
    images = preprocess_input(np.array(images, dtype=np.float32))
    features = model.predict(images, verbose=0)

    for metadata, feature_vector in zip(metadata_rows, features):
        row = metadata.copy()
        for i, value in enumerate(feature_vector):
            row[f"resnet50_f{i}"] = float(value)
        result_rows.append(row)


def main():
    tf.random.set_seed(42)
    model = build_extractor()

    for split in ["train", "val", "test"]:
        df = pd.read_csv(PROCESSED_DIR / split / "metadata.csv")
        result_rows = []
        images = []
        metadata_rows = []

        for _, row in df.iterrows():
            images.append(load_image(row["image_path"]))
            metadata_rows.append(row.to_dict())

            if len(images) == BATCH_SIZE:
                save_batch(model, images, metadata_rows, result_rows)
                images, metadata_rows = [], []

        if images:
            save_batch(model, images, metadata_rows, result_rows)

        output = pd.DataFrame(result_rows)
        output.to_csv(FEATURES_DIR / f"{split}_resnet50_features.csv", index=False)
        print(f"{split} : {len(output)} features ResNet50 extraites")


if __name__ == "__main__":
    main()
