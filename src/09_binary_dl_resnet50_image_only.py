from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import utils_memoire as u

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results/dl_binary_resnet50_image_only")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
IMAGE_SIZE = (224, 224)


def load_metadata(split):
    df = pd.read_csv(FEATURES_DIR / f"{split}_resnet50_features.csv", low_memory=False)
    df["target"] = df["birads"].astype(int).map(u.BINARY_MAP)
    df = df.dropna(subset=["target", "image_path"]).reset_index(drop=True)
    return df


def make_dataset(df, training=False, augment=False):
    image_paths = df["image_path"].astype(str).values
    labels = df["target"].astype(np.float32).values
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    def load_image(image_path, label):
        image = tf.io.read_file(image_path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, IMAGE_SIZE)

        if augment:
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, 0.05)

        image = preprocess_input(image)
        return image, label

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(len(df), seed=u.RANDOM_STATE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model():
    image_input = Input((224, 224, 3))
    base_model = ResNet50(weights="imagenet", include_top=False, input_tensor=image_input)
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation="sigmoid")(x)

    return Model(image_input, output), base_model


def train_model(model, base_model, train_ds, val_ds, class_weights, checkpoint_path):
    callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.3, patience=2, min_lr=1e-7),
        ModelCheckpoint(checkpoint_path, save_best_only=True),
    ]

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=12,
              class_weight=class_weights, callbacks=callbacks)

    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=8,
              class_weight=class_weights, callbacks=callbacks)


def main():
    tf.random.set_seed(u.RANDOM_STATE)

    train_df = load_metadata("train")
    val_df = load_metadata("val")
    test_df = load_metadata("test")

    train_ds = make_dataset(train_df, training=True, augment=True)
    val_ds = make_dataset(val_df)
    test_ds = make_dataset(test_df)

    class_weights = compute_class_weight(
        "balanced", classes=np.array([0, 1]), y=train_df["target"].astype(int).values
    )
    class_weights = dict(zip([0, 1], class_weights))

    model, base_model = build_model()
    checkpoint_path = RESULTS_DIR / "best_model.keras"
    train_model(model, base_model, train_ds, val_ds, class_weights, checkpoint_path)

    if checkpoint_path.exists():
        model = tf.keras.models.load_model(checkpoint_path, compile=False)

    val_score = model.predict(val_ds, verbose=0).ravel()
    test_score = model.predict(test_ds, verbose=0).ravel()
    threshold = u.choose_binary_threshold(val_df["target"].values, val_score)

    rows = []
    for y_true, score, split in [
        (val_df["target"].values, val_score, "validation"),
        (test_df["target"].values, test_score, "test"),
    ]:
        pred = (score >= threshold).astype(int)
        metrics = u.metrics_binary(y_true, pred, score)
        metrics.update({"model": "DL ResNet50 image-only", "split": split, "threshold": threshold})
        rows.append(metrics)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "results.csv", index=False)

    test_pred = (test_score >= threshold).astype(int)
    cm = confusion_matrix(test_df["target"].values, test_pred, labels=[0, 1])
    pd.DataFrame(cm, index=[0, 1], columns=[0, 1]).to_csv(RESULTS_DIR / "confusion_matrix_test.csv")

    print(results)
    print("\nMatrice de confusion test :")
    print(cm)


if __name__ == "__main__":
    main()
