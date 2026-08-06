"""
train.py — Natural Scene Image Classifier
Extends the CNN concepts from Andrew Ng's Deep Learning Specialization by applying
transfer learning (MobileNetV2) to a new dataset: Intel Image Classification
(6 classes: buildings, forest, glacier, mountain, sea, street).

Dataset (download first — see README.md):
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

Expected folder structure after download:
    data/
      seg_train/seg_train/<class_name>/*.jpg
      seg_test/seg_test/<class_name>/*.jpg
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import json
import os

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 10
DATA_DIR_TRAIN = "data/seg_train/seg_train"
DATA_DIR_TEST = "data/seg_test/seg_test"

def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_TRAIN,
        validation_split=0.15,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_TRAIN,
        validation_split=0.15,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_TEST,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    class_names = train_ds.class_names

    # Cache/prefetch for training speed
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def build_model(num_classes):
    # Data augmentation — reduces overfitting on a moderately small dataset
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
    ])

    # Transfer learning: MobileNetV2 pretrained on ImageNet as a frozen feature extractor.
    # This is the key extension beyond the course's "train a CNN from scratch" approach —
    # it's the realistic, practical way this gets built in industry.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze base for initial training

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def fine_tune(model, base_model):
    # Unfreeze the top layers of the base model for fine-tuning at a low learning rate.
    # Worth being able to explain this tradeoff in an interview: fine-tuning too much,
    # too early, on a small dataset risks destroying the pretrained features.
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, fname="training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(fname)
    print(f"Saved {fname}")


def main():
    print("Loading datasets...")
    train_ds, val_ds, test_ds, class_names = load_datasets()
    print("Classes:", class_names)

    model, base_model = build_model(num_classes=len(class_names))

    print("\n=== Phase 1: training the classification head (base frozen) ===")
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    print("\n=== Phase 2: fine-tuning top layers of MobileNetV2 ===")
    model = fine_tune(model, base_model)
    history2 = model.fit(train_ds, validation_data=val_ds, epochs=5)

    # Evaluate on held-out test set
    print("\n=== Evaluating on test set ===")
    y_true = np.concatenate([y for _, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print(classification_report(y_true, y_pred, target_names=class_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    # Save model + class names for the Streamlit app
    os.makedirs("model", exist_ok=True)
    model.save("model/scene_classifier.keras")
    with open("model/class_names.json", "w") as f:
        json.dump(class_names, f)
    print("\nSaved model to model/scene_classifier.keras")

    # Combine both training phases for one plot
    combined_history = {
        "accuracy": history1.history["accuracy"] + history2.history["accuracy"],
        "val_accuracy": history1.history["val_accuracy"] + history2.history["val_accuracy"],
        "loss": history1.history["loss"] + history2.history["loss"],
        "val_loss": history1.history["val_loss"] + history2.history["val_loss"],
    }
    class FakeHistory:
        pass
    fh = FakeHistory()
    fh.history = combined_history
    plot_history(fh)


if __name__ == "__main__":
    main()
