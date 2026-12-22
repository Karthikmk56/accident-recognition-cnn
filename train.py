"""
Accident Recognition and Classification through CNN.

Transfer learning with an ImageNet-pretrained VGG16 (frozen base
plus added convolutional/dense layers) to classify CCTV-footage
images as accident vs. non-accident.

SRM University AP, BTech capstone, May 2024.
Reported results: 90.82% accuracy, 91.18% precision, 91.01% F1.

Dataset: Kaggle CCTV accident dataset, arranged as
  data/train/{accident,non_accident}/  data/val/...  data/test/...
Usage: python train.py
"""
import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (250, 250)
BATCH = 32
EPOCHS = 50


def build_model():
    base = VGG16(weights="imagenet", include_top=False,
                 input_shape=(*IMG_SIZE, 3))
    base.trainable = False  # frozen feature extractor
    model = Sequential([
        base,
        Conv2D(256, (3, 3), activation="relu", padding="same"),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),  # accident vs. non-accident
    ])
    model.compile(optimizer=Adam(learning_rate=1e-4),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    train_gen = ImageDataGenerator(
        rescale=1 / 255, rotation_range=15, horizontal_flip=True,
        validation_split=0.15,
    )
    test_gen = ImageDataGenerator(rescale=1 / 255)

    train = train_gen.flow_from_directory(
        "data/train", target_size=IMG_SIZE, batch_size=BATCH,
        class_mode="binary", subset="training")
    val = train_gen.flow_from_directory(
        "data/train", target_size=IMG_SIZE, batch_size=BATCH,
        class_mode="binary", subset="validation")
    test = test_gen.flow_from_directory(
        "data/test", target_size=IMG_SIZE, batch_size=BATCH,
        class_mode="binary", shuffle=False)

    model = build_model()
    model.fit(train, validation_data=val, epochs=EPOCHS)
    model.save("accident_cnn.h5")

    y_pred = (model.predict(test) > 0.5).astype(int).ravel()
    print(classification_report(test.classes, y_pred,
                                target_names=["non_accident", "accident"]))


if __name__ == "__main__":
    main()
