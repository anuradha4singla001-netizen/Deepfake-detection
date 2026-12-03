import json
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")  # save figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------- Config ---------------------------------------
SEED = 42
IMG_SIZE = (96, 96)
BATCH_SIZE = 32
EPOCHS = 30  # EarlyStopping will usually stop sooner
CLASSES = ["fake", "real"]  # fixed order -> fake = 0, real = 1
BASE_DIR = "real_and_fake_face_detection/real_and_fake_face"
MODEL_PATH = "deepfake_detection_model.keras"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ----------------------------- Data -----------------------------------------
def build_dataframe():
    rows = []
    for label, folder in [("real", "training_real"), ("fake", "training_fake")]:
        folder_path = os.path.join(BASE_DIR, folder)
        for name in sorted(os.listdir(folder_path)):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append({"filename": os.path.join(folder_path, name), "label": label})
    return pd.DataFrame(rows)


df = build_dataframe()
print(df["label"].value_counts())

# Stratified 70 / 15 / 15 split: train / validation / test (test is never used in training)
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED)
print(f"train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")


def show_samples(frame, label, out_file):
    subset = frame[frame["label"] == label].head(16)
    plt.figure(figsize=(10, 10))
    for i, path in enumerate(subset["filename"]):
        img = cv2.resize(cv2.imread(path), (224, 224))[..., ::-1]  # BGR -> RGB for matplotlib
        plt.subplot(4, 4, i + 1)
        plt.imshow(img)
        plt.axis("off")
    plt.suptitle(f"{label.capitalize()} faces", fontsize=20)
    plt.savefig(out_file)
    plt.close()


show_samples(df, "real", "samples_real.png")
show_samples(df, "fake", "samples_fake.png")

# Augmentation ONLY for training. Validation/test just get MobileNetV2 preprocessing ([-1, 1]).
train_datagen = ImageDataGenerator(preprocessing_function=preprocess_input, horizontal_flip=True)
eval_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

flow_args = dict(x_col="filename", y_col="label", classes=CLASSES,
                 class_mode="sparse", target_size=IMG_SIZE, batch_size=BATCH_SIZE)

train = train_datagen.flow_from_dataframe(train_df, shuffle=True, seed=SEED, **flow_args)
val = eval_datagen.flow_from_dataframe(val_df, shuffle=False, **flow_args)
test = eval_datagen.flow_from_dataframe(test_df, shuffle=False, **flow_args)  # shuffle=False keeps labels aligned
print("Class indices:", train.class_indices)

# ----------------------------- Model ----------------------------------------
base = MobileNetV2(include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,))
base.trainable = False  # freeze the pretrained feature extractor

model = Sequential([
    base,
    GlobalAveragePooling2D(),
    Dense(512, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dropout(0.1),
    Dense(2, activation="softmax"),
])

model.compile(loss="sparse_categorical_crossentropy",
              optimizer=Adam(learning_rate=1e-3),
              metrics=["accuracy"])
model.summary()

callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
]

hist = model.fit(train, epochs=EPOCHS, validation_data=val, callbacks=callbacks)

# ----------------------------- Curves ---------------------------------------
n_epochs = len(hist.history["loss"])  # may be < EPOCHS because of early stopping
xc = range(1, n_epochs + 1)

plt.figure(figsize=(7, 5))
plt.plot(xc, hist.history["loss"], label="Train")
plt.plot(xc, hist.history["val_loss"], label="Validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Train vs Validation Loss")
plt.grid(True); plt.legend()
plt.savefig("Figure_1.png"); plt.close()

plt.figure(figsize=(7, 5))
plt.plot(xc, hist.history["accuracy"], label="Train")
plt.plot(xc, hist.history["val_accuracy"], label="Validation")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Train vs Validation Accuracy")
plt.grid(True); plt.legend(loc=4)
plt.savefig("Figure_2.png"); plt.close()

# ----------------------------- Test evaluation ------------------------------
best_model = load_model(MODEL_PATH)
probs = best_model.predict(test)
y_pred = np.argmax(probs, axis=1)
y_true = test.classes

test_acc = float((y_pred == y_true).mean())
print(f"\nTest accuracy: {test_acc:.4f}")
print("Confusion matrix (rows=true, cols=pred; order = fake, real):")
print(confusion_matrix(y_true, y_pred))
report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
print(classification_report(y_true, y_pred, target_names=CLASSES))

# The Streamlit app reads this file instead of using a hard-coded accuracy
with open("metrics.json", "w") as f:
    json.dump({"test_accuracy": test_acc, "report": report}, f, indent=2)

print(f"Saved model to {MODEL_PATH}")
