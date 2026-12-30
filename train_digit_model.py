from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from PIL import Image, ImageOps
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
IMAGE_DIR = DATA / "meter_images"
MODEL_DIR = BASE / "models"
EVAL_DIR = BASE / "evaluation"

MODEL_DIR.mkdir(exist_ok=True)
EVAL_DIR.mkdir(exist_ok=True)


# HOG feature extraction

def extract_hog(image):
    image = image.convert("L")
    image = ImageOps.autocontrast(image)
    image = image.resize((32, 48))

    pixels = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    gy, gx = np.gradient(pixels)

    magnitude = np.sqrt(gx**2 + gy**2)
    angle = np.degrees(
        np.arctan2(gy, gx)
    ) % 180

    bins = np.floor(
        angle / 20
    ).astype(int) % 9

    histograms = []

    for y in range(0, 48, 8):
        for x in range(0, 32, 8):

            cell_bins = bins[
                y:y+8, x:x+8
            ].ravel()

            cell_mag = magnitude[
                y:y+8, x:x+8
            ].ravel()

            hist = np.bincount(
                cell_bins,
                weights=cell_mag,
                minlength=9
            )

            hist = hist / (
                np.linalg.norm(hist) + 1e-6
            )

            histograms.extend(hist)

    return np.array(histograms)


def main():

    # Load labelled digit data

    df = pd.read_csv(
        DATA / "FieldDNA_Meter_Digit_Annotations.csv",
        dtype={"digit": str}
    )

    # Retain one image per exact duplicate group

    unique_images = df.drop_duplicates(
        subset=["image_sha256"]
    )[["image_sha256", "image_file"]]

    df = df.merge(
        unique_images,
        on=["image_sha256", "image_file"]
    )

    X = []
    y = []
    groups = []

    print("Preparing digit crops...")

    for _, row in df.iterrows():

        path = IMAGE_DIR / row["image_file"]

        with Image.open(path) as image:

            left = int(np.floor(row["bbox_x"]))
            top = int(np.floor(row["bbox_y"]))

            right = int(np.ceil(
                row["bbox_x"] + row["bbox_width"]
            ))

            bottom = int(np.ceil(
                row["bbox_y"] + row["bbox_height"]
            ))

            digit_crop = image.crop(
                (left, top, right, bottom)
            )

            features = extract_hog(digit_crop)

        X.append(features)
        y.append(row["digit"])
        groups.append(row["image_sha256"])

    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)

    print("Total digit samples:", len(X))
    print("Features per sample:", X.shape[1])

    # Group-aware train/test split

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    assert not (
        set(groups[train_idx]) &
        set(groups[test_idx])
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Train baseline

    baseline = DummyClassifier(
        strategy="most_frequent"
    )

    baseline.fit(X_train, y_train)

    baseline_acc = baseline.score(
        X_test, y_test
    )

    # Train HOG + SVM model

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=5,
            class_weight="balanced"
        )
    )

    print("Training SVM model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=list("0123456789"),
        average="macro",
        zero_division=0
    )

    print("\n--- MODEL RESULTS ---")

    print(f"Baseline Accuracy: {baseline_acc:.2%}")
    print(f"Model Accuracy: {accuracy:.2%}")
    print(f"Macro F1 Score: {macro_f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=list("0123456789"),
        zero_division=0
    ))

    # Generate confusion matrix

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list("0123456789")
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list("0123456789"),
        yticklabels=list("0123456789")
    )

    plt.xlabel("Predicted Digit")
    plt.ylabel("Actual Digit")
    plt.title("FieldDNA - Digit Recognition")

    plt.tight_layout()

    plt.savefig(
        EVAL_DIR / "digit_confusion_matrix.png",
        dpi=200
    )

    plt.close()



    joblib.dump(
        model,
        MODEL_DIR / "digit_classifier.joblib"
    )

    print("\nModel saved successfully.")


if __name__ == "__main__":
    main()