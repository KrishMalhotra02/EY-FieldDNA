from pathlib import Path
import math

import pandas as pd
import joblib

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from train_digit_model import extract_hog


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE = Path(__file__).resolve().parent

DATA = BASE / "data"
IMAGE_DIR = DATA / "meter_images"
MODEL_DIR = BASE / "models"
EVAL_DIR = BASE / "evaluation"

EVAL_DIR.mkdir(exist_ok=True)


def main():

    print("Loading FieldDNA meter dataset...")

    # --------------------------------------------------
    # 2. LOAD DATASET
    # --------------------------------------------------

    df = pd.read_csv(
        DATA / "FieldDNA_Meter_Digit_Annotations.csv",
        dtype={"digit": str}
    )

    # Remove exact duplicate images
    # Same methodology as training

    unique_images = df.drop_duplicates(
        subset=["image_sha256"]
    )[["image_sha256", "image_file"]]

    df = df.merge(
        unique_images,
        on=["image_sha256", "image_file"]
    )

    # --------------------------------------------------
    # 3. RECREATE ORIGINAL TEST SPLIT
    # --------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            df["digit"],
            df["image_sha256"]
        )
    )

    test_df = df.iloc[test_idx].copy()

    assert not (
        set(df.iloc[train_idx]["image_sha256"])
        & set(test_df["image_sha256"])
    )

    print("Test digit samples:", len(test_df))

    # --------------------------------------------------
    # 4. LOAD TRAINED MODEL
    # --------------------------------------------------

    model = joblib.load(
        MODEL_DIR / "digit_classifier.joblib"
    )

    print("Trained model loaded successfully.")
    print("Evaluating complete digit sequences...")

    results = []

    # --------------------------------------------------
    # 5. EVALUATE EVERY TEST IMAGE
    # --------------------------------------------------

    for image_file, group in test_df.groupby(
        "image_file"
    ):

        group = group.sort_values(
            "candidate_left_to_right_order"
        )

        image_path = IMAGE_DIR / image_file

        actual = ""
        predicted = ""

        with Image.open(image_path) as image:

            for _, row in group.iterrows():

                # Same cropping logic as training

                left = math.floor(
                    row["bbox_x"]
                )

                top = math.floor(
                    row["bbox_y"]
                )

                right = math.ceil(
                    row["bbox_x"]
                    + row["bbox_width"]
                )

                bottom = math.ceil(
                    row["bbox_y"]
                    + row["bbox_height"]
                )

                crop = image.crop(
                    (left, top, right, bottom)
                )

                # Extract HOG features

                features = extract_hog(crop)

                # Predict digit

                prediction = model.predict(
                    [features]
                )[0]

                actual += str(row["digit"])
                predicted += str(prediction)

        correct_digits = sum(
            a == b
            for a, b in zip(actual, predicted)
        )

        results.append({
            "image_file": image_file,
            "condition": image_file.split("/")[0],
            "actual_digits": actual,
            "predicted_digits": predicted,
            "total_digits": len(actual),
            "correct_digits": correct_digits,
            "correct": actual == predicted
        })

    # --------------------------------------------------
    # 6. CALCULATE PERFORMANCE
    # --------------------------------------------------

    results = pd.DataFrame(results)

    total_images = len(results)

    correct_images = results["correct"].sum()

    sequence_accuracy = (
        correct_images / total_images
    )

    digit_accuracy = (
        results["correct_digits"].sum()
        / results["total_digits"].sum()
    )

    print("\n" + "=" * 55)
    print("FIELDDNA - METER MODEL EVALUATION")
    print("=" * 55)

    print("Total test images:", total_images)

    print("Correct complete sequences:", correct_images)

    print(
        "Individual digit accuracy:",
        f"{digit_accuracy:.2%}"
    )

    print(
        "Exact sequence accuracy:",
        f"{sequence_accuracy:.2%}"
    )

    # --------------------------------------------------
    # 7. CONDITION-WISE STRESS TEST
    # --------------------------------------------------

    condition_results = (
        results.groupby("condition")["correct"]
        .agg(
            test_images="count",
            correct_images="sum",
            accuracy="mean"
        )
    )

    condition_results["accuracy"] = (
        condition_results["accuracy"] * 100
    ).round(2)

    print("\n--- CONDITION-WISE PERFORMANCE ---")

    print(condition_results)

    # --------------------------------------------------
    # 8. ERROR ANALYSIS
    # --------------------------------------------------

    incorrect = results[
        ~results["correct"]
    ]

    print("\n--- INCORRECT SEQUENCES ---")

    if incorrect.empty:

        print("No incorrect sequences.")

    else:

        print(
            incorrect[[
                "image_file",
                "actual_digits",
                "predicted_digits"
            ]].to_string(index=False)
        )

    # --------------------------------------------------
    # 9. SAVE EVALUATION RESULTS
    # --------------------------------------------------

    results.to_csv(
        EVAL_DIR / "meter_sequence_results.csv",
        index=False
    )

    condition_results.to_csv(
        EVAL_DIR / "condition_stress_test.csv"
    )

    print("\nEvaluation files saved successfully.")


if __name__ == "__main__":
    main()