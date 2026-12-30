from pathlib import Path
import argparse
import json

import joblib
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw

from train_digit_model import extract_hog


BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "models" / "digit_classifier.joblib"
)

OUTPUT_DIR = BASE / "evaluation"
OUTPUT_DIR.mkdir(exist_ok=True)


def select_display(image):

    # User selects opposite corners of the display

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.imshow(image)

    ax.set_title(
        "Click top-left and bottom-right "
        "corners of the digit display"
    )

    points = plt.ginput(2, timeout=0)

    plt.close(fig)

    if len(points) != 2:
        raise ValueError(
            "Please select exactly two corners."
        )

    x1, y1 = points[0]
    x2, y2 = points[1]

    return (
        int(min(x1, x2)),
        int(min(y1, y2)),
        int(max(x1, x2)),
        int(max(y1, y2))
    )


def read_meter(image_path, digit_count, roi=None):

    model = joblib.load(MODEL_PATH)

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    if roi is None:
        roi = select_display(image)

    left, top, right, bottom = roi

    if not (
        0 <= left < right <= image.width
        and 0 <= top < bottom <= image.height
    ):
        raise ValueError("Invalid display region.")

    display = image.crop(roi)

    width, height = display.size

    if not 1 <= digit_count <= 12:
        raise ValueError("Invalid digit count.")

    predicted_digits = []

    preview = display.copy()
    draw = ImageDraw.Draw(preview)

    for i in range(digit_count):

        # Divide display into digit regions

        start = round(
            i * width / digit_count
        )

        end = round(
            (i + 1) * width / digit_count
        )

        digit_crop = display.crop(
            (start, 0, end, height)
        )

        # Use our trained ML model

        features = extract_hog(digit_crop)

        prediction = str(
            model.predict([features])[0]
        )

        predicted_digits.append(prediction)

        # Draw recognition boundaries

        draw.rectangle(
            (start, 0, end - 1, height - 1),
            outline="#00FF80",
            width=4
        )

        print(
            f"Digit {i + 1}: {prediction}"
        )

    sequence = "".join(predicted_digits)

    preview_path = (
        OUTPUT_DIR / "meter_prediction.png"
    )

    preview.save(preview_path)

    return {
        "image": str(image_path),
        "model": "FieldDNA HOG-SVM",
        "detected_digits": sequence,
        "digit_count": digit_count,
        "display_region": list(roi),
        "segmentation": "guided_equal_width",
        "numeric_reading": None,
        "decimal_verified": False,
        "status": "confirmation_required",
        "preview": str(preview_path)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("image")

    parser.add_argument(
        "--digits",
        type=int,
        required=True
    )

    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        default=None
    )

    args = parser.parse_args()

    result = read_meter(
        args.image,
        args.digits,
        args.roi
    )

    print("\n--- FIELDDNA VISION ENGINE ---")

    print(json.dumps(result, indent=4))

    output_path = (
        OUTPUT_DIR / "vision_result.json"
    )

    with open(output_path, "w") as f:
        json.dump(result, f, indent=4)


if __name__ == "__main__":
    main()