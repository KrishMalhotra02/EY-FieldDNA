from pathlib import Path
from functools import lru_cache

import numpy as np
import joblib

from PIL import Image, ImageOps


BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "models" / "digit_classifier.joblib"
)


def extract_hog(image):

    image = image.convert("L")

    image = ImageOps.autocontrast(image)

    image = image.resize((32, 48))

    pixels = np.asarray(
        image,
        dtype=np.float32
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


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            "Trained model not found."
        )

    return joblib.load(MODEL_PATH)


def read_meter(
    image_source,
    digit_count,
    roi=None
):

    model = load_model()

    if isinstance(image_source, Image.Image):

        image = image_source.convert("RGB")

    else:

        with Image.open(image_source) as source:

            image = source.convert("RGB")

    if roi is None:

        raise ValueError(
            "Select the display region."
        )

    left, top, right, bottom = roi

    if not (
        0 <= left < right <= image.width
        and 0 <= top < bottom <= image.height
    ):

        raise ValueError(
            "Invalid display region."
        )

    if not 1 <= digit_count <= 12:

        raise ValueError(
            "Invalid digit count."
        )

    display = image.crop(roi)

    width, height = display.size

    features = []

    for i in range(digit_count):

        start = round(
            i * width / digit_count
        )

        end = round(
            (i + 1) * width / digit_count
        )

        digit_crop = display.crop(
            (start, 0, end, height)
        )

        features.append(
            extract_hog(digit_crop)
        )

    predictions = model.predict(
        np.array(features)
    )

    sequence = "".join(
        str(prediction)
        for prediction in predictions
    )

    return {

        "model": "FieldDNA HOG-SVM",

        "detected_digits": sequence,

        "digit_count": digit_count,

        "display_region": list(roi),

        "segmentation": "guided_equal_width",

        "numeric_reading": None,

        "decimal_verified": False,

        "status": "confirmation_required"
    }