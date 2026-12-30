import os
import io
import uuid
import hmac
import base64
import hashlib

from pathlib import Path
from datetime import datetime, timezone

from flask import (
    Flask,
    request,
    jsonify,
    send_file,
    Response
)

from werkzeug.exceptions import HTTPException

from PIL import Image, ImageOps

from report_engine import (
    new_session,
    next_field,
    next_question,
    apply_answer,
    generate_report
)

from vision_engine import read_meter, load_model

from evidence_engine import verify_meter_evidence

from cloud_storage import (
    save_session,
    load_session,
    upload_photo,
    check_storage
)


# ==========================================
# FIELDDNA CLOUD BACKEND
# ==========================================

app = Flask(__name__, static_folder=None)

BASE_DIR = Path(__file__).resolve().parent

MAX_IMAGE_SIZE = 3_000_000

MAX_IMAGE_PIXELS = 16_000_000

app.config["MAX_CONTENT_LENGTH"] = 4_200_000


# ==========================================
# API ERRORS
# ==========================================

class APIError(Exception):

    def __init__(self, message, status=400):

        self.message = message
        self.status = status

        super().__init__(message)


@app.errorhandler(APIError)
def handle_api_error(error):

    return jsonify({
        "error": error.message
    }), error.status


@app.errorhandler(HTTPException)
def handle_http_error(error):

    return jsonify({
        "error": error.description
    }), error.code


@app.errorhandler(Exception)
def handle_exception(error):

    print("Backend error:", type(error).__name__)

    return jsonify({
        "error": "Backend processing failed."
    }), 500


# ==========================================
# DEMO ACCESS PROTECTION
# ==========================================

@app.before_request
def protect_demo():

    if request.path in {
        "/api/health",
        "/favicon.ico"
    }:

        return None

    expected_code = os.environ.get(
        "FIELDDNA_DEMO_CODE"
    )

    if not expected_code:

        return jsonify({
            "error": "Demo access is not configured."
        }), 503

    auth = request.authorization

    if auth and auth.type == "basic":

        username = auth.username or ""

        password = auth.password or ""

        if (
            username == "fielddna"
            and hmac.compare_digest(
                password.encode("utf-8"),
                expected_code.encode("utf-8")
            )
        ):

            return None

    return Response(
        "FieldDNA demo authentication required.",
        status=401,
        headers={
            "WWW-Authenticate":
                'Basic realm="FieldDNA"'
        }
    )


@app.after_request
def set_response_headers(response):

    response.headers["Cache-Control"] = "no-store"

    response.headers[
        "X-Content-Type-Options"
    ] = "nosniff"

    return response


# ==========================================
# REQUEST VALIDATION
# ==========================================

def get_payload():

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):

        raise APIError("Invalid JSON request.")

    return payload


def get_session(session_id):

    session = load_session(session_id)

    if session is None:

        raise APIError("Session not found.", 404)

    return session


# ==========================================
# IMAGE VALIDATION
# ==========================================

def decode_image(encoded_image):

    if not isinstance(encoded_image, str):

        raise APIError(
            "Image must be base64 text."
        )

    if encoded_image.startswith("data:"):

        if "," not in encoded_image:

            raise APIError(
                "Invalid image data URL."
            )

        encoded_image = encoded_image.split(
            ",", 1
        )[1]

    try:

        image_bytes = base64.b64decode(
            encoded_image,
            validate=True
        )

    except Exception:

        raise APIError("Invalid base64 image.")

    if not image_bytes:

        raise APIError("Empty image.")

    if len(image_bytes) > MAX_IMAGE_SIZE:

        raise APIError(
            "Image must be smaller than 3 MB.",
            413
        )

    try:

        with Image.open(
            io.BytesIO(image_bytes)
        ) as original:

            width, height = original.size

            if width * height > MAX_IMAGE_PIXELS:

                raise APIError(
                    "Image resolution is too large."
                )

            image_format = original.format

            if image_format not in {"JPEG", "PNG"}:

                raise APIError(
                    "Only JPEG and PNG are accepted."
                )

            original.load()

            normalized = ImageOps.exif_transpose(
                original
            ).convert("RGB")

        return (
            image_bytes,
            normalized,
            image_format
        )

    except APIError:

        raise

    except Exception:

        raise APIError(
            "Invalid or unreadable image."
        )


# ==========================================
# METER DISPLAY ROI VALIDATION
# ==========================================

def validate_roi(roi, digit_count, image):

    if (
        type(digit_count) is not int
        or not 1 <= digit_count <= 12
    ):

        raise APIError(
            "Digit count must be between 1 and 12."
        )

    if not isinstance(roi, list) or len(roi) != 4:

        raise APIError(
            "ROI must contain four coordinates."
        )

    if not all(type(value) is int for value in roi):

        raise APIError(
            "ROI coordinates must be integers."
        )

    x1, y1, x2, y2 = roi

    width, height = image.size

    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
    ):

        raise APIError(
            "Display region is outside the image."
        )

    if x2 - x1 < digit_count * 5:

        raise APIError(
            "Display region is too narrow."
        )

    if y2 - y1 < 10:

        raise APIError(
            "Display region is too short."
        )

    return tuple(roi)


# ==========================================
# FRONTEND
# ==========================================

@app.get("/")
@app.get("/voice_test.html")
def frontend():

    html = BASE_DIR / "voice_test.html"

    if not html.is_file():

        raise APIError(
            "Frontend not found.",
            404
        )

    return send_file(
        html,
        mimetype="text/html",
        conditional=False
    )


@app.get("/favicon.ico")
def favicon():

    return "", 204


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/api/health")
def health():

    result = {
        "service": "FieldDNA Cloud",
        "status": "degraded",
        "model_loaded": False,
        "redis": "unavailable",
        "blob_configured": bool(
            os.environ.get("BLOB_READ_WRITE_TOKEN")
            or os.environ.get("BLOB_STORE_ID")
        ),
        "demo_access_configured": bool(
            os.environ.get("FIELDDNA_DEMO_CODE")
        )
    }

    try:

        model = load_model()

        result["model_loaded"] = True

        result["model_features"] = int(
            getattr(model, "n_features_in_", 216)
        )

    except Exception as error:

        print(
            "Model load error:",
            type(error).__name__
        )

    try:

        storage = check_storage()

        result["redis"] = storage["redis"]

    except Exception as error:

        print(
            "Storage error:",
            type(error).__name__
        )

    ready = (
        result["model_loaded"]
        and result["redis"] == "PONG"
        and result["blob_configured"]
        and result["demo_access_configured"]
    )

    result["status"] = (
        "online" if ready else "degraded"
    )

    return jsonify(result), 200 if ready else 503


# ==========================================
# START A CALL
# ==========================================

@app.post("/api/call/start")
def start_call():

    get_payload()

    session = new_session()

    save_session(session)

    return jsonify({

        "session_id": session["session_id"],

        "question": next_question(session),

        "next_field": next_field(session),

        "status": session["status"]

    })


# ==========================================
# PROCESS WORKER ANSWER
# ==========================================

@app.post("/api/call/answer")
def answer_call():

    payload = get_payload()

    session_id = payload.get("session_id")

    answer = payload.get("answer")

    if (
        not isinstance(answer, str)
        or not answer.strip()
        or len(answer) > 5000
    ):

        raise APIError("Invalid answer.")

    session = get_session(session_id)

    if next_field(session) is None:

        raise APIError(
            "Call has already been completed."
        )

    if len(session.get("transcript", [])) >= 60:

        raise APIError(
            "Maximum conversation length reached."
        )

    question = apply_answer(
        session,
        answer
    )

    save_session(session)

    return jsonify({

        "session_id": session_id,

        "question": question,

        "next_field": next_field(session),

        "status": session["status"],

        "report": generate_report(session)

    })


# ==========================================
# GENERATE STRUCTURED CALL DNA
# ==========================================

@app.post("/api/call/report")
def call_report():

    payload = get_payload()

    session = get_session(
        payload.get("session_id")
    )

    return jsonify({

        "report": generate_report(session)

    })


# ==========================================
# PHOTO EVIDENCE VERIFICATION
# ==========================================

@app.post("/api/call/photo")
def verify_photo():

    payload = get_payload()

    session_id = payload.get("session_id")

    session = get_session(session_id)

    if next_field(session) is not None:

        raise APIError(
            "Complete the call before uploading evidence."
        )

    report = generate_report(session)

    raw_image, image, image_format = decode_image(
        payload.get("photo_base64")
    )

    digit_count = payload.get("digit_count")

    roi = validate_roi(
        payload.get("roi"),
        digit_count,
        image
    )

    photo_meter_id = payload.get(
        "photo_meter_id",
        ""
    )

    photo_reading = payload.get(
        "photo_reading",
        ""
    )

    photo_register = payload.get(
        "photo_register",
        "unknown"
    )

    for value in [
        photo_meter_id,
        photo_reading,
        photo_register
    ]:

        if not isinstance(value, str):

            raise APIError(
                "Photo details must be text."
            )

        if len(value) > 200:

            raise APIError(
                "Photo detail is too long."
            )


    # Unique evidence identifier

    photo_id = uuid.uuid4().hex


    # SHA-256 digital fingerprint

    image_hash = hashlib.sha256(
        raw_image
    ).hexdigest()


    # Run trained HOG-SVM model

    vision_result = read_meter(
        image,
        digit_count,
        roi
    )

    vision_result = dict(vision_result)

    vision_result.pop("preview", None)

    vision_result.pop("image", None)


    # Compare voice report with photo evidence

    verification = verify_meter_evidence(

        report=report,

        vision_result=vision_result,

        photo_meter_id=photo_meter_id,

        photo_reading=photo_reading,

        photo_register=photo_register

    )


    # Upload original image privately

    stored_photo = upload_photo(

        raw_image,

        image_format,

        session["session_id"],

        photo_id

    )


    # Create evidence metadata

    verification["photo_metadata"] = {

        "photo_id": photo_id,

        "sha256": image_hash,

        "uploaded_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "image_width": image.width,

        "image_height": image.height,

        "digit_count": digit_count,

        "roi": list(roi),

        "storage": stored_photo,

        "location": None,

        "authenticity_verified": False

    }


    # Save verification results in Redis

    session["photo_evidence"] = verification

    save_session(session)

    updated_report = generate_report(session)

    return jsonify({

        "status": "evidence_processed",

        "session_id": session_id,

        "verification": verification,

        "report": updated_report

    })


# ==========================================
# LOCAL FLASK SERVER
# ==========================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=8000,

        debug=False

    )