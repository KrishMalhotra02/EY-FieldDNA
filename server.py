import io
import json
import uuid
import base64
import hashlib
import shutil
import threading

from pathlib import Path
from datetime import datetime, timezone

from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer
)

from urllib.parse import urlsplit

from PIL import Image, ImageOps

from report_engine import (
    new_session,
    next_field,
    next_question,
    apply_answer,
    generate_report
)

from vision_engine import read_meter

from evidence_engine import verify_meter_evidence


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

EVIDENCE_DIR = BASE_DIR / "evidence_data"

EVIDENCE_DIR.mkdir(exist_ok=True)

HOST = "127.0.0.1"

PORT = 8000

MAX_REQUEST_SIZE = 12 * 1024 * 1024

MAX_IMAGE_SIZE = 8 * 1024 * 1024

MAX_IMAGE_PIXELS = 16_000_000


# ==========================================
# SESSION STORAGE
# ==========================================

SESSIONS = {}

SESSION_LOCK = threading.Lock()

VISION_LOCK = threading.Lock()


# ==========================================
# CUSTOM API ERROR
# ==========================================

class APIError(Exception):

    def __init__(self, message, status=400):

        self.message = message

        self.status = status

        super().__init__(message)


# ==========================================
# IMAGE VALIDATION
# ==========================================

def decode_image(encoded_image):

    if not isinstance(encoded_image, str):

        raise APIError("Image must be base64 text.")

    if encoded_image.startswith("data:"):

        if "," not in encoded_image:

            raise APIError("Invalid image data URL.")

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
            "Image must be smaller than 8 MB.",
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
                    "Only JPEG and PNG images are accepted."
                )

            original.load()

            normalized = ImageOps.exif_transpose(
                original
            ).convert("RGB")

        return image_bytes, normalized, image_format

    except APIError:

        raise

    except Exception:

        raise APIError(
            "Invalid or unreadable image file."
        )


# ==========================================
# ROI VALIDATION
# ==========================================

def validate_roi(roi, digit_count, image):

    if type(digit_count) is not int:

        raise APIError(
            "Digit count must be an integer."
        )

    if not 1 <= digit_count <= 12:

        raise APIError(
            "Digit count must be between 1 and 12."
        )

    if not isinstance(roi, list):

        raise APIError(
            "ROI must contain four coordinates."
        )

    if len(roi) != 4:

        raise APIError(
            "ROI must contain x1, y1, x2 and y2."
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
            "Selected display region is too narrow."
        )

    if y2 - y1 < 10:

        raise APIError(
            "Selected display region is too short."
        )

    return tuple(roi)


# ==========================================
# PHOTO EVIDENCE PIPELINE
# ==========================================

def process_photo(payload):

    session_id = payload.get("session_id")

    with SESSION_LOCK:

        session = SESSIONS.get(session_id)

        if session is None:

            raise APIError(
                "Session not found.",
                404
            )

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
        "photo_meter_id", ""
    )

    photo_reading = payload.get(
        "photo_reading", ""
    )

    photo_register = payload.get(
        "photo_register", "unknown"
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


    # Create a unique evidence folder.

    photo_id = uuid.uuid4().hex

    photo_folder = EVIDENCE_DIR / photo_id

    photo_folder.mkdir()


    try:

        extension = (
            ".jpg"
            if image_format == "JPEG"
            else ".png"
        )

        original_path = (
            photo_folder / ("original" + extension)
        )

        original_path.write_bytes(raw_image)

        image_path = (
            photo_folder / "normalized.png"
        )

        image.save(
            image_path,
            format="PNG"
        )


        # Hash preserves a fingerprint of the
        # original uploaded file.

        image_hash = hashlib.sha256(
            raw_image
        ).hexdigest()


        # Run only one vision inference at a time,
        # because the current vision engine writes
        # to a shared preview path.

        with VISION_LOCK:

            vision_result = read_meter(

                image_path,

                digit_count,

                roi
            )

            preview = vision_result.get(
                "preview"
            )

            if preview:

                preview_path = Path(preview)

                if preview_path.is_file():

                    shutil.copy2(

                        preview_path,

                        photo_folder / "prediction.png"
                    )


        # Remove private local paths from the API result.

        vision_result = dict(vision_result)

        vision_result.pop("preview", None)

        vision_result.pop("image", None)


        verification = verify_meter_evidence(

            report=report,

            vision_result=vision_result,

            photo_meter_id=photo_meter_id,

            photo_reading=photo_reading,

            photo_register=photo_register
        )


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

            "location": None,

            "authenticity_verified": False
        }


        # Persist evidence result.

        result_path = (
            photo_folder / "verification.json"
        )

        result_path.write_text(

            json.dumps(

                verification,

                indent=4,

                ensure_ascii=False,

                default=str
            ),

            encoding="utf-8"
        )


        with SESSION_LOCK:

            session["photo_evidence"] = verification

            updated_report = generate_report(
                session
            )


        return {

            "status": "evidence_processed",

            "session_id": session_id,

            "verification": verification,

            "report": updated_report
        }


    except Exception:

        # Remove incomplete evidence files if
        # processing fails.

        shutil.rmtree(
            photo_folder,
            ignore_errors=True
        )

        raise


# ==========================================
# HTTP SERVER
# ==========================================

class FieldDNAHandler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):

        body = json.dumps(

            data,

            ensure_ascii=False,

            default=str

        ).encode("utf-8")

        self.send_response(status)

        self.send_header(

            "Content-Type",

            "application/json; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(body))
        )

        self.send_header(
            "Cache-Control",
            "no-store"
        )

        self.end_headers()

        self.wfile.write(body)


    def read_json(self):

        try:

            length = int(
                self.headers.get(
                    "Content-Length", "0"
                )
            )

        except ValueError:

            raise APIError(
                "Invalid Content-Length."
            )

        if length <= 0:

            raise APIError(
                "Request body is empty."
            )

        if length > MAX_REQUEST_SIZE:

            raise APIError(
                "Request too large.",
                413
            )

        try:

            raw = self.rfile.read(length)

            payload = json.loads(
                raw.decode("utf-8")
            )

            if not isinstance(payload, dict):

                raise ValueError()

            return payload

        except Exception:

            raise APIError(
                "Invalid JSON request."
            )


    # ======================================
    # GET ENDPOINTS
    # ======================================

    def do_GET(self):

        path = urlsplit(self.path).path


        # Frontend

        if path in {"/", "/voice_test.html"}:

            html = BASE_DIR / "voice_test.html"

            if not html.is_file():

                self.send_json(
                    {"error": "Frontend not found."},
                    404
                )

                return

            body = html.read_bytes()

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8"
            )

            self.send_header(
                "Content-Length",
                str(len(body))
            )

            self.send_header(
                "Cache-Control",
                "no-store"
            )

            self.end_headers()

            self.wfile.write(body)

            return


        # Health check

        if path == "/api/health":

            self.send_json({

                "status": "online",

                "service": "FieldDNA",

                "features": [

                    "call_reporter",

                    "structured_call_dna",

                    "computer_vision",

                    "evidence_fusion"
                ],

                "active_sessions": len(SESSIONS)
            })

            return


        if path == "/favicon.ico":

            self.send_response(204)

            self.end_headers()

            return


        self.send_json(

            {"error": "Endpoint not found."},

            404
        )


    # ======================================
    # POST ENDPOINTS
    # ======================================

    def do_POST(self):

        path = urlsplit(self.path).path

        try:

            payload = self.read_json()


            # START CALL

            if path == "/api/call/start":

                session = new_session()

                with SESSION_LOCK:

                    SESSIONS[
                        session["session_id"]
                    ] = session

                self.send_json({

                    "session_id": session[
                        "session_id"
                    ],

                    "question": next_question(
                        session
                    ),

                    "next_field": next_field(
                        session
                    ),

                    "status": session["status"]
                })

                return


            # SUBMIT WORKER ANSWER

            if path == "/api/call/answer":

                session_id = payload.get(
                    "session_id"
                )

                answer = payload.get("answer")

                if (

                    not isinstance(answer, str)

                    or not answer.strip()

                    or len(answer) > 5000

                ):

                    raise APIError(
                        "Invalid answer."
                    )

                with SESSION_LOCK:

                    session = SESSIONS.get(
                        session_id
                    )

                    if session is None:

                        raise APIError(
                            "Session not found.",
                            404
                        )

                    question = apply_answer(
                        session,
                        answer
                    )

                    result = {

                        "session_id": session_id,

                        "question": question,

                        "next_field": next_field(
                            session
                        ),

                        "status": session["status"],

                        "report": generate_report(
                            session
                        )
                    }

                self.send_json(result)

                return


            # GET STRUCTURED REPORT

            if path == "/api/call/report":

                with SESSION_LOCK:

                    session = SESSIONS.get(
                        payload.get("session_id")
                    )

                    if session is None:

                        raise APIError(
                            "Session not found.",
                            404
                        )

                    report = generate_report(
                        session
                    )

                self.send_json({
                    "report": report
                })

                return


            # PHOTO EVIDENCE VERIFICATION

            if path == "/api/call/photo":

                result = process_photo(
                    payload
                )

                self.send_json(result)

                return


            raise APIError(
                "Endpoint not found.",
                404
            )


        except APIError as error:

            self.send_json(

                {"error": error.message},

                error.status
            )


        except Exception as error:

            print(
                "Backend error:",
                repr(error)
            )

            self.send_json(

                {
                    "error": "Backend processing failed."
                },

                500
            )


# ==========================================
# RUN SERVER
# ==========================================

def main():

    server = ThreadingHTTPServer(

        (HOST, PORT),

        FieldDNAHandler
    )

    print("\nFIELDDNA BACKEND ONLINE")

    print("=" * 50)

    print(f"Frontend: http://localhost:{PORT}")

    print(
        f"Health: http://localhost:{PORT}/api/health"
    )

    print("\nAvailable endpoints:")

    print("POST /api/call/start")

    print("POST /api/call/answer")

    print("POST /api/call/report")

    print("POST /api/call/photo")

    print("\nPress Control+C to stop.")

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nFieldDNA server stopped.")

    finally:

        server.server_close()


if __name__ == "__main__":

    main()