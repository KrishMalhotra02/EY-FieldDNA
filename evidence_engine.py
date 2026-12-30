import re
import json
import argparse

from pathlib import Path
from decimal import Decimal

from vision_engine import read_meter

from report_engine import (
    new_session,
    next_field,
    next_question,
    apply_answer,
    generate_report,
    normalize_text,
    extract_meter_id
)


def parse_reading(value):

    if value is None:
        return None

    value = normalize_text(str(value))

    if not re.fullmatch(
        r"[0-9]+(?:\.[0-9]+)?",
        value
    ):
        return None

    return Decimal(value)


def get_report_value(report, field):

    return report.get(
        "captured_fields", {}
    ).get(
        field, {}
    ).get("value")


def compare_values(expected, observed):

    if expected is None or observed is None:
        return "missing"

    if expected == observed:
        return "match"

    return "mismatch"


def verify_meter_evidence(
    report,
    vision_result,
    photo_meter_id,
    photo_reading,
    photo_register
):

    # Worker-reported values

    worker_meter_id = get_report_value(
        report, "meter_id"
    )

    worker_reading = get_report_value(
        report, "reported_reading"
    )

    worker_register = get_report_value(
        report, "register"
    )


    # Human-confirmed photograph details

    confirmed_meter_id = extract_meter_id(
        photo_meter_id or ""
    )

    confirmed_reading = parse_reading(
        photo_reading
    )

    confirmed_register = (
        "kWh"
        if str(photo_register).strip().lower() == "kwh"
        else None
    )


    # ML model prediction

    detected_digits = vision_result.get(
        "detected_digits"
    )

    if isinstance(detected_digits, list):

        detected_digits = "".join(
            str(digit)
            for digit in detected_digits
        )

    elif detected_digits is not None:

        detected_digits = str(detected_digits)

    if (
        detected_digits is not None
        and not re.fullmatch(
            r"[0-9]+", detected_digits
        )
    ):

        detected_digits = None


    # Compare model digits with manually
    # confirmed display digits.

    confirmed_digits = None

    if confirmed_reading is not None:

        confirmed_digits = normalize_text(
            str(photo_reading)
        ).replace(".", "")


    checks = {

        "meter_identity": compare_values(
            worker_meter_id,
            confirmed_meter_id
        ),

        "reading_consistency": compare_values(
            parse_reading(worker_reading),
            confirmed_reading
        ),

        "register_consistency": compare_values(
            worker_register,
            confirmed_register
        ),

        "vision_prediction_consistency": compare_values(
            detected_digits,
            confirmed_digits
        )
    }


    # Decision engine

    mismatch_fields = [

        field

        for field, status in checks.items()

        if status == "mismatch"
    ]

    missing_fields = [

        field

        for field, status in checks.items()

        if status == "missing"
    ]


    if mismatch_fields:

        decision = "review_required"

        message = (
            "One or more evidence discrepancies "
            "were detected."
        )

    elif missing_fields:

        decision = "insufficient_evidence"

        message = (
            "Additional evidence is required "
            "before completing verification."
        )

    else:

        decision = "evidence_match"

        message = (
            "Reported information is consistent "
            "with the supplied photo evidence."
        )


    return {

        "session_id": report.get("session_id"),

        "worker_claim": {

            "meter_id": worker_meter_id,

            "reading": worker_reading,

            "register": worker_register
        },

        "computer_vision": {

            "detected_digits": detected_digits,

            "raw_prediction": vision_result,

            "decimal_verified_by_model": False,

            "register_verified_by_model": False
        },

        "human_confirmed_photo": {

            "meter_id": confirmed_meter_id,

            "reading": (
                str(confirmed_reading)
                if confirmed_reading is not None
                else None
            ),

            "register": confirmed_register
        },

        "verification_checks": checks,

        "mismatch_fields": mismatch_fields,

        "missing_fields": missing_fields,

        "decision": decision,

        "message": message,

        "photo_authenticity_verified": False,

        "expert_review": "pending"
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image",
        type=Path
    )

    parser.add_argument(
        "--digits",
        type=int,
        required=True
    )

    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        required=True
    )

    args = parser.parse_args()

    if not args.image.is_file():

        parser.error("Image file not found.")


    print("\nFIELDDNA EVIDENCE FUSION ENGINE")
    print("=" * 55)


    # PHASE 1: Capture worker report

    session = new_session()

    while next_field(session) is not None:

        print("\nAI:", next_question(session))

        answer = input("Worker: ")

        response = apply_answer(
            session,
            answer
        )

        if response != next_question(session):

            print("Clarification:", response)

    report = generate_report(session)


    # PHASE 2: Independently inspect photo

    print("\n--- PHOTO DETAILS ---")

    print(
        "Inspect the photograph manually "
        "before seeing the ML prediction."
    )

    photo_meter_id = input(
        "Visible meter ID (or unknown): "
    )

    photo_reading = input(
        "Exact visible reading, including decimal: "
    )

    photo_register = input(
        "Visible register (kWh or unknown): "
    )


    # PHASE 3: Computer vision prediction

    print("\nRunning trained meter model...")

    vision_result = read_meter(
        args.image,
        args.digits,
        tuple(args.roi)
    )

    print("\nMachine predicted digits:")

    print(
        vision_result.get(
            "detected_digits"
        )
    )


    # PHASE 4: Evidence fusion

    result = verify_meter_evidence(

        report=report,

        vision_result=vision_result,

        photo_meter_id=photo_meter_id,

        photo_reading=photo_reading,

        photo_register=photo_register
    )


    print("\n--- VERIFICATION RESULTS ---\n")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            default=str
        )
    )


    # Save verification result

    output_directory = Path("evaluation")

    output_directory.mkdir(
        exist_ok=True
    )

    output_file = (
        output_directory
        / "evidence_verification.json"
    )

    output_file.write_text(

        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            default=str
        ),

        encoding="utf-8"
    )

    print("\nResult saved:", output_file)


if __name__ == "__main__":

    main()