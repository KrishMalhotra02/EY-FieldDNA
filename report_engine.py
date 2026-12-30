import re
import json
import uuid
import unicodedata

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation


QUESTIONS = {
    "meter_id":
        "Aapne kis meter ka inspection kiya? Meter ID batayein.",

    "reported_reading":
        "Meter display par exact reading kya thi?",

    "register":
        "Kya display par kWh likha hai? kWh ya unknown batayein.",

    "condition":
        "Meter display aur uski visible condition kaisi thi?"
}

REQUIRED_FIELDS = list(QUESTIONS)

COMPLETION_QUESTION = (
    "Thank you. Ab meter ki photograph "
    "upload kijiye verification ke liye."
)

UNKNOWN = {
    "unknown", "skip", "not available", "not sure",
    "i don't know", "do not know",
    "pata nahi", "pata nahin",
    "पता नहीं", "नहीं पता", "नही पता",
    "मुझे नहीं पता",
    "पता नइखे", "मालूम नइखे",
    "हमरा नइखे मालूम",
    "माहित नाही", "मला माहित नाही", "माहीत नाही",
    "தெரியாது", "எனக்கு தெரியாது",
    "తెలియదు", "నాకు తెలియదు"
}

AFFIRMATIVE = {
    "yes", "yes it is", "yes it is written",
    "haan", "han", "ha", "haan likha hai",
    "हाँ", "हां", "हाँ जी", "हां जी",
    "हाँ लिखा है", "हां लिखा है",
    "हँ", "हँ बा", "हाँ बा", "लिखल बा",
    "हाँ लिखल बा",
    "हो", "होय", "हो आहे", "लिहिले आहे",
    "ஆம்", "ஆமாம்", "இருக்கு",
    "அவును", "అవును", "ఉంది"
}

NEGATIVE = {
    "no", "nahi", "nahin",
    "नहीं", "नही", "नहीं लिखा है",
    "nahi likha hai",
    "ना", "नइखे", "ना लिखल बा",
    "नाही", "नाही लिहिले",
    "இல்லை", "இல்ல",
    "లేదు", "కాదు"
}

REGISTER_UNITS = {
    "kwh", "k w h",
    "kilowatt hour", "kilowatt hours",
    "kilo watt hour", "kilo watt hours",
    "kilowatt-hour", "kilowatt-hours",

    "किलोवाट आवर", "किलो वाट आवर",
    "किलोवॉट आवर", "किलो वॉट आवर",
    "किलोवाट घंटा", "किलोवाट घंटे",
    "किलोवॅट तास",
    "के डब्ल्यू एच", "के डब्लू एच",

    "கிலோவாட் மணி",
    "கிலோவாட் அவர்",

    "కిలోవాట్ గంట",
    "కిలోవాట్ అవర్"
}

VAGUE_CONDITIONS = {
    "bad", "not good", "bekaar", "bekar",
    "kharab", "खराब", "बेकार",
    "खराब बा", "ठीक नइखे",
    "खराब आहे",
    "மோசம்", "சரியில்லை",
    "బాగోలేదు"
}


def new_session():

    return {
        "session_id": str(uuid.uuid4()),

        "task_type": "Electricity Meter Verification",

        "protocol": "FieldDNA Demo Protocol V1",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "fields": {},

        "transcript": [],

        "photo_evidence": None,

        "status": "in_progress"
    }


# Convert regional numeral scripts to standard digits.

def normalize_text(text):

    text = unicodedata.normalize("NFKC", str(text))

    result = []

    for character in text:

        try:
            result.append(
                str(unicodedata.decimal(character))
            )

        except ValueError:
            result.append(character)

    return "".join(result).strip()


def normalized_answer(text):

    text = normalize_text(text).casefold()

    text = text.strip(" .,!?:।…")

    return re.sub(r"\s+", " ", text).strip()


# Meter ID extraction

def extract_meter_id(text):

    text = normalize_text(text)

    regional_prefixes = [
        "एम",
        "எம்",
        "ఎమ్",
        "ఎం"
    ]

    for prefix in regional_prefixes:
        text = text.replace(prefix, "M")

    matches = re.findall(
        r"\bM[\s-]*(\d+)\b",
        text,
        re.IGNORECASE
    )

    if len(matches) == 1:
        return "M-" + matches[0]

    if len(matches) > 1:
        return None

    # Accept a bare number when asked for the demo meter ID.

    if re.fullmatch(r"\d+", text):

        return "M-" + text

    return None


# Meter reading extraction

def extract_reading(text):

    text = normalize_text(text)

    # Do not silently convert negative readings to positive.

    if re.search(r"[-−]\s*\d", text):
        return None

    text = re.sub(
        r"(\d+)\s+(?:point|decimal|दशमलव|"
        r"पॉइंट|प्वाइंट|புள்ளி|దశాంశం|పాయింట్)"
        r"\s+(\d+)",

        r"\1.\2",

        text,

        flags=re.IGNORECASE
    )

    matches = re.findall(
        r"\d+(?:[.,]\d+)*",
        text
    )

    if len(matches) != 1:
        return None

    value = matches[0]

    if not re.fullmatch(
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?",
        value
    ):
        return None

    try:

        return format(
            Decimal(value.replace(",", "")),
            "f"
        )

    except InvalidOperation:

        return None


def next_field(session):

    for field in REQUIRED_FIELDS:

        if field not in session["fields"]:

            return field

    return None


def next_question(session):

    field = next_field(session)

    if field is not None:

        return QUESTIONS[field]

    session["status"] = "awaiting_evidence"

    return COMPLETION_QUESTION


def apply_answer(session, answer):

    field = next_field(session)

    if field is None:

        return next_question(session)

    raw_answer = str(answer).strip()

    normalized = normalized_answer(raw_answer)

    turn_id = len(session["transcript"]) + 1

    session["transcript"].append({
        "turn_id": turn_id,
        "field": field,
        "speaker": "worker",
        "text": raw_answer
    })

    if normalized in UNKNOWN:

        value = None

    elif field == "meter_id":

        value = extract_meter_id(raw_answer)

        if value is None:

            return (
                "Meter ID clear nahi hai. "
                "Please M-104 jaise format mein batayein."
            )

    elif field == "reported_reading":

        value = extract_reading(raw_answer)

        if value is None:

            return (
                "Reading clear nahi hui. Please ek "
                "exact numerical reading dobara batayein."
            )

    elif field == "register":

        if (
            normalized in AFFIRMATIVE
            or normalized in REGISTER_UNITS
        ):

            value = "kWh"

        elif normalized in NEGATIVE:

            value = None

        else:

            return (
                "Register confirm nahi hua. "
                "Please kWh ya unknown batayein."
            )

    elif field == "condition":

        if not normalized:

            return "Please visible condition batayein."

        if normalized in VAGUE_CONDITIONS:

            return (
                "Condition clear nahi hai. "
                "Display readable tha ya koi "
                "visible damage tha?"
            )

        value = raw_answer

    else:

        value = raw_answer

    session["fields"][field] = {
        "value": value,

        "source_turn_id": turn_id,

        "verification": (
            "unknown"
            if value is None
            else "worker_reported"
        )
    }

    return next_question(session)


def generate_report(session):

    missing = []

    for field in REQUIRED_FIELDS:

        if (
            field not in session["fields"]
            or session["fields"][field]["value"] is None
        ):

            missing.append(field)

    if session["photo_evidence"] is None:

        missing.append("photo_evidence")

    return {

        "session_id": session["session_id"],

        "task_type": session["task_type"],

        "protocol": session["protocol"],

        "captured_fields": session["fields"],

        "missing_information": missing,

        "photo_evidence": session["photo_evidence"],

        "transcript": session["transcript"],

        "task_completion": "not_verified",

        "expert_review": "pending"
    }


def main():

    session = new_session()

    print("\nFIELDDNA CALL REPORTER")

    print("=" * 50)

    question = next_question(session)

    while next_field(session) is not None:

        print("\nAI:", question)

        answer = input("Worker: ")

        question = apply_answer(session, answer)

    print("\nAI:", question)

    print("\n--- STRUCTURED CALL DNA ---")

    print(
        json.dumps(
            generate_report(session),
            indent=4,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    main()