import os
import json
import uuid
import asyncio

import requests


# =========================================
# FIELDDNA CLOUD STORAGE ENGINE
# =========================================

SESSION_TTL = 7 * 24 * 60 * 60


# =========================================
# REDIS DATABASE CONNECTION
# =========================================

def redis_command(*arguments):

    url = (
        os.environ.get("UPSTASH_REDIS_REST_URL")
        or os.environ.get("KV_REST_API_URL")
    )

    token = (
        os.environ.get("UPSTASH_REDIS_REST_TOKEN")
        or os.environ.get("KV_REST_API_TOKEN")
    )

    if not url or not token:
        raise RuntimeError(
            "Redis credentials are not configured."
        )

    response = requests.post(
        url.rstrip("/"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        },
        json=list(arguments),
        timeout=15
    )

    response.raise_for_status()

    result = response.json()

    if result.get("error"):
        raise RuntimeError("Redis command failed.")

    return result.get("result")


# =========================================
# SESSION MANAGEMENT
# =========================================

def session_key(session_id):

    return f"fielddna:session:{session_id}"


def save_session(session):

    redis_command(
        "SET",
        session_key(session["session_id"]),
        json.dumps(
            session,
            ensure_ascii=False,
            default=str
        ),
        "EX",
        SESSION_TTL
    )


def load_session(session_id):

    try:
        uuid.UUID(str(session_id))

    except (ValueError, TypeError, AttributeError):
        return None

    raw = redis_command(
        "GET",
        session_key(session_id)
    )

    if raw is None:
        return None

    return json.loads(raw)


# =========================================
# PRIVATE PHOTO STORAGE
# =========================================

async def upload_photo_async(
    image_bytes,
    image_format,
    session_id,
    photo_id
):

    from vercel import blob

    if image_format not in ("JPEG", "PNG"):
        raise ValueError("Unsupported image format.")

    is_jpeg = image_format == "JPEG"

    extension = "jpg" if is_jpeg else "png"

    content_type = (
        "image/jpeg"
        if is_jpeg
        else "image/png"
    )

    pathname = (
        f"evidence/{session_id}/"
        f"{photo_id}.{extension}"
    )

    uploaded = await blob.put_blob(
        pathname,
        image_bytes,
        access="private",
        content_type=content_type
    )

    return {
        "pathname": uploaded.pathname,
        "storage": "vercel_private_blob",
        "access": "private"
    }


def upload_photo(
    image_bytes,
    image_format,
    session_id,
    photo_id
):

    return asyncio.run(
        upload_photo_async(
            image_bytes,
            image_format,
            session_id,
            photo_id
        )
    )


# =========================================
# STORAGE HEALTH CHECK
# =========================================

def check_storage():

    return {
        "redis": redis_command("PING"),
        "session_ttl_seconds": SESSION_TTL
    }