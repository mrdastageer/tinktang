import base64
import hashlib
import io
import logging
import os
import re
import uuid
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image, UnidentifiedImageError

from utils.config import Config


IMAGE_MODEL = "gemini-nano-banana-2.1"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
_DATA_HOME = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
DEFAULT_IMAGE_ROOT = _DATA_HOME / "ThinkTank" / "generated_images"
logger = logging.getLogger(__name__)


class ImageGenerationError(RuntimeError):
    pass


def _member(value, key):
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _decode_generated_image(interaction):
    output_image = _member(interaction, "output_image")
    image_data = _member(output_image, "data") if output_image else None
    if not image_data:
        raise ImageGenerationError("The image model returned no image.")

    if isinstance(image_data, bytes) and image_data.startswith(b"\x89PNG\r\n\x1a\n"):
        raw_bytes = image_data
    else:
        try:
            encoded = image_data.decode("ascii") if isinstance(image_data, bytes) else str(image_data)
            if encoded.startswith("data:"):
                encoded = encoded.split(",", 1)[-1]
            raw_bytes = base64.b64decode(encoded, validate=True)
        except (ValueError, UnicodeDecodeError, UnicodeEncodeError) as error:
            raise ImageGenerationError("The image model returned invalid image data.") from error

    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ImageGenerationError("The generated image is empty or exceeds the size limit.")
    return _normalize_png(raw_bytes)


def _normalize_png(raw_bytes):
    try:
        with Image.open(io.BytesIO(raw_bytes)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ImageGenerationError("The image model returned an unsupported image format.")
            if image.width < 1 or image.height < 1 or image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageGenerationError("The generated image dimensions are invalid or too large.")
            image.load()
            normalized = io.BytesIO()
            mode = "RGBA" if "A" in image.getbands() else "RGB"
            image.convert(mode).save(normalized, format="PNG", optimize=True)
    except UnidentifiedImageError as error:
        raise ImageGenerationError("The image model response was not a valid image.") from error
    except Image.DecompressionBombError as error:
        raise ImageGenerationError("The generated image dimensions are too large.") from error
    except OSError as error:
        raise ImageGenerationError("The image model response could not be decoded.") from error

    normalized_bytes = normalized.getvalue()
    if len(normalized_bytes) > MAX_IMAGE_BYTES:
        raise ImageGenerationError("The generated image exceeds the storage size limit.")
    return normalized_bytes


def generate_image_bytes(prompt):
    api_key = Config.get_api_key("google-gemini")
    if not api_key:
        raise ImageGenerationError("Image generation is unavailable because Google Gemini is not configured.")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
        raise ImageGenerationError("The image prompt is empty or too long.")

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        interaction = client.interactions.create(
            model=IMAGE_MODEL,
            input=prompt.strip(),
            response_format={
                "type": "image",
                "mime_type": "image/jpeg",
                "aspect_ratio": "16:9",
                "image_size": "1K",
            },
            store=False,
            timeout=120,
        )
    except Exception as error:
        logger.warning(
            "Google Gemini image request failed (%s, HTTP status %s).",
            type(error).__name__,
            getattr(error, "code", "unknown"),
        )
        raise ImageGenerationError(
            "Google Gemini image generation failed. Check image-model access, quota, and server logs."
        ) from error
    return _decode_generated_image(interaction)


def _user_directory(user_uid, storage_root=DEFAULT_IMAGE_ROOT):
    if not isinstance(user_uid, str) or not user_uid:
        raise ImageGenerationError("A signed-in user is required to store generated images.")
    user_hash = hashlib.sha256(user_uid.encode("utf-8")).hexdigest()
    return Path(storage_root) / user_hash


def store_generated_image(image_bytes, user_uid, storage_root=DEFAULT_IMAGE_ROOT):
    png_bytes = _normalize_png(image_bytes)
    user_directory = _user_directory(user_uid, storage_root)
    image_id = uuid.uuid4().hex
    destination = user_directory / f"{image_id}.png"
    temporary_path = user_directory / f".{image_id}.tmp"
    try:
        user_directory.mkdir(parents=True, exist_ok=True)
        temporary_path.write_bytes(png_bytes)
        temporary_path.replace(destination)
    except OSError as error:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            logger.warning(
                "Could not remove a temporary image file after storage failed (%s).",
                type(cleanup_error).__name__,
            )
        raise ImageGenerationError("The generated image could not be stored.") from error
    return image_id


def generate_and_store_image(prompt, user_uid, storage_root=DEFAULT_IMAGE_ROOT):
    image_bytes = generate_image_bytes(prompt)
    image_id = store_generated_image(image_bytes, user_uid, storage_root)
    return {"image_id": image_id, "image_url": f"/api/images/{image_id}", "mime_type": "image/png"}


def load_user_image(image_id, user_uid, storage_root=DEFAULT_IMAGE_ROOT):
    if not isinstance(image_id, str) or not re.fullmatch(r"[0-9a-f]{32}", image_id):
        return None
    path = _user_directory(user_uid, storage_root) / f"{image_id}.png"
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ImageGenerationError("The generated image could not be read.") from error
