"""
LeafLens AI - Leaf Image Validation Engine
Provides multi-stage validation to ensure uploaded images contain valid plant leaves
before disease classification and Grad-CAM explainability pipelines are executed.
"""

import io
import os
from pathlib import Path
from typing import Tuple, Dict, Any, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
os.environ["KERAS_HOME"] = str(ROOT / ".keras")

import tensorflow as tf

VALIDATOR_MODEL_PATH = ROOT / "models" / "leaflens_validator.keras"
USER_WARNING_MESSAGE = "Invalid Image! Please upload a clear image of a plant leaf to detect diseases."

# Global cached model reference
_VALIDATOR_MODEL = None


def get_validator_model() -> tf.keras.Model:
    """
    Load and cache the dedicated binary leaf validator model.
    Compatible with Streamlit and CLI environments.
    """
    global _VALIDATOR_MODEL
    if _VALIDATOR_MODEL is None:
        if not VALIDATOR_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Leaf validation model not found at: {VALIDATOR_MODEL_PATH}\n"
                f"Run 'python src/train_validator.py' to generate it."
            )
        _VALIDATOR_MODEL = tf.keras.models.load_model(
            str(VALIDATOR_MODEL_PATH),
            compile=False,
        )
    return _VALIDATOR_MODEL


def validate_image_integrity(
    image_input: Union[bytes, io.BytesIO, Image.Image, str, Path],
    max_mb: float = 15.0,
) -> Tuple[bool, str, Union[Image.Image, None], Dict[str, Any]]:
    """
    Stage 1: Verify file integrity, non-emptiness, format, dimensions,
    and visual variation (reject solid color / empty images).

    Returns:
        (is_valid, error_message, pil_image, metadata)
    """
    metadata: Dict[str, Any] = {}

    # Handle raw bytes or file paths
    try:
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                return False, "File does not exist.", None, {"error": "file_not_found"}
            image_bytes = path.read_bytes()
        elif isinstance(image_input, io.BytesIO):
            image_bytes = image_input.getvalue()
        elif isinstance(image_input, bytes):
            image_bytes = image_input
        elif isinstance(image_input, Image.Image):
            # Already a PIL image
            pil_img = image_input
            image_bytes = None
        else:
            # File-like object (e.g. Streamlit UploadedFile)
            if hasattr(image_input, "getvalue"):
                image_bytes = image_input.getvalue()
            elif hasattr(image_input, "read"):
                image_bytes = image_input.read()
            else:
                return False, "Unsupported upload type.", None, {"error": "unsupported_type"}

        # Empty file check
        if image_bytes is not None:
            if len(image_bytes) == 0:
                return False, "The uploaded file is empty (0 bytes). Please upload a valid image file.", None, {"error": "empty_file"}
            if len(image_bytes) > max_mb * 1024 * 1024:
                return False, f"Image file is larger than the {max_mb:.0f} MB limit.", None, {"error": "file_too_large"}

            # Attempt to open with PIL
            try:
                pil_img = Image.open(io.BytesIO(image_bytes))
                pil_img = ImageOps.exif_transpose(pil_img)
                pil_img.load()
            except (UnidentifiedImageError, OSError, ValueError) as err:
                return False, (
                    "Could not decode image file. Please provide a valid, non-corrupted JPG, JPEG, or PNG image."
                ), None, {"error": "corrupted_or_unsupported", "detail": str(err)}
        else:
            pil_img = ImageOps.exif_transpose(pil_img)

        # Convert to RGB
        rgb_img = pil_img.convert("RGB")
        width, height = rgb_img.size

        metadata["width"] = width
        metadata["height"] = height

        # Dimension checks
        if width < 32 or height < 32:
            return False, (
                f"Image resolution ({width}x{height} px) is too low to reliably detect plant leaf features. "
                f"Please upload an image of at least 64x64 pixels."
            ), None, {"error": "resolution_too_low", "dimensions": (width, height)}

        aspect_ratio = max(width / height, height / width)
        if aspect_ratio > 15.0:
            return False, (
                f"Image aspect ratio ({aspect_ratio:.1f}:1) is too extreme for plant leaf analysis. "
                f"Please upload a standard photograph."
            ), None, {"error": "extreme_aspect_ratio", "aspect_ratio": aspect_ratio}

        # Check for solid / blank / uninformative images
        arr = np.asarray(rgb_img, dtype=np.float32)
        std_dev = float(np.std(arr))
        metadata["pixel_std"] = std_dev

        if std_dev < 6.0:
            return False, (
                "The uploaded image appears completely blank or solid-colored without distinguishable leaf features. "
                "Please upload a clear photograph of a plant leaf."
            ), None, {"error": "blank_or_solid_image", "std_dev": std_dev}

        return True, "", rgb_img, metadata

    except Exception as err:
        return False, f"Unexpected error while reading image: {str(err)}", None, {"error": "unexpected_error", "detail": str(err)}


def validate_leaf_content(
    image: Image.Image,
    model: tf.keras.Model = None,
    threshold: float = 0.50,
) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Stage 2: Deep content validation using LeafLens binary classifier.
    Examines visual features to determine whether the image represents a plant leaf.

    Returns:
        (is_leaf: bool, leaf_score: float, details: dict)
    """
    if model is None:
        model = get_validator_model()

    # Fit / resize to (224, 224)
    resized = ImageOps.fit(
        image.convert("RGB"),
        (224, 224),
        method=Image.Resampling.BILINEAR,
    )
    arr = np.asarray(resized, dtype=np.float32)
    # Apply standard MobileNetV2 preprocessing: inputs mapped to [-1, 1]
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(np.expand_dims(arr, axis=0))

    prediction = model.predict(preprocessed, verbose=0)
    score = float(prediction[0][0])

    is_leaf = score >= threshold

    details = {
        "leaf_confidence": score,
        "threshold": threshold,
        "is_leaf": is_leaf,
    }

    return is_leaf, score, details


def validate_leaf_image(
    image_input: Union[bytes, io.BytesIO, Image.Image, str, Path],
    model: tf.keras.Model = None,
    threshold: float = 0.50,
) -> Tuple[bool, str, Union[Image.Image, None], Dict[str, Any]]:
    """
    End-to-end Leaf Validation Pipeline.
    Integrates integrity checks and deep content validation.

    Returns:
        (is_valid: bool, message: str, pil_image: Image.Image or None, details: dict)

    If valid:
        is_valid = True
        message = ""
        pil_image = RGB PIL image ready for classification
        details = {...}

    If invalid:
        is_valid = False
        message = User-facing warning message explaining why the image was rejected
        pil_image = None (or raw image if integrity passed)
        details = {...}
    """
    # 1. Image integrity check
    integrity_ok, error_msg, pil_img, integrity_meta = validate_image_integrity(image_input)
    if not integrity_ok:
        return False, error_msg, None, {"stage": "integrity", **integrity_meta}

    # 2. Deep content validation
    is_leaf, leaf_score, content_meta = validate_leaf_content(
        image=pil_img,
        model=model,
        threshold=threshold,
    )

    all_details = {
        "stage": "content",
        "leaf_score": leaf_score,
        **integrity_meta,
        **content_meta,
    }

    if not is_leaf:
        # Required standard user-facing warning
        return False, USER_WARNING_MESSAGE, pil_img, all_details

    return True, "", pil_img, all_details
