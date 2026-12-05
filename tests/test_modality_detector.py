"""Tests for automatic image-modality detection.

These use synthetic images that reproduce the *capture characteristics* of
each modality (a fundus camera's circular aperture, MRI's absence of
colour, a dermatology close-up filling the frame) rather than real medical
images, which aren't distributable. They therefore test the routing logic
and the physical constraints, NOT diagnostic accuracy on real scans.
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from services.modality_detector import (
    MODALITY_BRAIN,
    MODALITY_EYE,
    MODALITY_SKIN,
    MODALITY_UNKNOWN,
    _heuristic_scores,
    _physical_constraints,
    detect_modality,
    image_features,
)

_GRID = np.mgrid[0:360, 0:360]


def fundus_image():
    """Red-orange disc on black with a bright optic disc and vessels."""
    yy, xx = _GRID
    dist = np.sqrt((xx - 180) ** 2 + (yy - 180) ** 2)
    mask = dist < 168
    arr = np.zeros((360, 360, 3), np.float32)
    arr[..., 0] = np.where(mask, 180 - dist * 0.25, 0)
    arr[..., 1] = np.where(mask, 70 - dist * 0.15, 0)
    arr[..., 2] = np.where(mask, 40 - dist * 0.10, 0)
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    draw = ImageDraw.Draw(img)
    draw.ellipse((225, 155, 272, 202), fill=(250, 220, 150))
    for angle in range(0, 360, 30):
        draw.line(
            (248, 178, 248 + 150 * math.cos(math.radians(angle)), 178 + 150 * math.sin(math.radians(angle))),
            fill=(120, 25, 25),
            width=3,
        )
    return img.filter(ImageFilter.GaussianBlur(1))


def brain_image():
    """Greyscale ellipse on a black field."""
    yy, xx = _GRID
    outer = ((xx - 180) / 118) ** 2 + ((yy - 180) / 150) ** 2
    arr = np.where(outer < 1, 140 + 40 * np.sin(xx / 9) * np.cos(yy / 11), 0)
    inner = ((xx - 180) / 63) ** 2 + ((yy - 180) / 86) ** 2
    arr = np.where(inner < 1, arr * 0.62 + 40, arr)
    return (
        Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
        .convert("RGB")
        .filter(ImageFilter.GaussianBlur(2))
    )


def skin_image():
    """Warm skin tone filling the frame with a darker lesion."""
    yy, xx = _GRID
    arr = np.zeros((360, 360, 3), np.float32)
    arr[..., 0] = 225 + 6 * np.sin(xx / 17)
    arr[..., 1] = 180 + 6 * np.cos(yy / 15)
    arr[..., 2] = 155 + 5 * np.sin((xx + yy) / 21)
    img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
    draw = ImageDraw.Draw(img)
    draw.ellipse((135, 126, 238, 229), fill=(105, 65, 50))
    draw.ellipse((157, 148, 211, 202), fill=(70, 42, 35))
    return img.filter(ImageFilter.GaussianBlur(2))


def landscape_image():
    img = Image.new("RGB", (360, 270), (110, 170, 230))
    ImageDraw.Draw(img).ellipse((250, 25, 315, 90), fill=(255, 240, 180))
    return img


# --- Measured features -----------------------------------------------------


def test_brain_scan_is_measured_as_greyscale():
    assert image_features(brain_image())["is_greyscale"] is True


def test_colour_photographs_are_not_measured_as_greyscale():
    assert image_features(fundus_image())["is_greyscale"] is False
    assert image_features(skin_image())["is_greyscale"] is False


def test_fundus_has_dark_corners_and_skin_does_not():
    """The circular aperture of a fundus camera is the single most reliable
    distinguishing feature between these two colour modalities."""
    assert image_features(fundus_image())["corner_darkness"] > 0.5
    assert image_features(skin_image())["corner_darkness"] < 0.15


# --- Heuristics on their own ----------------------------------------------


def test_heuristics_alone_rank_each_modality_correctly():
    """The heuristics must stand on their own, because CLIP is optional."""
    for builder, expected in (
        (fundus_image, MODALITY_EYE),
        (brain_image, MODALITY_BRAIN),
        (skin_image, MODALITY_SKIN),
    ):
        scores = _heuristic_scores(image_features(builder()))
        assert max(scores, key=scores.get) == expected, f"{expected} misranked as {max(scores, key=scores.get)}"


# --- Physical constraints --------------------------------------------------


def test_greyscale_rules_out_colour_photograph_modalities():
    multipliers, notes = _physical_constraints(image_features(brain_image()))
    assert multipliers[MODALITY_EYE] < 0.3
    assert multipliers[MODALITY_SKIN] < 0.3
    assert notes


def test_frame_filling_image_cannot_be_a_fundus_photograph():
    """A fundus camera always images through a round aperture, so an image
    with content to every edge physically cannot be one. This constraint is
    what stops CLIP calling a skin close-up a retinal photograph."""
    multipliers, _ = _physical_constraints(image_features(skin_image()))
    assert multipliers[MODALITY_EYE] < 0.3


# --- End to end ------------------------------------------------------------


def test_detects_each_modality_end_to_end():
    for builder, expected in (
        (fundus_image, MODALITY_EYE),
        (brain_image, MODALITY_BRAIN),
        (skin_image, MODALITY_SKIN),
    ):
        result = detect_modality(builder())
        assert result["modality"] == expected, f"expected {expected}, got {result['modality']}"


def test_non_medical_image_is_not_forced_into_a_modality():
    assert detect_modality(landscape_image())["modality"] == MODALITY_UNKNOWN


def test_detection_always_reports_its_reasoning():
    result = detect_modality(fundus_image())
    assert result["evidence"]
    assert result["method"] in ("heuristics", "clip+heuristics")
    assert 0.0 <= result["confidence"] <= 1.0


def test_detection_is_independent_of_which_models_are_loaded():
    """Regression: detection was once restricted to modalities that had a
    loaded model, so with the brain model disabled a brain scan came back
    as an eye image. Detection must describe the image, not the registry."""
    assert detect_modality(brain_image())["modality"] == MODALITY_BRAIN


def chest_xray_image():
    """Fills the frame, bright spine column top to bottom, darker lung
    fields either side - the geometry that separates a chest film from a
    brain slice, since both are greyscale."""
    arr = np.full((360, 360), 30.0)
    arr[30:340, 25:335] = 95
    for centre_x in (120, 240):
        arr[70:280, centre_x - 55 : centre_x + 55] = 45
    arr[:, 168:192] = 175
    for row in range(60, 290, 26):
        arr[row : row + 6, 25:335] = 120
    arr[250:340, 60:300] = 150
    return (
        Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
        .convert("RGB")
        .filter(ImageFilter.GaussianBlur(3))
    )


def test_chest_xray_is_detected():
    from services.modality_detector import MODALITY_CHEST

    assert detect_modality(chest_xray_image())["modality"] == MODALITY_CHEST


def test_chest_and_brain_are_told_apart_despite_both_being_greyscale():
    from services.modality_detector import MODALITY_CHEST

    assert detect_modality(chest_xray_image())["modality"] == MODALITY_CHEST
    assert detect_modality(brain_image())["modality"] == MODALITY_BRAIN


def test_spine_column_spans_the_full_height_on_a_chest_film():
    """Regression: the column feature compared whole-area means, so a
    brain scan's merely-bright middle scored as a spine and pushed its
    'chest' heuristic to 0.85. It is now measured per row."""
    chest = image_features(chest_xray_image())
    brain = image_features(brain_image())
    assert chest["column_row_fraction"] > 0.6
    assert _heuristic_scores(brain)[MODALITY_BRAIN] > _heuristic_scores(brain)["chest_xray"]


def test_a_slice_floating_in_a_black_field_is_not_a_chest_film():
    scores = _heuristic_scores(image_features(brain_image()))
    assert scores["chest_xray"] < 0.5
