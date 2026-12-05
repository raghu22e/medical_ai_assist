"""
Automatic image-modality detection.

THE PROBLEM THIS SOLVES

Every classifier in this project is modality-specific: the eye model only
means anything on a retinal photograph, the skin model only on a skin
photograph. The obvious shortcut - run all of them and keep the highest
softmax score - does not work, because a model asked about an image from
outside its training distribution still returns a confident-looking
distribution. Confidence is not evidence of applicability.

So applicability has to be decided BEFORE any classifier runs, by looking
at what the image actually is. That is this module's only job. It never
classifies disease; it only answers "what kind of picture is this?".

TWO INDEPENDENT STRATEGIES

1. `_heuristic_scores()` - measurable image properties. No download, fast,
   and fully explainable, which matters when this has to be justified:

     brain MRI / CT   near-grayscale (R≈G≈B), mostly black background,
                      one bright centred structure
     retinal fundus   a bright circle on a black background, strongly
                      red/orange
     skin photograph  fills the frame, no black border, warm skin tones,
                      colourful

2. `_clip_scores()` - OpenAI CLIP zero-shot matching against natural
   language descriptions of each modality. More robust on unusual images,
   but a black box. Optional: if CLIP isn't installed or downloaded, the
   detector degrades to heuristics alone rather than failing.

The two are combined in `detect_modality()`. Agreement raises confidence;
disagreement lowers it, and low confidence is reported honestly rather
than smoothed over - see AMBIGUOUS_MARGIN below.
"""

import os
import threading

import numpy as np
from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_clip_bundle = None
_clip_unavailable_reason = ""

# Modality ids must match the 'used_for' values in config/models_config.json.
MODALITY_EYE = "eye_image"
MODALITY_SKIN = "skin_image"
MODALITY_BRAIN = "brain_image"
MODALITY_CHEST = "chest_xray"
MODALITY_UNKNOWN = "unknown"

KNOWN_MODALITIES = (MODALITY_EYE, MODALITY_SKIN, MODALITY_BRAIN, MODALITY_CHEST)

# Natural-language prompts for CLIP. Several phrasings per modality, plus a
# set of "none of the above" prompts so an ordinary photo (a cat, a
# screenshot, a person) doesn't get forced into a medical category.
CLIP_PROMPTS = {
    MODALITY_EYE: [
        "a retinal fundus photograph showing the optic disc and blood vessels",
        "a close-up medical photograph of a human eye",
        "an ophthalmic retina scan",
    ],
    MODALITY_SKIN: [
        "a close-up clinical photograph of a skin lesion on human skin",
        "a dermatology photograph of a mole or rash",
        "a macro photo of human skin",
    ],
    MODALITY_BRAIN: [
        "an axial MRI scan of a human brain",
        "a greyscale CT scan of a head",
        "a black and white brain scan showing a rounded cross-section of a skull",
    ],
    # Chest X-rays and brain scans are both greyscale, so the prompts have
    # to lean on anatomy rather than on colour - the ribcage and lung
    # fields are what separate them.
    MODALITY_CHEST: [
        "a chest X-ray radiograph showing the ribcage and both lungs",
        "a frontal chest radiograph of a human torso",
        "a black and white X-ray of the lungs and heart",
    ],
}

NEGATIVE_PROMPTS = [
    "a photograph of an animal",
    "a photograph of food",
    "a screenshot of a computer screen",
    "a page of printed text or a document",
    "an outdoor landscape photograph",
    "a photograph of a person's whole face",
]

# If the best and second-best modality scores are closer than this, the
# result is reported as ambiguous instead of picked.
AMBIGUOUS_MARGIN = 0.12

# Below this, we don't claim a modality at all.
MIN_CONFIDENCE = 0.35


# ----------------------------------------------------------------------
# Strategy 1: explainable image statistics
# ----------------------------------------------------------------------


def image_features(pil_image: Image.Image) -> dict:
    """Measurable properties used by the heuristic. Returned separately so
    the UI and the logs can show WHY a modality was chosen."""
    img = pil_image.convert("RGB")
    # Work small - none of these statistics need full resolution.
    img.thumbnail((256, 256))
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    gray = arr.mean(axis=2)

    # How close to greyscale is this? MRI/CT are near-zero here; colour
    # photographs are much higher.
    channel_spread = float(np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0)

    # Proportion of near-black pixels - high for scans and fundus photos
    # (both sit on a black background), low for a skin photo filling the frame.
    dark_fraction = float(np.mean(gray < 25))

    # Is the dark area specifically a border/corner region? A fundus image
    # and an MRI both have dark corners; a skin close-up does not.
    corner = max(2, min(h, w) // 8)
    corners = np.concatenate(
        [
            gray[:corner, :corner].ravel(),
            gray[:corner, -corner:].ravel(),
            gray[-corner:, :corner].ravel(),
            gray[-corner:, -corner:].ravel(),
        ]
    )
    corner_darkness = float(np.mean(corners < 30))

    # Centre brightness relative to the frame - both fundus and brain scans
    # put their content in a bright central blob.
    ch0, ch1 = h // 4, 3 * h // 4
    cw0, cw1 = w // 4, 3 * w // 4
    centre_mean = float(gray[ch0:ch1, cw0:cw1].mean())
    overall_mean = float(gray.mean()) or 1.0
    centre_ratio = centre_mean / overall_mean

    # Warm/reddish dominance. Fundus images are strongly red-orange; skin is
    # warm but much less extreme; MRI is neutral.
    total = float(np.mean(r + g + b)) or 1.0
    redness = float(np.mean(r) * 3.0 / total)

    # Skin tones: R > G > B with moderate separation, across a large area.
    skin_mask = (r > g + 8) & (g > b + 3) & (r > 70) & (r < 250)
    skin_fraction = float(np.mean(skin_mask))

    # --- Separating a chest X-ray from a brain scan -------------------
    # Both are greyscale on a dark field, so colour is useless here and
    # the distinction has to come from anatomy/geometry.
    #
    # A brain scan is a single rounded mass centred in the frame with
    # dark space all round it. A chest radiograph fills the frame much
    # more completely, and has two dark lung fields either side of a
    # bright central column of spine and mediastinum.

    # Bright content reaching the left and right edges: high for a chest
    # film (shoulders/ribcage run to the sides), low for a brain scan.
    edge_band = max(2, w // 12)
    side_brightness = float(
        (gray[:, :edge_band].mean() + gray[:, -edge_band:].mean()) / 2.0
    ) / (overall_mean or 1.0)

    # A vertical bright column down the middle relative to the regions
    # either side of it - the spine/mediastinum signature.
    #
    # Measured PER ROW and then averaged, not as one overall ratio. A
    # brain scan also has a bright middle, but only across its central
    # band; a spine runs the full height of the film. Comparing whole-area
    # means cannot tell those apart, and an earlier version scored a brain
    # MRI 0.85 for "chest" because of it.
    mid0, mid1 = int(w * 0.42), int(w * 0.58)
    left0, left1 = int(w * 0.12), int(w * 0.38)
    right0, right1 = int(w * 0.62), int(w * 0.88)

    row_centre = gray[:, mid0:mid1].mean(axis=1)
    row_flanks = (gray[:, left0:left1].mean(axis=1) + gray[:, right0:right1].mean(axis=1)) / 2.0
    # Only rows with actual content count; empty black rows say nothing.
    active = (row_centre + row_flanks) > 20
    if active.sum() >= 8:
        brighter = row_centre[active] > (row_flanks[active] * 1.08)
        column_row_fraction = float(brighter.mean())
        central_column_ratio = float(
            (row_centre[active] / np.maximum(row_flanks[active], 1.0)).mean()
        )
    else:
        column_row_fraction = 0.0
        central_column_ratio = 1.0

    # How symmetric is the image about its vertical axis? Chest films are
    # strongly symmetric; so are many brain slices, so this only
    # contributes weakly.
    mirror_symmetry = 1.0 - float(np.mean(np.abs(gray - gray[:, ::-1]))) / 255.0

    return {
        "channel_spread": round(channel_spread, 3),
        "dark_fraction": round(dark_fraction, 3),
        "corner_darkness": round(corner_darkness, 3),
        "centre_ratio": round(centre_ratio, 3),
        "redness": round(redness, 3),
        "skin_fraction": round(skin_fraction, 3),
        "side_brightness": round(side_brightness, 3),
        "central_column_ratio": round(central_column_ratio, 3),
        "column_row_fraction": round(column_row_fraction, 3),
        "mirror_symmetry": round(mirror_symmetry, 3),
        "aspect_ratio": round(w / max(h, 1), 3),
        "is_greyscale": channel_spread < 6.0,
    }


def _heuristic_scores(features: dict) -> dict:
    """Turn the measured features into a score per modality in [0, 1].

    Written as explicit additive evidence rather than a trained model so
    that every point of every score can be explained.
    """
    spread = features["channel_spread"]
    dark = features["dark_fraction"]
    corner_dark = features["corner_darkness"]
    centre = features["centre_ratio"]
    redness = features["redness"]
    skin = features["skin_fraction"]

    side = features["side_brightness"]
    column = features["central_column_ratio"]

    # Both greyscale modalities start from the same "is it greyscale at
    # all" evidence, then diverge on geometry.
    greyscale_evidence = 0.0
    if spread < 4:
        greyscale_evidence = 0.55
    elif spread < 8:
        greyscale_evidence = 0.30
    elif spread < 14:
        greyscale_evidence = 0.10

    # --- Brain MRI / CT: one rounded mass, isolated in a dark field ---
    brain = greyscale_evidence
    if dark > 0.35:
        brain += 0.15
    if corner_dark > 0.6:
        brain += 0.15
    if centre > 1.25:
        brain += 0.10
    # Dark at the sides: the scan does not reach the left/right edges.
    if side < 0.45:
        brain += 0.15

    # --- Chest X-ray: fills the frame, bright spine column, dark lungs ---
    chest = greyscale_evidence
    # Content running out to both side edges is the clearest separator
    # from a brain scan, which floats in the middle of a black field.
    if side > 0.55:
        chest += 0.25
    elif side > 0.40:
        chest += 0.12
    # A bright central column running the FULL height (spine +
    # mediastinum) between darker lung fields. The row fraction is what
    # distinguishes this from a brain scan's merely-bright middle.
    column_rows = features["column_row_fraction"]
    if column_rows > 0.75 and column > 1.10:
        chest += 0.25
    elif column_rows > 0.55 and column > 1.05:
        chest += 0.12
    if corner_dark < 0.45:
        chest += 0.10
    if features["mirror_symmetry"] > 0.80:
        chest += 0.05

    # A scan floating in a black field with dark corners is a cross-
    # sectional slice, not a chest film.
    if corner_dark > 0.7 and side < 0.3:
        chest *= 0.3

    # --- Retinal fundus: bright red/orange disc on black ---
    eye = 0.0
    if redness > 1.25:
        eye += 0.35
    elif redness > 1.12:
        eye += 0.20
    if corner_dark > 0.55:
        eye += 0.30
    if dark > 0.25:
        eye += 0.15
    if centre > 1.3:
        eye += 0.15
    # A fundus photo is colour, so greyscale rules it out.
    if spread < 6:
        eye *= 0.25

    # --- Skin: fills the frame, warm, no dark border ---
    skin_score = 0.0
    if skin > 0.5:
        skin_score += 0.40
    elif skin > 0.25:
        skin_score += 0.22
    if corner_dark < 0.15:
        skin_score += 0.25
    if dark < 0.12:
        skin_score += 0.20
    if 1.0 <= redness <= 1.22:
        skin_score += 0.15
    if spread < 6:
        skin_score *= 0.25

    scores = {
        MODALITY_BRAIN: brain,
        MODALITY_EYE: eye,
        MODALITY_SKIN: skin_score,
        MODALITY_CHEST: chest,
    }
    return {k: float(min(v, 1.0)) for k, v in scores.items()}


def _physical_constraints(features: dict) -> tuple[dict, list[str]]:
    """Multipliers expressing facts about how these images are *captured*,
    independent of what any model thinks is depicted.

    These are applied to the COMBINED score, not just the heuristic, and
    they exist because CLIP reasons about semantic content and will happily
    call a flat orange field with a dark blob in it a retinal photograph.
    It cannot be one: a fundus camera always images through a round
    aperture, so the corners are always black. Encoding that as a hard
    constraint is more reliable than out-voting CLIP with a soft score.

    Returns (multipliers, notes-explaining-any-suppression).
    """
    multipliers = {m: 1.0 for m in KNOWN_MODALITIES}
    notes: list[str] = []

    greyscale = features["channel_spread"] < 6.0
    no_dark_border = features["corner_darkness"] < 0.10 and features["dark_fraction"] < 0.10

    if greyscale:
        # Fundus photography and dermatology photography are colour by
        # definition; MRI and CT are not.
        multipliers[MODALITY_EYE] *= 0.10
        multipliers[MODALITY_SKIN] *= 0.15
        notes.append(
            "the image has no colour information, which rules out a retinal or skin photograph"
        )

    if no_dark_border:
        # Both a fundus image and a brain scan sit on a black field. A frame
        # filled edge-to-edge with content is neither.
        multipliers[MODALITY_EYE] *= 0.15
        multipliers[MODALITY_BRAIN] *= 0.20
        notes.append(
            "the subject reaches every edge of the frame, whereas fundus photographs and "
            "brain scans both sit inside a black border"
        )

    if features["skin_fraction"] > 0.80 and no_dark_border and not greyscale:
        # Overwhelmingly skin-toned, edge to edge, in colour.
        multipliers[MODALITY_BRAIN] *= 0.15
        multipliers[MODALITY_CHEST] *= 0.15
        notes.append(
            f"{round(features['skin_fraction'] * 100)}% of the frame falls in the skin-tone range"
        )

    if not greyscale:
        # Radiographs are greyscale by definition. A colour photograph is
        # not one, no matter what it depicts.
        multipliers[MODALITY_CHEST] *= 0.10

    return multipliers, notes


def _explain_heuristic(features: dict, modality: str) -> list[str]:
    """Plain-language evidence for the chosen modality, shown in the UI."""
    notes = []
    if features["is_greyscale"]:
        notes.append("the image is essentially greyscale, typical of MRI or CT")
    else:
        notes.append("the image is in colour, so it is a photograph rather than a scan")

    if features["corner_darkness"] > 0.55:
        notes.append("the corners are black, so the content sits inside a circular frame")
    elif features["corner_darkness"] < 0.15:
        notes.append("the subject fills the whole frame with no dark border")

    if modality == MODALITY_EYE and features["redness"] > 1.12:
        notes.append("strong red-orange dominance, characteristic of a retinal photograph")
    if modality == MODALITY_SKIN and features["skin_fraction"] > 0.25:
        notes.append(
            f"{round(features['skin_fraction'] * 100)}% of pixels fall in the skin-tone range"
        )
    if modality == MODALITY_BRAIN and features["centre_ratio"] > 1.25:
        notes.append("a single bright structure sits in the centre of a dark field")
    if modality == MODALITY_CHEST:
        if features["central_column_ratio"] > 1.05:
            notes.append(
                "a bright vertical column runs down the middle with darker fields either side, "
                "which is how a spine and lungs appear on a radiograph"
            )
        if features["side_brightness"] > 0.5:
            notes.append("content extends to both side edges, as a chest film does")
    return notes


# ----------------------------------------------------------------------
# Strategy 2: CLIP zero-shot
# ----------------------------------------------------------------------


def _load_clip():
    """Lazily load CLIP. Returns None (and records why) when unavailable, so
    the detector can fall back to heuristics instead of erroring."""
    global _clip_bundle, _clip_unavailable_reason

    if _clip_bundle is not None:
        return _clip_bundle
    if _clip_unavailable_reason:
        return None

    with _lock:
        if _clip_bundle is not None:
            return _clip_bundle
        if _clip_unavailable_reason:
            return None
        try:
            # transformers probes for a TensorFlow backend on import, which
            # hard-fails against Keras 3. Disable the unused backends first.
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_FLAX", "0")

            import torch
            from transformers import CLIPModel, CLIPProcessor

            from config.config import config

            name = config.CLIP_MODEL_NAME
            logger.info("Loading CLIP modality detector '%s'...", name)

            # Try the local cache FIRST. Without this, huggingface_hub
            # revalidates over the network on every load, and on a network
            # that intercepts TLS that means five SSL retries with backoff
            # - roughly 30 seconds of startup delay and a wall of
            # tracebacks - before it falls back to the cache anyway.
            try:
                model = CLIPModel.from_pretrained(name, local_files_only=True)
                processor = CLIPProcessor.from_pretrained(name, local_files_only=True)
                logger.info("Loaded CLIP from the local cache.")
            except Exception:  # noqa: BLE001
                logger.info("CLIP is not cached yet - downloading it (one time, ~600MB).")
                model = CLIPModel.from_pretrained(name)
                processor = CLIPProcessor.from_pretrained(name)
            model.eval()
            _clip_bundle = {"model": model, "processor": processor, "torch": torch}
            logger.info("CLIP modality detector ready.")
            return _clip_bundle
        except Exception as exc:  # noqa: BLE001
            _clip_unavailable_reason = str(exc)
            logger.warning(
                "CLIP unavailable (%s) - modality detection will use image analysis only.",
                exc,
            )
            return None


def _clip_scores(pil_image: Image.Image) -> tuple[dict, float]:
    """Zero-shot scores per modality, plus the probability mass that landed
    on the non-medical prompts. Returns ({}, 0.0) when CLIP isn't loaded."""
    bundle = _load_clip()
    if bundle is None:
        return {}, 0.0

    torch = bundle["torch"]

    prompts, owners = [], []
    for modality in KNOWN_MODALITIES:
        for text in CLIP_PROMPTS[modality]:
            prompts.append(text)
            owners.append(modality)
    for text in NEGATIVE_PROMPTS:
        prompts.append(text)
        owners.append(MODALITY_UNKNOWN)

    inputs = bundle["processor"](
        text=prompts, images=pil_image.convert("RGB"), return_tensors="pt", padding=True
    )
    with torch.no_grad():
        outputs = bundle["model"](**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0].tolist()

    # Each modality takes the best of its own phrasings, so adding another
    # way of describing a modality never inflates its total.
    scores = {m: 0.0 for m in KNOWN_MODALITIES}
    non_medical = 0.0
    for owner, prob in zip(owners, probs):
        if owner == MODALITY_UNKNOWN:
            non_medical += prob
        else:
            scores[owner] = max(scores[owner], prob)

    total = sum(scores.values())
    if total > 0:
        scores = {k: v / total for k, v in scores.items()}
    return scores, float(non_medical)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def detector_status() -> dict:
    """What the detector can currently do - surfaced on /api/health."""
    from config.config import config

    if not config.USE_CLIP_DETECTION:
        return {"clip": False, "reason": "Disabled via USE_CLIP_DETECTION in .env.", "heuristics": True}
    available = _load_clip() is not None
    return {
        "clip": available,
        "reason": "" if available else _clip_unavailable_reason,
        "heuristics": True,
    }


def detect_modality(pil_image: Image.Image) -> dict:
    """Decide what kind of medical image this is.

    Detection is deliberately INDEPENDENT of which models happen to be
    loaded. An earlier version restricted the answer to modalities that had
    a working model, which meant that with the brain model disabled a brain
    MRI was confidently reported as an eye image - the detector was pushed
    into picking the best available wrong answer. Whether a model exists to
    act on the result is a separate question, handled by the caller
    (services/model_service.py::predict_image).

    Returns:
        {
          "modality":       "eye_image" | "skin_image" | "brain_image" | "unknown",
          "confidence":     0.0-1.0,
          "ambiguous":      bool,   # top two were too close to separate
          "runner_up":      modality id or None,
          "scores":         {modality: score},
          "evidence":       [human-readable reasons],
          "method":         "clip+heuristics" | "heuristics",
          "features":       {...raw measurements...},
          "looks_medical":  bool,
        }
    """
    from config.config import config

    features = image_features(pil_image)
    heuristic = _heuristic_scores(features)

    clip, non_medical = ({}, 0.0)
    if config.USE_CLIP_DETECTION:
        try:
            clip, non_medical = _clip_scores(pil_image)
        except Exception as exc:  # noqa: BLE001
            logger.warning("CLIP scoring failed, using heuristics only: %s", exc)
            clip, non_medical = {}, 0.0

    if clip:
        method = "clip+heuristics"
        # CLIP generalizes better on real images, so it leads the weighted
        # vote; the heuristics corroborate and break ties.
        combined = {
            m: config.CLIP_WEIGHT * clip.get(m, 0.0)
            + (1.0 - config.CLIP_WEIGHT) * heuristic.get(m, 0.0)
            for m in KNOWN_MODALITIES
        }
    else:
        method = "heuristics"
        combined = dict(heuristic)

    # Physical capture constraints are applied AFTER the vote, so they can
    # veto a semantically-plausible but physically-impossible answer.
    constraints, constraint_notes = _physical_constraints(features)
    combined = {m: combined.get(m, 0.0) * constraints[m] for m in KNOWN_MODALITIES}

    total = sum(combined.values())
    normalized = {m: (s / total if total else 0.0) for m, s in combined.items()}
    ranked = sorted(normalized.items(), key=lambda kv: kv[1], reverse=True)

    best, best_score = ranked[0]
    runner_up, runner_score = ranked[1] if len(ranked) > 1 else (None, 0.0)

    ambiguous = (best_score - runner_score) < AMBIGUOUS_MARGIN

    # CLIP matching "an animal" or "a document" is a strong signal this
    # isn't a medical image - but not an absolute one. CLIP reasons about
    # semantic content and is unreliable on the flat, low-texture look of
    # some radiographs. So it only vetoes when the measured image
    # properties don't independently point somewhere specific: strong
    # geometric evidence outranks CLIP's opinion.
    if clip:
        strong_heuristic = max(heuristic.values(), default=0.0) >= 0.7
        looks_medical = non_medical < 0.5 or strong_heuristic
    else:
        looks_medical = True

    evidence = _explain_heuristic(features, best)
    evidence.extend(constraint_notes)
    if clip:
        evidence.insert(
            0,
            f"CLIP matched this image most closely to {_label(best)} "
            f"({round(clip.get(best, 0.0) * 100)}%)",
        )
    if not looks_medical:
        evidence.append(
            "CLIP also matched non-medical descriptions strongly, so this may not be a medical image"
        )

    confident = best_score >= MIN_CONFIDENCE and not ambiguous and looks_medical

    return {
        "modality": best if confident else MODALITY_UNKNOWN,
        "best_guess": best,
        "confidence": round(best_score, 3),
        "ambiguous": ambiguous,
        "runner_up": runner_up,
        "runner_up_confidence": round(runner_score, 3),
        "scores": {m: round(s, 3) for m, s in normalized.items()},
        "evidence": evidence,
        "method": method,
        "features": features,
        "looks_medical": looks_medical,
    }


_LABELS = {
    MODALITY_EYE: "a retinal / eye photograph",
    MODALITY_SKIN: "a skin photograph",
    MODALITY_BRAIN: "a brain MRI or CT scan",
    MODALITY_CHEST: "a chest X-ray",
    MODALITY_UNKNOWN: "an unrecognised image type",
}


def _label(modality: str) -> str:
    return _LABELS.get(modality, modality)


def warm_up() -> None:
    """Load CLIP on a background thread at startup so the first upload
    doesn't pay the initialization cost."""
    from config.config import config

    if not config.USE_CLIP_DETECTION:
        return

    def _warm():
        try:
            _load_clip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("CLIP warm-up failed (will retry on first use): %s", exc)

    threading.Thread(target=_warm, name="clip-warmup", daemon=True).start()
