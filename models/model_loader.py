"""
Generic model loader supporting TWO different model formats, since not
every model is a Keras network:

    format: "keras"    (default) - .h5 or .keras, loaded via
                        tf.keras.models.load_model(). Takes a preprocessed
                        image directly.
    format: "sklearn"  - .pkl or .joblib, loaded via joblib.load(). Takes a
                        FEATURE VECTOR, not a raw image - so it also needs
                        a 'feature_extractor' (a pretrained CNN that turns
                        an image into that vector) configured alongside it.
                        See services/model_service.py for the extractor
                        implementations and where the feature-extraction
                        step actually happens.

Everything is declared in config/models_config.json - add/remove/rename a
model there, never in this file.

RULES that still apply regardless of format:
- Never retrain a model here.
- Never change a model's architecture.
- Each model is loaded exactly once (singleton) and reused across requests.
- Class labels come from config/*.json, never hardcoded in Python.
"""

import json
import os
import threading
from dataclasses import dataclass, field
from typing import Optional

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()

_SKLEARN_EXTENSIONS = (".pkl", ".joblib")


def _load_class_map(path: str) -> dict:
    """Loads an index->label JSON map. Keys starting with '_' are ignored.
    Returns {} if missing so callers degrade gracefully rather than crash."""
    if not path or not os.path.exists(path):
        logger.warning("Class config not found at '%s' - predictions will use generic labels.", path)
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items() if not k.startswith("_")}
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to parse class config '%s': %s", path, exc)
        return {}


def _load_models_config(path: str) -> list[dict]:
    if not os.path.exists(path):
        logger.error(
            "Models config not found at '%s'. Create it (see config/models_config.json "
            "for the expected format) - the app will run with zero models loaded until then.",
            path,
        )
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("models", [])


# Which Keras application a saved backbone is, identified from the layer
# names inside it. Order matters: the more specific signature wins.
_BACKBONE_SIGNATURES = [
    ("block1_conv1", "block5_conv4", "VGG19"),
    ("block1_conv1", None, "VGG16"),
    ("stem_conv", None, "EfficientNetB0"),
    ("conv1/conv", None, "DenseNet121"),
    ("conv1_conv", None, "ResNet50"),
    ("Conv1", None, "MobileNetV2"),
]


def _identify_backbone(inner_layer_names: list[str]) -> str | None:
    names = set(inner_layer_names)
    for required, distinguishing, application in _BACKBONE_SIGNATURES:
        if required in names and (distinguishing is None or distinguishing in names):
            return application
    return None


def _rebuild_and_load_weights(path: str):
    """Reconstruct a model from the architecture stored in its .h5, then
    load the weights into it.

    WHY THIS IS NEEDED

    Keras 3 changed how a nested `Functional` model (a pretrained backbone
    such as VGG16) inside a `Sequential` is serialized. A file written by
    Keras 3.5 or 3.8 fails to deserialize under 3.12 with errors like
    'Layer "dense" expects 1 input(s), but it received 2 input tensors'.
    The weights in the file are perfectly fine - only the graph
    description cannot be replayed.

    So the architecture is rebuilt from the description that IS readable
    (layer types, units, activations, dropout rates, and which pretrained
    application the backbone is), and the weights are then loaded into
    that. Loading is by topological order, and Keras raises if the shapes
    don't line up, so a silent mismatch is not possible.
    """
    import json

    import h5py
    import tensorflow as tf

    with h5py.File(path, "r") as f:
        raw = f.attrs.get("model_config")
    if raw is None:
        raise RuntimeError(f"'{path}' has no stored architecture to rebuild from.")
    if isinstance(raw, bytes):
        raw = raw.decode()
    config = json.loads(raw)

    if config.get("class_name") != "Sequential":
        raise RuntimeError(
            f"Can only rebuild Sequential models, but '{path}' is a {config.get('class_name')}."
        )

    layers_config = config["config"]["layers"]
    input_shape = None
    rebuilt = []

    for entry in layers_config:
        class_name = entry.get("class_name")
        layer_config = entry.get("config", {})

        if class_name == "InputLayer":
            batch_shape = layer_config.get("batch_shape") or layer_config.get("batch_input_shape")
            if batch_shape:
                input_shape = tuple(batch_shape[1:])
            continue

        if class_name == "Functional":
            inner = [l.get("config", {}).get("name", "") for l in layer_config.get("layers", [])]
            application = _identify_backbone(inner)
            if application is None:
                raise RuntimeError(
                    f"Could not identify the pretrained backbone inside '{path}'. "
                    f"Its inner layers start with {inner[:4]}. Add a signature for it to "
                    f"_BACKBONE_SIGNATURES in models/model_loader.py."
                )
            builder = getattr(tf.keras.applications, application)
            # weights=None: the real trained values come from the file a
            # moment later. Downloading ImageNet weights here would be
            # wasted work and would need network access.
            base = builder(weights=None, include_top=False, input_shape=input_shape or (224, 224, 3))
            # Keep the saved name so weight loading lines up.
            base._name = layer_config.get("name", base.name)
            rebuilt.append(base)
            continue

        # Resolve the class off tf.keras.layers directly. keras.layers
        # .deserialize() needs a "module" key that these older configs
        # don't carry, and fails with "Could not locate class 'Flatten'".
        layer_class = getattr(tf.keras.layers, class_name, None)
        if layer_class is None:
            raise RuntimeError(
                f"'{path}' uses layer type '{class_name}', which is not a standard "
                f"tf.keras.layers class. Rebuilding it is not supported."
            )
        rebuilt.append(layer_class.from_config(layer_config))

    model = tf.keras.Sequential(
        [tf.keras.layers.Input(shape=input_shape or (224, 224, 3))] + rebuilt
    )
    model.load_weights(path)
    return model


@dataclass
class ModelBundle:
    """Wraps one loaded model with the metadata needed to use it correctly."""

    id: str
    path: str
    classes_path: str
    used_for: str
    format: str = "keras"  # "keras" or "sklearn"
    preprocessing: str = "rescale_0_1"  # see services/model_service.py PREPROCESSORS
    feature_extractor: str = "none"  # only relevant when format == "sklearn"
    # "softmax" (default) = a probability per class.
    # "binary_sigmoid"    = ONE output that is the probability of class 1.
    # Taking argmax of a single-element vector always yields class 0, so a
    # binary model silently reports the negative class for every image
    # unless it is handled separately.
    output: str = "softmax"
    binary_threshold: float = 0.5
    description: str = ""
    label: str = ""  # human-readable name shown in the UI
    enabled: bool = True
    labels_verified: bool = False  # have the class names been checked against training?
    model: Optional[object] = None
    loaded: bool = False
    load_error: str = ""  # why loading failed, surfaced to /api/health
    input_size: tuple = (224, 224)
    class_names: dict = field(default_factory=dict)  # {index: label}

    @property
    def display_name(self) -> str:
        return self.label or self.id.replace("_", " ").title()


class ModelRegistry:
    """Process-wide singleton holding every model declared in
    config/models_config.json, keyed by id.

    THREAD SAFETY

    Flask serves requests on multiple threads, and loading the models takes
    several seconds. An earlier version set its `_initialized` flag BEFORE
    calling _load_all(), so a second request arriving during that window
    saw an "initialized" registry whose `bundles` dict was still empty and
    concluded that no models were registered at all - an intermittent
    "no model was able to analyze it" that only appeared under concurrency.

    The flag is therefore set only after loading finishes, and the whole
    load happens under the lock, so a concurrent caller blocks until the
    registry is genuinely ready.
    """

    _instance = None

    def __new__(cls):
        with _lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._initialized = False
                instance.bundles = {}
                cls._instance = instance
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        with _lock:
            # Re-check inside the lock: another thread may have finished
            # loading while this one was waiting for it.
            if self._initialized:
                return
            self.bundles: dict[str, ModelBundle] = {}
            self._load_all()
            self._initialized = True

    def _build_bundle(self, entry: dict) -> ModelBundle:
        input_size = tuple(entry.get("input_size", [224, 224]))
        path = entry["path"]
        # Auto-detect sklearn format from extension if not explicitly set,
        # so a stray .pkl doesn't get force-fed to tf.keras.models.load_model.
        detected_format = entry.get("format")
        if not detected_format:
            detected_format = "sklearn" if path.lower().endswith(_SKLEARN_EXTENSIONS) else "keras"

        return ModelBundle(
            id=entry["id"],
            path=path,
            classes_path=entry.get("classes_path", ""),
            used_for=entry.get("used_for", "unspecified"),
            format=detected_format,
            preprocessing=entry.get("preprocessing", "rescale_0_1"),
            feature_extractor=entry.get("feature_extractor", "none"),
            output=entry.get("output", "softmax"),
            binary_threshold=float(entry.get("binary_threshold", 0.5)),
            description=entry.get("description", ""),
            label=entry.get("label", ""),
            enabled=bool(entry.get("enabled", True)),
            labels_verified=bool(entry.get("labels_verified", False)),
            input_size=input_size,
            class_names=_load_class_map(entry.get("classes_path", "")),
        )

    def _load_keras(self, bundle: ModelBundle) -> None:
        import tensorflow as tf

        # If a specific model needs custom layers/objects, add a branch
        # here keyed on bundle.id, e.g.:
        #   custom_objects = {"MyLayer": MyLayer} if bundle.id == "my_model" else None
        try:
            bundle.model = tf.keras.models.load_model(bundle.path, compile=False)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Standard load failed for '%s' (%s). Trying to rebuild the architecture "
                "and load the weights instead.",
                bundle.id,
                str(exc).splitlines()[0][:160],
            )
            bundle.model = _rebuild_and_load_weights(bundle.path)
            logger.info("Rebuilt '%s' from its stored architecture and loaded its weights.", bundle.id)

    def _load_sklearn(self, bundle: ModelBundle) -> None:
        import joblib

        bundle.model = joblib.load(bundle.path)

    def _load_one(self, bundle: ModelBundle) -> None:
        if not bundle.enabled:
            bundle.load_error = "Disabled in config/models_config.json."
            logger.info("Model '%s' is disabled in config - skipping load.", bundle.id)
            return

        if not os.path.exists(bundle.path):
            bundle.load_error = f"Weights file not found at '{bundle.path}'."
            logger.warning(
                "Model '%s' not found at '%s' - it will be reported as unavailable. "
                "This does not affect other models.",
                bundle.id,
                bundle.path,
            )
            return
        try:
            if bundle.format == "sklearn":
                self._load_sklearn(bundle)
            else:
                self._load_keras(bundle)
            bundle.loaded = True
            bundle.load_error = ""
            logger.info("Loaded %s model '%s' from '%s'.", bundle.format, bundle.id, bundle.path)
        except Exception as exc:  # noqa: BLE001
            bundle.load_error = str(exc)
            logger.error("Failed to load model '%s' (format=%s): %s", bundle.id, bundle.format, exc)

    def _load_all(self) -> None:
        entries = _load_models_config(config.MODELS_CONFIG_PATH)
        for entry in entries:
            bundle = self._build_bundle(entry)
            self._load_one(bundle)
            self.bundles[bundle.id] = bundle

    def get(self, model_id: str) -> Optional[ModelBundle]:
        return self.bundles.get(model_id)

    def get_by_category(self, used_for: str) -> list[ModelBundle]:
        """Returns every registered model whose 'used_for' matches - lets
        you register several models for the same category (e.g. two
        different chest classifiers) and have all of them run."""
        return [b for b in self.bundles.values() if b.used_for == used_for]

    def list_categories(self) -> list[str]:
        """Every distinct 'used_for' value currently registered - lets
        model_service run an image across every image-type category when
        the caller doesn't know which organ/model-type it is."""
        return sorted({b.used_for for b in self.bundles.values()})

    def list_available_categories(self) -> list[str]:
        """Only categories that have at least one model actually loaded.
        The UI uses this so it never offers a modality that can't run."""
        return sorted({b.used_for for b in self.bundles.values() if b.loaded})

    def status(self) -> dict:
        return {
            model_id: {
                "label": b.display_name,
                "loaded": b.loaded,
                "enabled": b.enabled,
                "load_error": b.load_error,
                "format": b.format,
                "path": b.path,
                "used_for": b.used_for,
                "labels_verified": b.labels_verified,
                "num_classes": len(b.class_names),
                "description": b.description,
            }
            for model_id, b in self.bundles.items()
        }


def get_registry() -> ModelRegistry:
    """Entry point the rest of the app should use to access loaded models."""
    return ModelRegistry()


def reload_registry() -> ModelRegistry:
    """Forces a fresh load from config/models_config.json - useful after
    adding/removing a model entry or swapping a file without restarting
    the whole process."""
    with _lock:
        ModelRegistry._instance = None
    return get_registry()
