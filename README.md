# Sahayak — Multilingual Multimodal Medical AI Assistant

A Flask-based medical AI assistant that accepts text questions, medical
report images, and medical scan images (X-ray/MRI/CT), routes each to the
right pipeline, grounds its answer with RAG, generates a dynamic explanation
via a pluggable LLM provider, and surfaces real YouTube educational videos —
all in the user's preferred language (English, Telugu, or Tamil).

**This is an AI-assisted educational tool, not a diagnostic device.** It
never presents a model prediction as a confirmed diagnosis, never invents
medications/dosages, and always includes guidance on seeking professional
care.

## 1. Architecture

```
USER (text / report image / medical image)
        │
        ▼
   Flask API (routes/)
        │
        ▼
  INPUT ROUTER (services/router_service.py)
        │
  ┌─────┼──────────┬───────────────┐
  ▼     ▼          ▼               ▼
TEXT  REPORT   MEDICAL IMAGE   UNSUPPORTED
  │     │            │               │
  │    OCR      preprocessing        │
  │     │            │               │
  │     ▼            ▼               │
  │  report_model  disease_model     │
  │  (services/model_service.py)     │
  └─────┴────────────┴───────────────┘
              │
              ▼
      Structured Analysis
              │
              ▼
             RAG (rag/) — grounds the explanation in real documents
              │
              ▼
      LLM provider (services/llm_service.py) — Sravana / mock / others
              │
              ▼
      YouTube query + real Data API search + ranking (youtube/)
              │
              ▼
        Final JSON response  →  Firebase chat/analysis history
```

**Model knowledge vs. RAG vs. LLM — kept deliberately separate:**
- The Keras models (`models/`) hold learned parameters from training and
  produce a classification (condition/confidence).
- The FAISS vector store (`rag/`) holds retrieval-only medical knowledge
  passages — it never stores model weights, and it is never used to pick
  which model runs (see `services/router_service.py`).
- The generative provider (`services/llm_service.py`) turns the model
  result + RAG context + user question into a natural-language explanation.
- An optional, separate embedding-based *router* extension point lives in
  `rag/embedding_router.py` — it's for choosing report-vs-scan, and is
  intentionally not the same index as the medical-knowledge RAG store.

## 2. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

The app runs with a blank `.env` — no credentials required to get started.

> **Do not put placeholder text in `.env`.** Leave a value **empty** if you
> don't have it yet. A non-empty placeholder such as
> `FIREBASE_PRIVATE_KEY="PASTE_YOUR_PRIVATE_KEY_HERE"` used to make the app
> think Firebase was configured; initialization then failed on the invalid
> PEM key and **every** API call returned HTTP 500, including login.
> `config/config.py` now detects placeholder values and
> `services/firebase_service.py` falls back to local storage if Firebase
> initialization fails for any reason, but empty is still the correct way
> to say "not configured yet".

### Model weights are not in this repo

`.gitignore` excludes `models/*.h5`, `*.pkl` and `*.pt`. They total ~613 MB
and `eye.h5` alone is over GitHub's 100 MB per-file limit, so a fresh clone
has `models/model_loader.py` but none of the weights.

**The app still starts without them.** `model_loader.py` checks each path and
marks a missing model `unavailable` with a `Weights file not found` message
rather than crashing — the chat, OCR report workflow, RAG and YouTube
features all work. Only the image classifiers are dark, and the UI shows each
one as unavailable.

Drop the files into `models/` to turn them on. Nothing else to configure:
`config/models_config.json` already points at these exact paths.

| File | Size | Modality | Registered in `models_config.json` |
|---|---|---|---|
| `eye.h5` | 310 MB | Eye images | yes — `eye_model` |
| `pneumonia_model.h5` | 206 MB | Chest X-rays | yes — `pneumonia_model` |
| `brain_model.h5` | 58 MB | Brain MRI | yes — `brain_model` |
| `SKin.pkl` | 20 MB | Skin images | yes — `skin_model` |
| `caugh.pt` | 21 MB | Cough audio | **no** — see §4, not wired up |

Verify a download finished intact:

```bash
cd models
sha256sum -c ../scripts/models.sha256     # Windows: certutil -hashfile eye.h5 SHA256
```

If you only have some of the files, set `"enabled": false` on the missing
entries in `config/models_config.json`. That keeps the slot wired into the UI
and suppresses the startup warning.

> **Where to get them.** They are not published anywhere yet — ask the project
> owner for a copy. If you are the owner and want them distributed with the
> repo, Git LFS handles the three smaller files, but `eye.h5` at 310 MB will
> need external hosting (a release asset is capped at 2 GB and is the simplest
> route).

### OCR (needed only for the report workflow)

The default engine is **EasyOCR** — pip-installable, no system binary:

```bash
pip install easyocr
```

Its recognition weights download on first use, so the first report upload
needs internet access once. Until an OCR engine is available, the
**Medical report** button in the UI is disabled and its tooltip tells you
exactly what to install — image analysis is unaffected.

If `pip` fails with `CERTIFICATE_VERIFY_FAILED`, your network is
intercepting TLS (corporate proxy or antivirus). Work around it with:

```bash
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org easyocr
```

### If model downloads fail with a certificate error

On a network that inspects HTTPS (corporate proxy, some antivirus), Python's
`requests` rejects the re-signed certificate even though your browser accepts
it, and every model download fails with `CERTIFICATE_VERIFY_FAILED`. Fix it
once:

```bash
python -m scripts.make_ca_bundle
```

That writes `config/ca_bundle.pem` from certifi plus the Windows trust store;
`config/config.py` picks it up automatically on import. Not needed on
networks without TLS inspection, or on macOS/Linux.

### Build the knowledge index (optional but recommended)

```bash
python -m rag.build_index
```

Without it the app still works, but answers carry a "no reference material
available" note instead of grounded context.

### Run it

```bash
python app.py
```

Visit http://localhost:5000, create an account, and pick a language.

On startup the OCR engine loads on a background thread, so the first report
upload doesn't stall. Watch the terminal for `EasyOCR ready.`

## 3. Reports are never handled by a model

**No classifier runs on an uploaded report or prescription — ever.** This
is a deliberate constraint, not a missing feature. A report is read as
text and parsed with rules:

```
services/ocr_service.py::extract_text()              -> raw text from the image
services/report_service.py::structure_report_text()  -> test names / values /
                                                        ranges / flags via regex
```

Enforced in three places:

- `config/models_config.json` has no `report_image` entry, and a comment
  saying not to add one.
- `services/model_service.py` has no report-prediction function.
- `tests/test_models.py::test_no_report_model_is_registered` fails if a
  report model is ever registered.

The report result card states plainly that no model was involved, so a
demo audience can't mistake extracted text for a prediction.

### Choosing an OCR engine

Set `OCR_ENGINE` in `.env` to one of:

| Engine | Install | Notes |
|---|---|---|
| `easyocr` (default) | `pip install easyocr` — pure pip, no system binary | Simplest install. First call downloads weights. Handles photographed (not just scanned) documents well. |
| `tesseract` | `pip install pytesseract` **+** the Tesseract program (Windows: https://github.com/UB-Mannheim/tesseract/wiki, then set `TESSERACT_CMD` in `.env`) | Fast and light, but needs a separate system install. |
| `paddleocr` | `pip install paddlepaddle paddleocr` | Strongest on tabular lab-report layouts. Heaviest dependency footprint. |

All three sit behind the same `extract_text()` in
`services/ocr_service.py` — switching is a one-line `.env` change.
`engine_status()` reports up front whether the selected engine can
actually run, which is what lets the UI disable report upload instead of
failing after the user waits.

## 4. Adding your trained models (any number, any format)

Models are declared in **`config/models_config.json`**. Two formats are
supported side by side:

- **`"format": "keras"`** (default) — `.h5` or `.keras`, takes a raw image.
- **`"format": "sklearn"`** — `.pkl` or `.joblib`, takes a **feature
  vector**, not a raw image. You must also set `"feature_extractor"` to
  name a pretrained CNN (see the table below) that converts the image into
  that vector first — a scikit-learn image classifier was never trained on
  raw pixels, so this step isn't optional.

Example — this is the actual config shipped with this build, based on the
real model files currently present in `models/`:

```json
{
  "models": [
    {
      "id": "eye_model", "enabled": true, "label": "Eye Model",
      "format": "keras", "path": "models/eye.h5",
      "classes_path": "config/eye_classes.json",
      "input_size": [224, 224], "preprocessing": "rescale_0_1",
      "used_for": "eye_image"
    },
    {
      "id": "skin_model", "enabled": true, "label": "Skin Model",
      "format": "sklearn", "path": "models/SKin.pkl",
      "classes_path": "config/skin_classes.json",
      "input_size": [224, 224], "feature_extractor": "efficientnet_b0",
      "used_for": "skin_image"
    },
    {
      "id": "brain_model", "enabled": false, "label": "Brain Model",
      "format": "keras", "path": "models/brain_model.h5",
      "classes_path": "config/brain_classes.json",
      "input_size": [224, 224], "preprocessing": "vgg16",
      "used_for": "brain_image"
    }
  ]
}
```

`"enabled": false` keeps a model's slot wired into the registry and the
sidebar while its weights file is absent — nothing crashes, and the
modality simply isn't offered in the picker.

**To add another model**: copy the file into `models/`, create a
class-label JSON, add one entry here, restart. No other file changes.

### Automatic modality detection

**The user is asked one thing about an upload: is it a medical image, or a
medical report?** Which *kind* of medical image — eye, skin or brain — is
worked out by the app, in `services/modality_detector.py`.

The tempting shortcut is to run all three classifiers and keep the highest
softmax score. That does not work: a model asked about an image from
outside its training distribution still returns a confident-looking
distribution. **Confidence is not evidence of applicability.** So
applicability is decided *before* any classifier runs, by identifying what
the picture actually is.

It covers four modalities: **eye / retinal photograph**, **skin lesion
photograph**, **brain MRI / CT**, and **chest X-ray**.

Detection combines three things:

1. **Image analysis** — measurable properties, no download, fully
   explainable: a brain MRI/CT is near-greyscale on a black field; a
   fundus photograph is a red-orange circle with black corners; a skin
   photograph fills the frame in warm tones.
2. **CLIP zero-shot** — matches the image against natural-language
   descriptions of each modality, plus a set of *non-medical* prompts so a
   pet photo or a screenshot isn't forced into a category.
3. **Physical capture constraints** — applied last, as a veto. A fundus
   camera always images through a round aperture, so an image with content
   to every edge cannot be one, whatever CLIP thinks; a greyscale image
   cannot be a colour photograph. This caught a real failure during
   development where CLIP called a skin close-up a retinal photograph.

**Brain MRI and chest X-ray are both greyscale**, so colour cannot separate
them; the distinction is geometric. A brain slice is a rounded mass
isolated in a black field. A chest film fills the frame and has a bright
spine column running its **full height** between two darker lung fields.
That last word matters: an earlier version compared whole-area means, and a
brain scan's merely-bright middle scored 0.85 for "chest". It is now
measured per row (`column_row_fraction`), and a slice with dark corners and
no content at the side edges has its chest score suppressed outright.

CLIP's "this is non-medical" vote is also no longer an absolute veto. It
reasons about semantic content and is unreliable on the flat, low-texture
look of a radiograph, so strong geometric evidence now outranks it.

Every result still carries an applicability status:

| Status | Meaning |
|---|---|
| `applicable` | The image was independently identified as this model's modality. Only these are ranked. |
| `experimental` | The model ran outside its trained modality. Shown for comparison, never as a finding. |
| `unavailable` | Disabled, weights missing, or inference raised. |

Three outcomes are reported honestly rather than smoothed over:

- **Not a medical image** → nothing is run at all.
- **Ambiguous** (top two too close to separate) → no modality is claimed.
- **Identified, but no model for it** → e.g. a brain MRI while the brain
  model is off. The app says exactly that instead of handing it to a model
  built for something else. Detection is deliberately independent of which
  models are loaded; an earlier version restricted it to available
  modalities and consequently reported brain scans as eye images.

The result card shows the detected modality, its confidence, and a **Why?**
expander listing the evidence — so a wrong call is visible, not silent.

Tune with `USE_CLIP_DETECTION` and `CLIP_WEIGHT` in `.env`. With CLIP off,
detection runs on image analysis alone: no download, fully offline.

`image_subtype` still exists on `/api/analyze/image` as an explicit
override for testing, but the UI never sends it.

## 4b. Explanations and follow-up questions

After any analysis you can ask **"what caused this?"**, **"is it
serious?"**, **"what should I do?"**, **"what are the symptoms?"** — in the
composer, or via the suggested chips under each result.

There is no LLM behind this, deliberately. Every medical sentence the app
states comes from exactly one of three places:

1. the analysis itself (a class label, a confidence, an extracted value),
2. `knowledge/*.json` — a fixed, reviewable corpus (`services/knowledge_base.py`),
3. the RAG store, quoted as retrieved reference material.

`services/explainer.py` builds the narrative; `services/followup_service.py`
classifies the question's intent and answers it against the stored
analysis. When the knowledge base has no entry for a predicted class,
**the app says so** rather than producing fluent text about something it
has no source for. Less fluency, no fabrication; for medical content that
is the right trade, and it means the app needs no API key.

Two things beyond the chips also work:

- **Asking for depth.** "Give me more information about this disease",
  "tell me more", "explain in detail", "elaborate" all resolve to a full
  overview. These phrasings previously matched nothing and fell through to
  the generic pipeline, which answered with unrelated placeholder text.
- **Naming a subject directly.** "What is melanoma?", "tell me about
  creatinine" are answered from the knowledge base with no prior upload,
  because naming the subject is a stronger signal than any pronoun.

To extend coverage, add an entry to `knowledge/conditions.json` whose key
matches a label in the relevant `config/*_classes.json`, or to
`knowledge/analytes.json` for a lab test.

If you later set a real `LLM_PROVIDER`, its prose is shown *alongside* this
as `generated_commentary`; the grounded layer remains the factual backbone.

### Conversations

Messages belong to a **conversation**, not to a user. You can keep several
separate chats, switch between them in the sidebar, delete them, and a
refresh reopens whichever was last active. Conversations are titled from
their first message, and stored assistant turns keep enough metadata that
reopening a chat rebuilds the full result cards — detection panel, model
table and all — rather than showing bare summary text.

That scoping is not cosmetic. Follow-up resolution walks back through the
**current conversation only**, so "what caused this?" in a fresh chat can
never latch onto an analysis from an unrelated one.

`find_last_analysis()` also treats a previous follow-up answer as setting
the subject. Without that, only the first follow-up worked: the second
found no analysis to attach to and fell through to placeholder text.

| Endpoint | Purpose |
|---|---|
| `GET /api/conversations` | list, most recently active first |
| `POST /api/conversations` | start a new one |
| `GET /api/conversations/<id>/messages` | full transcript |
| `DELETE /api/conversations/<id>` | remove it and its messages |

`/api/chat` takes an optional `conversation_id`; omitted or unknown, the
server starts a new conversation rather than erroring, so a stale tab is
never stuck.

### Comparing two uploads in one chat

Upload an image, upload another in the same chat, then ask *"what is the
difference between both?"*, *"compare these two"* or *"which one is worse?"*.

`find_analyses()` collects every analysis in the conversation rather than
just the latest, which is what the single-analysis path did — asking about
"both" used to answer about only the most recent upload, making the app
look like it had forgotten the earlier one. The `compare` intent is checked
**first**, because "difference" also matches the overview patterns and the
comparison reading is the more specific one.

The answer contrasts modality, predicted class and confidence, and is
careful about what it does not claim:

- Different modalities → says plainly they are **not directly comparable**,
  because different models produced them.
- Same prediction twice → "consistency between two runs, **not
  confirmation**" — the same model making the same mistake twice looks
  identical.
- Different predictions → could be a genuine difference, or one image
  sitting near the decision boundary; an automated result cannot say which.

### Emergency phrases

`services/explainer.py::detect_emergency()` scans what you typed and the
OCR'd report text for genuine red flags (chest pain, stroke signs, seizure,
sudden vision loss) and shows an urgent-care banner above everything else.
It handles recorded negatives — "no chest pain", "denies seizures" — because
reports are full of them and firing on those would teach you to ignore the
banner.

## 4c. Interface languages

English, Telugu and Tamil. Strings live in `i18n/<code>.json`; English is
the reference and any key missing from a translation falls back to it, so
adding a string never leaves a blank label.

**What is translated:** the entire interface — sidebar, buttons, section
headings, table headers, status pills, follow-up chips, notices, error
messages, image-quality warnings.

**What is not:** medical content. Condition names, model class labels and
the knowledge-base explanations stay in English **by design**. None of
these translations could be clinically reviewed, and a mistranslated
clinical term is worse than an untranslated one. `tests/test_i18n.py`
enforces the boundary in both directions — it fails if a clinical term
appears in the interface strings, or if a translated copy of the knowledge
base ever appears.

Switching language updates **already-rendered messages**, not just new
ones. The server renders the initial strings into the page so the first
paint is correct, then `static/js/i18n.js` fetches the new set on a switch
and notifies listeners; `chat.js` reopens the current conversation, which
rebuilds every card from stored metadata. A chat left half in English and
half in Tamil would be worse than either.

The chosen language also biases YouTube search (`relevanceLanguage` plus a
language suffix on the query).

To add a language: copy `i18n/en.json` to `i18n/<code>.json`, translate the
values, add the name to `SUPPORTED_LANGUAGES` in `.env`, and map it in
`LANGUAGE_CODES` in `services/i18n_service.py`.


### Choosing a `feature_extractor` for a scikit-learn model

| Name | Pretrained network | Output dim |
|---|---|---|
| `mobilenet_v2` | MobileNetV2, ImageNet, GAP | 1280 |
| `resnet50` | ResNet50, ImageNet, GAP | 2048 |
| `vgg16` | VGG16, ImageNet, GAP | 512 |
| `efficientnet_b0` | EfficientNetB0, ImageNet, GAP | 1280 |

Match this to whatever you actually used at training time. If you're not
sure, `model.n_features_in_` on the loaded sklearn model tells you the
expected vector length — cross-reference against the table above, but
treat a dimension match as a hint to verify, not proof, since more than
one network can produce the same output size.

### The model files in `models/`

Each file below was opened and inspected directly (architecture and shapes
only — nothing was run or retrained) so the config matches reality.

> These files are **not in the repo** — see
> [Model weights are not in this repo](#model-weights-are-not-in-this-repo)
> in §2 for why, and for what the app does without them.

**`eye.h5` — loads and runs.** Verified from the file: Keras 3 `Sequential`,
input `224×224×3`, output `Dense(4, softmax)`, 32 layers, no `Rescaling`
layer baked in — so training almost certainly used
`ImageDataGenerator(rescale=1./255)`, which `"preprocessing": "rescale_0_1"`
reproduces.
⚠️ `config/eye_classes.json` labels (Cataract / Diabetic Retinopathy /
Glaucoma / Normal) are **inferred from common 4-class datasets, not
verified**. Confirm the order with `print(train_generator.class_indices)`
in your training notebook.

**`SKin.pkl` — loads and runs.** Verified from the file:
`SVC(C=10, probability=True)`, `n_features_in_ = 1280`, `classes_ = [0…8]`.
Not a Keras model — it needs a CNN to turn the image into a 1280-dim
vector first, configured as `"feature_extractor": "efficientnet_b0"`.
`_predict_sklearn()` now asserts the extractor's output width matches
`n_features_in_` and raises a specific error rather than predicting on a
mismatched vector.
Class names are now filled in (`config/skin_classes.json`), supplied by the
project owner from the training code:

| Index | Class | Urgency in `knowledge/conditions.json` |
|---|---|---|
| 0 | Acne | routine |
| 1 | Atopic Dermatitis | routine |
| 2 | Psoriasis | routine |
| 3 | Rosacea | routine |
| 4 | Urticaria | prompt — anaphylaxis warning attached |
| 5 | Fungal Infections | routine |
| 6 | Basal Cell Carcinoma | prompt |
| 7 | Squamous Cell Carcinoma | urgent |
| 8 | Melanoma | urgent |

Indices 6–8 are skin cancers, so their knowledge entries carry raised
urgency and explicitly state that an automated image result is not a
diagnosis — plenty of benign lesions look concerning and only biopsy can
tell.

⚠️ Confirm EfficientNetB0 is what produced your training features. If it
was MobileNetV2 (also 1280-dim), change `feature_extractor` to
`mobilenet_v2` — a wrong extractor yields confident nonsense.

**`brain_model.h5` — loads and runs.** Verified from the file: Keras 3
`Sequential`, VGG16 backbone → GlobalAveragePooling → `Dense(128)` →
`Dense(64)` → `Dense(4, softmax)`, `categorical_crossentropy`, input
`224×224×3`. `"preprocessing": "vgg16"` applies BGR + ImageNet mean
subtraction, which is what a VGG16 transfer-learning model needs — not 0–1
scaling.

Class order was supplied by the project owner and is **deliberately not
alphabetical**, so don't "correct" it to match `flow_from_directory`:

| Index | Class |
|---|---|
| 0 | No Tumor |
| 1 | Glioma |
| 2 | Pituitary |
| 3 | Meningioma |

Note: `brain-tumor-detection-using-vgg16.ipynb` in the parent folder trains
a **2-class** model (`Dense(2)`, classes `['No Tumor','Tumor']`). That is a
different model from this 4-class file — don't use it to infer labels here.

**`pneumonia_model.h5` — loads and runs. Binary, not softmax.** Verified
from the file: VGG16 backbone → Flatten → `Dense(128)` →
`Dense(1, **sigmoid**)`, `binary_crossentropy`.

That single output needed a dedicated code path. A softmax model gives one
probability per class and you take the argmax; a sigmoid model gives *one*
number that is P(class 1). Running argmax over a one-element vector returns
index 0 every time, so without special handling this model would have
reported "Normal" for **every** chest X-ray, at whatever confidence the
network produced. `"output": "binary_sigmoid"` in `config/models_config.json`
selects the right path, and `_predict_keras()` raises a specific error if a
single-output model is ever configured as softmax (or vice versa) rather
than failing silently.

Class order follows `{'NORMAL': 0, 'PNEUMONIA': 1}`, confirmed from the
owner's training notebook output. `binary_threshold` (default 0.5) is
configurable.

#### A Keras version incompatibility you may hit again

Both of these files were saved with Keras 3.5/3.8 and fail to deserialize
under the installed Keras 3.12 — a nested `Functional` backbone inside a
`Sequential` raises *'Layer "dense" expects 1 input(s), but it received 2
input tensors'*. The weights are fine; only the graph description can't be
replayed.

`models/model_loader.py::_rebuild_and_load_weights()` handles this: it
reads the architecture description that *is* readable, rebuilds the model
(identifying the backbone from its layer names via `_BACKBONE_SIGNATURES`),
and loads the weights into it. Verified byte-identical to the file
afterwards. It only runs after a normal load fails, and logs when it does.

**`caugh.pt` — not registered.** This is a PyTorch audio model. The
registry supports Keras and scikit-learn only, and an audio model must
never receive an image, so it is deliberately left out. Wiring it up needs
a separate loader and an audio upload route.

The pickle was saved with **scikit-learn 1.6.1**; `requirements.txt` pins
that version to avoid unpickling across a version mismatch.

If a specific model needs custom Keras layers/objects to load, add a
branch in `models/model_loader.py::_load_one()` keyed on `bundle.id`.

Your Keras/h5 models are classifiers — input an image, output a label +
confidence. They do not contain retrievable "knowledge," and there's no
mechanism (here or anywhere) that extracts embeddings from a trained
model's weights into FAISS. The only connection between the two: a
model's predicted label is used as the **search query** into the RAG
knowledge base (`rag/documents/`), which you populate separately with
text you write or curate. See `services/rag_service.py` and
`routes/chat_routes.py` for exactly where that handoff happens.

## 5. About the Sravana integration

This project's spec calls for a "Sravana API" as the generative-response
provider. I searched for an official, documented API by that exact name
and couldn't find one — it may be a misremembering of **Sarvam AI** (a real
Indic-language LLM platform), an internal/unreleased product, or a typo.

Per the spec's own instruction not to invent API details, `SravanaProvider`
in `services/llm_service.py` is a **best-effort placeholder**: it POSTs a
generic JSON payload (`{"model", "system", "prompt"}`) to `SRAVANA_API_URL`
with a bearer token from `SRAVANA_API_KEY`, and expects a `{"text": ...}`
or `{"response": ...}` reply. **This has not been tested against a real
endpoint.**

To use it for real:
1. Get the official Sravana (or Sarvam AI, if that's what was meant) API
   docs.
2. Edit only `SravanaProvider.generate()` in `services/llm_service.py` to
   match the real request/response schema.
3. Set `LLM_PROVIDER=sravana`, `SRAVANA_API_URL`, `SRAVANA_API_KEY`,
   `SRAVANA_MODEL` in `.env`.

Until then, `LLM_PROVIDER=mock` (the default) exercises the full pipeline
with clearly-labeled placeholder text. `AnthropicProvider` and
`OpenAIProvider` are also implemented as ready-to-use alternatives if you'd
rather not wait on Sravana access.

## 6. RAG

Add `.txt`/`.md` documents under `rag/documents/<category>/`, then build
the index:

```bash
python -m rag.build_index
```

A few starter documents already exist so retrieval isn't empty out of the
box. RAG failures (missing index, missing `faiss`/`sentence-transformers`)
degrade gracefully — the chat pipeline still returns a full response
without retrieved context rather than crashing.

## 7. YouTube

Set `YOUTUBE_API_KEY` in `.env` to get real results; leave it blank for a
clearly-labeled mock video list. The key is read **server-side only** and
never reaches the browser. The LLM is never allowed to invent a URL —
`youtube/youtube_service.py` is the only place video IDs/URLs are produced,
always from actual Data API responses.

### The quota, and why queries are filtered

A YouTube Data API project gets **10,000 quota units per day**, and
`search.list` costs **100 units per call** — so 100 searches a day for the
whole app. Two things protect that budget:

- **Disk cache** (`.cache/youtube_search.json`, TTL `YOUTUBE_CACHE_TTL_HOURS`,
  default 7 days) keyed on query + language. Repeated or overlapping
  analyses cost nothing and it survives restarts.
- **`YOUTUBE_MAX_QUERIES`** (default 2) caps searches per analysis.

Quota exhaustion is detected explicitly and logged as such, so it doesn't
vanish into a generic error mid-demo. Delete `.cache/` to force refresh.

`youtube/query_generator.py` also refuses to spend a call on a query that
won't return anything useful. Two failures found during testing shaped it:

- The internal placeholder question *"Please explain this medical image
  analysis."* was being fed in, producing the search **`explain explained`**
  — which returned comedy clips and anime shorts next to the real result.
  Only text the user actually typed is used now.
- Each key word of a question became its **own** query, so one question
  fired several 100-unit calls for meaningless one-word searches. A
  question now collapses into a single query.

On top of that, placeholder class labels (`class_5`) and filler-only
questions ("what does this result mean") generate no query at all.

## 8. Firebase

Set `FIREBASE_PROJECT_ID` / `FIREBASE_CLIENT_EMAIL` / `FIREBASE_PRIVATE_KEY`
for real auth and storage; leave them **blank** for a local JSON-file mock
(`uploads/_mock_db.json`) so you can develop without credentials. Never put
placeholder text in `FIREBASE_PRIVATE_KEY` — see the warning in section 2.

With credentials configured, accounts and chats live in Firestore:

```
users/{userId}                                  email, password_hash, preferred_language, created_at
users/{userId}/conversations/{conversationId}   title, created_at, updated_at, message_count
users/{userId}/conversations/{id}/messages/{id} role, content, metadata, timestamp
```

Passwords are hashed with Werkzeug's scrypt before they are written; the
plaintext is never stored or logged. Login reads the user back out of
Firestore and compares the hash.

### Two things that broke this in practice

**`limit_to_last()` cannot be streamed.** `get_messages()` used
`.order_by(...).limit_to_last(n).stream()`, and Firestore rejects that
combination outright: *"Query results for queries that include
limit_to_last() constraints cannot be streamed. Use Query.get() instead."*
It raised on **every** attempt to load a conversation, so with real
credentials configured, signup would succeed and write to Firestore while
the chat itself appeared broken. Now uses `.get()`.

**`message_count` is maintained, not counted.** The sidebar shows a count
per chat. Counting the messages sub-collection at list time costs a query
per conversation on the app's most frequent call, so the count lives on
the conversation document and `append_message()` bumps it with
`firestore.Increment(1)`.

Also fixed: `where("email", "==", ...)` positional filters (deprecated,
warned on every lookup) now use `FieldFilter`.

### Document size

Firestore rejects any document over 1 MiB. A stored analysis is normally
5–10 KB, but a long OCR'd report carries its full extracted text.
`_fit_document()` trims before writing rather than letting the write fail
and lose the turn: raw OCR text first, then per-model alternatives, and as
a last resort everything except what a follow-up question needs (the
condition key). `tests/test_conversations.py` covers all three stages.

### Tests never touch the live database

`tests/conftest.py` sets `FORCE_LOCAL_STORAGE` for the whole suite. Without
it, running the tests against a configured project would create accounts
and conversations in your real Firestore. `FORCE_LOCAL_STORAGE=true` in
`.env` does the same thing manually, which is also useful offline.

### Security rules

The app connects with a **service account**, which bypasses Firestore
security rules entirely — so rules do not protect this server, but they do
control what anything else (a browser, another app) can read. If your
database was created in test mode, its rules are open and the `users`
collection, password hashes included, is world-readable. Since only this
server needs access, lock it down in the Firebase console:

```
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    match /{document=**} { allow read, write: if false; }
  }
}
```

The Admin SDK still works; everything else is denied.

## 9. API response format

Every API endpoint returns:

```json
{ "success": true, "...": "..." }
```
or
```json
{ "success": false, "error": { "code": "SOME_CODE", "message": "Human readable." } }
```

## 10. Testing

```bash
pytest tests/
```

Covers: dummy model loading/prediction structure, input routing (text /
report / image / unsupported), report text structuring, RAG retrieval
(including the missing-index case), YouTube query generation + mock search,
and Flask page/health/error-envelope smoke tests.

## 11. Security

- No secrets hardcoded — everything routes through `config/config.py`.
- Passwords hashed with Werkzeug (mock mode) or handled by Firebase Auth.
- Uploads validated by extension and size before processing.
- API keys are server-side only; never exposed to browser JS.
- `.env` is git-ignored.

## 12. Medical disclaimer

Sahayak is an educational, AI-assisted tool. It does not provide medical
diagnoses, does not prescribe treatment, and is not a substitute for
professional medical care. Model predictions are described as "AI-assisted
findings," never as confirmed diagnoses. Users experiencing urgent symptoms
are advised to seek professional care regardless of what the app reports.
