Multilingual Multimodal Medical AI Assistant

A Flask-based medical AI assistant that accepts text questions, medical
report images, and medical scan images (X-ray/MRI/CT), routes each to the
right pipeline, grounds its answer with RAG, generates a dynamic explanation
via a pluggable LLM provider, and surfaces real YouTube educational videos —
all in the user's preferred language (English, Telugu, or Tamil).

**This is an AI-assisted educational tool, not a diagnostic device.** It
never presents a model prediction as a confirmed diagnosis, never invents
medications/dosages, and always includes guidance on seeking professional
care.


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
