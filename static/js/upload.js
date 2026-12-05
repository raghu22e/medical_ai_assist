/**
 * Attachment handling.
 *
 * The user is asked exactly one question about an upload: is it a medical
 * image, or a medical report? That distinction picks between two entirely
 * different pipelines (classifiers vs OCR) and cannot be inferred
 * reliably, so it is worth asking.
 *
 * Which KIND of medical image it is - eye, skin, brain or chest - is deliberately
 * NOT asked. The server identifies that itself from the image
 * (services/modality_detector.py) and routes it to the matching model.
 *
 * Exposes window.SahayakUpload for chat.js.
 */
(function () {
  const t = (key, params) => window.SahayakT.t(key, params);
  const fileInput = document.getElementById("file-input");
  const panel = document.getElementById("attachment-panel");
  const thumb = document.getElementById("attachment-thumb");
  const nameEl = document.getElementById("attachment-name");
  const removeBtn = document.getElementById("attachment-remove");
  const modeButtons = Array.from(document.querySelectorAll(".mode-choice"));
  const reportModeBtn = document.getElementById("mode-report");
  const modalityNote = document.getElementById("modality-note");

  if (!fileInput) return;

  const MAX_BYTES = 15 * 1024 * 1024;
  const ALLOWED = ["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"];

  let mode = null; // "image" | "report"
  // ocr.available starts as null meaning "not known yet", NOT "unavailable" -
  // blocking on the unloaded default would reject report uploads during the
  // first moment after page load. The server re-checks anyway.
  let capabilities = { modalities: [], ocr: { available: null, hint: "" } };

  function setMode(next) {
    mode = next;
    modeButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === next)));
    if (modalityNote) modalityNote.hidden = next !== "image";
  }

  function clear() {
    fileInput.value = "";
    panel.hidden = true;
    thumb.src = "";
    nameEl.textContent = "";
    setMode(null);
  }

  window.SahayakUpload = {
    getSelectedFile: () => fileInput.files[0] || null,
    getMode: () => mode,
    getThumbUrl: () => thumb.src || null,
    clear,

    /**
     * Returns null when the attachment is ready to send, or a message
     * explaining what is still missing.
     */
    validate() {
      if (!fileInput.files[0]) return null;
      if (!mode) return t("attachment.choose_type");
      // Only block when we positively know OCR is unavailable.
      if (mode === "report" && capabilities.ocr.available === false) {
        return capabilities.ocr.hint || t("attachment.ocr_unavailable");
      }
      return null;
    },
  };

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) return;

    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED.includes(ext)) {
      window.SahayakNotify(t("attachment.bad_type"));
      clear();
      return;
    }
    if (file.size > MAX_BYTES) {
      window.SahayakNotify(t("attachment.too_large"));
      clear();
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      thumb.src = e.target.result;
      nameEl.textContent = file.name;
      panel.hidden = false;
      setMode(null);
    };
    reader.onerror = () => {
      window.SahayakNotify(t("attachment.unreadable"));
      clear();
    };
    reader.readAsDataURL(file);
  });

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  removeBtn.addEventListener("click", clear);

  /**
   * Fetch what the server can currently do, so report upload can be
   * disabled up front when no OCR engine is installed.
   */
  async function loadCapabilities() {
    try {
      const res = await fetch("/api/models", { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      if (!data.success) return;

      capabilities = { modalities: data.modalities || [], ocr: data.ocr || capabilities.ocr };

      if (!capabilities.ocr.available && reportModeBtn) {
        reportModeBtn.disabled = true;
        reportModeBtn.title = capabilities.ocr.hint || t("attachment.ocr_unavailable");
      }

      // Cached as well as dispatched, so a listener that registers after
      // this resolves can still pick the payload up.
      window.SahayakCapabilities = data;
      document.dispatchEvent(new CustomEvent("sahayak:capabilities", { detail: data }));
    } catch (err) {
      // The server re-validates everything; a failure here is not fatal.
    }
  }

  loadCapabilities();
})();
