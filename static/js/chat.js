/**
 * Conversation + result rendering.
 *
 * The result card deliberately keeps three numbers separate and never
 * combines them: a model's confidence on THIS image, whether the model was
 * even applicable to this image, and whether several models agreed. None of
 * them is an accuracy figure, and none of them is a diagnosis.
 */
(function () {
  const messagesEl = document.getElementById("messages");
  const chatScroll = document.getElementById("chat-scroll");
  const composer = document.getElementById("composer");
  const input = document.getElementById("message-input");
  const sendBtn = document.getElementById("send-btn");
  const conversationList = document.getElementById("conversation-list");
  const modelStatusEl = document.getElementById("model-status");
  const languageSwitch = document.getElementById("language-switch");
  const newChatBtn = document.getElementById("new-chat-btn");
  const welcomeCard = document.getElementById("welcome-card");

  const LOW_CONFIDENCE = 0.55;

  // Shorthand for the translation helper defined in static/js/i18n.js.
  const t = (key, params) => window.SahayakT.t(key, params);

  // The conversation every request belongs to. null means "the server
  // should start a new one", which is what a fresh page or the New
  // conversation button leaves it as.
  let currentConversationId = null;

  function esc(str) {
    const div = document.createElement("div");
    div.textContent = str === null || str === undefined ? "" : String(str);
    return div.innerHTML;
  }

  function pct(value) {
    return value === null || value === undefined ? null : Math.round(value * 1000) / 10;
  }

  /**
   * Minimal, safe formatter for text produced by services/explainer.py and
   * services/followup_service.py. Escapes FIRST, then re-introduces only
   * **bold**, "- " bullets and paragraph breaks - so no server text can
   * ever inject markup.
   */
  function richText(text) {
    if (!text) return "";
    return esc(text)
      .split(/\n\s*\n/)
      .map(renderBlock)
      .join("");
  }

  /**
   * A block may mix a lead-in sentence with a bullet list, e.g.
   *   Things that make it more likely:
   *   - Duration of diabetes
   * so prose runs and bullet runs are emitted separately rather than
   * requiring the whole block to be one or the other.
   */
  function renderBlock(block) {
    const out = [];
    let prose = [];
    let bullets = [];

    const flushProse = () => {
      if (prose.length) out.push(`<p>${bold(prose.join("<br>"))}</p>`);
      prose = [];
    };
    const flushBullets = () => {
      if (bullets.length) out.push(`<ul>${bullets.map((b) => `<li>${bold(b)}</li>`).join("")}</ul>`);
      bullets = [];
    };

    block.split("\n").forEach((line) => {
      if (!line.trim()) return;
      if (/^\s*-\s+/.test(line)) {
        flushProse();
        bullets.push(line.replace(/^\s*-\s+/, ""));
      } else {
        flushBullets();
        prose.push(line);
      }
    });

    flushProse();
    flushBullets();
    return out.join("");
  }

  function bold(text) {
    return text.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function scrollToBottom() {
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  /** Small toast-free notifier so upload.js doesn't need to call alert(). */
  window.SahayakNotify = function (message) {
    appendAssistantNotice(message);
  };

  // -------------------------------------------------------------------
  // Message shells
  // -------------------------------------------------------------------

  function hideWelcome() {
    if (welcomeCard) welcomeCard.style.display = "none";
  }

  function appendUserMessage(text, fileDataUrl, fileName, tags) {
    hideWelcome();
    const row = document.createElement("div");
    row.className = "msg-row role-user";
    const thumb = fileDataUrl
      ? `<img class="uploaded-thumb" src="${fileDataUrl}" alt="${esc(fileName || "uploaded file")}" />`
      : "";
    const tagHtml = (tags || []).length
      ? `<div class="user-tags">${tags.map((t) => `<span class="user-tag">${esc(t)}</span>`).join("")}</div>`
      : "";
    row.innerHTML = `<div class="bubble">${thumb}${tagHtml}${text ? esc(text) : ""}</div>`;
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  function appendLoadingBubble() {
    const row = document.createElement("div");
    row.className = "msg-row role-assistant";
    row.id = "loading-bubble";
    row.innerHTML =
      '<div class="bubble"><div class="loading-dots"><span></span><span></span><span></span></div></div>';
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  function removeLoadingBubble() {
    const loading = document.getElementById("loading-bubble");
    if (loading) loading.remove();
  }

  function appendAssistantNotice(message, kind) {
    hideWelcome();
    removeLoadingBubble();
    const row = document.createElement("div");
    row.className = "msg-row role-assistant";
    row.innerHTML = `<div class="bubble"><div class="notice notice-${kind || "muted"}">${esc(message)}</div></div>`;
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  // -------------------------------------------------------------------
  // Image result rendering
  // -------------------------------------------------------------------

  const STATUS_KEYS = {
    applicable: "pill.applicable",
    experimental: "pill.experimental",
    unavailable: "pill.unavailable",
  };

  function renderConfidenceCell(result) {
    if (!result.success || result.confidence === null || result.confidence === undefined) {
      return '<span class="conf-na">—</span>';
    }
    const value = pct(result.confidence);
    let fillClass = "";
    if (result.status !== "applicable") fillClass = "experimental";
    else if (result.confidence < LOW_CONFIDENCE) fillClass = "low";
    return `<div class="conf-wrap">
      <div class="conf-bar"><div class="conf-fill ${fillClass}" style="width:${value}%"></div></div>
      <span class="conf-value">${value}%</span>
    </div>`;
  }

  function renderPredictionCell(result) {
    if (!result.success) {
      return `<span class="conf-na">${esc(result.message || t("detection.did_not_run"))}</span>`;
    }
    const isPlaceholder = /^class_\d+$/.test(result.predicted_class || "");
    if (isPlaceholder) {
      return `<span class="prediction-label unverified" title="This model's class names have not been filled in. See config/skin_classes.json.">${esc(
        result.predicted_class
      )} (${t("detection.unnamed_class")})</span>`;
    }
    const cls = result.labels_verified ? "" : " unverified";
    const title = result.labels_verified
      ? ""
      : ' title="Class labels for this model have not been verified against its training data."';
    return `<span class="prediction-label${cls}"${title}>${esc(result.predicted_class)}</span>`;
  }

  function renderModelsTable(results) {
    if (!results || !results.length) return "";
    let rank = 0;
    const rows = results
      .map((r) => {
        const ranked = r.success && r.status === "applicable";
        if (ranked) rank += 1;
        const badge = ranked
          ? `<span class="rank-badge${rank === 1 ? " top" : ""}">${rank}</span>`
          : '<span class="rank-badge">–</span>';
        return `<tr class="${r.success ? "" : "is-unavailable"}">
          <td>${badge}</td>
          <td>
            <div class="model-cell-name">${esc(r.model_name)}</div>
            <div class="model-cell-modality">${esc(r.modality)}</div>
          </td>
          <td>${renderPredictionCell(r)}</td>
          <td>${renderConfidenceCell(r)}</td>
          <td><span class="pill pill-${esc(r.status)}">${esc(STATUS_KEYS[r.status] ? t(STATUS_KEYS[r.status]) : r.status)}</span></td>
        </tr>`;
      })
      .join("");

    return `<div class="result-section">
      <div class="result-section-title">${t("section.model_results")}</div>
      <table class="models-table">
        <thead><tr><th>${t("table.rank")}</th><th>${t("table.model")}</th><th>${t("table.prediction")}</th><th>${t("table.confidence")}</th><th>${t("table.applicability")}</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
  }

  function renderAgreement(analysis) {
    const results = analysis.results || [];
    const applicable = results.filter((r) => r.status === "applicable" && r.success);
    if (!applicable.length) return "";

    const confidences = applicable
      .map((r) => r.confidence)
      .filter((c) => c !== null && c !== undefined);
    const distinct = new Set(applicable.map((r) => r.predicted_class));
    const highest = confidences.length ? Math.max(...confidences) : null;
    const average = confidences.length
      ? confidences.reduce((a, b) => a + b, 0) / confidences.length
      : null;

    const metrics = [
      { value: applicable.length, label: t("metric.models_run") },
      { value: distinct.size, label: t("metric.distinct") },
      { value: highest === null ? "—" : `${pct(highest)}%`, label: t("metric.highest") },
    ];
    // An average across a single model is just that model's number again.
    if (applicable.length > 1 && average !== null) {
      metrics.push({ value: `${pct(average)}%`, label: t("metric.average") });
    }

    const disagreement =
      applicable.length > 1 && distinct.size > 1
        ? `<div class="notice notice-warn"><span>${esc(t("notice.models_disagree"))}</span></div>`
        : "";

    return `<div class="result-section">
      <div class="result-section-title">${t("section.agreement")}</div>
      ${disagreement}
      <div class="metric-grid">
        ${metrics
          .map(
            (m) =>
              `<div class="metric"><div class="metric-value">${esc(m.value)}</div><div class="metric-label">${esc(
                m.label
              )}</div></div>`
          )
          .join("")}
      </div>
    </div>`;
  }

  /**
   * How the app decided what kind of image this is. Shown prominently
   * because the user no longer tells it - they are entitled to see the
   * reasoning and to catch it being wrong.
   */
  function renderDetection(analysis) {
    const detection = analysis.detection;
    if (!detection) return "";

    const known = detection.modality && detection.modality !== "unknown";
    const label = known
      ? analysis.selected_modality_label || detection.modality
      : t("detection.not_identified");
    const confidence = pct(detection.confidence);

    const evidence = (detection.evidence || [])
      .map((e) => `<li>${esc(e)}</li>`)
      .join("");

    const runnerUp =
      detection.ambiguous && detection.runner_up
        ? `<div class="detection-alt">${esc(
            t("detection.close_second", {
              modality: detection.runner_up.replace("_image", "").replace("_", " "),
              confidence: pct(detection.runner_up_confidence),
            })
          )}</div>`
        : "";

    return `<div class="result-section detection-block">
      <div class="result-section-title">${t("section.identification")}</div>
      <div class="detection-head">
        <span class="detection-icon ${known ? "ok" : "unknown"}" aria-hidden="true"></span>
        <div>
          <div class="detection-label">${esc(label)}</div>
          <div class="detection-meta">
            ${known ? t("detection.identified", { confidence }) : t("detection.none_applicable")}
            · ${t("detection.method")}: ${esc(detection.method || "heuristics")}
          </div>
        </div>
      </div>
      ${runnerUp}
      ${evidence ? `<details class="detection-why"><summary>${t("detection.why")}</summary><ul>${evidence}</ul></details>` : ""}
    </div>`;
  }

  /** The grounded narrative: what was found, what it means, why, what next. */
  function renderNarrative(narrative) {
    if (!narrative) return "";
    const parts = [];

    if (narrative.what_it_means) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.what_means")}</div>${richText(
          narrative.what_it_means
        )}</div>`
      );
    }
    if (narrative.why_it_happens) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.why_happens")}</div>${richText(
          narrative.why_it_happens
        )}</div>`
      );
    }

    const explained = narrative.explained_values || [];
    if (explained.length) {
      const blocks = explained
        .map((v) => {
          const causes = (v.common_causes || []).map((c) => `<li>${esc(c)}</li>`).join("");
          return `<div class="value-explain">
            <div class="value-explain-head">
              <span class="value-explain-name">${esc(v.test_name)}</span>
              <span class="flag-${esc(v.flag)}">${esc(v.flag)}</span>
            </div>
            <p>${esc(v.what_it_measures)}</p>
            ${v.what_this_direction_means ? `<p>${esc(v.what_this_direction_means)}</p>` : ""}
            ${causes ? `<div class="value-explain-sub">Commonly associated with:</div><ul>${causes}</ul>` : ""}
          </div>`;
        })
        .join("");
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.about_values")}</div>${blocks}</div>`
      );
    }

    if (narrative.risk_factors && narrative.risk_factors.length) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.risk_factors")}</div>${renderList(
          narrative.risk_factors
        )}</div>`
      );
    }
    if (narrative.common_symptoms && narrative.common_symptoms.length) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.symptoms")}</div>${renderList(
          narrative.common_symptoms
        )}</div>`
      );
    }
    if (narrative.questions_for_clinician && narrative.questions_for_clinician.length) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.questions")}</div>${renderList(
          narrative.questions_for_clinician
        )}</div>`
      );
    }

    return parts.join("");
  }

  /** Clickable prompts so the follow-up capability is discoverable. */
  function renderFollowupChips(data) {
    const analysis = data.analysis || {};
    const narrative = analysis.narrative;
    if (!narrative || !narrative.knowledge_available) return "";

    const questions =
      data.input_type === "report_image"
        ? [t("chip.what_caused"), t("chip.is_serious"), t("chip.what_do")]
        : [t("chip.what_caused"), t("chip.is_serious"), t("chip.symptoms"), t("chip.what_do")];

    const chips = questions
      .map((q) => `<button type="button" class="followup-chip" data-question="${esc(q)}">${esc(q)}</button>`)
      .join("");
    return `<div class="result-section"><div class="result-section-title">${t("section.ask_about")}</div>
      <div class="followup-chips">${chips}</div></div>`;
  }

  function renderImageNotices(analysis) {
    const parts = [];

    if (analysis.emergency) {
      parts.push(
        `<div class="notice notice-danger"><span>${esc(analysis.emergency.message)}</span></div>`
      );
    }

    if (analysis.modality_known === false && analysis.detection) {
      parts.push(
        `<div class="notice notice-warn"><span>${esc(t("notice.unidentified"))}</span></div>`
      );
    }

    if (analysis.any_model_ran === false) {
      parts.push(
        `<div class="notice notice-danger"><span>${esc(t("notice.no_model_ran"))}</span></div>`
      );
    }

    const results = analysis.results || [];
    const applicable = results.filter((r) => r.status === "applicable" && r.success);
    const lowOnly =
      applicable.length > 0 && applicable.every((r) => (r.confidence || 0) < LOW_CONFIDENCE);
    if (lowOnly) {
      parts.push(
        `<div class="notice notice-warn"><span>${esc(t("notice.low_confidence"))}</span></div>`
      );
    }

    const unnamed = applicable.some((r) => /^class_\d+$/.test(r.predicted_class || ""));
    if (unnamed) {
      parts.push(
        `<div class="notice notice-warn"><span>${esc(t("notice.unnamed_classes"))}</span></div>`
      );
    }

    // Quality warnings arrive as translation keys (see image_service.py).
    (analysis.quality_warnings || []).forEach((key) => {
      parts.push(`<div class="notice notice-muted"><span>${esc(t(key))}</span></div>`);
    });

    if (analysis.routing_confident === false && analysis.routing_note) {
      parts.push(`<div class="notice notice-muted"><span>${esc(analysis.routing_note)}</span></div>`);
    }

    return parts.length ? `<div class="result-section">${parts.join("")}</div>` : "";
  }

  // -------------------------------------------------------------------
  // Report result rendering
  // -------------------------------------------------------------------

  function renderFindingsTable(findings) {
    if (!findings || !findings.length) return "";
    const rows = findings
      .map(
        (f) => `<tr>
          <td>${esc(f.test_name)}</td>
          <td>${esc(f.value)} ${esc(f.unit || "")}</td>
          <td>${esc(f.reference_range || "—")}</td>
          <td class="flag-${esc(f.flag)}">${esc(f.flag)}</td>
        </tr>`
      )
      .join("");
    return `<div class="result-section">
      <div class="result-section-title">${t("section.values_found")}</div>
      <table class="findings-table">
        <thead><tr><th>${t("table.test")}</th><th>${t("table.value")}</th><th>${t("table.range")}</th><th>${t("table.flag")}</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
  }

  function renderReportNotices(analysis) {
    const parts = [
      `<div class="notice notice-info"><span>${esc(t("notice.no_report_model"))}</span></div>`,
    ];
    if (analysis.extraction_confidence === "low") {
      parts.push(
        `<div class="notice notice-warn"><span>${esc(t("notice.no_values"))}</span></div>`
      );
    }
    if (analysis.note) {
      parts.push(`<div class="notice notice-muted"><span>${esc(analysis.note)}</span></div>`);
    }
    return `<div class="result-section">${parts.join("")}</div>`;
  }

  function renderExtractedText(text) {
    if (!text || !text.trim()) return "";
    return `<div class="result-section">
      <details class="raw-text">
        <summary>${t("section.raw_text")}</summary>
        <pre class="extracted-text">${esc(text)}</pre>
      </details>
    </div>`;
  }

  // -------------------------------------------------------------------
  // Card assembly
  // -------------------------------------------------------------------

  function renderHeader(data) {
    const analysis = data.analysis || {};
    let eyebrow = t("result.eyebrow.response");
    let title = t("result.title.general");
    let sub = "";

    if (data.input_type === "medical_image") {
      eyebrow = t("result.eyebrow.prototype");
      title = analysis.selected_modality_label || t("result.title.image");
      sub = t("result.sub.research");
    } else if (data.input_type === "report_image") {
      eyebrow = t("result.eyebrow.document");
      title = t("result.title.report");
      sub = t("result.sub.textonly");
    } else if (data.input_type === "unsupported") {
      eyebrow = t("result.eyebrow.failed");
      title = t("result.title.unsupported");
    }

    return `<div class="result-header">
      <div class="eyebrow">${esc(eyebrow)}</div>
      <h3>${esc(title)}</h3>
      ${sub ? `<div class="sub">${esc(sub)}</div>` : ""}
    </div>`;
  }

  function renderList(items) {
    if (!items || !items.length) return "";
    return `<ul>${items.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>`;
  }

  function renderResultCard(data) {
    const analysis = data.analysis || {};
    const narrative = analysis.narrative;

    // A follow-up answer is a plain prose reply, not a full analysis card.
    if (analysis.followup) {
      return `<div class="bubble result-card">
        <div class="result-header">
          <div class="eyebrow">${esc(t("result.eyebrow.answering"))} ${esc(analysis.followup.subject)}</div>
          <h3>${esc(analysis.followup.heading)}</h3>
        </div>
        <div class="result-section">${richText(analysis.followup.body)}</div>
        <div class="care-note">${esc(
          data.when_to_seek_professional_care ? data.when_to_seek_professional_care.join(" ") : ""
        )}</div>
      </div>`;
    }

    const parts = [renderHeader(data)];

    if (data.input_type === "medical_image") {
      parts.push(renderImageNotices(analysis));
      parts.push(renderDetection(analysis));
      if (data.summary) {
        parts.push(
          `<div class="result-section"><div class="result-section-title">${t("section.what_found")}</div><p>${esc(
            data.summary
          )}</p></div>`
        );
      }
      parts.push(renderModelsTable(analysis.results));
      parts.push(renderAgreement(analysis));
    } else if (data.input_type === "report_image") {
      parts.push(renderReportNotices(analysis));
      if (data.summary) {
        parts.push(
          `<div class="result-section"><div class="result-section-title">${t("section.what_found")}</div><p>${esc(
            data.summary
          )}</p></div>`
        );
      }
      parts.push(renderFindingsTable(analysis.findings));
      parts.push(renderExtractedText(data.extracted_text));
    } else if (data.summary) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.summary")}</div><p>${esc(
          data.summary
        )}</p></div>`
      );
    }

    if (narrative) {
      parts.push(renderNarrative(narrative));
    } else if (data.explanation) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.explanation")}</div><p>${esc(
          data.explanation
        )}</p></div>`
      );
    }

    if (data.precautions && data.precautions.length) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${
          narrative ? t("section.what_to_do") : t("section.precautions")
        }</div>${renderList(data.precautions)}</div>`
      );
    }

    parts.push(renderFollowupChips(data));
    if (data.youtube && data.youtube.length && window.SahayakYoutube) {
      parts.push(
        `<div class="result-section"><div class="result-section-title">${t("section.videos")}</div>${window.SahayakYoutube.renderVideoGrid(
          data.youtube
        )}</div>`
      );
    }
    if (data.when_to_seek_professional_care && data.when_to_seek_professional_care.length) {
      parts.push(
        `<div class="care-note"><strong>${esc(t("notice.care_prefix"))}</strong> ${esc(
          data.when_to_seek_professional_care.join(" ")
        )}</div>`
      );
    }

    return `<div class="bubble result-card">${parts.filter(Boolean).join("")}</div>`;
  }

  function appendAssistantResult(data) {
    hideWelcome();
    removeLoadingBubble();
    const row = document.createElement("div");
    row.className = "msg-row role-assistant";
    row.innerHTML = renderResultCard(data);
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  // -------------------------------------------------------------------
  // Submit
  // -------------------------------------------------------------------

  async function sendMessage(e) {
    e.preventDefault();
    const text = input.value.trim();
    const upload = window.SahayakUpload;
    const file = upload ? upload.getSelectedFile() : null;

    if (!text && !file) return;

    if (file && upload) {
      const problem = upload.validate();
      if (problem) {
        appendAssistantNotice(problem, "warn");
        return;
      }
    }

    const mode = file && upload ? upload.getMode() : null;
    const thumbUrl = file && upload ? upload.getThumbUrl() : null;

    const tags = [];
    if (mode === "image") tags.push("Medical image");
    if (mode === "report") tags.push("Medical report");

    appendUserMessage(text, thumbUrl, file ? file.name : null, tags);
    input.value = "";
    input.style.height = "auto";
    sendBtn.disabled = true;
    appendLoadingBubble();

    const formData = new FormData();
    if (text) formData.append("message", text);
    if (file) formData.append("file", file);
    // No image_subtype is sent: the server identifies the modality itself.
    if (mode) formData.append("analysis_mode", mode);
    // Absent on the first message of a chat - the server creates the
    // conversation then and returns its id below.
    if (currentConversationId) formData.append("conversation_id", currentConversationId);

    if (upload) upload.clear();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        credentials: "same-origin",
        body: formData,
      });

      if (res.status === 401) {
        appendAssistantNotice(t("error.session_expired"), "warn");
        setTimeout(() => (window.location.href = "/login"), 1400);
        return;
      }

      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.success) {
        appendAssistantNotice(
          (data.error && data.error.message) || t("error.server"),
          "danger"
        );
        return;
      }
      if (data.conversation_id) currentConversationId = data.conversation_id;
      appendAssistantResult(data);
      loadConversations();
    } catch (err) {
      appendAssistantNotice(
        t("error.unreachable"),
        "danger"
      );
    } finally {
      sendBtn.disabled = false;
      removeLoadingBubble();
    }
  }

  composer.addEventListener("submit", sendMessage);

  // Clicking a suggested follow-up sends it as if the user had typed it.
  messagesEl.addEventListener("click", (e) => {
    const chip = e.target.closest(".followup-chip");
    if (!chip) return;
    input.value = chip.dataset.question || chip.textContent;
    composer.requestSubmit();
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      composer.requestSubmit();
    }
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 140) + "px";
  });

  newChatBtn.addEventListener("click", startNewConversation);

  // -------------------------------------------------------------------
  // Sidebar
  // -------------------------------------------------------------------

  function renderModelStatus(payload) {
    const models = payload.models || {};
    const ids = Object.keys(models);
    if (!ids.length) {
      modelStatusEl.innerHTML = `<div class="history-empty">${esc(t("status.no_models"))}</div>`;
      return;
    }

    const rows = ids.map((id) => {
      const m = models[id];
      let why = "";
      if (!m.loaded) why = m.enabled ? t("status.missing") : t("status.off");
      return `<div class="model-status-row" title="${esc(m.load_error || m.description || "")}">
        <span class="status-dot ${m.loaded ? "on" : "off"}"></span>
        <span>${esc(m.label || id)}</span>
        ${why ? `<span class="why">${esc(why)}</span>` : ""}
      </div>`;
    });

    const detection = payload.detection || {};
    const method = detection.clip ? "CLIP + image analysis" : "image analysis";
    rows.push(`<div class="model-status-row" title="${esc(
      detection.reason || "Identifies eye / skin / brain automatically"
    )}">
      <span class="status-dot on"></span>
      <span>${esc(t("status.auto_detect"))} (${esc(detection.clip ? "CLIP" : "basic")})</span>
    </div>`);

    const ocr = payload.ocr || {};
    rows.push(`<div class="model-status-row" title="${esc(ocr.hint || "")}">
      <span class="status-dot ${ocr.available ? "on" : "off"}"></span>
      <span>${esc(t("status.report_text"))} (${esc(ocr.engine || "ocr")})</span>
      ${ocr.available ? "" : `<span class="why">${esc(t("status.off"))}</span>`}
    </div>`);

    const youtube = payload.youtube || {};
    rows.push(`<div class="model-status-row" title="${esc(
      youtube.configured ? "YouTube Data API key configured" : "Set YOUTUBE_API_KEY in .env"
    )}">
      <span class="status-dot ${youtube.configured ? "on" : "off"}"></span>
      <span>${esc(t("status.video_search"))}</span>
      ${youtube.configured ? "" : `<span class="why">${esc(t("status.mock"))}</span>`}
    </div>`);

    modelStatusEl.innerHTML = rows.join("");
  }

  document.addEventListener("sahayak:capabilities", (e) => renderModelStatus(e.detail));
  if (window.SahayakCapabilities) renderModelStatus(window.SahayakCapabilities);

  // -------------------------------------------------------------------
  // Conversations
  // -------------------------------------------------------------------

  async function loadConversations() {
    try {
      const res = await fetch("/api/conversations", { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      const items = data.conversations || [];

      if (!items.length) {
        conversationList.innerHTML = `<div class="history-empty">${esc(t("nav.chats_empty"))}</div>`;
        return;
      }

      conversationList.innerHTML = items
        .map(
          (c) => `<div class="conversation-item${
            c.id === currentConversationId ? " active" : ""
          }" data-id="${esc(c.id)}">
            <button type="button" class="conversation-open" title="${esc(c.title)}">${esc(
            c.title
          )}</button>
            <button type="button" class="conversation-delete" title="${esc(t("nav.delete_chat"))}" aria-label="Delete ${esc(
              c.title
            )}">&times;</button>
          </div>`
        )
        .join("");
    } catch (err) {
      // The sidebar is a convenience; a failure must not disrupt chat.
    }
  }

  /**
   * Rebuild the response shape renderResultCard expects from a stored
   * message, so reopening a chat shows the full result cards again rather
   * than a wall of bare summary text.
   */
  function storedMessageToResponse(message) {
    const meta = message.metadata || {};
    return {
      input_type: meta.input_type || "text",
      analysis: meta.analysis || {},
      summary: message.content || "",
      explanation: meta.explanation || "",
      precautions: meta.precautions || [],
      when_to_seek_professional_care: meta.when_to_seek_professional_care || [],
      youtube: meta.youtube || [],
      extracted_text: meta.extracted_text || null,
    };
  }

  function renderStoredMessages(messages) {
    messagesEl.innerHTML = "";
    if (!messages.length) {
      if (welcomeCard) welcomeCard.style.display = "";
      return;
    }
    hideWelcome();

    messages.forEach((m) => {
      const row = document.createElement("div");
      if (m.role === "user") {
        row.className = "msg-row role-user";
        row.innerHTML = `<div class="bubble">${esc(m.content)}</div>`;
      } else {
        row.className = "msg-row role-assistant";
        row.innerHTML = renderResultCard(storedMessageToResponse(m));
      }
      messagesEl.appendChild(row);
    });
    scrollToBottom();
  }

  async function openConversation(conversationId) {
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}/messages`, {
        credentials: "same-origin",
      });
      if (!res.ok) {
        appendAssistantNotice(t("error.chat_open"), "warn");
        return;
      }
      const data = await res.json();
      currentConversationId = conversationId;
      renderStoredMessages(data.messages || []);
      loadConversations();
    } catch (err) {
      appendAssistantNotice(t("error.unreachable"), "danger");
    }
  }

  async function deleteConversation(conversationId) {
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`, {
        method: "DELETE",
        credentials: "same-origin",
      });
      if (!res.ok) return;
      if (conversationId === currentConversationId) {
        startNewConversation();
      }
      loadConversations();
    } catch (err) {
      appendAssistantNotice(t("error.chat_delete"), "warn");
    }
  }

  function startNewConversation() {
    // Left null on purpose: the server creates the conversation when the
    // first message actually arrives, so clicking "New conversation"
    // repeatedly doesn't litter the sidebar with empty chats.
    currentConversationId = null;
    messagesEl.innerHTML = "";
    input.value = "";
    input.style.height = "auto";
    if (welcomeCard) welcomeCard.style.display = "";
    if (window.SahayakUpload) window.SahayakUpload.clear();
    loadConversations();
  }

  conversationList.addEventListener("click", (e) => {
    const item = e.target.closest(".conversation-item");
    if (!item) return;
    const id = item.dataset.id;
    if (e.target.closest(".conversation-delete")) {
      deleteConversation(id);
      return;
    }
    if (id !== currentConversationId) openConversation(id);
  });

  async function loadProfileLanguage() {
    try {
      const res = await fetch("/api/user/profile", { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      if (data.user && data.user.preferred_language) {
        languageSwitch.value = data.user.preferred_language;
      }
    } catch (err) {
      // Default selection is fine if this fails.
    }
  }

  /**
   * Redraw every message already on screen.
   *
   * Switching language has to change what is ALREADY displayed, not just
   * what comes next - a chat left half in English and half in Tamil is
   * worse than either. Since assistant turns are rebuilt from stored
   * metadata anyway, reopening the current conversation is the simplest
   * correct way to do it.
   */
  function rerenderCurrentView() {
    if (currentConversationId) {
      openConversation(currentConversationId);
    } else {
      loadConversations();
    }
    if (window.SahayakCapabilities) renderModelStatus(window.SahayakCapabilities);
  }

  window.SahayakT.onChange(rerenderCurrentView);

  languageSwitch.addEventListener("change", async () => {
    const chosen = languageSwitch.value;
    try {
      const res = await fetch("/api/user/profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ preferred_language: chosen }),
      });
      if (!res.ok) throw new Error("save failed");
      // Fetch the new strings and redraw; onChange above handles the
      // already-rendered messages.
      await window.SahayakT.setLanguage(chosen);
    } catch (err) {
      appendAssistantNotice(t("error.language_save"), "warn");
    }
  });

  /**
   * Reopen whichever chat was most recently active, so a page refresh
   * lands you back where you were rather than in an empty window.
   */
  async function restoreLastConversation() {
    try {
      const res = await fetch("/api/conversations", { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      const items = data.conversations || [];
      if (items.length) {
        await openConversation(items[0].id);
      } else {
        loadConversations();
      }
    } catch (err) {
      loadConversations();
    }
  }

  restoreLastConversation();
})();
