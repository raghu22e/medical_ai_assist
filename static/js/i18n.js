/**
 * Interface translation on the client.
 *
 * The initial strings are rendered into the page by the server, so the
 * first paint is already in the right language. This module handles what
 * happens afterwards: switching language without a reload, which has to
 * update BOTH the static chrome and every message already on screen.
 *
 * Medical content - condition names and the knowledge-base explanations -
 * is not translated; see services/i18n_service.py for why.
 */
(function () {
  let strings = window.SahayakI18n || {};
  let language = window.SahayakLanguage || "English";

  /** Translate a key, substituting {placeholders}. Falls back to the key
   *  itself so a missing string is visible rather than blank. */
  function t(key, params) {
    let text = Object.prototype.hasOwnProperty.call(strings, key) ? strings[key] : key;
    if (params) {
      Object.keys(params).forEach((name) => {
        text = text.replace(new RegExp("\\{" + name + "\\}", "g"), params[name]);
      });
    }
    return text;
  }

  /** Re-apply strings to the static chrome marked up with data-i18n. */
  function applyToStaticMarkup(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    scope.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      el.placeholder = t(el.dataset.i18nPlaceholder);
    });
    scope.querySelectorAll("[data-i18n-title]").forEach((el) => {
      el.title = t(el.dataset.i18nTitle);
    });
    scope.querySelectorAll("[data-i18n-aria]").forEach((el) => {
      el.setAttribute("aria-label", t(el.dataset.i18nAria));
    });
  }

  const listeners = [];

  async function setLanguage(next) {
    if (next === language) return;
    try {
      const res = await fetch("/api/i18n/" + encodeURIComponent(next), {
        credentials: "same-origin",
      });
      if (!res.ok) return false;
      const data = await res.json();
      if (!data.success) return false;

      strings = data.strings || strings;
      language = next;
      document.documentElement.lang = data.code || "en";
      applyToStaticMarkup();
      // Everything already rendered has to be redrawn, otherwise a chat
      // opened before the switch stays in the old language - which is
      // exactly the half-translated state this is meant to avoid.
      listeners.forEach((fn) => {
        try {
          fn();
        } catch (err) {
          /* one bad listener must not block the rest */
        }
      });
      return true;
    } catch (err) {
      return false;
    }
  }

  window.SahayakT = {
    t,
    get language() {
      return language;
    },
    setLanguage,
    applyToStaticMarkup,
    /** Register a callback to re-render dynamic content on a switch. */
    onChange(fn) {
      listeners.push(fn);
    },
  };
})();
