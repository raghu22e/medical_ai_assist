(function () {
  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str || "";
    return div.innerHTML;
  }

  window.SahayakYoutube = {
    renderVideoGrid(videos) {
      if (!videos || videos.length === 0) return "";
      const cards = videos
        .map((v) => {
          // An <img> with an empty src renders as a broken-image icon, so
          // fall back to a plain coloured block instead.
          const thumb = v.thumbnail
            ? `<img src="${escapeHtml(v.thumbnail)}" alt="" loading="lazy" />`
            : `<span class="video-thumb-placeholder" aria-hidden="true"></span>`;
          return `
            <a class="video-card" href="${escapeHtml(v.url)}" target="_blank" rel="noopener noreferrer">
              ${thumb}
              <span class="video-title">${escapeHtml(v.title)}</span>
              ${v.channel ? `<span class="video-channel">${escapeHtml(v.channel)}</span>` : ""}
            </a>`;
        })
        .join("");
      return `<div class="video-grid">${cards}</div>`;
    },
  };
})();
