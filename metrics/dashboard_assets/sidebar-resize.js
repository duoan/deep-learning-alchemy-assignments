const widthPreference = "dl-alchemy.trackio.sidebar-width";
const minimumWidth = 240;
const keyboardStep = 16;

export function mountSidebarResize(sidebar) {
  const handle = document.createElement("div");
  handle.className = "sidebar-resize-handle";
  handle.tabIndex = 0;
  handle.title = "Drag to resize sidebar";
  handle.setAttribute("role", "separator");
  handle.setAttribute("aria-label", "Sidebar width");
  handle.setAttribute("aria-orientation", "vertical");

  function applyWidth(width) {
    sidebar.style.setProperty("--trackio-sidebar-width", `${Math.max(minimumWidth, width)}px`);
  }

  try {
    const saved = Number(localStorage.getItem(widthPreference));
    if (Number.isFinite(saved) && saved >= minimumWidth) applyWidth(saved);
  } catch {
    // Resizing still works when browser storage is disabled.
  }

  function getBounds() {
    const max = Math.floor(parseFloat(getComputedStyle(sidebar).maxWidth));
    return { min: Math.min(minimumWidth, max), max };
  }

  function resize(width) {
    const { min, max } = getBounds();
    const next = Math.min(max, Math.max(min, Math.round(width)));
    applyWidth(next);
    return next;
  }

  function saveWidth(width) {
    try {
      localStorage.setItem(widthPreference, String(Math.max(minimumWidth, width)));
    } catch {
      // The in-page width still applies.
    }
  }

  let drag = null;
  handle.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    handle.focus({ preventScroll: true });
    handle.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, initialWidth: sidebar.getBoundingClientRect().width, width: null };
    sidebar.dataset.resizing = "true";
  });
  handle.addEventListener("pointermove", (event) => {
    if (drag && handle.hasPointerCapture(event.pointerId) && !sidebar.classList.contains("collapsed")) {
      drag.width = resize(drag.initialWidth + event.clientX - drag.x);
    }
  });
  handle.addEventListener("lostpointercapture", () => {
    if (drag?.width != null) saveWidth(drag.width);
    drag = null;
    delete sidebar.dataset.resizing;
  });
  handle.addEventListener("keydown", (event) => {
    const { min, max } = getBounds();
    const preferred = parseFloat(sidebar.style.getPropertyValue("--trackio-sidebar-width"));
    const width = Number.isFinite(preferred)
      ? Math.min(preferred, max)
      : sidebar.getBoundingClientRect().width;
    const targets = { ArrowLeft: width - keyboardStep, ArrowRight: width + keyboardStep, Home: min, End: max };
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    saveWidth(resize(targets[event.key]));
  });

  const observer = new ResizeObserver(() => {
    if (sidebar.classList.contains("collapsed")) return;
    const { min, max } = getBounds();
    const width = Math.round(sidebar.getBoundingClientRect().width);
    handle.setAttribute("aria-valuemin", min);
    handle.setAttribute("aria-valuemax", max);
    handle.setAttribute("aria-valuenow", Math.min(max, Math.max(min, width)));
  });
  sidebar.append(handle);
  observer.observe(sidebar);
  observer.observe(sidebar.parentElement);
  return () => {
    observer.disconnect();
    handle.remove();
  };
}
