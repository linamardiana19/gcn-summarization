import { TABS, state, $, $$ } from "./config.js";

function tabClass(active) {
  return `relative -mb-px inline-flex items-center gap-2 px-4 py-2.5 text-[13px] font-medium rounded-t-lg whitespace-nowrap transition ${
    active
      ? "text-brand-800 bg-white border border-slate-200 border-b-white"
      : "text-slate-500 hover:text-slate-700 border border-transparent"
  }`;
}

function segOption({ groupName, id, label, tag, checked }) {
  return `
  <label class="flex-1 cursor-pointer">
    <input type="radio" name="${groupName}" value="${id}" class="sr-only" ${checked ? "checked" : ""}>
    <span class="seg flex items-center justify-center gap-1.5 px-2 py-1.5 rounded-md text-[12.5px] font-medium text-slate-500 transition whitespace-nowrap">
      ${label}
      ${tag ? `<span class="seg-tag text-[9px] font-bold uppercase tracking-wide px-1.5 py-0.5 rounded">${tag}</span>` : ""}
    </span>
  </label>`;
}

function syncRadioVisual(group) {
  $$(`input[name="${group}"]`).forEach((input) => {
    const seg = input.nextElementSibling;
    const tag = seg.querySelector(".seg-tag");
    if (input.checked) {
      seg.classList.add("bg-white", "shadow-sm", "text-brand-700", "font-semibold");
      seg.classList.remove("text-slate-500");
      if (tag) {
        tag.classList.add("bg-brand-100", "text-brand-700");
        tag.classList.remove("bg-slate-200", "text-slate-500");
      }
    } else {
      seg.classList.remove("bg-white", "shadow-sm", "text-brand-700", "font-semibold");
      seg.classList.add("text-slate-500");
      if (tag) {
        tag.classList.remove("bg-brand-100", "text-brand-700");
        tag.classList.add("bg-slate-200", "text-slate-500");
      }
    }
  });
}

export function buildRadioGroup(containerId, groupName, options, selectedId, onChange) {
  $(containerId).innerHTML = options
    .map((o) => segOption({ groupName, id: o.id, label: o.label, tag: o.tag, checked: o.id === selectedId }))
    .join("");

  $$(`input[name="${groupName}"]`).forEach((r) =>
    r.addEventListener("change", (e) => {
      onChange(e.target.value);
      syncRadioVisual(groupName);
    }),
  );
  syncRadioVisual(groupName);
}

export function buildTabs(onSwitch) {
  $("#tabs").innerHTML = TABS.map(
    (t) => `
    <button data-tab="${t.id}" class="${tabClass(t.id === state.activeTab)}">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="${t.id === state.activeTab ? "#047857" : "#94a3b8"}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${t.icon}</svg>
      ${t.label}
    </button>`,
  ).join("");

  $$("#tabs [data-tab]").forEach((b) => b.addEventListener("click", () => onSwitch(b.dataset.tab)));
}

export function switchTab(id) {
  state.activeTab = id;
  $$("#tabs [data-tab]").forEach((b) => {
    const active = b.dataset.tab === id;
    b.className = tabClass(active);
    b.querySelector("svg").setAttribute("stroke", active ? "#047857" : "#94a3b8");
  });
  $$("#results .panel").forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== id));
}

export function updateKSlider() {
  const k = +$("#k-slider").value;
  state.k = k;
  $("#k-value").textContent = k;
  $("#k-slider").style.setProperty("--pct", `${((k - 1) / 4) * 100}%`);
}

export function updateCharCount() {
  $("#char-count").textContent = `${$("#doc-text").value.length} kar`;
}

const LOADING_STEPS = [
  "menghitung embedding SBERT",
  "membangun graf kalimat",
  "propagasi GCN & skoring",
  "memilih kalimat terbaik",
];

export function showLoading() {
  $("#placeholder").classList.add("hidden");
  $("#results").classList.add("hidden");
  const loading = $("#loading");
  loading.classList.remove("hidden");
  loading.classList.add("grid");

  let i = 0;
  const sub = $("#loading-sub");
  return setInterval(() => {
    i = (i + 1) % LOADING_STEPS.length;
    sub.textContent = LOADING_STEPS[i];
  }, 600);
}

export function hideLoading(timer) {
  clearInterval(timer);
  const loading = $("#loading");
  loading.classList.add("hidden");
  loading.classList.remove("grid");
}

export function showResults() {
  const el = $("#results");
  el.classList.remove("hidden");
  el.classList.add("fade-in");
  setTimeout(() => el.classList.remove("fade-in"), 400);
}

export function showPlaceholder() {
  $("#placeholder").classList.remove("hidden");
}

export function flashTextarea() {
  const ta = $("#doc-text");
  ta.classList.add("ring-2", "ring-red-400", "border-red-400");
  ta.focus();
  setTimeout(() => ta.classList.remove("ring-2", "ring-red-400", "border-red-400"), 1100);
}
