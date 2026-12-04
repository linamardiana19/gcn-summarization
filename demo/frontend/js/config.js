export const API_BASE = "";

export const TABS = [
  { id: "dokumen", label: "Dokumen", icon: '<path d="M4 5h16M4 10h10M4 15h16M4 20h7"/>' },
  { id: "summary", label: "Summary", icon: '<path d="M7 8h10M7 12h10M7 16h6"/><rect x="3" y="4" width="18" height="16" rx="2"/>' },
  { id: "graf",    label: "Graf",    icon: '<circle cx="6" cy="6" r="2.4"/><circle cx="18" cy="7" r="2.4"/><circle cx="9" cy="18" r="2.4"/><path d="M7.7 7.4 8 16M8 7 16 7M16.2 9 10.4 16.6"/>' },
  { id: "skor",    label: "Skor Kalimat", icon: '<path d="M4 19V5M9 19V9M14 19v-7M19 19v-11"/>' },
];

export const DATASET_OPTIONS = [
  { id: "xlsum",    label: "XL-Sum" },
  { id: "liputan6", label: "Liputan6" },
  { id: "custom",   label: "Custom Text" },
];

export const MODEL_OPTIONS = [
  { id: "gcn",   label: "SBERT+GCN", tag: "Best" },
  { id: "sbert", label: "SBERT only", tag: "Ablation" },
];

export const state = {
  dataset: "xlsum",
  articleIdx: 0,
  model: "gcn",
  k: 2,
  activeTab: "dokumen",
  result: null,
  samples: {},
  customText: "",
};

export const $ = (s) => document.querySelector(s);
export const $$ = (s) => [...document.querySelectorAll(s)];

export function currentArticle() {
  if (state.dataset === "custom") return null;
  const articles = state.samples[state.dataset] || [];
  return articles[state.articleIdx] || null;
}

export function modelName() {
  return state.model === "gcn" ? "SBERT+GCN" : "SBERT only";
}
