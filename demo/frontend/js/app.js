import { DATASET_OPTIONS, MODEL_OPTIONS, state, $, currentArticle } from "./config.js";
import { fetchSamples, postSummarize } from "./api.js";
import {
  buildRadioGroup, buildTabs, switchTab, updateKSlider, updateCharCount,
  showLoading, hideLoading, showResults, showPlaceholder, flashTextarea,
} from "./ui.js";
import { renderAll, renderActivePanel, fitGraph } from "./render.js";

function populateSamples() {
  if (state.dataset === "custom") return;
  const articles = state.samples[state.dataset] || [];
  const sel = $("#sample-select");
  sel.innerHTML = articles.map((a, i) => `<option value="${i}">${a.title || a.id}</option>`).join("");
  state.articleIdx = 0;
  sel.value = "0";
  fillTextareaFromArticle();
}

function fillTextareaFromArticle() {
  const art = currentArticle();
  if (!art) return;
  $("#doc-text").value = art.sentences.join(" ");
  updateCharCount();
}

async function onDatasetChange() {
  const isCustom = state.dataset === "custom";
  $("#sample-wrap").style.display = isCustom ? "none" : "";
  const ta = $("#doc-text");
  if (isCustom) {
    ta.value = state.customText;
    ta.readOnly = false;
    ta.classList.remove("opacity-60", "cursor-not-allowed");
    ta.placeholder = "Tempel atau ketik teks berita di sini. Pisahkan kalimat dengan tanda titik.";
    updateCharCount();
  } else {
    ta.readOnly = true;
    ta.classList.add("opacity-60", "cursor-not-allowed");
    await fetchSamples(state.dataset);
    populateSamples();
  }
}

let busy = false;

async function runSummarize() {
  if (busy) return;

  const text = $("#doc-text").value.trim();
  if (!text || text.length < 20) {
    flashTextarea();
    return;
  }

  busy = true;
  const timer = showLoading();

  try {
    const article = currentArticle();
    const reference = article?.summary ?? null;
    const result = await postSummarize(text, state.model, state.k, reference);

    state.result = {
      sentences: result.sentences,
      scores: result.scores,
      selected: result.selected_indices,
      summary: result.summary,
      reference,
      rouge: result.rouge || null,
      sim_matrix: result.sim_matrix,
      title: article ? article.title : "Teks Kustom",
    };

    renderAll();
    hideLoading(timer);
    showResults();
    renderActivePanel();
  } catch (e) {
    hideLoading(timer);
    showPlaceholder();
    alert("Error: " + e.message);
  }
  busy = false;
}

function onTabSwitch(id) {
  switchTab(id);
  if (state.result) renderActivePanel();
}

function onRandomArticle() {
  const articles = state.samples[state.dataset] || [];
  if (!articles.length) return;
  state.articleIdx = Math.floor(Math.random() * articles.length);
  $("#sample-select").value = state.articleIdx;
  fillTextareaFromArticle();

  const btn = $("#random-btn");
  btn.style.transform = "rotate(360deg)";
  btn.style.transition = "transform .5s ease";
  setTimeout(() => { btn.style.transform = ""; btn.style.transition = ""; }, 520);
}

async function init() {
  buildRadioGroup("#dataset-group", "dataset", DATASET_OPTIONS, state.dataset, (val) => {
    if (state.dataset === "custom") state.customText = $("#doc-text").value;
    state.dataset = val;
    onDatasetChange();
  });
  buildRadioGroup("#model-group", "model", MODEL_OPTIONS, state.model, (val) => {
    state.model = val;
  });
  buildTabs(onTabSwitch);
  updateKSlider();

  $("#doc-text").readOnly = true;
  $("#doc-text").classList.add("opacity-60", "cursor-not-allowed");
  await fetchSamples("xlsum");
  populateSamples();

  $("#sample-select").addEventListener("change", (e) => {
    state.articleIdx = +e.target.value;
    fillTextareaFromArticle();
  });
  $("#random-btn").addEventListener("click", onRandomArticle);
  $("#doc-text").addEventListener("input", updateCharCount);
  $("#k-slider").addEventListener("input", updateKSlider);
  $("#run-btn").addEventListener("click", runSummarize);
  window.addEventListener("resize", () => { if (state.activeTab === "graf") fitGraph(); });
}

document.addEventListener("DOMContentLoaded", init);
