import { state, $, modelName } from "./config.js";

let visNetwork = null;

function scoreColor(s) {
  if (s >= 0.75) return { bar: "from-brand-500 to-brand-600", text: "text-brand-700", bg: "bg-brand-50", ring: "ring-brand-200" };
  if (s >= 0.55) return { bar: "from-brand-400 to-brand-500", text: "text-brand-600", bg: "bg-brand-50", ring: "ring-brand-100" };
  if (s >= 0.40) return { bar: "from-emerald-300 to-brand-400", text: "text-slate-600", bg: "bg-slate-50", ring: "ring-slate-200" };
  return { bar: "from-slate-300 to-slate-400", text: "text-slate-500", bg: "bg-slate-50", ring: "ring-slate-200" };
}

function sentenceBadge(index, selected, extraCls = "") {
  const cls = selected ? "bg-brand-600 text-white" : "bg-slate-100 text-slate-500";
  return `<span class="shrink-0 ${extraCls} inline-grid place-items-center h-7 w-9 rounded-md text-[12px] font-mono font-semibold ${cls}">S${index + 1}</span>`;
}

function scoreBadge(score) {
  const c = scoreColor(score);
  return `<span class="shrink-0 mt-0.5 tnum font-mono text-[11.5px] font-semibold px-2 py-1 rounded-md ${c.bg} ${c.text} ring-1 ${c.ring}" title="Skor confidence">${score.toFixed(2)}</span>`;
}

function renderDokumen() {
  const { sentences, selected, scores, title } = state.result;
  const selSet = new Set(selected);

  $('[data-panel="dokumen"]').innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 mb-5">
      <div>
        <h3 class="text-[15px] font-bold text-slate-900">${title}</h3>
        <p class="text-[12.5px] text-slate-500 mt-0.5">${sentences.length} kalimat &middot; ${selected.length} terpilih sebagai ringkasan</p>
      </div>
      <div class="flex items-center gap-4 text-[11.5px]">
        <span class="inline-flex items-center gap-1.5 text-slate-600"><span class="h-3 w-3 rounded-sm bg-brand-100 border-l-2 border-brand-500"></span> Terpilih</span>
        <span class="inline-flex items-center gap-1.5 text-slate-600"><span class="h-3 w-3 rounded-sm bg-white border border-slate-200"></span> Tidak terpilih</span>
      </div>
    </div>
    <div class="space-y-2.5">
      ${sentences.map((sen, i) => {
        const sel = selSet.has(i);
        return `
        <div class="sentence-row group flex items-start gap-3 rounded-xl border p-3.5 ${sel
          ? "bg-brand-50/70 border-brand-200 border-l-[5px] border-l-brand-500 shadow-sm"
          : "bg-white border-slate-200 border-l-[5px] border-l-transparent hover:border-slate-300"}">
          ${sentenceBadge(i, sel, "mt-0.5")}
          <p class="flex-1 text-[14px] leading-relaxed ${sel ? "text-slate-900" : "text-slate-600"}">${sen}</p>
          ${scoreBadge(scores[i])}
        </div>`;
      }).join("")}
    </div>`;
}

function renderRougeCards(rouge, name) {
  const items = [
    { k: "r1", label: "ROUGE-1", sub: "unigram overlap" },
    { k: "r2", label: "ROUGE-2", sub: "bigram overlap" },
    { k: "rl", label: "ROUGE-L", sub: "longest subsequence" },
  ];
  return `
    <div class="grid grid-cols-3 gap-3">
      ${items.map((it) => `
        <div class="rounded-xl border border-slate-200 bg-gradient-to-b from-brand-50/60 to-white px-3 py-4 text-center">
          <div class="tnum font-mono text-[30px] sm:text-[34px] font-extrabold text-brand-700 leading-none">${rouge[it.k].toFixed(2)}</div>
          <div class="text-[12px] font-semibold text-slate-700 mt-2">${it.label}</div>
          <div class="text-[10.5px] text-slate-400 mt-0.5">${it.sub}</div>
        </div>`).join("")}
    </div>
    <p class="text-[11px] text-slate-400 mt-2 text-center">Skor F1 terhadap reference summary &middot; model <span class="font-semibold text-slate-500">${name}</span></p>`;
}

function renderRougeWarning() {
  return `
    <div class="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3.5 flex items-start gap-3">
      <svg class="shrink-0 mt-0.5" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#d97706" stroke-width="2" stroke-linecap="round"><path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>
      <p class="text-[13px] text-amber-800 leading-relaxed">ROUGE tidak tersedia untuk custom text &mdash; tidak ada <span class="font-semibold">reference summary</span> sebagai pembanding.</p>
    </div>`;
}

function renderSummary() {
  const { summary, reference, rouge } = state.result;
  const name = modelName();

  $('[data-panel="summary"]').innerHTML = `
    <div class="grid grid-cols-1 xl:grid-cols-2 gap-5 mb-6">
      <div class="rounded-xl border border-brand-200 bg-brand-50/40 overflow-hidden">
        <div class="px-4 py-2.5 bg-brand-100/70 border-b border-brand-200 flex items-center justify-between">
          <span class="text-[12.5px] font-semibold text-brand-800 flex items-center gap-2">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#047857" stroke-width="2" stroke-linecap="round"><path d="M20 6 9 17l-5-5"/></svg>
            Hasil Model
          </span>
          <span class="text-[11px] font-mono text-brand-700 bg-white/70 rounded px-1.5 py-0.5">${name} &middot; K=${state.k}</span>
        </div>
        <p class="p-4 text-[14px] leading-relaxed text-slate-800">${summary || '<span class="text-slate-400">&mdash;</span>'}</p>
      </div>
      <div class="rounded-xl border border-slate-200 bg-slate-50/60 overflow-hidden">
        <div class="px-4 py-2.5 bg-slate-100 border-b border-slate-200 flex items-center justify-between">
          <span class="text-[12.5px] font-semibold text-slate-700 flex items-center gap-2">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="2" stroke-linecap="round"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>
            Reference Summary
          </span>
          <span class="text-[11px] font-mono text-slate-400">${reference ? "dataset" : "n/a"}</span>
        </div>
        <p class="p-4 text-[14px] leading-relaxed text-slate-600">${reference || '<span class="text-slate-400">Tidak tersedia untuk custom text.</span>'}</p>
      </div>
    </div>
    <div>
      <h4 class="text-[12px] font-semibold text-slate-700 mb-3 flex items-center gap-2">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round"><path d="M3 3v18h18"/><path d="m7 14 3-3 3 3 5-6"/></svg>
        Evaluasi ROUGE
      </h4>
      ${rouge ? renderRougeCards(rouge, name) : renderRougeWarning()}
    </div>`;
}

function renderGraf() {
  if (visNetwork) { visNetwork.destroy(); visNetwork = null; }
  $('[data-panel="graf"]').innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
      <div>
        <h3 class="text-[15px] font-bold text-slate-900">Graf Kalimat</h3>
        <p class="text-[12.5px] text-slate-500 mt-0.5">Node = kalimat &middot; tebal edge = tingkat similarity &middot; arahkan kursor untuk melihat teks</p>
      </div>
      <div class="flex items-center gap-4 text-[11.5px]">
        <span class="inline-flex items-center gap-1.5 text-slate-600"><span class="h-3 w-3 rounded-full bg-brand-500"></span> Terpilih</span>
        <span class="inline-flex items-center gap-1.5 text-slate-600"><span class="h-3 w-3 rounded-full bg-slate-300"></span> Tidak terpilih</span>
      </div>
    </div>
    <div id="graph-canvas" class="w-full h-[460px] rounded-xl border border-slate-200 bg-slate-50/40"></div>`;
}

function buildGraphNodes(sentences, scores, selSet) {
  return sentences.map((sen, i) => {
    const sel = selSet.has(i);
    return {
      id: i,
      label: `S${i + 1}`,
      title: `S${i + 1} · skor ${scores[i].toFixed(2)}\n${sen}`,
      shape: "circle",
      size: sel ? 26 : 20,
      color: {
        background: sel ? "#10b981" : "#e2e8f0",
        border: sel ? "#047857" : "#cbd5e1",
        highlight: { background: sel ? "#059669" : "#cbd5e1", border: sel ? "#065f46" : "#94a3b8" },
      },
      font: { color: sel ? "#ffffff" : "#475569", size: 14, face: "JetBrains Mono", strokeWidth: 0 },
      borderWidth: sel ? 3 : 1.5,
    };
  });
}

function buildGraphEdges(simMatrix, n, selSet) {
  const edges = [];
  const threshold = 0.3;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const s = simMatrix[i][j];
      if (s < threshold) continue;
      edges.push({
        from: i,
        to: j,
        value: s,
        title: `S${i + 1} ↔ S${j + 1}\nsimilarity: ${s.toFixed(3)}`,
        width: 1 + (s - threshold) * 8,
        color: { color: selSet.has(i) && selSet.has(j) ? "#34d399" : "#cbd5e1", highlight: "#059669", hover: "#059669", opacity: 0.9 },
        smooth: { type: "continuous" },
      });
    }
  }
  return edges;
}

function buildGraph() {
  const { sentences, scores, selected, sim_matrix } = state.result;
  const el = $("#graph-canvas");
  if (!el || !sim_matrix) return;
  if (visNetwork) { visNetwork.destroy(); visNetwork = null; }

  const selSet = new Set(selected);
  const nodes = buildGraphNodes(sentences, scores, selSet);
  const edges = buildGraphEdges(sim_matrix, sentences.length, selSet);

  visNetwork = new vis.Network(el, { nodes, edges }, {
    physics: {
      enabled: true,
      solver: "forceAtlas2Based",
      forceAtlas2Based: { gravitationalConstant: -100, centralGravity: 0.008, springLength: 170, springConstant: 0.04, avoidOverlap: 0.7 },
      stabilization: { iterations: 220 },
    },
    interaction: { hover: true, tooltipDelay: 80, zoomView: true, dragView: true, zoomSpeed: 0.5 },
    nodes: { shadow: { enabled: true, size: 6, x: 0, y: 2, color: "rgba(2,6,23,0.10)" } },
    edges: { selectionWidth: 1.5 },
  });
  visNetwork.on("zoom", () => {
    const scale = visNetwork.getScale();
    if (scale < 0.5) visNetwork.moveTo({ scale: 0.5 });
    else if (scale > 3) visNetwork.moveTo({ scale: 3 });
  });
  visNetwork.once("stabilizationIterationsDone", () => {
    visNetwork?.setOptions({ physics: { enabled: false } });
    visNetwork?.fit({ animation: { duration: 400 } });
  });
}

function renderSkor() {
  const { scores, selected } = state.result;
  const selSet = new Set(selected);
  const ranked = scores.map((s, i) => ({ i, s })).sort((a, b) => b.s - a.s);
  const maxScore = ranked.length ? ranked[0].s : 1;

  $('[data-panel="skor"]').innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 mb-5">
      <div>
        <h3 class="text-[15px] font-bold text-slate-900">Skor Kalimat</h3>
        <p class="text-[12.5px] text-slate-500 mt-0.5">Diurutkan dari skor tertinggi &middot; &#9733; menandai kalimat terpilih</p>
      </div>
      <span class="text-[11.5px] font-mono text-slate-400">${ranked.length} kalimat</span>
    </div>
    <div class="space-y-2">
      ${ranked.map((row, rank) => {
        const sel = selSet.has(row.i);
        const c = scoreColor(row.s);
        const pct = Math.round((row.s / Math.max(maxScore, 0.001)) * 100);
        return `
        <div class="flex items-center gap-3 rounded-lg px-3 py-2.5 ${sel ? "bg-brand-50/70 ring-1 ring-brand-200" : "bg-white hover:bg-slate-50"}">
          <span class="shrink-0 w-5 text-center text-[12px] font-mono ${sel ? "text-brand-600" : "text-slate-300"}">${sel ? "&#9733;" : rank + 1}</span>
          ${sentenceBadge(row.i, sel)}
          <div class="flex-1 min-w-0">
            <div class="h-3 w-full rounded-full bg-slate-100 overflow-hidden">
              <div class="h-full rounded-full bg-gradient-to-r ${c.bar}" style="width:${pct}%"></div>
            </div>
          </div>
          <span class="shrink-0 tnum font-mono text-[13px] font-bold ${sel ? "text-brand-700" : "text-slate-500"} w-12 text-right">${row.s.toFixed(2)}</span>
        </div>`;
      }).join("")}
    </div>`;
}

export function renderAll() {
  renderDokumen();
  renderSummary();
  renderGraf();
  renderSkor();
}

export function renderActivePanel() {
  if (state.activeTab === "graf") {
    if (visNetwork) visNetwork.fit();
    else buildGraph();
  }
}

export function fitGraph() {
  if (visNetwork) visNetwork.fit();
}
