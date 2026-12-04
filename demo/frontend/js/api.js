import { API_BASE, state } from "./config.js";

export async function fetchSamples(dataset) {
  if (state.samples[dataset]) return;
  try {
    const res = await fetch(`${API_BASE}/api/samples/${dataset}`);
    state.samples[dataset] = await res.json();
  } catch (e) {
    console.error("Failed to fetch samples:", e);
    state.samples[dataset] = [];
  }
}

export async function postSummarize(text, model, k, reference) {
  const res = await fetch(`${API_BASE}/api/summarize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, model, k, reference }),
  });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}
