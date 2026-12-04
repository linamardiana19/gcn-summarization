from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SelectionResult:
    selected_indices: list[int]
    summary: str


def _get_trigrams(sentence: str) -> set[tuple[str, ...]]:
    words = sentence.lower().split()
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def select_sentences(
    sentences: list[str],
    scores: torch.Tensor,
    k: int = 3,
) -> SelectionResult:
    ranked = scores.argsort(descending=True).tolist()

    selected: list[int] = []
    used_trigrams: set[tuple[str, ...]] = set()

    for idx in ranked:
        if len(selected) >= k:
            break

        trigrams = _get_trigrams(sentences[idx])
        if trigrams & used_trigrams:
            continue

        selected.append(idx)
        used_trigrams.update(trigrams)

    selected.sort()
    summary = " ".join(sentences[i] for i in selected)

    return SelectionResult(selected_indices=selected, summary=summary)


def select_sentences_mmr(
    sentences: list[str],
    scores: torch.Tensor,
    embeddings: torch.Tensor,
    k: int = 3,
    lambda_: float = 0.7,
) -> SelectionResult:
    n = len(sentences)
    if n == 0:
        return SelectionResult(selected_indices=[], summary="")

    relevance = scores.float()
    r_min, r_max = relevance.min(), relevance.max()
    if r_max > r_min:
        relevance = (relevance - r_min) / (r_max - r_min)

    norm = F.normalize(embeddings.float(), p=2, dim=1)
    sim_matrix = norm @ norm.t()

    selected: list[int] = []
    candidates = set(range(n))

    for _ in range(min(k, n)):
        best_idx = -1
        best_mmr = float("-inf")

        for idx in candidates:
            rel = relevance[idx].item()
            if selected:
                max_sim = max(sim_matrix[idx, s].item() for s in selected)
            else:
                max_sim = 0.0
            mmr = lambda_ * rel - (1 - lambda_) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx

        if best_idx == -1:
            break
        selected.append(best_idx)
        candidates.remove(best_idx)

    selected.sort()
    summary = " ".join(sentences[i] for i in selected)
    return SelectionResult(selected_indices=selected, summary=summary)


# ============================================================
# Faktor 4a: filter panjang + filter redundansi (cosine SBERT)
# Mengikuti https://aclanthology.org/K17-1045.pdf
#
# 1. Urutkan kalimat berdasarkan skor model.
# 2. Pass 1: ambil kalimat yang lolos filter panjang (min_words..max_words)
#    dan filter redundansi (cosine <= max_sim terhadap kalimat terpilih).
# 3. Pass 2 (fallback): jika masih < k, isi dari kalimat skor tertinggi berikutnya.
# 4. Urutkan sesuai posisi asli.
#
# Nonaktifkan filter: min_words<=0 / max_words<=0 / max_sim>=1.0
# `embeddings` harus embedding SBERT saja (tanpa dimensi positional encoding).
# ============================================================

import numpy as np
from dataclasses import field

@dataclass
class FilteredSelectionResult(SelectionResult):
    n_fallback: int = 0                      # jumlah kalimat yang diambil lewat fallback
    skipped_length: list[int] = field(default_factory=list)
    skipped_redundant: list[int] = field(default_factory=list)


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):            # torch.Tensor
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _trigrams(sentence: str) -> set[tuple[str, ...]]:
    words = sentence.lower().split()
    return {tuple(words[i: i + 3]) for i in range(len(words) - 2)}


def word_count(sentence: str) -> int:
    return len(sentence.split())


def length_ok(sentence: str, min_words: int, max_words: int) -> bool:
    n = word_count(sentence)
    if min_words > 0 and n < min_words:
        return False
    if max_words > 0 and n > max_words:
        return False
    return True


def select_sentences_filtered(
    sentences: list[str],
    scores,
    embeddings,
    k: int = 2,
    min_words: int = 8,
    max_words: int = 55,
    max_sim: float = 0.5,
    trigram_block: bool = False,
    fallback: bool = True,
) -> FilteredSelectionResult:
    """
    sentences  : list kalimat dokumen
    scores     : skor model per kalimat [N] (tensor / array)
    embeddings : embedding SBERT per kalimat [N, d] — HANYA SBERT,
                 jangan sertakan dimensi positional encoding
    """
    n = len(sentences)
    if n == 0:
        return FilteredSelectionResult([], "")

    scores = _to_numpy(scores).reshape(-1)
    ranked = np.argsort(-scores, kind="stable").tolist()

    use_sim = max_sim < 1.0
    if use_sim:
        emb = _to_numpy(embeddings)
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.clip(norm, 1e-12, None)

    selected: list[int] = []
    used_trigrams: set[tuple[str, ...]] = set()
    skipped_length: list[int] = []
    skipped_redundant: list[int] = []

    # ---------------- pass 1: dengan filter ----------------
    for idx in ranked:
        if len(selected) >= k:
            break

        if not length_ok(sentences[idx], min_words, max_words):
            skipped_length.append(idx)
            continue

        if use_sim and selected:
            sim = float(np.max(emb[selected] @ emb[idx]))
            if sim > max_sim:
                skipped_redundant.append(idx)
                continue

        if trigram_block:
            tri = _trigrams(sentences[idx])
            if tri & used_trigrams:
                skipped_redundant.append(idx)
                continue
            used_trigrams.update(tri)

        selected.append(idx)

    # ---------------- pass 2: fallback ----------------
    n_fallback = 0
    if fallback and len(selected) < min(k, n):
        for idx in ranked:
            if len(selected) >= k:
                break
            if idx in selected:
                continue
            selected.append(idx)
            n_fallback += 1

    selected.sort()
    summary = " ".join(sentences[i] for i in selected)

    return FilteredSelectionResult(
        selected_indices=selected,
        summary=summary,
        n_fallback=n_fallback,
        skipped_length=skipped_length,
        skipped_redundant=skipped_redundant,
    )
