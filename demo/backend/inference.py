from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import joblib

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from summarizer.encoder import SBERTEncoder, ENCODER_CONFIGS, build_graph_hybrid
from summarizer.model import SBERTSummarizer
from summarizer.positional import make_position_encoding, make_simple_features, get_pos_dim
from summarizer.selector import select_sentences
from evaluation.rouge import compute_rouge


def _infer_pos_method(ckpt: dict) -> tuple[str, int]:
    if "pos_method" in ckpt:
        return ckpt["pos_method"], ckpt.get("pos_dim", 0)
    pos_dim = ckpt.get("pos_dim", 0)
    if pos_dim == 0:
        return "none", 0
    return "sinusoidal", pos_dim


class SummarizationEngine:
    def __init__(self):
        self.encoder = None
        self.vectorizer = None
        self.models: dict[str, SBERTSummarizer] = {}
        self.pos_methods: dict[str, str] = {}
        self.pos_dims: dict[str, int] = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self, checkpoints: dict[str, str | Path]):
        self._load_encoder()
        self._load_vectorizer()
        for name, path in checkpoints.items():
            self._load_checkpoint(name, Path(path))
        print(f"Engine ready. Models: {list(self.models.keys())}, Device: {self.device}")

    def _load_encoder(self):
        cfg = ENCODER_CONFIGS["mpnet"]
        print(f"Loading encoder: {cfg['model']}...")
        self.encoder = SBERTEncoder(model_name=cfg["model"], device=self.device)

    def _load_vectorizer(self):
        path = ROOT / "dataset" / "xlsum" / "vectorizers" / "tfidf_vectorizer.joblib"

        if path.exists():
            print("Loading TF-IDF vectorizer...")
            self.vectorizer = joblib.load(path)
        else:
            print("WARNING: TF-IDF vectorizer not found, hybrid graph will fall back to cosine-only")

    def _load_checkpoint(self, name: str, path: Path):
        if not path.exists():
            print(f"WARNING: checkpoint {path} not found, skipping {name}")
            return
        print(f"Loading model '{name}' from {path}...")
        ckpt = torch.load(path, weights_only=False, map_location=self.device)
        pos_method, pos_dim = _infer_pos_method(ckpt)
        pos_dim_eff = get_pos_dim(pos_method, pos_dim)
        model = SBERTSummarizer(
            in_dim=ckpt.get("in_dim", 256),
            hidden_dim=ckpt["hidden_dim"],
            num_layers=ckpt.get("num_layers", 2),
            residual=ckpt.get("residual", "outer"),
            scoring=ckpt.get("scoring", "linear"),
            multi_gcn=ckpt.get("multi_gcn", False),
            pos_method=pos_method,
            pos_dim=pos_dim_eff,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        self.models[name] = model
        self.pos_methods[name] = pos_method
        self.pos_dims[name] = pos_dim_eff
        best_rouge = ckpt.get("best_rouge_f1", ckpt.get("rouge2_f1", 0.0))
        print(f"  Loaded '{name}': epoch={ckpt['epoch']}, ROUGE={best_rouge:.4f}, pos={pos_method}, pos_dim={pos_dim_eff}, params={sum(p.numel() for p in model.parameters()):,}")

    def _split_sentences(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text.strip())
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _build_graph(self, embeddings: torch.Tensor, sentences: list[str]):
        emb_cpu = embeddings.cpu()
        if self.vectorizer:
            return build_graph_hybrid(
                emb_cpu, sentences, self.vectorizer, threshold="adaptive"
            )
        norm = F.normalize(emb_cpu, p=2, dim=1)
        sim = norm @ norm.t()
        n = len(sentences)
        upper_tri = sim[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)]
        t = max((upper_tri.mean() - upper_tri.std()).item(), 0.0) if upper_tri.numel() > 1 else 0.0
        src, dst = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        mask = (src != dst) & (sim > t)
        return torch.stack([src[mask], dst[mask]], dim=0), sim[mask]

    def _compute_similarity_matrix(self, embeddings: torch.Tensor) -> list[list[float]]:
        norm = F.normalize(embeddings.cpu(), p=2, dim=1)
        return (norm @ norm.t()).tolist()

    def _evaluate_rouge(self, reference: str | None, summary: str) -> dict[str, float] | None:
        if not reference:
            return None
        raw = compute_rouge(reference, summary)
        return {
            "r1": raw["rouge1"]["f1"],
            "r2": raw["rouge2"]["f1"],
            "rl": raw["rougeL"]["f1"],
        }

    def summarize(
        self, text: str, model_name: str = "gcn", k: int = 2, reference: str | None = None,
    ) -> dict:
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not loaded. Available: {list(self.models.keys())}")

        sentences = self._split_sentences(text)

        if len(sentences) < 2:
            return {
                "sentences": sentences,
                "scores": [1.0] * len(sentences),
                "selected_indices": list(range(len(sentences))),
                "summary": text,
                "rouge": None,
                "sim_matrix": [[1.0]],
            }

        with torch.no_grad():
            embeddings = self.encoder.encode(sentences).to(self.device)
            edge_index, edge_weight = self._build_graph(embeddings, sentences)
            n = len(sentences)
            pos_method = self.pos_methods.get(model_name, "none")
            pos_dim = self.pos_dims.get(model_name, 0)

            model_input = embeddings
            pos_idx = None
            if pos_method == "simple":
                pe = make_simple_features(n).to(self.device)
                model_input = torch.cat([embeddings, pe], dim=-1)
            elif pos_method == "sinusoidal":
                pe = make_position_encoding(n, pos_dim).to(self.device)
                model_input = torch.cat([embeddings, pe], dim=-1)
            elif pos_method == "learned":
                pos_idx = torch.arange(n).to(self.device)

            logits = self.models[model_name](
                model_input, edge_index.to(self.device), edge_weight.to(self.device),
                pos_idx=pos_idx,
            )
            scores = torch.sigmoid(logits).cpu().tolist()

        selection = select_sentences(sentences, torch.tensor(scores), k=k)

        return {
            "sentences": sentences,
            "scores": scores,
            "selected_indices": selection.selected_indices,
            "summary": selection.summary,
            "rouge": self._evaluate_rouge(reference, selection.summary),
            "sim_matrix": self._compute_similarity_matrix(embeddings),
        }
