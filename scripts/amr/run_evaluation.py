
"""Evaluate AMR-GCN extractive summarization with ROUGE."""

"""
uv run python scripts/amr/run_evaluation.py \
    --dataset xlsum \
    --encoder mpnet \
    --graph_name smatch_tfully_connected \
    --checkpoint checkpoints/xlsum/amr/amr_gcn_10ep_1e-3_256_bs16_smatch_tfully_connected_Empnet_d00_Smlp_Psin16/best.pt \
    --split test \
    --top_k 2
    
"""


import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

import torch
from torch_geometric.data import Data
from tqdm import tqdm

from summarizer.encoder import ENCODER_CONFIGS
from summarizer.model import SBERTSummarizer
from summarizer.positional import (
    make_position_encoding,
    make_simple_features,
    get_pos_dim,
)
from summarizer.selector import (
    select_sentences,
    select_sentences_mmr,
)
from evaluation.rouge import compute_rouge, aggregate_rouge


# ============================================================
# UTILITIES
# ============================================================

def load_pt(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def by_id(records, name):
    result = {}

    for row in records:
        key = str(row["id"])

        if key in result:
            raise ValueError(
                f"Duplicate ID in {name}: {key}"
            )

        result[key] = row

    return result


def infer_position(ckpt):
    if "pos_method" in ckpt:
        return (
            ckpt["pos_method"],
            ckpt.get("pos_dim", 0),
        )

    dim = ckpt.get("pos_dim", 0)

    return (
        "sinusoidal" if dim else "none",
        dim,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate AMR-GCN extractive summarization"
    )

    parser.add_argument(
        "--dataset",
        choices=["xlsum", "liputan6"],
        required=True,
    )

    parser.add_argument(
        "--encoder",
        choices=list(ENCODER_CONFIGS),
        required=True,
    )

    parser.add_argument(
        "--graph_name",
        required=True,
        help="smatch_tfully_connected or smatch_tadaptive",
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to best.pt",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "dev", "test"],
        default="test",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--selection",
        choices=["topk", "mmr"],
        default="topk",
    )

    parser.add_argument(
        "--lambda_mmr",
        type=float,
        default=0.7,
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top_k must be >= 1")

    if not (0.0 <= args.lambda_mmr <= 1.0):
        parser.error(
            "--lambda_mmr must be between 0 and 1"
        )

    # ========================================================
    # LOAD CHECKPOINT
    # ========================================================

    ckpt_path = Path(args.checkpoint).expanduser()

    if not ckpt_path.is_absolute():
        ckpt_path = BASE_DIR / ckpt_path

    ckpt = load_pt(ckpt_path)

    pos_method, pos_dim = infer_position(ckpt)

    # ========================================================
    # DIRECTORIES
    # ========================================================

    encoder_dir = (
        BASE_DIR
        / "dataset"
        / args.dataset
        / ENCODER_CONFIGS[args.encoder]["sbert_subdir"]
    )

    graph_dir = (
        BASE_DIR
        / "dataset"
        / args.dataset
        / "amr"
        / "graphs"
        / args.graph_name
    )

    prep_path = (
        BASE_DIR
        / "dataset"
        / args.dataset
        / "preprocessed"
        / f"{args.split}.jsonl"
    )

    # ========================================================
    # LOAD DATA
    # ========================================================

    embeddings = by_id(
        load_pt(
            encoder_dir
            / "embeddings"
            / f"{args.split}.pt"
        ),
        "embeddings",
    )

    graphs = by_id(
        load_pt(
            graph_dir / f"{args.split}.pt"
        ),
        "AMR graphs",
    )

    texts = {}

    if not prep_path.is_file():
        raise FileNotFoundError(prep_path)

    with prep_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                texts[str(row["id"])] = row

    common_ids = (
        embeddings.keys()
        & graphs.keys()
        & texts.keys()
    )

    # ========================================================
    # DATA SUMMARY
    # ========================================================

    print("=" * 72)
    print("AMR-GCN EVALUATION")
    print("=" * 72)

    print(f"Checkpoint        : {ckpt_path}")
    print(f"Graph             : {graph_dir}")
    print(f"Split             : {args.split}")
    print(f"Embedding IDs     : {len(embeddings):,}")
    print(f"AMR graph IDs     : {len(graphs):,}")
    print(f"Preprocessed IDs  : {len(texts):,}")
    print(f"Common IDs        : {len(common_ids):,}")
    print(f"Position encoding : {pos_method} ({pos_dim})")

    if not common_ids:
        raise ValueError(
            "No common IDs across embeddings, AMR graphs and text"
        )

    if ckpt.get("multi_gcn", False):
        raise ValueError(
            "This script supports single AMR graph only"
        )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    model = SBERTSummarizer(
        in_dim=ckpt.get("in_dim", 256),
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt.get("num_layers", 2),
        residual=ckpt.get("residual", "outer"),
        scoring=ckpt.get("scoring", "linear"),
        multi_gcn=False,
        pos_method=pos_method,
        pos_dim=get_pos_dim(pos_method, pos_dim),
    )

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device).eval()

    print(f"Device            : {device}")
    print(f"Checkpoint epoch  : {ckpt.get('epoch', 'N/A')}")

    # ========================================================
    # EVALUATION
    # ========================================================

    results = []

    skipped = {
        "length_mismatch": 0,
        "empty_graph": 0,
        "invalid_edge": 0,
        "missing_text": 0,
    }

    with torch.no_grad():

        for doc_id in tqdm(
            sorted(common_ids),
            desc=f"Evaluating {args.split}",
        ):

            row = texts[doc_id]

            sentences = row.get("sentences", [])
            reference = row.get("summary", "")

            if not sentences or not reference:
                skipped["missing_text"] += 1
                continue

            x = embeddings[doc_id]["embeddings"]
            n = x.size(0)

            if n != len(sentences):
                skipped["length_mismatch"] += 1
                continue

            graph = graphs[doc_id]

            ei = graph["edge_index"]
            ew = graph["edge_weight"]

            if (
                ei.ndim != 2
                or ei.shape[0] != 2
                or ei.shape[1] == 0
            ):
                skipped["empty_graph"] += 1
                continue

            if (
                ei.min().item() < 0
                or ei.max().item() >= n
                or ew.numel() != ei.shape[1]
                or not torch.isfinite(ew).all().item()
            ):
                skipped["invalid_edge"] += 1
                continue

            # ------------------------------------------------
            # POSITIONAL ENCODING
            # ------------------------------------------------

            if pos_method == "simple":

                x = torch.cat(
                    [x, make_simple_features(n)],
                    dim=-1,
                )

            elif pos_method == "sinusoidal":

                x = torch.cat(
                    [x, make_position_encoding(n, pos_dim)],
                    dim=-1,
                )

            elif pos_method not in ("none", "learned"):

                raise ValueError(
                    f"Unsupported pos_method: {pos_method}"
                )

            # ------------------------------------------------
            # GRAPH DATA
            # ------------------------------------------------

            data = Data(
                x=x,
                edge_index=ei,
                edge_weight=ew,
            )

            if pos_method == "learned":
                data.pos_idx = torch.arange(n)

            data = data.to(device)

            # ------------------------------------------------
            # MODEL PREDICTION
            # ------------------------------------------------

            scores = model.predict(
                data.x,
                data.edge_index,
                data.edge_weight,
                pos_idx=getattr(data, "pos_idx", None),
            )

            scores = scores.detach().cpu()

            # ------------------------------------------------
            # SENTENCE SELECTION
            # ------------------------------------------------

            if args.selection == "mmr":

                selected = select_sentences_mmr(
                    sentences,
                    scores,
                    x.cpu(),
                    k=args.top_k,
                    lambda_=args.lambda_mmr,
                )

            else:

                selected = select_sentences(
                    sentences,
                    scores,
                    k=args.top_k,
                )

            # ------------------------------------------------
            # ROUGE EVALUATION
            # ------------------------------------------------

            rouge = compute_rouge(
                reference,
                selected.summary,
            )

            results.append({
                "id": doc_id,
                "reference": reference,
                "generated": selected.summary,
                "selected_indices": selected.selected_indices,
                "rouge1": rouge["rouge1"]["f1"],
                "rouge2": rouge["rouge2"]["f1"],
                "rougeL": rouge["rougeL"]["f1"],
                "_full_rouge": rouge,
            })

    if not results:
        raise ValueError(
            f"No documents evaluated. Skipped: {skipped}"
        )

    # ========================================================
    # AGGREGATE ROUGE
    # ========================================================

    agg = aggregate_rouge(
        [r["_full_rouge"] for r in results]
    )

    agg.update({
        "num_documents": len(results),
        "checkpoint": str(ckpt_path),
        "graph_name": args.graph_name,
        "encoder": args.encoder,
        "split": args.split,
        "top_k": args.top_k,
        "selection": args.selection,
        "skipped": skipped,
    })

    if args.selection == "mmr":
        agg["lambda_mmr"] = args.lambda_mmr

    # ========================================================
    # SAVE OUTPUT
    # ========================================================

    out_dir = (
        BASE_DIR
        / "results"
        / args.dataset
        / ckpt_path.parent.name
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        f"_{args.split}"
        f"_k{args.top_k}"
        f"_{args.selection}"
    )

    if args.selection == "mmr":
        suffix += f"_l{args.lambda_mmr:g}"

    prefix = ckpt_path.stem

    summaries_path = (
        out_dir
        / f"summaries_{prefix}{suffix}.jsonl"
    )

    scores_path = (
        out_dir
        / f"scores_{prefix}{suffix}.json"
    )

    # --------------------------------------------------------
    # SAVE DOCUMENT-LEVEL RESULTS
    # --------------------------------------------------------

    with summaries_path.open(
        "w",
        encoding="utf-8",
    ) as fh:

        for item in results:

            output_item = {
                k: v
                for k, v in item.items()
                if k != "_full_rouge"
            }

            fh.write(
                json.dumps(
                    output_item,
                    ensure_ascii=False,
                ) + "\n"
            )

    # --------------------------------------------------------
    # SAVE AGGREGATED SCORES
    # --------------------------------------------------------

    scores_path.write_text(
        json.dumps(
            agg,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 72)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 72)

    print(f"Evaluated documents : {len(results):,}")

    for key, value in skipped.items():
        print(f"Skipped {key:<16}: {value:,}")

    print(f"ROUGE-1 F1         : {agg['rouge1']['f1']:.4f}")
    print(f"ROUGE-2 F1         : {agg['rouge2']['f1']:.4f}")
    print(f"ROUGE-L F1         : {agg['rougeL']['f1']:.4f}")

    print(f"Summaries saved    : {summaries_path}")
    print(f"Scores saved       : {scores_path}")

    print("=" * 72)


if __name__ == "__main__":
    main()
