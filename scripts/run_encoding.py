import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import torch
from tqdm import tqdm

from summarizer.encoder import SBERTEncoder, IndoT5Encoder, ENCODER_CONFIGS


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_CONFIG = {
    "xlsum": {"splits": ["train", "val", "test"]},
    "liputan6": {"splits": ["train", "dev", "test"]},
}

CHECKPOINT_INTERVAL = 1000


# ============================================================
# ENCODE DATASET SPLIT
# ============================================================

def encode_split(
    encoder: SBERTEncoder | IndoT5Encoder,
    input_path: Path,
    output_path: Path,
    expected_dim: int,
    overwrite: bool = False,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = output_path.with_suffix(".ckpt")

    # --------------------------------------------------------
    # 1. Protect existing output
    # --------------------------------------------------------

    if output_path.exists() and not overwrite:
        print(f"  Already encoded: {output_path}")
        print("  Skipping. Use --overwrite to regenerate.")
        return

    if overwrite:
        if output_path.exists():
            output_path.unlink()

        if checkpoint_path.exists():
            checkpoint_path.unlink()

    # --------------------------------------------------------
    # 2. Resume checkpoint
    # --------------------------------------------------------

    done_ids: set[str] = set()
    results: list[dict] = []

    if checkpoint_path.exists():

        results = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        done_ids = {
            str(r["id"])
            for r in results
        }

        print(
            f"  Resumed from checkpoint: "
            f"{len(results):,} documents"
        )

    # --------------------------------------------------------
    # 3. Load preprocessed documents
    # --------------------------------------------------------

    docs = []

    with open(input_path, encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            docs.append(json.loads(line))

    # --------------------------------------------------------
    # 4. Filter already encoded documents
    # --------------------------------------------------------

    remaining = [
        d for d in docs
        if str(d["id"]) not in done_ids
    ]

    print(f"  Total documents     : {len(docs):,}")
    print(f"  Already encoded     : {len(done_ids):,}")
    print(f"  Remaining documents : {len(remaining):,}")

    if not remaining:

        torch.save(results, output_path)

        if checkpoint_path.exists():
            checkpoint_path.unlink()

        print(f"  Finalized: {output_path}")
        return

    # --------------------------------------------------------
    # 5. Sentence encoding
    # --------------------------------------------------------

    for i, doc in enumerate(
        tqdm(remaining, desc="  Encoding"),
        start=1,
    ):

        doc_id = doc["id"]
        sentences = doc["sentences"]

        if not sentences:
            raise ValueError(
                f"Document {doc_id} has no sentences"
            )

        embeddings = encoder.encode(sentences)

        # Validate embedding shape
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(sentences)
            or embeddings.shape[1] != expected_dim
        ):
            raise ValueError(
                f"Invalid embedding shape for {doc_id}: "
                f"{tuple(embeddings.shape)}. "
                f"Expected ({len(sentences)}, {expected_dim})"
            )

        results.append({
            "id": doc_id,
            "embeddings": embeddings.cpu(),
        })

        # ----------------------------------------------------
        # Save checkpoint periodically
        # ----------------------------------------------------

        if i % CHECKPOINT_INTERVAL == 0:

            torch.save(
                results,
                checkpoint_path,
            )

    # --------------------------------------------------------
    # 6. Save final embeddings
    # --------------------------------------------------------

    torch.save(
        results,
        output_path,
    )

    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(
        f"  Saved {len(results):,} documents "
        f"to {output_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    ap = argparse.ArgumentParser(
        description="Encode sentences using SBERT, S3BERT, or the IndoT5 encoder."
    )

    ap.add_argument(
        "--dataset",
        choices=list(DATASET_CONFIG),
        required=True,
    )

    ap.add_argument(
        "--encoder",
        default="denaya",
        choices=list(ENCODER_CONFIGS),
    )

    ap.add_argument(
        "--split",
        default=None,
        help="Specific dataset split. Default: all splits.",
    )

    ap.add_argument(
        "--device",
        default=None,
        help="Device: cpu, cuda:0, cuda:1, etc.",
    )

    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing embeddings and checkpoints.",
    )

    # --------------------------------------------------------
    # Khusus encoder IndoT5 (diabaikan untuk SBERT)
    # --------------------------------------------------------

    ap.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="[IndoT5] Maks. token per kalimat (default: 128).",
    )

    ap.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="[IndoT5] Jumlah kalimat per batch (default: 64).",
    )

    ap.add_argument(
        "--pooling",
        choices=["mean", "first"],
        default="mean",
        help="[IndoT5] Pooling token -> kalimat (default: mean).",
    )

    args = ap.parse_args()

    # --------------------------------------------------------
    # 1. Load encoder configuration
    # --------------------------------------------------------

    enc_cfg = ENCODER_CONFIGS[args.encoder]
    cfg = DATASET_CONFIG[args.dataset]
    is_t5 = enc_cfg.get("type") == "t5"

    if args.split and args.split not in cfg["splits"]:
        ap.error(
            f"Invalid split '{args.split}' for "
            f"{args.dataset}. Available: {cfg['splits']}"
        )

    splits = (
        [args.split]
        if args.split
        else cfg["splits"]
    )

    # --------------------------------------------------------
    # 2. Dataset paths
    # --------------------------------------------------------

    prep_dir = (
        BASE_DIR
        / "dataset"
        / args.dataset
        / "preprocessed"
    )

    out_dir = (
        BASE_DIR
        / "dataset"
        / args.dataset
        / enc_cfg["sbert_subdir"]
        / "embeddings"
    )

    # --------------------------------------------------------
    # 3. Initialize encoder
    # --------------------------------------------------------

    print("=" * 65)
    print("SENTENCE ENCODING")
    print("=" * 65)

    print(f"Dataset          : {args.dataset}")
    print(f"Encoder          : {args.encoder}")
    print(f"Model            : {enc_cfg['model']}")
    print(f"Expected dim     : {enc_cfg['dim']}")
    print(f"Output directory : {out_dir}")

    if is_t5:

        print(f"Max length       : {args.max_length}")
        print(f"Pooling          : {args.pooling}")

        encoder = IndoT5Encoder(
            model_name=enc_cfg["model"],
            device=args.device,
            max_length=args.max_length,
            batch_size=args.batch_size,
            pooling=args.pooling,
        )

        actual_dim = encoder.dim

    else:

        encoder = SBERTEncoder(
            model_name=enc_cfg["model"],
            device=args.device,
        )

        actual_dim = encoder.model.get_embedding_dimension()

    print(f"Device           : {encoder.device}")

    # --------------------------------------------------------
    # 4. Validate model embedding dimension
    # --------------------------------------------------------

    if actual_dim != enc_cfg["dim"]:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"model={actual_dim}, "
            f"config={enc_cfg['dim']}"
        )

    print(f"Actual dim       : {actual_dim}")

    # --------------------------------------------------------
    # 5. Process selected splits
    # --------------------------------------------------------

    for split in splits:

        input_path = prep_dir / f"{split}.jsonl"
        output_path = out_dir / f"{split}.pt"

        if not input_path.exists():

            print(
                f"Skipping {split}: "
                f"{input_path} not found"
            )

            continue

        print(f"\n{'=' * 65}")
        print(f"SPLIT: {split.upper()}")
        print("=" * 65)

        encode_split(
            encoder=encoder,
            input_path=input_path,
            output_path=output_path,
            expected_dim=enc_cfg["dim"],
            overwrite=args.overwrite,
        )

    print("\nEncoding process finished.")


if __name__ == "__main__":
    main()