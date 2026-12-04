# 03. Data Preparation

[Main README](../README.md) | [Reproducibility notebook](../GCN_Summarization_Reproducibility.ipynb)

Run commands from the repository root. Commands below are source-compatible reproduction examples; exact historical invocations were not supplied for every stage. Use the notebook for download and archive extraction, or place existing artifacts in their original paths. Do not regenerate and overwrite archived artifacts unintentionally.

## Environment

```bash
git clone https://github.com/linamardiana19/gcn-summarization.git sbert-gcn
cd sbert-gcn
uv sync --locked --python 3.12
```

A CUDA-compatible GPU is recommended. Follow [model_amr_download.ipynb](../model_amr_download.ipynb) for the AMR parser and its separate environment (Python 3.10 in prior instructions). Public model weights are downloaded from their original sources; record exact revisions for archival reproducibility. S3BERT's exact public weight revision remains unconfirmed.

| Model | Source | Local directory under `models/` |
|---|---|---|
| MPNet | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | `sentence-transformers-paraphrase-multilingual-mpnet-base-v2` |
| IndoSBERT | `denaya/indoSBERT-large` | `denaya-indoSBERT-large` |
| IndoT5 | `Wikidepia/IndoT5-base` | `Wikidepia-IndoT5-base` |
| S3BERT | Verify original artifact | `s3bert_all-mpnet-base-v2` |
| AMR parser | AMR download notebook | `amr_abdi/` |

## Research artifacts

| Artifact | Drive | Destination |
|---|---|---|
| Raw XL-Sum | [ZIP](https://drive.google.com/file/d/1uNXJAQL4IMadBJa6peSe-Jz9vW7n39Rh/view) | `dataset/xlsum/indonesian_{train,val,test}.jsonl` |
| R1 labels | [Folder](https://drive.google.com/drive/folders/1FfxWQSHAYlOKFE5JXWKAOo8MFyfqaa2E) | `dataset/xlsum/labels/rouge1/` |
| IndoT5 embeddings | [Folder](https://drive.google.com/drive/folders/14XsDphuQ6YNRbeBmzcCcrPM8nmHF5SAM) | `dataset/xlsum/indo_t5/embeddings/` |
| Parsed AMR | [ZIP](https://drive.google.com/file/d/1BAllfbaIER2l7uPuXWfJ5xXIpabXE-R0/view) | `dataset/xlsum/amr/parsed/` |
| IndoT5 hybrid graph | [Folder](https://drive.google.com/drive/folders/1XbrnrLX-K5LsqW0lOJ69jY1rkumcR3Dv) | `dataset/xlsum/indo_t5/graphs/hybrid_tadaptive/` |
| AMR fully connected graph | [Folder](https://drive.google.com/drive/folders/1ezI0Bnynvpia3Wwy2Qjywomiihv6nNma) | `dataset/xlsum/amr/graphs/smatch_tfully_connected/` |

Drive access and archive contents have not been verified. Precomputed artifacts cover selected configurations, not every experiment. Ensure split filenames and document IDs match before training.

## 1. Sentence splitting

```bash
uv run python scripts/run_preprocessing.py --dataset xlsum
```

Output: `dataset/xlsum/preprocessed/{train,val,test}.jsonl`. The source also supports `liputan6`; reported experiments here concern XL-Sum only.

## 2. Oracle labeling

```bash
uv run python scripts/run_labeling.py --dataset xlsum --metric rouge1
uv run python scripts/run_labeling.py --dataset xlsum --metric rouge2
```

Output: `dataset/xlsum/labels/<metric>/{train,val,test}.jsonl`. Use R1 labels for the documented extractive configurations. Abstractive training does not require oracle labels.

## 3. Sentence encoding

```bash
uv run python scripts/run_encoding.py --dataset xlsum --encoder denaya
uv run python scripts/run_encoding.py --dataset xlsum --encoder mpnet
uv run python scripts/run_encoding.py --dataset xlsum --encoder indot5
uv run python scripts/run_encoding.py --dataset xlsum --encoder s3mpnet
```

Outputs: `sbert_denaya`, `sbert_mpnet`, `indo_t5`, and `sbert_s3mpnet` under `dataset/xlsum/`, each containing `embeddings/{train,val,test}.pt`. Encoder options include `--device`, `--pooling`, `--max_length`, and `--batch_size`; exact historical values are not established by the recap. The notebook provides illustrative settings.

## 4. Similarity graph construction

```bash
# Fixed-threshold cosine variants (historical OFAT)
for t in 0.0 0.1 0.2 0.3 0.5 adaptive; do
  uv run python scripts/run_graph.py --dataset xlsum --encoder mpnet --method cosine --threshold "$t"
done
uv run python scripts/run_graph.py --dataset xlsum --encoder denaya --method cosine --threshold 0.3
uv run python scripts/run_graph.py --dataset xlsum --encoder mpnet --method cosine --threshold fully_connected
uv run python scripts/run_graph.py --dataset xlsum --encoder mpnet --method tfidf
uv run python scripts/run_graph.py --dataset xlsum --encoder mpnet --method hybrid --threshold adaptive
uv run python scripts/run_graph.py --dataset xlsum --encoder mpnet --method hybrid_not_normalize --threshold adaptive
uv run python scripts/run_graph.py --dataset xlsum --encoder mpnet --method hybrid_intersect --threshold adaptive
uv run python scripts/run_graph.py --dataset xlsum --encoder indot5 --method hybrid --threshold adaptive
uv run python scripts/run_graph.py --dataset xlsum --encoder s3mpnet --method hybrid --threshold adaptive
```

The normalized hybrid graph combines cosine and TF-IDF with equal weights in the documented configuration; adaptive thresholding uses document-dependent similarity statistics. Training uses the resulting graph folder name, e.g. `hybrid_tadaptive`, not the graph-builder method alone. TF-IDF has its own `tfidf` output; the default minimum document frequency is 100. Multi-GCN was explored historically; verify its exact graph inputs before rerunning.

## 5. AMR parsing and SMATCH graphs

```bash
python3.10 scripts/amr/run_parsing.py --dataset xlsum
uv run python scripts/amr/run_similarity.py --dataset xlsum --method smatch --workers 4
uv run python scripts/amr/run_graph.py --dataset xlsum --method smatch --threshold adaptive
uv run python scripts/amr/run_graph.py --dataset xlsum --method smatch --threshold fully_connected
```

The parser generates sentence-level AMR representations; pairwise SMATCH similarity is computed before graph construction. Output graph directories are `dataset/xlsum/amr/graphs/smatch_tadaptive/` and `dataset/xlsum/amr/graphs/smatch_tfully_connected/`. A numeric threshold is another supported construction scenario, but its historical use is not established in the latest recap.

For the archived abstractive reader, the graph lookup uses `dataset/xlsum/sbert_mpnet/graphs/<graph_name>/`. If required, create aliases to the AMR graph folders (Linux example, only if destinations do not already exist):

```bash
mkdir -p dataset/xlsum/sbert_mpnet/graphs
ln -s ../../amr/graphs/smatch_tfully_connected dataset/xlsum/sbert_mpnet/graphs/amr_smatch_fully_connected
ln -s ../../amr/graphs/smatch_tadaptive dataset/xlsum/sbert_mpnet/graphs/amr_smatch_tadaptive
```

## 6. Factuality-filtered training data

Scenario 8 uses `scripts/run_factuality_filter.py` to retain training documents with factuality value 1, strict alignment, R1 labels, MPNet and hybrid adaptive graphs; validation is unfiltered. The original factuality file and its exact column mapping were not supplied. Inspect `--help` and recover the original metadata before running. The reported output root is `dataset/faktualitas/xlsum`.
