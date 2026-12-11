# Graph Convolutional Networks for Indonesian Text Summarization

This repository contains a graph-based framework for **extractive and abstractive summarization of Indonesian news articles**. It investigates how inter-sentence relationships, represented by lexical, semantic, and Abstract Meaning Representation (AMR) graphs, can enhance pretrained language models through Graph Convolutional Networks (GCNs).

The implementation supports multiple sentence encoders, graph construction methods, model configurations, and evaluation scenarios. Experiments use the Indonesian XL-Sum and Liputan6 datasets; the reproducibility examples below focus on XL-Sum.

## 1. Research Overview

The research investigates two summarization approaches:

| Approach | Model variants | Output |
|---|---|---|
| Extractive | SBERT-GCN, IndoT5-GCNExt, AMR-GCN and other encoder/graph configurations | Sentences selected from the original document |
| Abstractive | IndoT5 baseline, IndoT5-GCN with hybrid graphs, AMR-GCNAbs | Generated summaries |

The two approaches share sentence-level graph construction but differ in how graph representations are used: extractive models score sentences, while abstractive models integrate graph information into the encoder representation before decoding.

## 2. Model Architectures

### 2.1 Extractive Summarization

```mermaid
flowchart LR
    A[Document] --> B[Sentence splitting]
    B --> C[Frozen sentence encoder]
    B --> D[Sentence graph]
    C --> E[Sentence features and positional encoding]
    E --> F[GCN]
    D --> F
    F --> G[Scoring head]
    G --> H[Sentence selection]
    H --> I[Extractive summary]
```

- **Sentence encoder:** produces a vector representation for each sentence independently.
- **Graph construction:** represents sentences as nodes and inter-sentence relationships as edges.
- **GCN:** aggregates information from neighbouring sentences.
- **Positional encoding:** incorporates sentence positions into node features.
- **Scoring head and selection:** predict sentence importance and select the highest-ranking sentences, with configurable selection strategies.
- **Supervision:** oracle labels derived from reference summaries using ROUGE-based greedy selection.

### 2.2 Abstractive Summarization

```mermaid
flowchart LR
    A[Document] --> B[Sentence splitting and tokenization]
    B --> C[IndoT5 encoder]
    B --> D[Sentence graph]
    C --> E[Sentence pooling]
    E --> F[GCN]
    D --> F
    F --> G[Gated fusion]
    C --> G
    G --> H[IndoT5 decoder]
    H --> I[Abstractive summary]
```

The abstractive model uses `Wikidepia/IndoT5-base` as an encoder-decoder backbone. Token representations are pooled into sentence representations, processed by a GCN, and integrated back into the encoder states through gated fusion. The decoder generates the final summary. Training uses human-written reference summaries rather than oracle sentence labels.

The implementation also supports an IndoT5 baseline without graph integration.

## 3. Supported Configurations

### Sentence encoders

| Encoder | CLI identifier | Local model directory |
|---|---|---|
| Multilingual SBERT MPNet | `mpnet` | `models/sentence-transformers-paraphrase-multilingual-mpnet-base-v2/` |
| IndoSBERT | `denaya` | `models/denaya-indoSBERT-large/` |
| IndoT5 | `indot5` | `models/Wikidepia-IndoT5-base/` |
| S3BERT | `s3mpnet` | `models/s3bert_all-mpnet-base-v2/` |

### Graph construction

| Graph | Method | Threshold examples |
|---|---|---|
| Semantic similarity | `cosine` | `adaptive`, `0.3`, `fully_connected` |
| Lexical similarity | `tfidf` | Not required |
| Hybrid union | `hybrid` | `adaptive`, `0.3`, `fully_connected` |
| Hybrid without normalization | `hybrid_not_normalize` | `adaptive` |
| Hybrid intersection | `hybrid_intersect` | `adaptive` |
| AMR semantic similarity | `smatch` | `adaptive`, `0.3`, `fully_connected` |

AMR graphs are constructed using pairwise SMATCH similarity between parsed sentence-level AMR representations.

## 4. Experimental Results

Evaluation uses ROUGE-1, ROUGE-2 and ROUGE-L F1 on the held-out test set. Scores below are expressed on a 0–1 scale.

### XL-Sum Indonesian test set (4,780 articles)

| Model | Summarization type | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|
| SBERT-GCN | Extractive | 0.2369 | 0.0746 | 0.1769 |
| AMR-GCNExt | Extractive | 0.2335 | 0.0727 | 0.1747 |
| **IndoT5-GCNExt** | Extractive | **0.2402** | **0.0775** | **0.1801** |
| IndoT5 (s2s) | Abstractive | 0.3714 | 0.1711 | 0.3088 |
| IndoT5-GCN | Abstractive | 0.3720 | 0.1743 | 0.3094 |
| **AMR-GCNAbs** | Abstractive | **0.3737** | **0.1746** | **0.3108** |

Bold scores indicate the best reported result within each summarization type. IndoT5-GCNExt achieves the highest ROUGE scores among the extractive models, while AMR-GCNAbs achieves the highest scores among the abstractive models. Here, `IndoT5-GCNExt` denotes the extractive IndoT5-GCN configuration.

The reproducibility guide provides checkpoints for the following selected configurations:

| Approach | Model | Graph |
|---|---|---|
| Extractive | IndoT5-GCNExt | Hybrid adaptive |
| Abstractive | AMR-GCNAbs | SMATCH fully connected |

Full validation and test results, including historical experiments and ablation analyses, are available in [Experimental Results](docs/06_experimental_results.md). These scores are descriptive comparisons; statistical significance has not been established.

## 5. Repository Structure

```text
sbert-gcn/
├── summarizer/               # Extractive model and shared GCN components
├── abstractive/              # IndoT5-GCN, data processing and graph fusion
├── preprocessing/           # Dataset preprocessing
├── evaluation/              # ROUGE metrics
├── scripts/
│   ├── run_preprocessing.py
│   ├── run_labeling.py
│   ├── run_encoding.py
│   ├── run_graph.py
│   ├── run_training.py
│   ├── run_evaluation.py
│   ├── amr/                 # AMR parsing, similarity and graph construction
│   └── abstractive/         # Abstractive training and evaluation
├── docs/                    # Research and experiment documentation
│   ├── 01_problem_analysis.md
│   ├── 02_dataset_analysis.md
│   ├── 03_data_preparation.md
│   ├── 04_extractive_experiments.md
│   ├── 05_abstractive_experiments.md
│   └── 06_experimental_results.md
├── dataset/                 # Raw and processed datasets
├── models/                  # Public pretrained models
├── checkpoints/             # Trained model checkpoints
├── results/                 # Generated evaluation outputs
├── model_amr_download.ipynb
├── GCN_Summarization_Reproducibility.ipynb
├── pyproject.toml
├── uv.lock
└── README.md
```

Large research artifacts are distributed separately from the source code.

## 6. Environment Setup

Requirements: Python 3.12 or later for the main pipeline, `uv`, and a compatible GPU for practical training and encoding. The AMR parser requires its own compatible environment; see [model_amr_download.ipynb](model_amr_download.ipynb).

```bash
git clone https://github.com/linamardiana19/gcn-summarization.git sbert-gcn
cd sbert-gcn
uv sync --locked
uv run python -m nltk.downloader punkt_tab
```

The locked environment specifies the PyTorch CUDA 12.8 package index. Ensure compatibility with the available hardware and drivers. Run all subsequent commands from the repository root.

## 7. Research Materials

Public pretrained models can be downloaded from their original repositories. The AMR model setup is described in [model_amr_download.ipynb](model_amr_download.ipynb). The following research artifacts can be downloaded instead of regenerating them.

| Artifact | Download | Destination relative to repository root |
|---|---|---|
| Raw XL-Sum | [Google Drive](https://drive.google.com/file/d/1uNXJAQL4IMadBJa6peSe-Jz9vW7n39Rh/view) | `dataset/xlsum/` |
| Oracle labels | [Google Drive](https://drive.google.com/drive/folders/1FfxWQSHAYlOKFE5JXWKAOo8MFyfqaa2E) | `dataset/xlsum/labels/rouge1/` |
| IndoT5 embeddings | [Google Drive](https://drive.google.com/drive/folders/14XsDphuQ6YNRbeBmzcCcrPM8nmHF5SAM) | `dataset/xlsum/indo_t5/embeddings/` |
| Parsed AMR | [Google Drive](https://drive.google.com/file/d/1BAllfbaIER2l7uPuXWfJ5xXIpabXE-R0/view) | `dataset/xlsum/amr/parsed/` |
| Hybrid adaptive graphs | [Google Drive](https://drive.google.com/drive/folders/1XbrnrLX-K5LsqW0lOJ69jY1rkumcR3Dv) | `dataset/xlsum/indo_t5/graphs/hybrid_tadaptive/` |
| AMR fully connected graphs | [Google Drive](https://drive.google.com/drive/folders/1ezI0Bnynvpia3Wwy2Qjywomiihv6nNma) | `dataset/xlsum/amr/graphs/smatch_tfully_connected/` |
| IndoT5-GCNExt checkpoint | [Google Drive](https://drive.google.com/file/d/1Qv2KpgOZZjWO_Yo6wUnFOYAJTHRQb9Jp/view) | `checkpoints/xlsum/<scenario>/` |
| AMR-GCNAbs checkpoint | [Google Drive](https://drive.google.com/file/d/1JtL7rot5QiDe5kDmmx9MzrZELhpZX-qM/view) | `checkpoints/xlsum/abstractive/<scenario>/` |

Extract archives so that the raw dataset contains `indonesian_train.jsonl`, `indonesian_val.jsonl`, and `indonesian_test.jsonl` directly inside `dataset/xlsum/`. Avoid introducing duplicate nested directories. Checkpoint paths in the commands below follow the training scripts' default directory structure; adjust the explicit checkpoint argument if stored elsewhere.

## 8. Data Preparation

### 8.1 Sentence splitting and oracle labeling

```bash
uv run python scripts/run_preprocessing.py --dataset xlsum
uv run python scripts/run_labeling.py --dataset xlsum --metric rouge1
```

Oracle labeling is required for extractive training, not abstractive training. Skip labeling if using the provided labels.

### 8.2 Sentence encoding

```bash
uv run python scripts/run_encoding.py --dataset xlsum --encoder indot5
```

Replace `indot5` with `mpnet`, `denaya`, or `s3mpnet` to use a different encoder. The corresponding pretrained model must be available.

### 8.3 Semantic and lexical graph construction

```bash
# Cosine similarity
uv run python scripts/run_graph.py --dataset xlsum --encoder indot5 --method cosine --threshold adaptive

# TF-IDF similarity
uv run python scripts/run_graph.py --dataset xlsum --encoder indot5 --method tfidf

# Hybrid union graph
uv run python scripts/run_graph.py --dataset xlsum --encoder indot5 --method hybrid --threshold adaptive
```

The selected extractive checkpoint uses `dataset/xlsum/indo_t5/graphs/hybrid_tadaptive/`.

### 8.4 AMR parsing and SMATCH graph construction

Set up the AMR parser using [model_amr_download.ipynb](model_amr_download.ipynb) before running parsing in its compatible Python environment.

```bash
python3.10 scripts/amr/run_parsing.py --dataset xlsum --device cuda:0 --batch_size 8
uv run python scripts/amr/run_similarity.py --dataset xlsum --method smatch --workers 4
uv run python scripts/amr/run_graph.py --dataset xlsum --method smatch --threshold fully_connected
```

For alternative graph configurations, replace `fully_connected` with `adaptive` or a numeric threshold such as `0.3`.

For the selected abstractive model, the original AMR graph is stored in `dataset/xlsum/amr/graphs/smatch_tfully_connected/`. The current abstractive loader reads the graph under the MPNet graph directory. On Linux, create the following alias if the destination does not already exist:

```bash
mkdir -p dataset/xlsum/sbert_mpnet/graphs
ln -s ../../amr/graphs/smatch_tfully_connected dataset/xlsum/sbert_mpnet/graphs/amr_smatch_fully_connected
```

On other systems, use an equivalent directory link or copy the graph files to the expected loader directory.

## 9. Extractive Summarization

### Training example: IndoT5-GCNExt

```bash
uv run python scripts/run_training.py \
    --dataset xlsum --encoder indot5 \
    --threshold hybrid_tadaptive \
    --epochs 10 --lr 1e-3 --batch_size 16 \
    --num_layers 1 --hidden_dim 256 --residual outer \
    --dropout 0.0 --scoring mlp \
    --pos_method sinusoidal --pos_dim 16 \
    --label_metric rouge1 --selection_metric rouge1 \
    --top_k 2 --pos_weight 11 --seed 42 --run_tag reproduction
```

The model configuration follows the recorded IndoT5-GCNExt training command. The explicit seed and reproduction run tag make the configuration clear and distinguish the new run from the archived checkpoint. See [Extractive Experiments](docs/04_extractive_experiments.md) for the full experiment history.

### Test-set inference with a trained checkpoint

```bash
uv run python scripts/run_evaluation.py \
    --dataset xlsum --encoder indot5 \
    --threshold hybrid_tadaptive --split test --top_k 2 \
    --selection topk \
    --checkpoint checkpoints/xlsum/sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Eindot5_L1_d00_Smlp_Psin16/best.pt
```

The reported experiment uses top-k selection with two sentences (`--top_k 2`).

## 10. Abstractive Summarization

### Training example: IndoT5 baseline

```bash
uv run python scripts/abstractive/run_training.py --dataset xlsum \
    --gpu 0 --epochs 5 --lr 3e-4 --batch_size 8 --grad_accum 2
```

### Training example: AMR-GCNAbs

```bash
uv run python scripts/abstractive/run_training.py \
    --dataset xlsum --gpu 0 --use_gcn --encoder mpnet \
    --graph_name amr_smatch_fully_connected \
    --gcn_layers 2 --gcn_hidden 256 \
    --epochs 5 --lr 3e-4 --batch_size 8 --grad_accum 2 \
    --max_source_len 512 --run_tag reproduction
```

To train a hybrid-graph variant, use `--graph_name hybrid_tadaptive` and prepare the corresponding MPNet hybrid graph. Adjust the GPU index for the available hardware.

### Test-set inference with a trained checkpoint

```bash
uv run python scripts/abstractive/run_evaluation.py \
    --checkpoint checkpoints/xlsum/abstractive/indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_gamr_smatch_fully_connected_L2_h256/best \
    --gpu 0 --split test --batch_size 4
```

The checkpoint directory includes the model configuration and trained weights. Evaluation generates summaries and ROUGE scores under `results/`. Back up existing evaluation outputs before rerunning an identical scenario.

## 11. Reproducibility and Experiment Documentation

Two reproduction workflows are documented:

- **Quick reproduction:** download the prepared research materials and selected trained checkpoints, regenerate sentence splitting if necessary, then run test-set inference without retraining.
- **Full reproduction:** start with the raw dataset and regenerate preprocessing, embeddings, AMR representations and graphs, then train and evaluate the models.

The companion [GCN_Summarization_Reproducibility.ipynb](GCN_Summarization_Reproducibility.ipynb) provides step-by-step instructions for environment setup, research material downloads, data preparation, training, and test-set inference using the selected checkpoints. Download and execution cells are separated so that existing artifacts can be reused without retraining.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/linamardiana19/gcn-summarization/blob/main/GCN_Summarization_Reproducibility.ipynb)

The notebook can also be opened in JupyterLab from the repository root.

### Research documentation

| Document | Description |
|---|---|
| [Problem Analysis](docs/01_problem_analysis.md) | Research background, problem formulation, objectives and hypotheses |
| [Dataset Analysis](docs/02_dataset_analysis.md) | Dataset characteristics, oracle labeling and baseline analysis |
| [Data Preparation](docs/03_data_preparation.md) | Preprocessing, labeling, encoding, AMR parsing and graph construction |
| [Extractive Experiments](docs/04_extractive_experiments.md) | Experimental configurations, training and evaluation commands |
| [Abstractive Experiments](docs/05_abstractive_experiments.md) | IndoT5 baseline, hybrid GCN and AMR-GCN experiments |
| [Experimental Results](docs/06_experimental_results.md) | Validation and test results, comparisons and discussion |

The README provides representative commands; the detailed documentation records additional scenarios. Some historical analysis scripts may require an earlier repository revision. Commands reconstructed from experiment configurations are distinguished from recorded commands in the detailed documentation. The notebook and public download workflow have not yet been validated end-to-end; for the reported extractive results, ensure the notebook uses `top_k=2` and `pos_weight=11` rather than the script defaults.

## 12. References

- Hasan et al. (2021). *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*. ACL-IJCNLP.
- Reimers and Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
- Kipf and Welling (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR.
- Raffel et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. JMLR.
- Jing et al. (2021). *Multi-GraS: Multi-Graph Summarization*. EMNLP.
- Banarescu et al. (2013). *Abstract Meaning Representation for Sembanking*. LAW.
- Cai and Knight (2013). *Smatch: an Evaluation Metric for Semantic Feature Structures*. ACL.


## 13. License

This repository is intended for non-commercial research purposes only. Commercial use is prohibited without prior written permission.

See the LICENSE file for details.

## 14. Research Team

- Masayu Leylia Khodra — Research Supervisor, Institut Teknologi Bandung (ITB).
- Lina Mardiana — Research Implementation and Experimental Development.