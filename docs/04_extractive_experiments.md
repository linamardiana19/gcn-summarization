# 04. Extractive Experiments

[Data preparation](03_data_preparation.md) | [Results](06_experimental_results.md)

The latest recap documents 18 extractive configurations or inference variants (including PageRank and the unnumbered IndoT5 row). IDs preserve the source numbering; `IndoT5-Ext` identifies the unnumbered row. Commands below reconstruct recorded configurations against the archived CLI; they are **not verbatim terminal history** and have not been executed. Recover original logs for exact invocation, checkpoint names not recorded, and unspecified settings. Run training only when intending to create a new model.

## Shared settings

Oracle R1; 10 epochs; learning rate 1e-3; batch 16; seed 42; outer residual; positive-class weight 11; top-k 2; validation ROUGE-1 checkpoint selection; patience 0. Frozen sentence embeddings are used. Do not substitute CLI defaults (`top_k=3`, `pos_weight=14`). Positional dimensions are 16 for sinusoidal and learned modes. Scenario 3 dropout is marked with a dagger in the recap and needs verification.

## Training matrix and commands

| ID | Encoder | Graph folder | Layers | Hidden | Dropout | Scoring | Position |
|---|---|---|---:|---:|---:|---|---|
| 1 | denaya | 0.3 | 2 | 256 | 0.0 | linear | none (0) |
| 2 | mpnet | 0.3 | 2 | 256 | 0.3 | linear | none (0) |
| 3 | mpnet | hybrid_tadaptive | 2 | 256 | 0.0 | mlp | none (0) |
| 4 | mpnet | hybrid_tadaptive | 2 | 256 | 0.0 | mlp | sinusoidal (16) |
| 5 | mpnet | fully_connected | 2 | 256 | 0.0 | mlp | sinusoidal (16) |
| 8 | mpnet | hybrid_tadaptive | 2 | 256 | 0.0 | mlp | sinusoidal (16) |
| 9 | mpnet | hybrid_not_normalize_tadaptive | 2 | 256 | 0.0 | mlp | sinusoidal (16) |
| 10 | mpnet | hybrid_tadaptive | 1 | 256 | 0.0 | mlp | sinusoidal (16) |
| 11 | mpnet | hybrid_tadaptive | 1 | 768 | 0.0 | mlp | sinusoidal (16) |
| 12 | s3mpnet | hybrid_tadaptive | 2 | 256 | 0.0 | mlp | sinusoidal (16) |
| 2a | mpnet | hybrid_tadaptive | 1 | 256 | 0.0 | mlp | learned (16) |
| IndoT5-Ext | indot5 | hybrid_tadaptive | 1 | 256 | 0.0 | mlp | sinusoidal (16) |

The following Bash helper keeps common parameters explicit. Each invocation is a separate experiment; run only the desired line. For scenario 8, verify the `--data_folder` semantics and recover the original factuality metadata first.

```bash
train_ext() {
  uv run python scripts/run_training.py --dataset xlsum --epochs 10 --lr 1e-3 \
    --batch_size 16 --residual outer --top_k 2 --pos_weight 11 \
    --label_metric rouge1 --selection_metric rouge1 --selection topk --seed 42 "$@"
}
```

### Scenario 1

```bash
train_ext --encoder denaya --threshold 0.3 --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring linear --pos_method none --pos_dim 0
```

### Scenario 2

```bash
train_ext --encoder mpnet --threshold 0.3 --num_layers 2 --hidden_dim 256 \
  --dropout 0.3 --scoring linear --pos_method none --pos_dim 0
```

### Scenario 3

```bash
train_ext --encoder mpnet --threshold hybrid_tadaptive --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method none --pos_dim 0
```

### Scenario 4

```bash
train_ext --encoder mpnet --threshold hybrid_tadaptive --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_d00_Smlp_Psin16`.

### Scenario 5

```bash
train_ext --encoder mpnet --threshold fully_connected --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_tfully_connected_Empnet_d00_Smlp_Psin16`.

### Scenario 8

```bash
train_ext --encoder mpnet --threshold hybrid_tadaptive --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16 --data_folder faktualitas
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_d00_Smlp_Psin16_factuality`.

Training-only factuality filter; validation remains unfiltered. Exact data-folder argument requires confirmation.

### Scenario 9

```bash
train_ext --encoder mpnet --threshold hybrid_not_normalize_tadaptive --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_not_normalize_tadaptive_Empnet_d00_Smlp_Psin16`.

### Scenario 10

```bash
train_ext --encoder mpnet --threshold hybrid_tadaptive --num_layers 1 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_L1_d00_Smlp_Psin16`.

### Scenario 11

```bash
train_ext --encoder mpnet --threshold hybrid_tadaptive --num_layers 1 --hidden_dim 768 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_768_bs16_thybrid_tadaptive_Empnet_L1_d00_Smlp_Psin16`.

### Scenario 12

```bash
train_ext --encoder s3mpnet --threshold hybrid_tadaptive --num_layers 2 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Es3mpnet_d00_Smlp_Psin16`.

### Scenario 2a

```bash
train_ext --encoder mpnet --threshold hybrid_tadaptive --num_layers 1 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method learned --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_L1_d00_Smlp_Plearned16`.

### Scenario IndoT5-Ext

```bash
train_ext --encoder indot5 --threshold hybrid_tadaptive --num_layers 1 --hidden_dim 256 \
  --dropout 0.0 --scoring mlp --pos_method sinusoidal --pos_dim 16
```

Recorded checkpoint scenario: `sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Eindot5_L1_d00_Smlp_Psin16`.

Best reported extractive model. The recap lists 500,481 parameters; verify this count against the one-layer checkpoint before publication.

## Inference-only and unsupervised variants

Scenario 6 uses the scenario 4 checkpoint and MMR (lambda 0.7), without retraining. Scenario 4a uses the scenario 10 checkpoint with length and similarity filtering. Scenario 7 is weighted PageRank, damping 0.85, without training or labels. The PageRank analysis script is present in the archived source but was omitted from a later repository update; restore the archived script if reproducing that experiment.

```bash
C4=checkpoints/xlsum/sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_d00_Smlp_Psin16/best.pt
C10=checkpoints/xlsum/sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Empnet_L1_d00_Smlp_Psin16/best.pt
uv run python scripts/run_evaluation.py --dataset xlsum --encoder mpnet --threshold hybrid_tadaptive --checkpoint "$C4" --split test --top_k 2 --selection mmr --lambda_mmr 0.7
uv run python scripts/run_evaluation.py --dataset xlsum --encoder mpnet --threshold hybrid_tadaptive --checkpoint "$C10" --split val --top_k 2 --selection filtered --min_words 8 --max_words 55 --max_sim 0.5
uv run python scripts/analyze_pagerank.py --dataset xlsum --encoder mpnet --threshold hybrid_tadaptive --top_k 2 --damping 0.85 --split test
```

## AMR-GCN extractive (13–15)

Use the same training settings as scenario 4, replacing the graph with AMR SMATCH. The node encoder remains MPNet or S3BERT as specified; AMR is the graph source, not a replacement node embedding.

```bash
train_amr() {
  uv run python scripts/amr/run_training.py --dataset xlsum --epochs 10 --lr 1e-3 \
    --batch_size 16 --num_layers 2 --hidden_dim 256 --residual outer --dropout 0.0 \
    --scoring mlp --pos_method sinusoidal --pos_dim 16 --pos_weight 11 --top_k 2 \
    --label_metric rouge1 --selection_metric rouge1 --seed 42 "$@"
}
train_amr --encoder mpnet --graph_name smatch_tadaptive
train_amr --encoder mpnet --graph_name smatch_tfully_connected
train_amr --encoder s3mpnet --graph_name smatch_tadaptive
```

Evaluate AMR variants using their actual checkpoint paths:

```bash
uv run python scripts/amr/run_evaluation.py --dataset xlsum --encoder mpnet \
  --graph_name smatch_tadaptive --checkpoint checkpoints/xlsum/amr/amr_gcn_10ep_1e-3_256_bs16_smatch_tadaptive_Empnet_d00_Smlp_Psin16/best.pt --split test --top_k 2
```

For each other supervised configuration, use the matching encoder, graph folder and checkpoint in `scripts/run_evaluation.py` (or `scripts/amr/run_evaluation.py` for AMR). Use `--split val` for validation and `--split test` for the held-out test set. Do not infer a checkpoint name if it was not recorded.

## Best checkpoint: IndoT5-GCNExt

[Checkpoint archive](https://drive.google.com/file/d/1Qv2KpgOZZjWO_Yo6wUnFOYAJTHRQb9Jp/view). Extract into the original scenario directory. The historical server path includes `checkpoints/xlsum/`; the notebook also accepts `checkpoints/<scenario>/`.

```bash
uv run python scripts/run_evaluation.py --dataset xlsum --encoder indot5 \
  --threshold hybrid_tadaptive --top_k 2 --selection topk --split test \
  --checkpoint checkpoints/xlsum/sbert_gcn_10ep_1e-3_256_bs16_thybrid_tadaptive_Eindot5_L1_d00_Smlp_Psin16/best.pt
```

Results and historical OFAT tables are in [06_experimental_results.md](06_experimental_results.md). The reported final extractive result is 24.02 / 7.75 / 18.01 (R1/R2/RL, 0–100 scale).
