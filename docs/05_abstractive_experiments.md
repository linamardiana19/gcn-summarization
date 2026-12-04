# 05. Abstractive Experiments

[Data preparation](03_data_preparation.md) | [Results](06_experimental_results.md)

## Architecture and common settings

IndoT5-base is fine-tuned on source articles and human reference summaries. The graph-enhanced models pool token-level encoder states into sentence nodes, run a two-layer GCN, project the graph signal back to tokens and integrate it through gated fusion before the decoder. The projection is initialized to zero in the archived design. Graphs are restricted to sentences retained after truncation. Oracle labels are not used.

| Parameter | Recorded setting |
|---|---|
| Model | Wikidepia/IndoT5-base |
| Prefix | `ringkas: ` |
| Max source / target tokens | 512 / 64 |
| Epochs | 5 |
| Batch / gradient accumulation | 8 / 2 (effective 16) |
| Learning rate | 3e-4; GCN/fusion 1e-3 |
| Warmup | 5% |
| Precision | fp32 |
| GCN | 2 layers, hidden 256, outer residual, dropout 0.1 |
| Generation | 4 beams, no-repeat n-gram 3, length penalty 1.0 |
| Seed | 42 |
| Selection | Validation R1; default generation subset 1,000 documents per epoch |

The commands reconstruct the supplied configurations; verify remaining defaults and exact historical invocations using logs. The validation subset used during checkpoint selection is not necessarily the same as the separately reported full validation evaluation.

## Training scenarios

Run from repository root. Use a suitable GPU index; `0` below is an example. Ensure the AMR aliases described in [data preparation](03_data_preparation.md) exist when required by the graph reader.

```bash
train_abs() {
  uv run python scripts/abstractive/run_training.py --dataset xlsum --gpu 0 \
    --epochs 5 --lr 3e-4 --batch_size 8 --grad_accum 2 --max_source_len 512 \
    --max_target_len 64 --precision fp32 --num_beams 4 "$@"
}
```

### 16 — IndoT5 sequence-to-sequence baseline

```bash
train_abs
```

Scenario: `indot5_base_5ep_3e-4_bs8x2_src512`.

### 17 — IndoT5-GCN, hybrid adaptive

```bash
train_abs --use_gcn --encoder mpnet --graph_name hybrid_tadaptive --gcn_layers 2 --gcn_hidden 256 --gcn_lr 1e-3
```

Scenario: `indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_ghybrid_tadaptive_L2_h256`.

### 18 — AMR-GCNAbs, SMATCH fully connected

```bash
train_abs --use_gcn --encoder mpnet --graph_name amr_smatch_fully_connected --gcn_layers 2 --gcn_hidden 256 --gcn_lr 1e-3
```

Scenario: `indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_gamr_smatch_fully_connected_L2_h256`.

### 19 — AMR-GCNAbs, SMATCH adaptive

```bash
train_abs --use_gcn --encoder mpnet --graph_name amr_smatch_tadaptive --gcn_layers 2 --gcn_hidden 256 --gcn_lr 1e-3
```

Scenario: `indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_gamr_smatch_tadaptive_L2_h256`.

## Evaluation of all four scenarios

```bash
for scenario in \
  indot5_base_5ep_3e-4_bs8x2_src512 \
  indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_ghybrid_tadaptive_L2_h256 \
  indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_gamr_smatch_fully_connected_L2_h256 \
  indot5_gcn_5ep_3e-4_bs8x2_src512_Empnet_gamr_smatch_tadaptive_L2_h256; do
  uv run python scripts/abstractive/run_evaluation.py --checkpoint "checkpoints/xlsum/abstractive/$scenario/best" --gpu 0 --split test --batch_size 4
done
```

For validation change `--split test` to `--split val`. Model and generation configurations are loaded from `abstractive_config.json`. The evaluation batch size is an example, not a confirmed historical value. Avoid overwriting archived results; save outputs before rerunning.

## Best checkpoint

[AMR-GCNAbs checkpoint archive](https://drive.google.com/file/d/1JtL7rot5QiDe5kDmmx9MzrZELhpZX-qM/view). Preserve `best/t5/`, `best/graph_fusion.pt` and `best/abstractive_config.json`. The historical path is `checkpoints/xlsum/abstractive/<scenario>/best`; the notebook also accepts the path without `xlsum`.

Reported output: `results/xlsum/abstractive/<scenario>/`, including generated summaries and ROUGE scores. See [06_experimental_results.md](06_experimental_results.md) for comparison.
