# 06. Experimental Results

[Extractive experiments](04_extractive_experiments.md) | [Abstractive experiments](05_abstractive_experiments.md)

## Reporting conventions

The latest recap reports 4,780 articles in each validation and test split. All scores in the detailed tables below use the 0–100 F1 scale. A dash denotes an unreported score, not zero. The older OFAT tables retain their original 0–1 scale and historical context. Headline statements in the recap predate later model rows; the numeric rows govern the comparisons below.

## Complete experiment comparison

### Extractive: similarity graph and selection variants

| ID | Scenario | Val R1 | Val R2 | Val RL | Test R1 | Test R2 | Test RL |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | IndoSBERT, cosine 0.3, linear | 20.56 | 5.82 | 15.38 | — | — | — |
| 2 | MPNet, cosine 0.3, linear | 21.80 | 6.47 | 16.40 | — | — | — |
| 3 | MPNet, hybrid adaptive, MLP, no position | 22.42 | 6.71 | 16.74 | — | — | — |
| 4 | MPNet, hybrid adaptive, 2 layers, sinusoidal | 23.50 | 7.38 | 17.66 | 23.68 | 7.49 | 17.73 |
| 5 | MPNet, cosine fully connected | 23.55 | 7.30 | 17.54 | 23.58 | 7.40 | 17.61 |
| 6 | Scenario 4 + MMR | 23.44 | 7.36 | 17.67 | 23.61 | 7.45 | 17.76 |
| 7 | PageRank (unsupervised) | 20.10 | 5.21 | 14.47 | 19.96 | 5.31 | 14.82 |
| 8 | Scenario 4, factuality-filtered training | 23.51 | 7.35 | 17.52 | 23.67 | 7.49 | 17.69 |
| 9 | Hybrid without normalization | 23.11 | 7.18 | 17.32 | 23.29 | 7.41 | 17.46 |
| 10 | MPNet, 1 layer, hidden 256 | 23.62 | 7.39 | 17.60 | 23.69 | 7.46 | 17.69 |
| 11 | MPNet, 1 layer, hidden 768 | 23.48 | 7.30 | 17.54 | 23.43 | 7.29 | 17.50 |
| 12 | S3BERT, hybrid adaptive | 22.99 | 6.95 | 17.20 | 23.00 | 7.04 | 17.20 |
| 2a | Scenario 10, learned position | 23.52 | 07.34 | 17.61 | 23.55 | 7.388 | 17.64 |
| 4a | Scenario 10, filtered selection | 23.47 | 7.04 | 17.17 | — | — | — |
| IndoT5-Ext | IndoT5-GCNExt, hybrid adaptive | 23.98 | 7.59 | 17.95 | 24.02 | 7.75 | 18.01 |

### Extractive: AMR graphs

| ID | Scenario | Val R1 | Val R2 | Val RL | Test R1 | Test R2 | Test RL |
|---|---|---:|---:|---:|---:|---:|---:|
| 13 | AMR adaptive, MPNet | 23.11 | 7.12 | 17.27 | 23.35 | 7.27 | 17.47 |
| 14 | AMR fully connected, MPNet | 23.15 | 7.10 | 17.25 | 23.34 | 7.27 | 17.41 |
| 15 | AMR adaptive, S3BERT | 22.77 | 6.91 | 17.11 | 22.82 | 6.93 | 17.11 |

### Abstractive

| ID | Scenario | Val R1 | Val R2 | Val RL | Test R1 | Test R2 | Test RL |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | IndoT5 (s2s) | 37.17 | 17.10 | 30.75 | 37.14 | 17.11 | 30.88 |
| 17 | IndoT5-GCN, hybrid adaptive | 37.20 | 17.15 | 30.91 | 37.20 | 17.43 | 30.94 |
| 18 | AMR-GCNAbs, fully connected | 37.29 | 17.16 | 30.90 | 37.37 | 17.46 | 31.08 |
| 19 | AMR-GCNAbs, adaptive | 37.13 | 17.15 | 30.94 | 37.18 | 17.22 | 30.86 |

## Final comparison (0–1 scale, test)

| Model | Type | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|
| SBERT-GCN | Extractive | 0.2369 | 0.0746 | 0.1769 |
| AMR-GCNExt | Extractive | 0.2335 | 0.0727 | 0.1747 |
| **IndoT5-GCNExt** | Extractive | **0.2402** | **0.0775** | **0.1801** |
| IndoT5 (s2s) | Abstractive | 0.3714 | 0.1711 | 0.3088 |
| IndoT5-GCN | Abstractive | 0.3720 | 0.1743 | 0.3094 |
| **AMR-GCNAbs** | Abstractive | **0.3737** | **0.1746** | **0.3108** |

## Interpretation

- IndoT5-GCNExt exceeds the selected one-layer SBERT-GCN by 0.33 / 0.29 / 0.32 percentage points (R1/R2/RL). It has the highest reported extractive R1 on both splits.
- The one-layer MPNet model gains 0.01 R1 point on test over the two-layer model, while the two-layer model is higher on R2 and RL. The recap reports 434,689 versus 500,481 parameters respectively; lower parameter count is a practical trade-off, not proof of superior generalization.
- AMR adaptive extractive slightly exceeds AMR fully connected on test R1 (0.01 point), ties R2 and exceeds RL by 0.06. It is below the selected similarity-based extractive models.
- MMR slightly lowers R1 but raises RL versus scenario 4 on test. Factuality-filtered training does not improve R1 relative to scenario 4. These ROUGE scores do not measure factuality directly.
- Hybrid IndoT5-GCN gains 0.06 / 0.32 / 0.06 points over IndoT5 baseline on test. AMR-GCNAbs fully connected gains 0.23 / 0.35 / 0.20 points over baseline, and 0.17 / 0.03 / 0.14 over hybrid GCN. It leads validation R1/R2 and all three test metrics; the adaptive variant leads validation RL (30.94).
- These are observed numerical differences. No confidence intervals, paired significance tests or multiple-seed results were supplied. Do not claim statistically significant improvement or causal effects from confounded comparisons.

## Historical OFAT experiments (archived source documentation)

These tables describe the earlier sequential configuration search, not the final six-model ranking. Historical settings and results are retained for traceability. The earlier two-layer configuration was selected before later one-layer and IndoT5 experiments. Exact terminal history for these historical variants is not supplied.

### Baseline

| Method | R1     | R2     | RL     |
| ------ | ------ | ------ | ------ |
| Oracle | 0.3660 | 0.1306 | 0.2505 |
| Lead-2 | 0.2189 | 0.0641 | 0.1621 |
| Lead-1 | 0.2119 | 0.0726 | 0.1755 |
| Lead-3 | 0.2073 | 0.0594 | 0.1472 |

### Eksperimen 1: Encoder

| Encoder                        | Dim     | R1         | R2         | RL         |
| ------------------------------ | ------- | ---------- | ---------- | ---------- |
| denaya (indoSBERT-large)       | 256     | 0.2056     | 0.0582     | 0.1538     |
| **mpnet (multilingual-mpnet)** | **768** | **0.2180** | **0.0647** | **0.1640** |

### Eksperimen 2: Threshold Graf

| Threshold          | R1         | R2         | RL         |
| ------------------ | ---------- | ---------- | ---------- |
| 0.0 (no threshold) | 0.2204     | 0.0660     | 0.1658     |
| 0.1                | 0.2198     | 0.0653     | 0.1651     |
| 0.2                | 0.2191     | 0.0655     | 0.1655     |
| 0.3 (default)      | 0.2180     | 0.0647     | 0.1640     |
| 0.5                | 0.2121     | 0.0614     | 0.1592     |
| **adaptive**       | **0.2209** | **0.0659** | **0.1658** |

### Eksperimen 3: Jenis Graf

| Jenis Graf       | R1         | R2         | RL         | Params |
| ---------------- | ---------- | ---------- | ---------- | ------ |
| cosine           | 0.2209     | 0.0659     | 0.1658     | 459K   |
| tfidf            | 0.2134     | 0.0632     | 0.1610     | 459K   |
| **hybrid_union** | **0.2217** | **0.0670** | **0.1669** | 459K   |
| hybrid_intersect | 0.2150     | 0.0637     | 0.1619     | 459K   |
| multi_gcn        | 0.2200     | 0.0662     | 0.1655     | 853K   |

### 4a: Jumlah Layer

| Num Layers | R1         | R2         | RL         | Params | Best Epoch |
| ---------- | ---------- | ---------- | ---------- | ------ | ---------- |
| 1          | 0.2216     | 0.0665     | 0.1665     | 394K   | 6          |
| **2**      | **0.2217** | **0.0670** | **0.1669** | 459K   | 9          |

### 4b: Hidden Dimension

| Hidden Dim | R1         | R2         | RL         | Params   | Best Epoch |
| ---------- | ---------- | ---------- | ---------- | -------- | ---------- |
| 128        | 0.2198     | 0.0656     | 0.1652     | 213K     | 7          |
| **256**    | **0.2217** | **0.0670** | **0.1669** | **459K** | 9          |
| 512        | 0.2203     | 0.0659     | 0.1656     | 1,050K   | 9          |

### 4c: Residual Connection

| Residual  | R1         | R2         | RL         | Params | Best Epoch |
| --------- | ---------- | ---------- | ---------- | ------ | ---------- |
| **outer** | **0.2217** | **0.0670** | **0.1669** | 459K   | 9          |
| none      | 0.2030     | 0.0542     | 0.1474     | 263K   | 4          |

### 4d: Dropout

| Dropout        | R1         | R2         | RL         | Best Epoch |
| -------------- | ---------- | ---------- | ---------- | ---------- |
| **0.0 (none)** | **0.2220** | **0.0669** | **0.1675** | 7          |
| 0.1            | 0.2203     | 0.0659     | 0.1661     | 9          |
| 0.3 (default)  | 0.2217     | 0.0670     | 0.1669     | 9          |
| 0.5            | 0.2199     | 0.0658     | 0.1653     | 7          |

### Ringkasan Eksperimen 4

| Sub-eksperimen   | Variasi diuji      | Terpilih | Val R1 |
| ---------------- | ------------------ | -------- | ------ |
| 4a: Jumlah Layer | 1, 2               | 2        | 0.2217 |
| 4b: Hidden Dim   | 128, 256, 512      | 256      | 0.2217 |
| 4c: Residual     | outer, none        | outer    | 0.2217 |
| 4d: Dropout      | 0.0, 0.1, 0.3, 0.5 | 0.0      | 0.2220 |

### Eksperimen 5: Scoring Head

| Scoring | R1         | R2         | RL         | Params | Best Epoch |
| ------- | ---------- | ---------- | ---------- | ------ | ---------- |
| linear  | 0.2220     | 0.0669     | 0.1675     | 459K   | 7          |
| **mlp** | **0.2242** | **0.0671** | **0.1674** | 492K   | 5          |
| context | 0.2230     | 0.0676     | 0.1680     | 460K   | 8          |

### Eksperimen 6: Positional Encoding

| Pos Method          | R1         | R2         | RL         | Params | Best Epoch |
| ------------------- | ---------- | ---------- | ---------- | ------ | ---------- |
| none                | 0.2242     | 0.0671     | 0.1674     | 492K   | 5          |
| simple              | 0.2336     | 0.0729     | 0.1748     | 494K   | 8          |
| **sinusoidal (16)** | **0.2350** | **0.0738** | **0.1766** | 500K   | 7          |
| learned (16)        | 0.2350     | 0.0741     | 0.1762     | 510K   | 7          |

### Konfigurasi Terbaik dari OFAT

| Eksperimen             | Variasi Diuji                                    | Terpilih       | Val R1 | Delta   |
| ---------------------- | ------------------------------------------------ | -------------- | ------ | ------- |
| Baseline (default)     | —                                                | —              | 0.2180 | —       |
| 1: Encoder             | denaya, mpnet                                    | mpnet          | 0.2180 | —       |
| 2: Threshold           | 0.0, 0.1, 0.2, 0.3, 0.5, adaptive                | adaptive       | 0.2209 | +0.0029 |
| 3: Jenis Graf          | cosine, tfidf, hybrid_union/intersect, multi_gcn | hybrid_union   | 0.2217 | +0.0008 |
| 4a: Jumlah Layer       | 1, 2                                             | 2              | 0.2217 | +0.0000 |
| 4b: Hidden Dim         | 128, 256, 512                                    | 256            | 0.2217 | +0.0000 |
| 4c: Residual           | outer, none                                      | outer          | 0.2217 | +0.0000 |
| 4d: Dropout            | 0.0, 0.1, 0.3, 0.5                               | 0.0            | 0.2220 | +0.0003 |
| 5: Scoring Head        | linear, mlp, context                             | mlp            | 0.2242 | +0.0022 |
| 6: Positional Encoding | none, simple, sinusoidal, learned                | sinusoidal(16) | 0.2350 | +0.0108 |

### Konfigurasi Terbaik dari OFAT

| Parameter  | Nilai          |
| ---------- | -------------- |
| encoder    | mpnet (768d)   |
| threshold  | adaptive       |
| graph      | hybrid_union   |
| num_layers | 2              |
| hidden_dim | 256            |
| residual   | outer          |
| dropout    | 0.0            |
| scoring    | mlp            |
| pos_method | sinusoidal(16) |
| params     | 500K           |

### Variasi Top-K

| Top-K | R1         | R2         | RL         |
| ----- | ---------- | ---------- | ---------- |
| 1     | 0.2161     | 0.0736     | 0.1785     |
| **2** | **0.2368** | **0.0749** | **0.1773** |
| 3     | 0.2263     | 0.0698     | 0.1617     |

### Perbandingan dengan Baseline

| Method              | R1         | R2         | RL         |
| ------------------- | ---------- | ---------- | ---------- |
| Oracle              | 0.3660     | 0.1306     | 0.2505     |
| **SBERT+GCN (k=2)** | **0.2368** | **0.0749** | **0.1773** |
| Lead-2              | 0.2189     | 0.0641     | 0.1621     |
| Lead-1              | 0.2119     | 0.0726     | 0.1755     |
| Lead-3              | 0.2073     | 0.0594     | 0.1472     |

### Perbandingan pada Val Set

| Konfigurasi                     | Val R1     | Val R2     | Val RL     | Params | Best Epoch |
| ------------------------------- | ---------- | ---------- | ---------- | ------ | ---------- |
| SBERT-only (num_layers=0)       | 0.2312     | 0.0704     | 0.1718     | 234K   | 8          |
| **SBERT+GCN (num_layers=2)**    | **0.2350** | **0.0738** | **0.1766** | 500K   | 7          |

### Perbandingan pada Test Set

| Konfigurasi                     | R1         | R2         | RL         | Params |
| ------------------------------- | ---------- | ---------- | ---------- | ------ |
| SBERT-only (num_layers=0)       | 0.2331     | 0.0729     | 0.1740     | 234K   |
| **SBERT+GCN (num_layers=2)**    | **0.2368** | **0.0749** | **0.1773** | 500K   |
| Delta (kontribusi GCN)          | +0.0037    | +0.0020    | +0.0033    | +266K  |

## Verification notes

The source recap marks scenario 3 dropout with a dagger without explaining it. It reports 500,481 parameters for the one-layer IndoT5 experiment; verify against the checkpoint. Validation/test score precision is preserved (including 7.388 for learned position test R2). Historical OFAT tables may use different settings from the latest recap, and some archived headings/labels remain in the original Indonesian to preserve provenance. The full original recap remains the source for detailed configuration wording; missing test scores were not invented.
