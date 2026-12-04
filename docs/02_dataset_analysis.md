# 02. Dataset Analysis

[Main README](../README.md) | [Data preparation](03_data_preparation.md)

## Dataset and descriptive statistics

XL-Sum Indonesian contains BBC news articles and human-written reference summaries. The following descriptive statistics are retained from the earlier dataset analysis in the source-code archive; they have not been recomputed against the current Drive files.

### Dataset splits

| Split      | Documents |
| ---------- | -------------- |
| Train      | 38,242         |
| Validation | 4,780          |
| Test       | 4,780          |

### Document statistics

| Metric             | Train | Val   | Test  |
| ------------------ | ----- | ----- | ----- |
| Mean sentences/document   | 24.8  | 20.7  | 21.2  |
| Median sentences/document | 15    | 14    | 15    |
| P95 sentences/document    | 74    | 57    | 60    |
| Max sentences/document    | 557   | 108   | 149   |
| Mean words/document      | 423.5 | 355.9 | 362.2 |
| Mean words/sentence  | 17.1  | 17.2  | 17.1  |

### Summary statistics

| Metric                 | Train | Val  | Test |
| ---------------------- | ----- | ---- | ---- |
| Mean words/summary      | 22.2  | 21.4 | 21.3 |
| Median words/summary    | 21    | 21   | 21   |
| Mean sentences/summary   | 1.11  | 1.06 | 1.07 |
| Median sentences/summary | 1     | 1    | 1    |

### Compression ratio

| Metric | Train | Val   | Test  |
| ------ | ----- | ----- | ----- |
| Mean   | 0.083 | 0.083 | 0.082 |
| Median | 0.076 | 0.079 | 0.078 |

### Extractive coverage and density

| Metric          | Train | Val   | Test  |
| --------------- | ----- | ----- | ----- |
| Coverage (mean) | 0.601 | 0.598 | 0.604 |
| Density (mean)  | 1.160 | 1.135 | 1.145 |

### Novel n-grams

| N-gram       | Train | Val   | Test  |
| ------------ | ----- | ----- | ----- |
| Novel 1-gram | 0.399 | 0.402 | 0.396 |
| Novel 2-gram | 0.811 | 0.815 | 0.810 |
| Novel 3-gram | 0.935 | 0.938 | 0.937 |
| Novel 4-gram | 0.973 | 0.976 | 0.975 |

The median reference contains one sentence and 21 words. The reported mean compression ratio is about 8%. Approximately 81% of reference bigrams are novel, indicating a highly paraphrastic target. Long documents and short references motivate compact sentence selection; these descriptive statistics do not prove identical split distributions.

## Oracle labeling comparison

The latest supplied oracle recap reports F1 on a 0–100 scale. ROUGE-L for R2-optimized labels was not supplied.

| Label objective | Split | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|
| ROUGE-1 | Train | 36.65 | 13.10 | 24.87 |
| ROUGE-1 | Validation | 36.55 | 13.16 | 24.94 |
| ROUGE-1 | Test | 36.60 | 13.06 | 25.05 |
| ROUGE-2 | Train | 33.01 | 16.79 | — |
| ROUGE-2 | Validation | 32.97 | 16.69 | — |
| ROUGE-2 | Test | 32.96 | 16.72 | — |

ROUGE-L values for R1 labels are from the earlier dataset analysis. The R1-optimized test oracle gains 3.64 percentage points in R1 relative to R2 optimization; the latter gains 3.66 points in R2. Across splits, the range of each reported objective/metric combination is at most 0.10 points. R1 labels are used in the documented supervised extractive experiments. This is a greedy empirical benchmark, not a proof of the maximum achievable extractive score.

## Lead-N baselines

| Method | R1 (test) | R2 (test) | RL (test) |
| ------ | --------- | --------- | --------- |
| Lead-1 | 0.2119    | 0.0726    | 0.1755    |
| Lead-2 | 0.2189    | 0.0641    | 0.1621    |
| Lead-3 | 0.2073    | 0.0594    | 0.1472    |

The historical baseline table uses 0–1 scores. Lead-2 has the highest R1, while Lead-1 has the highest R2 and RL. Lead-3 is lower than both across these metrics.

## Label distribution and class imbalance

| Metric               | Train  | Val   | Test  |
| -------------------- | ------ | ----- | ----- |
| Mean positive sentences/document      | 2.04   | 1.98  | 1.98  |
| Negative:positive ratio        | 11.2:1 | 9.5:1 | 9.7:1 |
| Suggested pos_weight | 11     | 9     | 10    |

The approximately 11:1 negative-to-positive ratio in training motivates `pos_weight=11`. Mean positive labels per document are close to two, consistent with the documented `top_k=2` setting. The abstractive model instead uses reference summaries directly.

## Reproduction

See the preprocessing and oracle commands in [03_data_preparation.md](03_data_preparation.md). Descriptive-statistics and baseline scripts in the archived source include `scripts/analyze_dataset.py`, `scripts/analyze_labels.py`, `scripts/analyze_oracle.py`, and `scripts/analyze_lead.py`; availability and exact arguments in the current repository should be checked before use.
