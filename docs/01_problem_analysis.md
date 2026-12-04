# 01. Problem Analysis

[Main README](../README.md) | [Dataset analysis](02_dataset_analysis.md) | [Data preparation](03_data_preparation.md) | [Results](06_experimental_results.md)

## Research background

This research investigates graph-based extractive and abstractive summarization of Indonesian news using the Indonesian subset of XL-Sum. Extractive summarization selects source sentences, whereas abstractive summarization generates new text. The short, paraphrastic reference summaries in XL-Sum make both content selection and concise realization important.

Sentence encoders provide vector representations but independently encoded sentences do not explicitly model document-level sentence relations. Graph construction supplies an explicit relational structure; a GCN propagates information between sentence nodes. Cosine similarity and TF-IDF capture complementary embedding-based and lexical relations. AMR-SMATCH offers an alternative derived from sentence-level semantic parses. AMR graphs themselves represent concepts and semantic relations; the downstream sentence graph uses sentences as nodes and SMATCH scores as edge weights or connectivity criteria.

## Research questions

1. How do sentence encoder, graph construction, GCN configuration and positional information affect extractive summarization?
2. How do AMR-derived sentence graphs compare with similarity-based graphs for extractive and abstractive summarization?
3. Does adding graph reasoning and gated fusion improve an IndoT5 sequence-to-sequence baseline under the reported experimental settings?
4. How do extractive and abstractive approaches differ in ROUGE performance on XL-Sum Indonesian?

## Experimental approach

| Family | Approach | Comparison |
|---|---|---|
| Extractive | Frozen sentence embeddings, GCN, scoring and selection | Lead-N, PageRank, encoder and graph variants, architecture and selection variants |
| Abstractive | Fine-tuned IndoT5 encoder-decoder | IndoT5 baseline versus hybrid-graph GCN and AMR-graph GCN |

Extractive models use oracle sentence labels; abstractive models learn from human reference summaries. The extractive pipeline uses sentence-level positional features and supervised sentence scoring. The abstractive GCN operates on pooled encoder states and projects graph information back to token representations through gated fusion.

## Hypotheses and limitations

Graph reasoning may complement sentence representations; AMR may provide useful semantic relations beyond lexical overlap. These are hypotheses, not guarantees. Independently encoded sentences reduce dependence on whole-document Transformer context windows, but individual sentence encoding and graph processing still have computational limits. Extractive outputs avoid generating new wording but may still omit context or select misleading statements; abstractive outputs may introduce unsupported claims. AMR parsing introduces potential parser errors and computational cost. ROUGE measures lexical overlap, not factuality or semantic correctness by itself. No statistical significance or multi-seed uncertainty is established by the supplied recap.

## Evaluation design

ROUGE-1, ROUGE-2 and ROUGE-L F1 are reported. ROUGE-1 is the documented checkpoint-selection objective in the latest recap. Validation is used for configuration selection, and test scores are reported separately. Greedy oracles are empirical reference benchmarks, not proven global optima. See [dataset analysis](02_dataset_analysis.md) and [experimental results](06_experimental_results.md).

## References

- Hasan et al. (2021), *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*.
- Reimers & Gurevych (2019), *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
- Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*.
- Raffel et al. (2020), *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*.
- Jing et al. (2021), *Multi-GraS: Multi-Graph Summarization*.
