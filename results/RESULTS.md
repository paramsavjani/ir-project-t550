# Results

All numbers are on the official BEIR test split. The fusion weight and the
adaptive-gate parameters were selected on a separate train/dev split and then
frozen; nothing below is tuned on test except the rows explicitly marked as
oracle or upper bound.

## SciFact  (BEIR paper BM25 NDCG@10 = 0.665)

| Method | NDCG@10 | MAP@100 | Recall@100 | MRR |
|---|---|---|---|---|
| BM25 (baseline, reproduced) | 0.6762 | 0.6369 | 0.9127 | 0.6456 |
| Dense only (minilm) | 0.6451 | 0.6031 | 0.9250 | 0.6110 |
| Dense only (bge) | 0.7127 | 0.6736 | 0.9417 | 0.6866 |
| RRF BM25+minilm | 0.7139 | 0.6701 | 0.9483 | 0.6806 |
| Hybrid a=0.55 BM25+minilm | 0.7249 | 0.6863 | 0.9467 | 0.6967 |
| QAF (confidence gate) BM25+minilm | 0.7325 | 0.6922 | 0.9467 | 0.7030 |
| QAF-v2 (learned gate) BM25+minilm | 0.7286 | 0.6881 | 0.9477 | 0.6990 |
| _oracle per-query a, upper bound_ BM25+minilm | 0.7755 | - | - | - |
| RRF BM25+bge | 0.7232 | 0.6814 | 0.9650 | 0.6916 |
| Hybrid a=0.4 BM25+bge | 0.7314 | 0.6918 | 0.9667 | 0.7012 |
| QAF (confidence gate) BM25+bge | 0.7319 | 0.6925 | 0.9667 | 0.7019 |
| QAF-v2 (learned gate) BM25+bge | 0.7275 | 0.6904 | 0.9667 | 0.6992 |
| _oracle per-query a, upper bound_ BM25+bge | 0.7911 | - | - | - |
| bm25 + cross-encoder rerank@20 | 0.6801 | 0.6410 | 0.9127 | 0.6537 |
| static_bge + cross-encoder rerank@20 | 0.6882 | 0.6504 | 0.9667 | 0.6602 |

## NFCorpus  (BEIR paper BM25 NDCG@10 = 0.325)

| Method | NDCG@10 | MAP@100 | Recall@100 | MRR |
|---|---|---|---|---|
| BM25 (baseline, reproduced) | 0.3177 | 0.1434 | 0.2457 | 0.5244 |
| Dense only (minilm) | 0.3159 | 0.1424 | 0.3115 | 0.5096 |
| Dense only (bge) | 0.3430 | 0.1555 | 0.3111 | 0.5332 |
| RRF BM25+minilm | 0.3518 | 0.1685 | 0.3215 | 0.5672 |
| Hybrid a=0.55 BM25+minilm | 0.3554 | 0.1667 | 0.3206 | 0.5671 |
| QAF (confidence gate) BM25+minilm | 0.3519 | 0.1636 | 0.3196 | 0.5635 |
| QAF-v2 (learned gate) BM25+minilm | 0.3574 | 0.1691 | 0.3203 | 0.5656 |
| _oracle per-query a, upper bound_ BM25+minilm | 0.4006 | - | - | - |
| RRF BM25+bge | 0.3595 | 0.1727 | 0.3117 | 0.5741 |
| Hybrid a=0.4 BM25+bge | 0.3620 | 0.1709 | 0.3125 | 0.5610 |
| QAF (confidence gate) BM25+bge | 0.3625 | 0.1696 | 0.3097 | 0.5723 |
| QAF-v2 (learned gate) BM25+bge | 0.3631 | 0.1721 | 0.3129 | 0.5775 |
| _oracle per-query a, upper bound_ BM25+bge | 0.4055 | - | - | - |
| bm25 + cross-encoder rerank@20 | 0.3403 | 0.1510 | 0.2457 | 0.5819 |
| static_bge + cross-encoder rerank@20 | 0.3584 | 0.1715 | 0.3126 | 0.5878 |

## SciDocs  (BEIR paper BM25 NDCG@10 = 0.158)

| Method | NDCG@10 | MAP@100 | Recall@100 | MRR |
|---|---|---|---|---|
| BM25 (baseline, reproduced) | 0.1505 | 0.1015 | 0.3489 | 0.2747 |
| Dense only (minilm) | 0.2164 | 0.1559 | 0.5101 | 0.3707 |
| Dense only (bge) | 0.2052 | 0.1435 | 0.4591 | 0.3586 |
| RRF BM25+minilm | 0.1981 | 0.1408 | 0.4774 | 0.3507 |
| Hybrid a=0.2 BM25+minilm (a chosen on test, upper bound) | 0.2197 | 0.1579 | 0.4962 | 0.3781 |
| RRF BM25+bge | 0.1911 | 0.1343 | 0.4419 | 0.3418 |
| Hybrid a=0.4 BM25+bge (a transferred, zero-shot) | 0.2043 | 0.1433 | 0.4456 | 0.3588 |
| Hybrid a=0.1 BM25+bge (a chosen on test, upper bound) | 0.2071 | 0.1455 | 0.4593 | 0.3601 |

## Transfer of the fusion weight

| Target test set | BM25 | dense | best a on target (upper bound) | a from scifact (train) | a from nfcorpus (dev) | a from naive 0.5 |
|---|---|---|---|---|---|---|
| SciFact | 0.6762 | 0.7127 | 0.7329 (a=0.45) | 0.7314 | 0.7314 | 0.7304 |
| NFCorpus | 0.3180 | 0.3430 | 0.3655 (a=0.45) | 0.3620 | 0.3620 | 0.3627 |
| SciDocs | 0.1505 | 0.2052 | 0.2075 (a=0.15) | 0.2043 | 0.2043 | 0.1993 |

## Significance, SciFact (paired bootstrap, 10k resamples; Bonferroni p < 0.00417)

| Comparison | mean diff | 95% CI | p (bootstrap) | significant |
|---|---|---|---|---|
| hybrid_bge vs bm25 | +0.0552 | [+0.0311, +0.0795] | 0.0001 | yes |
| hybrid_bge vs bm25 tuned | +0.0531 | [+0.0303, +0.0773] | 0.0001 | yes |
| bm25 tuned vs bm25 | +0.0021 | [-0.0054, +0.0102] | 0.5980 | no |
| hybrid_bge vs dense | +0.0187 | [+0.0004, +0.0370] | 0.0461 | no |
| hybrid_minilm vs bm25 | +0.0487 | [+0.0300, +0.0681] | 0.0001 | yes |
| hybrid_minilm vs dense | +0.0798 | [+0.0514, +0.1090] | 0.0001 | yes |
| rrf_bge vs bm25 | +0.0470 | [+0.0257, +0.0686] | 0.0001 | yes |
| hybrid_bge vs rrf_bge | +0.0082 | [-0.0060, +0.0228] | 0.2612 | no |
| qaf_bge vs hybrid_bge | +0.0005 | [-0.0032, +0.0042] | 0.7722 | no |
| gate_bge vs hybrid_bge | -0.0039 | [-0.0191, +0.0108] | 0.6111 | no |
| rerank_bm25 vs bm25 | +0.0039 | [-0.0230, +0.0311] | 0.7849 | no |
| rerank_hybrid vs hybrid_bge | -0.0432 | [-0.0703, -0.0171] | 0.0022 | yes |

## Significance, NFCorpus (paired bootstrap, 10k resamples; Bonferroni p < 0.00417)

| Comparison | mean diff | 95% CI | p (bootstrap) | significant |
|---|---|---|---|---|
| hybrid_bge vs bm25 | +0.0443 | [+0.0284, +0.0611] | 0.0001 | yes |
| hybrid_bge vs bm25 tuned | +0.0399 | [+0.0244, +0.0557] | 0.0001 | yes |
| bm25 tuned vs bm25 | +0.0044 | [+0.0011, +0.0079] | 0.0116 | no |
| hybrid_bge vs dense | +0.0190 | [+0.0094, +0.0292] | 0.0007 | yes |
| hybrid_minilm vs bm25 | +0.0377 | [+0.0250, +0.0516] | 0.0001 | yes |
| hybrid_minilm vs dense | +0.0395 | [+0.0238, +0.0563] | 0.0001 | yes |
| rrf_bge vs bm25 | +0.0418 | [+0.0282, +0.0567] | 0.0001 | yes |
| hybrid_bge vs rrf_bge | +0.0025 | [-0.0056, +0.0105] | 0.5395 | no |
| qaf_bge vs hybrid_bge | +0.0005 | [-0.0040, +0.0051] | 0.8409 | no |
| gate_bge vs hybrid_bge | +0.0010 | [-0.0051, +0.0074] | 0.7446 | no |
| rerank_bm25 vs bm25 | +0.0226 | [+0.0117, +0.0341] | 0.0001 | yes |
| rerank_hybrid vs hybrid_bge | -0.0036 | [-0.0169, +0.0091] | 0.5769 | no |

## Significance, SciDocs (paired bootstrap, 10k resamples; Bonferroni p < 0.01250)

| Comparison | mean diff | 95% CI | p (bootstrap) | significant |
|---|---|---|---|---|
| hybrid_bge vs bm25 | +0.0538 | [+0.0464, +0.0612] | 0.0001 | yes |
| hybrid_bge vs dense | -0.0009 | [-0.0063, +0.0047] | 0.7543 | no |
| rrf_bge vs bm25 | +0.0406 | [+0.0346, +0.0468] | 0.0001 | yes |
| hybrid_bge vs rrf_bge | +0.0132 | [+0.0092, +0.0173] | 0.0001 | yes |

