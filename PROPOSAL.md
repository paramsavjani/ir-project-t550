# Project Proposal

**Title.** Which fusion function should a hybrid retriever use? A controlled comparison of
score, rank and learned fusion on BEIR and BRIGHT

**Course.** IT550 Information Retrieval  **Team.** Param Savjani (202303046), Nidhi Dodiya (202303009)

**Basis paper.** Bruch, Gai and Ingber (2023), *An Analysis of Fusion Functions for Hybrid
Retrieval*, ACM Transactions on Information Systems 42(1). https://arxiv.org/abs/2210.11934

**Benchmarks.** BEIR (Thakur et al., NeurIPS 2021 Datasets and Benchmarks,
https://arxiv.org/abs/2104.08663) and BRIGHT (Su et al., 2024,
https://arxiv.org/abs/2407.12883).

## 1. Task and scope

Ad-hoc document retrieval with a hybrid first stage: one lexical retriever, one dense
retriever, and a fusion function that merges their two ranked lists. The object of study is
the fusion function. The two retrievers are held fixed throughout, so every difference in
the results is attributable to the merging rule alone.

Collections: SciFact, NFCorpus and SciDocs from BEIR, plus four subsets of BRIGHT (Pony,
TheoremQA-Theorems, Economics, Psychology), a 2024 reasoning-intensive benchmark on which
both retrievers are weak. The primary metric is NDCG@10, with MAP@100, Recall@100 and MRR
alongside it. Retrieval depth is 100 everywhere.

## 2. Problem

Hybrid retrieval is now the default design for a first stage, and the merge step is the
part that receives the least attention. In practice it is a library default: reciprocal
rank fusion with k = 60, or a weighted sum of min-max normalised scores. Those defaults are
rarely checked against the data they run on, even though the step is free to change.

## 3. Baseline

Two baselines. First, the published BM25 numbers for the BEIR collections, which the
lexical retriever must reproduce (Lucene-style scoring, k1 = 0.9, b = 0.4, English
stopwords, Porter stemming, via `bm25s`). Second, the two fusion functions people actually
deploy — reciprocal rank fusion at k = 60, and the convex combination of min-max normalised
scores — which every other function is measured against.

## 4. What is reproduced, and what is added

Bruch et al. argue that the convex combination of normalised scores is preferable to
reciprocal rank fusion, that reciprocal rank fusion is sensitive to its parameter despite
its reputation, that ordinary min-max normalisation discards information in favour of a
theoretical min-max variant, and that the convex weight is sample efficient. All four
claims are tested here.

The extension widens the comparison considerably:

1. **Four families instead of a handful.** Score-based (convex combination under nine
   normalisations, a gamma-sharpened variant, and the Fox & Shaw CombSUM/MNZ/ANZ/MAX/MIN/MED
   family), rank-based (reciprocal rank fusion, rank-biased centroid, inverse square rank,
   Borda count, each with a weighted form), a score-and-rank family that contains the two
   standard choices as special cases, and learned fusion (logistic regression and
   gradient-boosted trees over ten per-query features).
2. **A newer and much harder benchmark.** BRIGHT, where both retrievers score very low, so
   a fusion rule cannot look good merely because its inputs are strong.
3. **Per-query significance tests** of every function against the two deployed defaults, so
   the reader can see which parts of the ranking are real and which are a cluster.
4. **Transfer cost.** How much each tunable function gives up when its parameter is frozen
   on one collection and applied to another — the situation in practice, since a new
   collection rarely comes with labels.
5. **Sample efficiency** of parameter selection, extended from the convex weight to the
   rank-based parameters.

## 5. Questions the project answers

1. Which fusion function is best, and by how much over the deployed defaults?
2. Does score normalisation matter, and which normalisation?
3. Is reciprocal rank fusion's default k a good choice?
4. Does a family that generalises both standard choices beat them?
5. Does learned fusion pay off at this data scale?
6. Can a tuned parameter be reused on an unseen collection?
7. How many labelled queries are needed to set a fusion parameter?
8. Which of the differences in the ranking survive a significance test?

## 6. Evaluation plan

Same collections, same metric and same retrieval depth for every function. A function with
parameters searches its whole grid on a train or dev split, is then frozen, and is applied
once to the test split. Collections with no tuning split use the parameter tuned on
SciFact, which is the out-of-domain setting. Each tunable function also reports its best
parameter on the target test set; that is an upper bound no deployed system could use, it
is reported only to measure what the frozen parameter gives up, and it is labelled as such
everywhere it appears. Differences are tested with a paired bootstrap over per-query
NDCG@10 (10,000 resamples) and a paired t-test, Bonferroni corrected. Rankings are made
deterministic by breaking ties on document id.

## 7. Deliverables

Source code with instructions (`README.md`, `src/`), the full per-collection table for
every fusion function (`FUSION_RESULTS.md`), the hybrid results table
(`results/RESULTS.md`), figures, the final report and the presentation. Everything runs on
a laptop CPU; no GPU and no fine-tuning.

## 8. Plan

| Week | Work |
|---|---|
| 1 | Read the basis paper and the two benchmark papers. Set up the environment, reproduce BM25 on the BEIR collections, run the dense retriever, convert BRIGHT into BEIR layout. |
| 2 | Implement the fusion library: all four families, every normalisation, the weighted and two-parameter variants, the learned models. Verify that the convex combination reproduces its own endpoints. |
| 3 | Run the comparison in and out of domain, the significance tests, the transfer study and the sample-efficiency study. |
| 4 | Figures, final report, slides, code clean-up. |

## 9. Risks and limitations

Seven English collections, and the BRIGHT subsets have around a hundred queries each, so
many of the gaps at the top of the ranking will not be statistically distinguishable; the
significance section is part of the plan rather than an afterthought. One dense model and
one BM25 configuration, so the conclusions are about the merging step given these two
inputs. All out-of-domain parameters are transferred from a single source collection, so
the transfer numbers should be read as one draw rather than an average. The learned models
are fitted on small tuning splits, so a poor showing is evidence about this data regime
rather than about learned fusion in general.
