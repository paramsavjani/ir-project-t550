import json
import sys
import time

import numpy as np

from common import (CACHE, DATA, RESULTS, bm25_search, doc_text, evaluate,
                    fuse_convex, load_beir, save_json)

K = 10


def topk(scores, k=K):
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]


def rel_set(qrels_q):
    return {d for d, g in qrels_q.items() if g > 0}


for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, queries, qrels = load_beir(ds)
    bm25 = json.load(open(RESULTS / f"{ds}_bm25_run.json"))
    dense = json.load(open(RESULTS / f"{ds}_dense_bge_run.json"))
    hyb = json.load(open(RESULTS / f"{ds}_static_bge_run.json"))
    out = {"dataset": ds}

    only_b, only_d, both, neither, overlap = [], [], [], [], []
    for q in qrels:
        if q not in bm25 or q not in dense:
            continue
        rel = rel_set(qrels[q])
        if not rel:
            continue
        tb, td = set(topk(bm25[q])), set(topk(dense[q]))
        rb, rd = rel & tb, rel & td
        only_b.append(len(rb - rd)); only_d.append(len(rd - rb))
        both.append(len(rb & rd)); neither.append(len(rel - rb - rd))
        overlap.append(len(tb & td) / K)
    out["complementarity_top10"] = {
        "relevant_found_by_bm25_only": float(np.mean(only_b)),
        "relevant_found_by_dense_only": float(np.mean(only_d)),
        "relevant_found_by_both": float(np.mean(both)),
        "relevant_found_by_neither": float(np.mean(neither)),
        "mean_top10_list_overlap": float(np.mean(overlap)),
    }
    print(f"[{ds}] per query, relevant docs in top-10: BM25-only {np.mean(only_b):.2f} | "
          f"dense-only {np.mean(only_d):.2f} | both {np.mean(both):.2f} | missed {np.mean(neither):.2f} | "
          f"list overlap {np.mean(overlap):.2f}")

    def recall_at(run, k=100):
        vals = []
        for q in qrels:
            rel = rel_set(qrels[q])
            if not rel or q not in run:
                continue
            vals.append(len(rel & set(topk(run[q], k))) / len(rel))
        return float(np.mean(vals))

    union_vals = []
    for q in qrels:
        rel = rel_set(qrels[q])
        if not rel:
            continue
        pool = set(topk(bm25.get(q, {}), 100)) | set(topk(dense.get(q, {}), 100))
        union_vals.append(len(rel & pool) / len(rel))
    out["pool_recall_100"] = {"bm25": recall_at(bm25), "dense": recall_at(dense),
                              "hybrid": recall_at(hyb),
                              "union_ceiling": float(np.mean(union_vals))}
    print(f"[{ds}] Recall@100 - BM25 {out['pool_recall_100']['bm25']:.4f} | "
          f"dense {out['pool_recall_100']['dense']:.4f} | hybrid {out['pool_recall_100']['hybrid']:.4f} | "
          f"union ceiling {out['pool_recall_100']['union_ceiling']:.4f}")

    import bm25s, Stemmer
    stemmer = Stemmer.Stemmer("english")
    texts = [doc_text(corpus[d]) for d in corpus]
    t0 = time.time()
    toks = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25(k1=0.9, b=0.4)
    retriever.index(toks, show_progress=False)
    bm25_index = time.time() - t0
    probe = [queries[q] for q in list(queries)[:50]]
    qt = bm25s.tokenize(probe, stopwords="en", stemmer=stemmer, show_progress=False)
    t0 = time.time()
    retriever.retrieve(qt, k=100, show_progress=False)
    bm25_query_ms = (time.time() - t0) / len(probe) * 1000
    emb_path = next(CACHE.glob(f"{ds}__BAAI*.npz"), None)
    emb_mb = emb_path.stat().st_size / 1e6 if emb_path else None
    n_docs = len(corpus)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    sample = [doc_text(corpus[d]) for d in list(corpus)[:200]]
    t0 = time.time(); model.encode(sample, batch_size=64, show_progress_bar=False)
    enc_rate = 200 / (time.time() - t0)
    qs = [queries[q] for q in list(queries)[:50]]
    t0 = time.time(); model.encode(qs, batch_size=64, show_progress_bar=False)
    q_enc_ms = (time.time() - t0) / 50 * 1000

    out["cost"] = {
        "n_docs": n_docs,
        "bm25_index_seconds": round(bm25_index, 2),
        "bm25_query_ms": round(bm25_query_ms, 2),
        "dense_corpus_encode_docs_per_sec": round(enc_rate, 1),
        "dense_corpus_encode_estimated_min": round(n_docs / enc_rate / 60, 1),
        "dense_query_encode_ms": round(q_enc_ms, 1),
        "embedding_index_mb": round(emb_mb, 1) if emb_mb else None,
        "bm25_index_mb_estimate": round(sum(len(doc_text(d)) for d in corpus.values()) / 1e6 * 0.4, 1),
    }
    print(f"[{ds}] cost: BM25 index {out['cost']['bm25_index_seconds']}s, query "
          f"{out['cost']['bm25_query_ms']}ms | dense encode {enc_rate:.0f} docs/s "
          f"(~{out['cost']['dense_corpus_encode_estimated_min']} min for {n_docs} docs), "
          f"query {q_enc_ms:.0f}ms, index {emb_mb:.0f}MB")

    _, pq_b = evaluate(qrels, bm25, per_query=True)
    _, pq_h = evaluate(qrels, hyb, per_query=True)
    diffs = sorted(((pq_h[q]["ndcg_cut_10"] - pq_b[q]["ndcg_cut_10"], q) for q in pq_h),
                   reverse=True)
    def describe(q):
        rel = rel_set(qrels[q])
        tb, th = topk(bm25.get(q, {}), 1), topk(hyb.get(q, {}), 1)
        return {"qid": q, "query": queries[q],
                "ndcg_bm25": round(pq_b[q]["ndcg_cut_10"], 3),
                "ndcg_hybrid": round(pq_h[q]["ndcg_cut_10"], 3),
                "n_relevant": len(rel),
                "top1_bm25": doc_text(corpus[tb[0]])[:160] if tb else "",
                "top1_hybrid": doc_text(corpus[th[0]])[:160] if th else ""}
    out["biggest_gains"] = [describe(q) for _, q in diffs[:5]]
    out["biggest_losses"] = [describe(q) for _, q in diffs[-5:]]
    save_json(out, RESULTS / f"{ds}_diagnostics.json")
