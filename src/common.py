import json
import os
from pathlib import Path

import numpy as np
import pytrec_eval

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)


def load_beir(name, split="test"):
    from beir.datasets.data_loader import GenericDataLoader

    corpus, queries, qrels = GenericDataLoader(str(DATA / name)).load(split=split)
    return corpus, queries, qrels


def canonical(run, k=None):
    out = {}
    for qid, docs in run.items():
        ranked = sorted(docs.items(), key=lambda x: (-x[1], x[0]))
        if k is not None:
            ranked = ranked[:k]
        out[qid] = dict(ranked)
    return out


def doc_text(doc):
    title = doc.get("title", "") or ""
    text = doc.get("text", "") or ""
    return (title + " " + text).strip()


def bm25_search(corpus, queries, k=100, k1=0.9, b=0.4):
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    doc_ids = list(corpus.keys())
    texts = [doc_text(corpus[d]) for d in doc_ids]
    tokens = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(tokens, show_progress=False)

    qids = list(queries.keys())
    qtok = bm25s.tokenize([queries[q] for q in qids], stopwords="en", stemmer=stemmer, show_progress=False)
    idx, scores = retriever.retrieve(qtok, k=min(k, len(doc_ids)), show_progress=False)

    run = {}
    for qi, qid in enumerate(qids):
        run[qid] = {doc_ids[int(d)]: float(s) for d, s in zip(idx[qi], scores[qi]) if s > 0}
    return canonical(run)


def encode_corpus(corpus, model_name, dataset, batch_size=64):
    from sentence_transformers import SentenceTransformer

    safe = model_name.replace("/", "__")
    path = CACHE / f"{dataset}__{safe}.npz"
    doc_ids = list(corpus.keys())
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if list(z["ids"]) == doc_ids:
            return doc_ids, z["emb"]
    model = SentenceTransformer(model_name)
    texts = [doc_text(corpus[d]) for d in doc_ids]
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    np.savez(path, ids=np.array(doc_ids), emb=emb.astype(np.float32))
    return doc_ids, emb


def dense_search(corpus, queries, model_name, dataset,
                 k = 100, query_prefix = ""):
    from sentence_transformers import SentenceTransformer

    doc_ids, demb = encode_corpus(corpus, model_name, dataset)
    model = SentenceTransformer(model_name)
    qids = list(queries.keys())
    qemb = model.encode([query_prefix + queries[q] for q in qids], batch_size=64,
                        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    sims = qemb @ demb.T
    k = min(k, len(doc_ids))
    top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    run = {}
    for qi, qid in enumerate(qids):
        cand = top[qi]
        order = cand[np.argsort(-sims[qi, cand])]
        run[qid] = {doc_ids[int(d)]: float(sims[qi, d]) for d in order}
    return canonical(run)


EPS = 1e-6


def minmax(scores):
    if not scores:
        return {}, 0.0
    v = np.array(list(scores.values()))
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-9:
        return {d: 1.0 for d in scores}, 0.0
    return {d: EPS + (1 - EPS) * (s - lo) / (hi - lo) for d, s in scores.items()}, 0.0


def zscore(scores):
    if not scores:
        return {}, 0.0
    v = np.array(list(scores.values()))
    mu, sd = v.mean(), v.std()
    if sd < 1e-9:
        z = {d: 0.0 for d in scores}
        return z, -1.0
    z = {d: (s - mu) / sd for d, s in scores.items()}
    return z, float(min(z.values())) - 1.0


def fuse_convex(run_a, run_b, alpha, norm=minmax, k=100):
    fused = {}
    for qid in sorted(run_a.keys() | run_b.keys()):
        a, a_absent = norm(run_a.get(qid, {}))
        b, b_absent = norm(run_b.get(qid, {}))
        w = alpha[qid] if isinstance(alpha, dict) else alpha
        docs = sorted(a.keys() | b.keys())
        s = {d: w * a.get(d, a_absent) + (1 - w) * b.get(d, b_absent) for d in docs}
        fused[qid] = dict(sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k])
    return fused


def fuse_rrf(runs, k_rrf=60, k=100):
    fused = {}
    qids = sorted(set().union(*[r.keys() for r in runs]))
    for qid in qids:
        s = {}
        for r in runs:
            ranked = sorted(r.get(qid, {}).items(), key=lambda x: (-x[1], x[0]))
            for rank, (d, _) in enumerate(ranked, start=1):
                s[d] = s.get(d, 0.0) + 1.0 / (k_rrf + rank)
        fused[qid] = dict(sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k])
    return fused


METRICS = {"ndcg_cut.10", "map_cut.100", "recall_100", "recip_rank"}


def evaluate(qrels, run, per_query=False):
    ev = pytrec_eval.RelevanceEvaluator(qrels, METRICS)
    res = ev.evaluate(run)
    keys = ["ndcg_cut_10", "map_cut_100", "recall_100", "recip_rank"]
    agg = {k: float(np.mean([r[k] for r in res.values()])) for k in keys}
    agg = {"NDCG@10": agg["ndcg_cut_10"], "MAP@100": agg["map_cut_100"],
           "Recall@100": agg["recall_100"], "MRR": agg["recip_rank"]}
    return (agg, res) if per_query else agg


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
