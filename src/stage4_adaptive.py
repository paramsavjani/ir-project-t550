import sys, json, itertools
import numpy as np
from common import (load_beir, bm25_search, dense_search, evaluate, save_json,
                    fuse_convex, minmax, RESULTS)

DENSE = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
         "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ")}
TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev"}


def confidence(run, topk=100):
    out = {}
    for q, docs in run.items():
        v = np.array(sorted(docs.values(), reverse=True)[:topk])
        out[q] = 0.0 if len(v) < 3 or v.std() < 1e-9 else float((v[0] - v.mean()) / v.std())
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def adaptive_alpha(cb, cd, w0, w1, w2, qids):
    return {q: float(sigmoid(w0 + w1 * cb.get(q, 0.0) - w2 * cd.get(q, 0.0))) for q in qids}


def get_runs(ds, split, corpus, dtag):
    _, queries, qrels = load_beir(ds, split)
    if split == "test":
        bm25 = json.load(open(RESULTS / f"{ds}_bm25_run.json"))
        dense = json.load(open(RESULTS / f"{ds}_dense_{dtag}_run.json"))
    else:
        bm25 = bm25_search(corpus, queries, k=100)
        name, prefix = DENSE[dtag]
        dense = dense_search(corpus, queries, name, ds, k=100, query_prefix=prefix)
    return bm25, dense, qrels


W0 = np.arange(-2.0, 2.01, 0.5)
W1 = np.arange(0.0, 1.01, 0.2)
W2 = np.arange(0.0, 1.01, 0.2)
ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.001, 0.05)]

for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, _, _ = load_beir(ds)
    out = {"dataset": ds, "tune_split": TUNE_SPLIT[ds], "results": {}}
    for dtag in DENSE:
        b_tr, d_tr, q_tr = get_runs(ds, TUNE_SPLIT[ds], corpus, dtag)
        cb, cd = confidence(b_tr), confidence(d_tr)
        static = {a: evaluate(q_tr, fuse_convex(b_tr, d_tr, a))["NDCG@10"] for a in ALPHAS}
        a_star = max(static, key=static.get)
        best, best_w = -1, None
        for w0, w1, w2 in itertools.product(W0, W1, W2):
            al = adaptive_alpha(cb, cd, w0, w1, w2, b_tr.keys() | d_tr.keys())
            s = evaluate(q_tr, fuse_convex(b_tr, d_tr, al))["NDCG@10"]
            if s > best:
                best, best_w = s, (float(w0), float(w1), float(w2))
        print(f"[{ds}/{dtag}] tuned on {TUNE_SPLIT[ds]}: static alpha*={a_star} ({static[a_star]:.4f}) | "
              f"QAF w={best_w} ({best:.4f})")

        b_te, d_te, q_te = get_runs(ds, "test", corpus, dtag)
        cb, cd = confidence(b_te), confidence(d_te)
        m_static = evaluate(q_te, fuse_convex(b_te, d_te, a_star))
        al = adaptive_alpha(cb, cd, *best_w, b_te.keys() | d_te.keys())
        m_qaf, per_q = evaluate(q_te, fuse_convex(b_te, d_te, al), per_query=True)
        _, per_q_static = evaluate(q_te, fuse_convex(b_te, d_te, a_star), per_query=True)
        oracle = {}
        for a in ALPHAS:
            _, pq = evaluate(q_te, fuse_convex(b_te, d_te, a), per_query=True)
            for q, r in pq.items():
                oracle[q] = max(oracle.get(q, 0.0), r["ndcg_cut_10"])
        print(f"[{ds}/{dtag}] TEST  static(alpha={a_star}) NDCG@10={m_static['NDCG@10']:.4f} | "
              f"QAF NDCG@10={m_qaf['NDCG@10']:.4f} | oracle per-query alpha={np.mean(list(oracle.values())):.4f}")
        out["results"][dtag] = {
            "static_alpha": a_star, "static_test": m_static,
            "qaf_w": best_w, "qaf_test": m_qaf,
            "oracle_ndcg10": float(np.mean(list(oracle.values()))),
            "alpha_dist": {"mean": float(np.mean(list(al.values()))), "std": float(np.std(list(al.values()))),
                           "min": float(min(al.values())), "max": float(max(al.values()))},
            "per_query": {q: {"static": per_q_static[q]["ndcg_cut_10"], "qaf": per_q[q]["ndcg_cut_10"],
                              "alpha": al[q]} for q in per_q},
        }
        save_json(fuse_convex(b_te, d_te, al), RESULTS / f"{ds}_qaf_{dtag}_run.json")
        save_json(fuse_convex(b_te, d_te, a_star), RESULTS / f"{ds}_static_{dtag}_run.json")
    save_json(out, RESULTS / f"{ds}_adaptive.json")
