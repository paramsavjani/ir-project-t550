import json
import re
import sys
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from common import (DATA, RESULTS, bm25_search, dense_search, doc_text, evaluate,
                    fuse_convex, load_beir, save_json)

DENSE = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
         "bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ")}
TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev"}
ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.001, 0.05)]
A_LO, A_HI = 0.2, 0.8
TOKEN = re.compile(r"[a-z0-9]+")


def tok(s):
    return TOKEN.findall(s.lower())


def build_idf(corpus):
    df = Counter()
    for d in corpus.values():
        df.update(set(tok(doc_text(d))))
    n = len(corpus)
    return {w: np.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}, np.log(1 + n)


def list_stats(scores):
    v = np.array(sorted(scores.values(), reverse=True)[:100], dtype=float)
    if len(v) < 3:
        return [0.0] * 5
    sd = v.std()
    gap = float(v[0] - v[1]) if len(v) > 1 else 0.0
    return [float(v[0]), float(v.mean()), float(sd), gap,
            float((v[0] - v.mean()) / sd) if sd > 1e-9 else 0.0]


def topk_set(scores, k):
    return {d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]}


def features(qids, queries, bm25, dense, idf, default_idf):
    X = []
    for q in qids:
        terms = tok(queries[q])
        idfs = [idf.get(t, default_idf) for t in terms] or [0.0]
        b, d = bm25.get(q, {}), dense.get(q, {})
        row = [len(terms), float(np.mean(idfs)), float(np.max(idfs))]
        row += list_stats(b) + list_stats(d)
        for k in (10, 20, 100):
            sb, sd_ = topk_set(b, k), topk_set(d, k)
            row.append(len(sb & sd_) / k)
        X.append(row)
    return np.array(X, dtype=float)


def per_query_ndcg(qrels, run):
    _, pq = evaluate(qrels, run, per_query=True)
    return {q: v["ndcg_cut_10"] for q, v in pq.items()}


def get_runs(ds, split, corpus, dtag):
    _, queries, qrels = load_beir(ds, split)
    if split == "test":
        bm25 = json.load(open(RESULTS / f"{ds}_bm25_run.json"))
        dense = json.load(open(RESULTS / f"{ds}_dense_{dtag}_run.json"))
    else:
        bm25 = bm25_search(corpus, queries, k=100)
        name, prefix = DENSE[dtag]
        dense = dense_search(corpus, queries, name, ds, k=100, query_prefix=prefix)
    return queries, qrels, bm25, dense


for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, _, _ = load_beir(ds)
    idf, default_idf = build_idf(corpus)
    out = {"dataset": ds, "tune_split": TUNE_SPLIT[ds], "results": {}}

    for dtag in DENSE:
        q_tr, qrels_tr, b_tr, d_tr = get_runs(ds, TUNE_SPLIT[ds], corpus, dtag)
        qids_tr = [q for q in q_tr if q in qrels_tr]
        ndcg_at = {a: per_query_ndcg(qrels_tr, fuse_convex(b_tr, d_tr, a)) for a in ALPHAS}
        const = {a: float(np.mean([ndcg_at[a][q] for q in qids_tr])) for a in ALPHAS}
        a_star = max(const, key=const.get)

        y_alpha = np.array([max(ALPHAS, key=lambda a: ndcg_at[a][q]) for q in qids_tr])
        y_cls = np.array([int(ndcg_at[A_LO][q] > ndcg_at[A_HI][q]) for q in qids_tr])

        X_tr = features(qids_tr, q_tr, b_tr, d_tr, idf, default_idf)
        scaler = StandardScaler().fit(X_tr)
        Xs = scaler.transform(X_tr)

        reg = Ridge(alpha=1.0).fit(Xs, y_alpha)
        clf = (LogisticRegression(max_iter=2000, C=1.0).fit(Xs, y_cls)
               if len(set(y_cls)) > 1 else None)

        def gate_alpha(X, qids):
            Z = scaler.transform(X)
            a_reg = dict(zip(qids, np.clip(reg.predict(Z), 0.0, 1.0)))
            if clf is None:
                a_cls = {q: a_star for q in qids}
            else:
                p = clf.predict_proba(Z)[:, 1]
                a_cls = dict(zip(qids, A_HI - (A_HI - A_LO) * p))
            return a_reg, a_cls

        a_reg_tr, a_cls_tr = gate_alpha(X_tr, qids_tr)
        tr_reg = evaluate(qrels_tr, fuse_convex(b_tr, d_tr, a_reg_tr))["NDCG@10"]
        tr_cls = evaluate(qrels_tr, fuse_convex(b_tr, d_tr, a_cls_tr))["NDCG@10"]
        print(f"[{ds}/{dtag}] tune({TUNE_SPLIT[ds]}, n={len(qids_tr)}): const a*={a_star} {const[a_star]:.4f} | "
              f"gate-reg {tr_reg:.4f} | gate-clf {tr_cls:.4f} | "
              f"P(dense better)={y_cls.mean():.2f}")

        q_te, qrels_te, b_te, d_te = get_runs(ds, "test", corpus, dtag)
        qids_te = [q for q in q_te if q in qrels_te]
        X_te = features(qids_te, q_te, b_te, d_te, idf, default_idf)
        a_reg_te, a_cls_te = gate_alpha(X_te, qids_te)

        m_const = evaluate(qrels_te, fuse_convex(b_te, d_te, a_star))
        m_reg = evaluate(qrels_te, fuse_convex(b_te, d_te, a_reg_te))
        m_cls = evaluate(qrels_te, fuse_convex(b_te, d_te, a_cls_te))
        print(f"[{ds}/{dtag}] TEST: const {m_const['NDCG@10']:.4f} | "
              f"gate-reg {m_reg['NDCG@10']:.4f} | gate-clf {m_cls['NDCG@10']:.4f}")

        best_tag = "reg" if tr_reg >= tr_cls else "clf"
        best_run = fuse_convex(b_te, d_te, a_reg_te if best_tag == "reg" else a_cls_te)
        save_json(best_run, RESULTS / f"{ds}_gate_{dtag}_run.json")
        out["results"][dtag] = {
            "const_alpha": a_star, "const_test": m_const,
            "gate_reg_test": m_reg, "gate_clf_test": m_cls,
            "selected_on_tune": best_tag,
            "tune": {"const": const[a_star], "reg": tr_reg, "clf": tr_cls},
            "alpha_spread": {"reg_std": float(np.std(list(a_reg_te.values()))),
                             "clf_std": float(np.std(list(a_cls_te.values())))},
            "feature_weights": dict(zip(
                ["qlen", "idf_mean", "idf_max",
                 "bm25_top1", "bm25_mean", "bm25_std", "bm25_gap", "bm25_peak",
                 "dense_top1", "dense_mean", "dense_std", "dense_gap", "dense_peak",
                 "overlap@10", "overlap@20", "overlap@100"],
                [round(float(w), 4) for w in reg.coef_])),
        }
    save_json(out, RESULTS / f"{ds}_gate.json")
