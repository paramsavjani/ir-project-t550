import json
import sys

import numpy as np
from scipy import stats

from common import RESULTS, evaluate, load_beir, save_json

B = 10000
RNG = np.random.default_rng(0)

COMPARISONS = [
    ("hybrid_bge", "bm25", "static_bge", "bm25"),
    ("hybrid_bge", "bm25 tuned", "static_bge", "bm25tuned"),
    ("bm25 tuned", "bm25", "bm25tuned", "bm25"),
    ("hybrid_bge", "dense", "static_bge", "dense_bge"),
    ("hybrid_minilm", "bm25", "static_minilm", "bm25"),
    ("hybrid_minilm", "dense", "static_minilm", "dense_minilm"),
    ("rrf_bge", "bm25", "rrf_bge", "bm25"),
    ("hybrid_bge", "rrf_bge", "static_bge", "rrf_bge"),
    ("qaf_bge", "hybrid_bge", "qaf_bge", "static_bge"),
    ("gate_bge", "hybrid_bge", "gate_bge", "static_bge"),
    ("rerank_bm25", "bm25", "rerank_bm25", "bm25"),
    ("rerank_hybrid", "hybrid_bge", "rerank_static_bge", "static_bge"),
]


def per_query(qrels, run):
    _, pq = evaluate(qrels, run, per_query=True)
    return {q: v["ndcg_cut_10"] for q, v in pq.items()}


def paired_bootstrap(d):
    n = len(d)
    idx = RNG.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    centred = means - d.mean()
    p = float((np.abs(centred) >= abs(d.mean())).mean())
    return float(lo), float(hi), max(p, 1.0 / B)


for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    _, _, qrels = load_beir(ds)
    cache, rows = {}, []

    def load(tag):
        if tag not in cache:
            p = RESULTS / f"{ds}_{tag}_run.json"
            cache[tag] = per_query(qrels, json.load(open(p))) if p.exists() else None
        return cache[tag]

    available = [c for c in COMPARISONS if load(c[2]) is not None and load(c[3]) is not None]
    threshold = 0.05 / max(len(available), 1)
    print(f"\n=== {ds} ({len(available)} comparisons, Bonferroni threshold p < {threshold:.5f}) ===")
    for name_a, name_b, tag_a, tag_b in available:
        a, b = load(tag_a), load(tag_b)
        qs = sorted(set(a) & set(b))
        d = np.array([a[q] - b[q] for q in qs])
        lo, hi, p_boot = paired_bootstrap(d)
        p_t = float(stats.ttest_rel([a[q] for q in qs], [b[q] for q in qs]).pvalue)
        sig = "yes" if p_boot < threshold else "no"
        rows.append({"comparison": f"{name_a} vs {name_b}", "n": len(qs),
                     "mean_diff": float(d.mean()), "ci95": [lo, hi],
                     "p_bootstrap": p_boot, "p_ttest": p_t,
                     "significant_bonferroni": sig == "yes",
                     "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum()),
                     "ties": int((np.abs(d) <= 1e-9).sum())})
        print(f"  {name_a:14s} vs {name_b:12s}  d={d.mean():+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  p_boot={p_boot:.4f}  p_t={p_t:.4f}  sig={sig}")
    save_json({"dataset": ds, "bootstrap_samples": B, "n_comparisons": len(available),
               "bonferroni_threshold": threshold, "comparisons": rows},
              RESULTS / f"{ds}_significance.json")
