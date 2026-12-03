import json
import sys

import numpy as np

import fusion as F
from common import RESULTS, bm25_search, dense_search, evaluate, load_beir, save_json

DENSE = {"bge": ("BAAI/bge-small-en-v1.5",
                 "Represent this sentence for searching relevant passages: ")}
TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev"}
SIZES = [2, 5, 10, 20, 50, 100, 200, 400]
REPEATS = 20
METHODS = ["CC (minmax)", "CC (zscore)", "CC (tmm)", "CC+RR (score-rank)",
           "RRF (tuned k)", "RRF (tuned w,k)", "RBC (tuned phi)"]


def per_query(qrels, run):
    _, pq = evaluate(qrels, run, per_query=True)
    return {q: v["ndcg_cut_10"] for q, v in pq.items()}


for ds in sys.argv[1:] or ["scifact", "nfcorpus"]:
    corpus, _, _ = load_beir(ds)
    _, q_tune, qrels_tune = load_beir(ds, TUNE_SPLIT[ds])
    a_tune = bm25_search(corpus, q_tune, k=100)
    name, prefix = DENSE["bge"]
    b_tune = dense_search(corpus, q_tune, name, ds, k=100, query_prefix=prefix)

    a_test = json.load(open(RESULTS / f"{ds}_bm25_run.json"))
    b_test = json.load(open(RESULTS / f"{ds}_dense_bge_run.json"))
    _, _, qrels_test = load_beir(ds)

    tunable = F.tunable_methods()
    out = {"dataset": ds, "tune_split": TUNE_SPLIT[ds], "repeats": REPEATS, "methods": {}}

    for mname in METHODS:
        build, grid = tunable[mname]
        tune_pq = {p: per_query(qrels_tune, build(a_tune, b_tune, p)) for p in grid}
        test_mean = {p: evaluate(qrels_test, build(a_test, b_test, p))["NDCG@10"] for p in grid}
        qids = sorted(set().union(*[set(v) for v in tune_pq.values()]))
        full_best = max(test_mean, key=test_mean.get)

        rng = np.random.default_rng(0)
        curve = []
        for n in SIZES:
            if n > len(qids):
                continue
            picks = []
            for _ in range(REPEATS):
                sample = rng.choice(len(qids), size=n, replace=False)
                sel = [qids[i] for i in sample]
                scores = {p: float(np.mean([tune_pq[p].get(q, 0.0) for q in sel])) for p in grid}
                chosen = max(scores, key=scores.get)
                picks.append(test_mean[chosen])
            curve.append({"n": n, "mean": float(np.mean(picks)), "std": float(np.std(picks)),
                          "min": float(np.min(picks)), "max": float(np.max(picks))})
            print(f"  [{ds}] {mname:16s} n={n:4d}  test NDCG@10 = "
                  f"{np.mean(picks):.4f} +/- {np.std(picks):.4f}")
        all_scores = {p: float(np.mean([tune_pq[p].get(q, 0.0) for q in qids])) for p in grid}
        chosen_all = max(all_scores, key=all_scores.get)
        out["methods"][mname] = {
            "curve": curve,
            "full_split": {"n": len(qids), "param": str(chosen_all),
                           "test": test_mean[chosen_all]},
            "ceiling_on_test": {"param": str(full_best), "test": test_mean[full_best]},
        }
        print(f"  [{ds}] {mname:16s} full ({len(qids)} q) = {test_mean[chosen_all]:.4f} | "
              f"ceiling {test_mean[full_best]:.4f}\n")
    save_json(out, RESULTS / f"{ds}_sample_efficiency.json")
