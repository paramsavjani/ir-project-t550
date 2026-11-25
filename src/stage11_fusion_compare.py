import json
import sys

import numpy as np

import fusion as F
from common import (RESULTS, bm25_search, dense_search, evaluate, load_beir,
                    save_json)

DENSE = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ""),
         "bge": ("BAAI/bge-small-en-v1.5",
                 "Represent this sentence for searching relevant passages: ")}
TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev"}
SOURCE = "scifact"
DTAG = "bge"
ALL = ["scifact", "nfcorpus", "scidocs",
       "bright_pony", "bright_theoremqa_theorems",
       "bright_economics", "bright_psychology"]


def per_query_ndcg(qrels, run):
    _, pq = evaluate(qrels, run, per_query=True)
    return {q: v["ndcg_cut_10"] for q, v in pq.items()}


def runs_for(ds, split, corpus=None):
    _, queries, qrels = load_beir(ds, split)
    if split == "test":
        a = json.load(open(RESULTS / f"{ds}_bm25_run.json"))
        b = json.load(open(RESULTS / f"{ds}_dense_{DTAG}_run.json"))
    else:
        a = bm25_search(corpus, queries, k=100)
        name, prefix = DENSE[DTAG]
        b = dense_search(corpus, queries, name, ds, k=100, query_prefix=prefix)
    return a, b, qrels


def tune(ds):
    corpus, _, _ = load_beir(ds)
    a, b, qrels = runs_for(ds, TUNE_SPLIT[ds], corpus)
    chosen, curves = {}, {}
    for name, (build, grid) in F.tunable_methods().items():
        scores = {p: evaluate(qrels, build(a, b, p))["NDCG@10"] for p in grid}
        best = max(scores, key=scores.get)
        chosen[name] = best
        curves[name] = {str(p): v for p, v in scores.items()}
        print(f"    {name:22s} best param = {best!s:7s} ({scores[best]:.4f})")
    models = {name: F.fit_learned(a, b, qrels, kind)
              for name, kind in F.LEARNED_METHODS.items()}
    return chosen, curves, models


if __name__ == "__main__":
    targets = sys.argv[1:] or ALL

    print(f"[tuning on {SOURCE} / {TUNE_SPLIT[SOURCE]}]")
    src_params, src_curves, src_models = tune(SOURCE)
    save_json({"source": SOURCE, "split": TUNE_SPLIT[SOURCE],
               "chosen": {k: str(v) for k, v in src_params.items()},
               "curves": src_curves},
              RESULTS / "fusion_tuning_source.json")

    for ds in targets:
        a, b, qrels = runs_for(ds, "test")
        in_domain = ds in TUNE_SPLIT
        if in_domain and ds != SOURCE:
            print(f"\n[tuning on {ds} / {TUNE_SPLIT[ds]}]")
            params, curves, models = tune(ds)
        else:
            params, curves, models = src_params, src_curves, src_models

        rows, perq = {}, {}
        base = {"BM25 only": a, "Dense only": b}
        for name, run in base.items():
            rows[name] = {"metrics": evaluate(qrels, run), "kind": "baseline", "param": None}
            perq[name] = per_query_ndcg(qrels, run)

        for name, fn in F.parameter_free_methods().items():
            run = fn(a, b)
            rows[name] = {"metrics": evaluate(qrels, run), "kind": "parameter-free", "param": None}
            perq[name] = per_query_ndcg(qrels, run)

        for name, (build, grid) in F.tunable_methods().items():
            p = params[name]
            run = build(a, b, p)
            on_test = {q: evaluate(qrels, build(a, b, q))["NDCG@10"] for q in grid}
            best_p = max(on_test, key=on_test.get)
            rows[name] = {"metrics": evaluate(qrels, run), "kind": "tunable", "param": str(p),
                          "param_source": SOURCE if not in_domain or ds != SOURCE else "self",
                          "best_param_on_test": str(best_p),
                          "best_ndcg_on_test": on_test[best_p],
                          "loss_vs_best": on_test[best_p] - evaluate(qrels, run)["NDCG@10"],
                          "sensitivity_range": max(on_test.values()) - min(on_test.values()),
                          "std_on_test": float(np.std(list(on_test.values()))),
                          "frac_within_1pct": float(np.mean(
                              [v >= 0.99 * on_test[best_p] for v in on_test.values()])),
                          "curve_on_test": {str(k): v for k, v in on_test.items()}}
            perq[name] = per_query_ndcg(qrels, run)

        for name in F.LEARNED_METHODS:
            run = F.learned(a, b, models.get(name))
            rows[name] = {"metrics": evaluate(qrels, run), "kind": "learned",
                          "param": None,
                          "param_source": "self" if in_domain and ds == SOURCE else SOURCE}
            perq[name] = per_query_ndcg(qrels, run)

        save_json({"dataset": ds, "dense_model": DTAG,
                   "setting": "in-domain" if in_domain else "out-of-domain (params from " + SOURCE + ")",
                   "methods": rows}, RESULTS / f"{ds}_fusion.json")
        save_json(perq, RESULTS / f"{ds}_fusion_perquery.json")

        order = sorted(rows.items(), key=lambda kv: -kv[1]["metrics"]["NDCG@10"])
        tag = "in-domain" if in_domain else "out-of-domain"
        print(f"\n=== {ds} ({tag}) ===")
        for name, r in order:
            extra = ""
            if r["kind"] == "tunable":
                extra = (f"  param={r['param']:>6s} best-on-test={r['best_param_on_test']:>6s} "
                         f"(-{r['loss_vs_best']:.4f}) grid-within-1%={r['frac_within_1pct']*100:3.0f}%")
            print(f"  {name:26s} {r['metrics']['NDCG@10']:.4f}{extra}")
