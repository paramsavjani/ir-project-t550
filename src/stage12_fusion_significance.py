import json
import sys

import numpy as np
from scipy import stats

from common import RESULTS, save_json

B = 10000
REFERENCES = ["RRF (k=60)", "CC (minmax)"]
BRIGHT = ["bright_pony", "bright_theoremqa_theorems",
          "bright_economics", "bright_psychology"]


def paired_bootstrap(d, rng):
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float((np.abs(means - d.mean()) >= abs(d.mean())).mean())
    return float(lo), float(hi), max(p, 1.0 / B)


def compare(perq, label):
    rng = np.random.default_rng(0)
    methods = sorted(perq, key=lambda m: -np.mean(list(perq[m].values())))
    out = {"name": label, "n_methods": len(methods), "references": {}}
    print(f"\n=== {label} ===")
    for ref in REFERENCES:
        if ref not in perq:
            continue
        others = [m for m in methods if m != ref]
        thr = 0.05 / max(len(others), 1)
        rows = []
        print(f"  vs {ref}   (Bonferroni p < {thr:.5f})")
        for m in others:
            qs = sorted(set(perq[m]) & set(perq[ref]))
            d = np.array([perq[m][q] - perq[ref][q] for q in qs])
            lo, hi, p = paired_bootstrap(d, rng)
            pt = float(stats.ttest_rel([perq[m][q] for q in qs],
                                       [perq[ref][q] for q in qs]).pvalue)
            sig = p < thr
            rows.append({"method": m, "n": len(qs), "mean_diff": float(d.mean()),
                         "ci95": [lo, hi], "p_bootstrap": p, "p_ttest": pt,
                         "significant": bool(sig)})
            mark = "*" if sig else " "
            print(f"    {mark} {m:26s} {d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
        out["references"][ref] = {"threshold": thr, "rows": rows}
    return out


if __name__ == "__main__":
    targets = sys.argv[1:] or ["scifact", "nfcorpus", "scidocs"] + BRIGHT
    results = {}
    for ds in targets:
        p = RESULTS / f"{ds}_fusion_perquery.json"
        if not p.exists():
            print(f"  (skipping {ds}, no per-query scores yet)")
            continue
        perq = json.load(open(p))
        results[ds] = compare(perq, ds)
        save_json(results[ds], RESULTS / f"{ds}_fusion_significance.json")

    have = [d for d in BRIGHT if (RESULTS / f"{d}_fusion_perquery.json").exists()]
    if len(have) > 1:
        pooled = {}
        for d in have:
            for m, scores in json.load(open(RESULTS / f"{d}_fusion_perquery.json")).items():
                pooled.setdefault(m, {}).update(scores)
        common = set.intersection(*[set(v) for v in pooled.values()])
        pooled = {m: {q: v for q, v in s.items() if q in common} for m, s in pooled.items()}
        res = compare(pooled, f"BRIGHT pooled ({len(have)} subsets, {len(common)} queries)")
        save_json(res, RESULTS / "bright_pooled_fusion_significance.json")
