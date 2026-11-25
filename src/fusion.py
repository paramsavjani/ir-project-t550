import numpy as np

EPS = 1e-6


def score_array(scores):
    return np.array(list(scores.values()), dtype=float)


def norm_none(scores):
    if not scores:
        return {}, 0.0
    return dict(scores), float(score_array(scores).min()) - 1.0


def norm_minmax(scores):
    if not scores:
        return {}, 0.0
    v = score_array(scores)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-12:
        return {d: 1.0 for d in scores}, 0.0
    return {d: EPS + (1 - EPS) * (s - lo) / (hi - lo) for d, s in scores.items()}, 0.0


def norm_zscore(scores):
    if not scores:
        return {}, 0.0
    v = score_array(scores)
    mu, sd = v.mean(), v.std()
    if sd < 1e-12:
        return {d: 0.0 for d in scores}, -1.0
    z = {d: (s - mu) / sd for d, s in scores.items()}
    return z, float(min(z.values())) - 1.0


def shift_up(scores):
    v = score_array(scores)
    lo = v.min()
    return ({d: s - lo + EPS for d, s in scores.items()} if lo < 0 else
            {d: s + EPS for d, s in scores.items()})


def norm_sum(scores):
    if not scores:
        return {}, 0.0
    sh = shift_up(scores)
    tot = sum(sh.values())
    if tot < 1e-12:
        return {d: 1.0 / len(sh) for d in sh}, 0.0
    return {d: s / tot for d, s in sh.items()}, 0.0


def norm_max(scores):
    if not scores:
        return {}, 0.0
    sh = shift_up(scores)
    hi = max(sh.values())
    if hi < 1e-12:
        return {d: 1.0 for d in sh}, 0.0
    return {d: s / hi for d, s in sh.items()}, 0.0


def norm_tmm(scores, theoretical_max=None):
    if not scores:
        return {}, 0.0
    v = score_array(scores)
    lo = min(0.0, float(v.min()))
    hi = float(v.max()) if theoretical_max is None else theoretical_max
    if hi - lo < 1e-12:
        return {d: 1.0 for d in scores}, 0.0
    return {d: EPS + (1 - EPS) * (s - lo) / (hi - lo) for d, s in scores.items()}, 0.0


def norm_rank(scores, k=100):
    if not scores:
        return {}, 0.0
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    n = max(len(ranked), 1)
    return {d: 1.0 - (i / n) for i, (d, _) in enumerate(ranked)}, 0.0


def norm_log(scores):
    if not scores:
        return {}, 0.0
    sh = shift_up(scores)
    return norm_minmax({d: float(np.log1p(s)) for d, s in sh.items()})


def norm_sigmoid(scores):
    if not scores:
        return {}, 0.0
    v = score_array(scores)
    mu, sd = v.mean(), v.std()
    if sd < 1e-12:
        return {d: 0.5 for d in scores}, 0.0
    sg = {d: float(1.0 / (1.0 + np.exp(-(s - mu) / sd))) for d, s in scores.items()}
    return sg, min(sg.values()) * 0.5


def norm_power(scores, gamma=1.0):
    n, _ = norm_minmax(scores)
    return {d: float(v ** gamma) for d, v in n.items()}, 0.0


NORMALISERS = {
    "none": norm_none, "minmax": norm_minmax, "zscore": norm_zscore,
    "sum": norm_sum, "max": norm_max, "tmm": norm_tmm, "rank": norm_rank,
    "log": norm_log, "sigmoid": norm_sigmoid,
}


def keep_top(fused, k):
    return {q: dict(sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k])
            for q, s in fused.items()}


def all_queries(runs):
    out = set()
    for r in runs:
        out |= r.keys()
    return sorted(out)


def ranks(run_q):
    ranked = sorted(run_q.items(), key=lambda x: (-x[1], x[0]))
    return {d: i + 1 for i, (d, _) in enumerate(ranked)}


def rank_weight(run_q, k_rrf=60):
    rk = ranks(run_q)
    if not rk:
        return {}
    w = {d: 1.0 / (k_rrf + r) for d, r in rk.items()}
    hi = max(w.values())
    return {d: v / hi for d, v in w.items()}


def convex(run_a, run_b, alpha=0.5, norm="minmax", k=100):
    f = NORMALISERS[norm]
    fused = {}
    for q in all_queries([run_a, run_b]):
        a, a0 = f(run_a.get(q, {}))
        b, b0 = f(run_b.get(q, {}))
        w = alpha[q] if isinstance(alpha, dict) else alpha
        fused[q] = {d: w * a.get(d, a0) + (1 - w) * b.get(d, b0)
                    for d in sorted(a.keys() | b.keys())}
    return keep_top(fused, k)


def convex_power(run_a, run_b, param, k=100):
    alpha, gamma = param
    fused = {}
    for q in all_queries([run_a, run_b]):
        a, a0 = norm_power(run_a.get(q, {}), gamma)
        b, b0 = norm_power(run_b.get(q, {}), gamma)
        fused[q] = {d: alpha * a.get(d, a0) + (1 - alpha) * b.get(d, b0)
                    for d in sorted(a.keys() | b.keys())}
    return keep_top(fused, k)


def convex_score_rank(run_a, run_b, param, norm="minmax", k_rrf=60, k=100):
    alpha, beta = param
    f = NORMALISERS[norm]
    fused = {}
    for q in all_queries([run_a, run_b]):
        sig = []
        for run in (run_a, run_b):
            s, s0 = f(run.get(q, {}))
            rw = rank_weight(run.get(q, {}), k_rrf)
            sig.append(({d: beta * s[d] + (1 - beta) * rw.get(d, 0.0) for d in s},
                        beta * s0))
        (a, a0), (b, b0) = sig
        fused[q] = {d: alpha * a.get(d, a0) + (1 - alpha) * b.get(d, b0)
                    for d in sorted(a.keys() | b.keys())}
    return keep_top(fused, k)


def comb(run_a, run_b, how, norm="minmax", k=100, weights=(1.0, 1.0)):
    f = NORMALISERS[norm]
    wa, wb = weights
    fused = {}
    for q in all_queries([run_a, run_b]):
        a, a0 = f(run_a.get(q, {}))
        b, b0 = f(run_b.get(q, {}))
        out = {}
        for d in sorted(a.keys() | b.keys()):
            n = (1 if d in a else 0) + (1 if d in b else 0)
            vals = [wa * a.get(d, a0), wb * b.get(d, b0)]
            if how == "sum":
                out[d] = sum(vals)
            elif how == "mnz":
                out[d] = sum(vals) * n
            elif how == "anz":
                out[d] = sum(vals) / max(n, 1)
            elif how == "max":
                out[d] = max(vals)
            elif how == "min":
                out[d] = min(vals)
            elif how == "med":
                out[d] = float(np.median(vals))
            else:
                raise ValueError(how)
        fused[q] = out
    return keep_top(fused, k)


def comb_sum(run_a, run_b, norm="minmax", k=100):
    return comb(run_a, run_b, "sum", norm, k)


def comb_mnz(run_a, run_b, norm="minmax", k=100, weights=(1.0, 1.0)):
    return comb(run_a, run_b, "mnz", norm, k, weights)


def comb_anz(run_a, run_b, norm="minmax", k=100):
    return comb(run_a, run_b, "anz", norm, k)


def comb_max(run_a, run_b, norm="minmax", k=100):
    return comb(run_a, run_b, "max", norm, k)


def comb_min(run_a, run_b, norm="minmax", k=100):
    return comb(run_a, run_b, "min", norm, k)


def comb_med(run_a, run_b, norm="minmax", k=100):
    return comb(run_a, run_b, "med", norm, k)


def rrf(run_a, run_b, k_rrf=60, weights=(1.0, 1.0), k=100):
    fused = {}
    for q in all_queries([run_a, run_b]):
        s = {}
        for run, w in ((run_a, weights[0]), (run_b, weights[1])):
            for d, r in ranks(run.get(q, {})).items():
                s[d] = s.get(d, 0.0) + w / (k_rrf + r)
        fused[q] = s
    return keep_top(fused, k)


def rrf_weighted(run_a, run_b, param, k=100):
    w, k_rrf = param
    return rrf(run_a, run_b, k_rrf, weights=(w, 1.0 - w), k=k)


def isr(run_a, run_b, k=100, weights=(1.0, 1.0)):
    fused = {}
    for q in all_queries([run_a, run_b]):
        s = {}
        for run, w in ((run_a, weights[0]), (run_b, weights[1])):
            for d, r in ranks(run.get(q, {})).items():
                s[d] = s.get(d, 0.0) + w / (r * r)
        fused[q] = s
    return keep_top(fused, k)


def borda(run_a, run_b, k=100, weights=(1.0, 1.0)):
    fused = {}
    for q in all_queries([run_a, run_b]):
        s = {}
        for run, w in ((run_a, weights[0]), (run_b, weights[1])):
            rk = ranks(run.get(q, {}))
            n = max(len(rk), 1)
            for d, r in rk.items():
                s[d] = s.get(d, 0.0) + w * (n - r + 1) / n
        fused[q] = s
    return keep_top(fused, k)


def rbc(run_a, run_b, phi=0.98, k=100, weights=(1.0, 1.0)):
    fused = {}
    for q in all_queries([run_a, run_b]):
        s = {}
        for run, w in ((run_a, weights[0]), (run_b, weights[1])):
            for d, r in ranks(run.get(q, {})).items():
                s[d] = s.get(d, 0.0) + w * (1 - phi) * (phi ** (r - 1))
        fused[q] = s
    return keep_top(fused, k)


def rbc_weighted(run_a, run_b, param, k=100):
    w, phi = param
    return rbc(run_a, run_b, phi, k=k, weights=(w, 1.0 - w))


def isr_weighted(run_a, run_b, w, k=100):
    return isr(run_a, run_b, k=k, weights=(w, 1.0 - w))


def borda_weighted(run_a, run_b, w, k=100):
    return borda(run_a, run_b, k=k, weights=(w, 1.0 - w))


def mnz_weighted(run_a, run_b, w, norm="minmax", k=100):
    return comb_mnz(run_a, run_b, norm, k, weights=(w, 1.0 - w))


FEATURE_NAMES = ["minmax_lex", "minmax_dense", "z_lex", "z_dense",
                 "rr_lex", "rr_dense", "found_lex", "found_dense",
                 "rank_lex", "rank_dense"]


def features(run_a, run_b, q, k_rrf=60):
    qa, qb = run_a.get(q, {}), run_b.get(q, {})
    ma, ma0 = norm_minmax(qa)
    mb, mb0 = norm_minmax(qb)
    za, za0 = norm_zscore(qa)
    zb, zb0 = norm_zscore(qb)
    ra, rb = rank_weight(qa, k_rrf), rank_weight(qb, k_rrf)
    ka, kb = norm_rank(qa)[0], norm_rank(qb)[0]
    docs = sorted(ma.keys() | mb.keys())
    X = [[ma.get(d, ma0), mb.get(d, mb0), za.get(d, za0), zb.get(d, zb0),
          ra.get(d, 0.0), rb.get(d, 0.0),
          1.0 if d in ma else 0.0, 1.0 if d in mb else 0.0,
          ka.get(d, 0.0), kb.get(d, 0.0)] for d in docs]
    return docs, np.array(X, dtype=float) if docs else np.zeros((0, 10))


def fit_learned(run_a, run_b, qrels, kind="logistic"):
    X, y = [], []
    for q in all_queries([run_a, run_b]):
        rel = {d for d, g in qrels.get(q, {}).items() if g > 0}
        docs, feats = features(run_a, run_b, q)
        if not docs:
            continue
        X.append(feats)
        y.extend(1 if d in rel else 0 for d in docs)
    if not X:
        return None
    X, y = np.vstack(X), np.array(y)
    if len(set(y.tolist())) < 2:
        return None
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
    if kind == "gbdt":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.1, max_depth=4,
            random_state=0).fit(X, y)
    raise ValueError(kind)


def learned(run_a, run_b, model, k=100):
    if model is None:
        return convex(run_a, run_b, 0.5, "minmax", k)
    fused = {}
    for q in all_queries([run_a, run_b]):
        docs, X = features(run_a, run_b, q)
        if not docs:
            fused[q] = {}
            continue
        if hasattr(model, "decision_function"):
            sc = model.decision_function(X)
        else:
            sc = model.predict_proba(X)[:, 1]
        fused[q] = dict(zip(docs, np.asarray(sc, dtype=float).tolist()))
    return keep_top(fused, k)


def fit_logistic(run_a, run_b, qrels, norm="minmax", C=1.0):
    return fit_learned(run_a, run_b, qrels, "logistic")


def logistic(run_a, run_b, model, norm="minmax", k=100):
    return learned(run_a, run_b, model, k)


LEARNED_METHODS = {
    "Learned (logistic)": "logistic",
    "Learned (GBDT)": "gbdt",
}


def parameter_free_methods():
    return {
        "CombSUM (minmax)":  lambda a, b: comb_sum(a, b, "minmax"),
        "CombMNZ (minmax)":  lambda a, b: comb_mnz(a, b, "minmax"),
        "CombANZ (minmax)":  lambda a, b: comb_anz(a, b, "minmax"),
        "CombMAX (minmax)":  lambda a, b: comb_max(a, b, "minmax"),
        "CombMIN (minmax)":  lambda a, b: comb_min(a, b, "minmax"),
        "CombMED (minmax)":  lambda a, b: comb_med(a, b, "minmax"),
        "CombSUM (zscore)":  lambda a, b: comb_sum(a, b, "zscore"),
        "CombSUM (log)":     lambda a, b: comb_sum(a, b, "log"),
        "CombSUM (sigmoid)": lambda a, b: comb_sum(a, b, "sigmoid"),
        "CombSUM (tmm)":     lambda a, b: comb_sum(a, b, "tmm"),
        "CombSUM (raw, no norm)": lambda a, b: comb_sum(a, b, "none"),
        "RRF (k=60)":        lambda a, b: rrf(a, b, 60),
        "ISR":               isr,
        "Borda":             borda,
        "RBC (phi=0.98)":    lambda a, b: rbc(a, b, 0.98),
    }


def tunable_methods():
    alphas = [float(round(x, 2)) for x in np.arange(0.0, 1.001, 0.05)]
    coarse = [float(round(x, 2)) for x in np.arange(0.0, 1.001, 0.1)]
    weights = [float(round(x, 2)) for x in np.arange(0.1, 0.91, 0.1)]
    ks = [1, 2, 5, 10, 20, 40, 60, 100, 200, 500, 1000]
    phis = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]
    gammas = [0.25, 0.5, 1.0, 2.0, 4.0]
    betas = [0.0, 0.25, 0.5, 0.75, 1.0]
    return {
        "CC (minmax)": (lambda a, b, p: convex(a, b, p, "minmax"), alphas),
        "CC (zscore)": (lambda a, b, p: convex(a, b, p, "zscore"), alphas),
        "CC (sum)":    (lambda a, b, p: convex(a, b, p, "sum"), alphas),
        "CC (max)":    (lambda a, b, p: convex(a, b, p, "max"), alphas),
        "CC (tmm)":    (lambda a, b, p: convex(a, b, p, "tmm"), alphas),
        "CC (rank)":   (lambda a, b, p: convex(a, b, p, "rank"), alphas),
        "CC (log)":    (lambda a, b, p: convex(a, b, p, "log"), alphas),
        "CC (sigmoid)": (lambda a, b, p: convex(a, b, p, "sigmoid"), alphas),
        "CC (raw, no norm)": (lambda a, b, p: convex(a, b, p, "none"), alphas),
        "CC (power gamma)": (convex_power, [(a, g) for a in coarse for g in gammas]),
        "CC+RR (score-rank)": (convex_score_rank,
                               [(a, b_) for a in coarse for b_ in betas]),
        "RRF (tuned k)": (lambda a, b, p: rrf(a, b, p), ks),
        "RRF (tuned w,k)": (rrf_weighted, [(w, kk) for w in weights for kk in ks]),
        "RBC (tuned phi)": (lambda a, b, p: rbc(a, b, p), phis),
        "RBC (tuned w,phi)": (rbc_weighted, [(w, p) for w in weights for p in phis]),
        "ISR (tuned w)": (isr_weighted, weights),
        "Borda (tuned w)": (borda_weighted, weights),
        "CombMNZ (tuned w)": (mnz_weighted, weights),
    }
