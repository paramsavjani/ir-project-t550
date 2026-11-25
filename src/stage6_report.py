import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, ROOT, evaluate, load_beir

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

C_BM25, C_DENSE, C_HYB, C_OTHER = "#0072B2", "#D55E00", "#009E73", "#8C6BB1"
GREY = "#555555"
PAPER = {"scifact": 0.665, "nfcorpus": 0.325, "scidocs": 0.158}
NICE = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SciDocs"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def has(ds, name):
    return (RESULTS / f"{ds}_{name}.json").exists()


def load(ds, name):
    return json.load(open(RESULTS / f"{ds}_{name}.json"))


DATASETS = [d for d in ["scifact", "nfcorpus", "scidocs"] if has(d, "bm25")]


def row(name, m):
    return f"| {name} | {m['NDCG@10']:.4f} | {m['MAP@100']:.4f} | {m['Recall@100']:.4f} | {m['MRR']:.4f} |"


lines = ["# Results", "",
         "All numbers are on the official BEIR test split. The fusion weight and the",
         "adaptive-gate parameters were selected on a separate train/dev split and then",
         "frozen; nothing below is tuned on test except the rows explicitly marked as",
         "oracle or upper bound.", ""]

for ds in DATASETS:
    bm25 = load(ds, "bm25")
    lines += [f"## {NICE[ds]}  (BEIR paper BM25 NDCG@10 = {PAPER[ds]})", "",
              "| Method | NDCG@10 | MAP@100 | Recall@100 | MRR |", "|---|---|---|---|---|",
              row("BM25 (baseline, reproduced)", bm25["metrics"])]
    for d in ["minilm", "bge"]:
        if has(ds, f"dense_{d}"):
            lines.append(row(f"Dense only ({d})", load(ds, f"dense_{d}")["metrics"]))
    if has(ds, "hybrid"):
        hyb = load(ds, "hybrid")
        ada = load(ds, "adaptive") if has(ds, "adaptive") else None
        for d in ["minilm", "bge"]:
            lines.append(row(f"RRF BM25+{d}", hyb["rrf"][d]))
            if ada:
                r = ada["results"][d]
                lines.append(row(f"Hybrid a={r['static_alpha']} BM25+{d}", r["static_test"]))
                lines.append(row(f"QAF (confidence gate) BM25+{d}", r["qaf_test"]))
                if has(ds, "gate"):
                    g = load(ds, "gate")["results"][d]
                    lines.append(row(f"QAF-v2 (learned gate) BM25+{d}", g["gate_clf_test"]))
                lines.append(f"| _oracle per-query a, upper bound_ BM25+{d} | {r['oracle_ndcg10']:.4f} | - | - | - |")
            else:
                zs = (json.load(open(RESULTS / "transfer.json"))["targets"].get(ds, {}).get("zero_shot")
                      if (RESULTS / "transfer.json").exists() else None)
                if zs and d == "bge":
                    lines.append(row(f"Hybrid a={zs['alpha']} BM25+{d} (a transferred, zero-shot)",
                                     zs["metrics"]))
                sw = hyb["sweep"][d]["minmax"]
                ba = max(sw, key=lambda a: sw[a]["NDCG@10"])
                lines.append(row(f"Hybrid a={ba} BM25+{d} (a chosen on test, upper bound)", sw[ba]))
    if has(ds, "rerank"):
        rr = load(ds, "rerank")
        for k, m in rr["results"].items():
            lines.append(row(f"{k} + cross-encoder rerank@{rr['topk']}", m))
    lines.append("")

if (RESULTS / "transfer.json").exists():
    t = json.load(open(RESULTS / "transfer.json"))
    lines += ["## Transfer of the fusion weight", "",
              "| Target test set | BM25 | dense | best a on target (upper bound) | " +
              " | ".join(f"a from {k}" for k in t["sources"]) + " |",
              "|---|---|---|---|" + "---|" * len(t["sources"])]
    for tgt, r in t["targets"].items():
        cells = " | ".join(f"{v['ndcg10']:.4f}" for v in r["transfer"].values())
        lines.append(f"| {NICE[tgt]} | {r['bm25_only']:.4f} | {r['dense_only']:.4f} | "
                     f"{r['best_ndcg_on_test']:.4f} (a={r['best_alpha_on_test']}) | {cells} |")
    lines.append("")

for ds in DATASETS:
    if has(ds, "significance"):
        s = load(ds, "significance")
        lines += [f"## Significance, {NICE[ds]} (paired bootstrap, 10k resamples; "
                  f"Bonferroni p < {s['bonferroni_threshold']:.5f})", "",
                  "| Comparison | mean diff | 95% CI | p (bootstrap) | significant |",
                  "|---|---|---|---|---|"]
        for c in s["comparisons"]:
            lines.append(f"| {c['comparison']} | {c['mean_diff']:+.4f} | "
                         f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['p_bootstrap']:.4f} | "
                         f"{'yes' if c['significant_bonferroni'] else 'no'} |")
        lines.append("")

(RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:40]))


sweep_ds = [d for d in DATASETS if has(d, "hybrid")]
fig, axes = plt.subplots(1, len(sweep_ds), figsize=(3.4 * len(sweep_ds), 3.1), squeeze=False)
for ax, ds in zip(axes[0], sweep_ds):
    sw = load(ds, "hybrid")["sweep"]["bge"]["minmax"]
    xs = sorted(sw, key=float)
    ys = [sw[a]["NDCG@10"] for a in xs]
    ax.plot([float(a) for a in xs], ys, "-o", color=C_HYB, lw=1.6, ms=4, label="hybrid")
    ax.axhline(ys[-1], color=C_BM25, lw=1.4, ls="--", label="BM25 only")
    ax.axhline(ys[0], color=C_DENSE, lw=1.4, ls=":", label="dense only")
    best = int(np.argmax(ys))
    ax.plot(float(xs[best]), ys[best], "o", ms=8, mfc="none", mec=C_HYB, mew=1.6)
    ax.annotate(f"{ys[best]:.3f}", (float(xs[best]), ys[best]), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=8, color=GREY)
    lo, hi = min(ys), max(ys)
    ax.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.22)
    ax.set_title(NICE[ds]); ax.set_xlabel("α  (weight on BM25)")
axes[0][0].set_ylabel("NDCG@10")
axes[0][0].legend(frameon=False, loc="lower center", ncol=3,
                  bbox_to_anchor=(0.5, -0.42), fontsize=7.5)
fig.suptitle("Fusion weight sweep, BM25 + bge-small (test split)", y=1.02, fontsize=10)
fig.savefig(FIG / "fig1_alpha_sweep.png"); plt.close(fig)


diag_ds = [d for d in DATASETS if has(d, "diagnostics")]
if diag_ds:
    fig, ax = plt.subplots(figsize=(6.6, 0.78 * len(diag_ds) + 1.7))
    labels = ["found by BM25 only", "found by both", "found by dense only"]
    colors = [C_BM25, C_HYB, C_DENSE]
    order = list(reversed(diag_ds))
    ypos = np.arange(len(order))
    vals = []
    for ds in order:
        c = load(ds, "diagnostics")["complementarity_top10"]
        parts = np.array([c["relevant_found_by_bm25_only"], c["relevant_found_by_both"],
                          c["relevant_found_by_dense_only"]])
        vals.append(parts / parts.sum())
    vals = np.array(vals)
    lefts = np.zeros(len(order))
    for i, (lab, col) in enumerate(zip(labels, colors)):
        ax.barh(ypos, vals[:, i], left=lefts, height=0.52, color=col, label=lab,
                edgecolor="white", linewidth=1.4)
        for y, (v, l) in enumerate(zip(vals[:, i], lefts)):
            if v > 0.05:
                ax.text(l + v / 2, y, f"{v*100:.0f}%", ha="center", va="center",
                        color="white", fontsize=8.5)
        lefts += vals[:, i]
    for y, ds in enumerate(order):
        ov = load(ds, "diagnostics")["complementarity_top10"]["mean_top10_list_overlap"]
        ax.text(1.015, y, f"top-10 lists\nshare {ov*100:.0f}%", va="center", fontsize=7.5, color=GREY)
    ax.set_yticks(ypos); ax.set_yticklabels([NICE[d] for d in order])
    ax.set_xlim(0, 1); ax.set_xlabel("relevant documents surfaced in a top-10 list")
    ax.xaxis.set_major_formatter(lambda v, p: f"{v*100:.0f}%")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.30))
    ax.set_title("Which system surfaced each relevant document", fontsize=9.5)
    fig.savefig(FIG / "fig2_complementarity.png"); plt.close(fig)


sig_ds = [d for d in DATASETS if has(d, "significance")]
if sig_ds:
    fig, axes = plt.subplots(1, len(sig_ds), figsize=(3.4 * len(sig_ds), 2.9), squeeze=False)
    for ax, ds in zip(axes[0], sig_ds):
        _, _, qrels = load_beir(ds)
        _, a = evaluate(qrels, json.load(open(RESULTS / f"{ds}_static_bge_run.json")), per_query=True)
        _, b = evaluate(qrels, json.load(open(RESULTS / f"{ds}_bm25_run.json")), per_query=True)
        d = np.array([a[q]["ndcg_cut_10"] - b[q]["ndcg_cut_10"] for q in a])
        ax.hist(d, bins=np.linspace(-1, 1, 41), color=C_HYB, edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=GREY, lw=1)
        c = next(x for x in load(ds, "significance")["comparisons"] if x["comparison"] == "hybrid_bge vs bm25")
        ax.set_title(f"{NICE[ds]}\n{c['wins']} better, {c['ties']} unchanged, {c['losses']} worse")
        ax.set_xlabel("NDCG@10, hybrid − BM25")
    axes[0][0].set_ylabel("queries")
    fig.savefig(FIG / "fig3_per_query.png"); plt.close(fig)


ada_ds = [d for d in DATASETS if has(d, "adaptive") and has(d, "gate")]
if ada_ds:
    fig, axes = plt.subplots(1, len(ada_ds), figsize=(3.6 * len(ada_ds), 3.0), squeeze=False)
    for ax, ds in zip(axes[0], ada_ds):
        r = load(ds, "adaptive")["results"]["bge"]
        g = load(ds, "gate")["results"]["bge"]
        names = ["BM25", "dense", "constant α", "QAF", "QAF-v2", "oracle α"]
        vals = [load(ds, "bm25")["metrics"]["NDCG@10"],
                load(ds, "dense_bge")["metrics"]["NDCG@10"],
                r["static_test"]["NDCG@10"], r["qaf_test"]["NDCG@10"],
                g["gate_clf_test"]["NDCG@10"], r["oracle_ndcg10"]]
        cols = [C_BM25, C_DENSE, C_HYB, C_HYB, C_HYB, "#BBBBBB"]
        bars = ax.bar(names, vals, color=cols, edgecolor="white", linewidth=1.2, width=0.68)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}",
                    ha="center", fontsize=7.5, color=GREY)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.set_title(NICE[ds]); ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("NDCG@10")
    fig.suptitle("Per-query weighting does not close the gap to its own oracle", y=1.03, fontsize=10)
    fig.savefig(FIG / "fig4_adaptive_gap.png"); plt.close(fig)

for f in sorted(FIG.glob("fig*.png")):
    print("wrote", f.name)
