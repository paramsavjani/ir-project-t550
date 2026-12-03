import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, ROOT

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

NICE = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "scidocs": "SciDocs",
        "bright_pony": "BRIGHT Pony",
        "bright_theoremqa_theorems": "BRIGHT TheoremQA-T",
        "bright_economics": "BRIGHT Economics",
        "bright_psychology": "BRIGHT Psychology"}
ORDER = ["scifact", "nfcorpus", "scidocs", "bright_pony",
         "bright_theoremqa_theorems", "bright_economics", "bright_psychology"]

C_SCORE, C_RANK, C_BOTH, C_LEARN, C_BASE = \
    "#0072B2", "#D55E00", "#009E73", "#8C6BB1", "#777777"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def show_param(v):
    s = "-" if v is None else str(v)
    return re.sub(r"np\.float64\(([^)]*)\)", r"\1", s)


def family(name):
    if name in ("BM25 only", "Dense only"):
        return "baseline"
    if name.startswith("CC+RR"):
        return "score+rank"
    if name.startswith("Learned"):
        return "learned"
    if name.startswith(("CC ", "CombSUM", "CombMNZ", "CombANZ", "CombMAX",
                        "CombMIN", "CombMED")):
        return "score-based"
    return "rank-based"


FAM_COLOUR = {"score-based": C_SCORE, "rank-based": C_RANK,
              "score+rank": C_BOTH, "learned": C_LEARN, "baseline": C_BASE}

DATA = {}
for ds in ORDER:
    p = RESULTS / f"{ds}_fusion.json"
    if p.exists():
        DATA[ds] = json.load(open(p))
DATASETS = list(DATA)
if not DATASETS:
    raise SystemExit("no fusion results yet")


def nd(ds, m):
    return DATA[ds]["methods"][m]["metrics"]["NDCG@10"]


def methods(ds):
    return DATA[ds]["methods"]


def fig_ranking(ds):
    ms = methods(ds)
    items = sorted(ms.items(), key=lambda kv: kv[1]["metrics"]["NDCG@10"])
    names = [k for k, _ in items]
    vals = [v["metrics"]["NDCG@10"] for _, v in items]
    cols = [FAM_COLOUR[family(n)] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * len(names) + 0.9))
    ax.barh(range(len(names)), vals, color=cols, height=0.72)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("NDCG@10")
    lo = min(vals)
    ax.set_xlim(lo - 0.02, max(vals) + 0.012)
    for i, v in enumerate(vals):
        ax.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAM_COLOUR[f])
               for f in ["score-based", "rank-based", "score+rank", "learned", "baseline"]]
    ax.legend(handles, ["score-based", "rank-based", "score+rank", "learned", "baseline"],
              loc="lower right", frameon=False)
    ax.set_title(f"{NICE[ds]} — every fusion function ({DATA[ds]['setting'].split(' (')[0]})")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / f"fig_fusion_ranking_{ds}.png")
    plt.close(fig)


def fig_normalisation():
    norms = ["minmax", "zscore", "tmm", "sum", "max", "rank", "log", "sigmoid",
             "raw, no norm"]
    labels = ["min-max", "z-score", "TMM", "sum", "max", "rank", "log", "sigmoid", "none"]
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    w = 0.8 / len(DATASETS)
    x = np.arange(len(norms))
    for i, ds in enumerate(DATASETS):
        ms = methods(ds)
        vals = [ms.get(f"CC ({n})", {}).get("metrics", {}).get("NDCG@10", np.nan)
                for n in norms]
        base = max(nd(ds, "BM25 only"), nd(ds, "Dense only"))
        vals = [(v - base) * 100 for v in vals]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=NICE[ds])
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("NDCG@10 gain over the\nbetter single retriever (points)")
    ax.set_title("Convex combination under nine score normalisations")
    ax.legend(frameon=False, ncol=2)
    fig.savefig(FIG / "fig_fusion_normalisation.png")
    plt.close(fig)


def fig_sensitivity():
    panels = [("CC (minmax)", r"convex weight $\alpha$", False),
              ("RRF (tuned k)", "RRF $k$", True),
              ("RBC (tuned phi)", r"RBC $\phi$", False)]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.7))
    for ax, (m, xlab, logx) in zip(axes, panels):
        for ds in DATASETS:
            r = methods(ds).get(m)
            if not r or "curve_on_test" not in r:
                continue
            xs = np.array([float(k) for k in r["curve_on_test"]])
            ys = np.array(list(r["curve_on_test"].values()))
            o = np.argsort(xs)
            best = ys.max()
            ax.plot(xs[o], 100 * (ys[o] - best), marker="o", ms=2.5, lw=1.1,
                    label=NICE[ds])
        if logx:
            ax.set_xscale("log")
        ax.axhline(0, color="#333333", lw=0.8)
        ax.axhline(-1, color="#999999", lw=0.7, ls=":")
        ax.set_xlabel(xlab)
        ax.set_title(m)
    axes[0].set_ylabel("NDCG@10 below the best\nvalue on that grid (points)")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.suptitle("How much a badly chosen parameter costs", y=1.02)
    fig.savefig(FIG / "fig_fusion_sensitivity.png")
    plt.close(fig)


def fig_transfer_loss():
    tun = [m for m, r in methods(DATASETS[0]).items() if r["kind"] == "tunable"]
    tun = sorted(tun, key=lambda m: np.mean(
        [methods(ds)[m]["loss_vs_best"] for ds in DATASETS if m in methods(ds)]))
    ood = [d for d in DATASETS if d not in ("scifact", "nfcorpus")]
    tun = sorted(tun, key=lambda m: np.mean(
        [methods(ds)[m]["loss_vs_best"] for ds in ood if m in methods(ds)]))
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    w = 0.8 / len(ood)
    x = np.arange(len(tun))
    for i, ds in enumerate(ood):
        vals = [100 * methods(ds).get(m, {}).get("loss_vs_best", np.nan) for m in tun]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=NICE[ds])
    ax.set_xticks(x)
    ax.set_xticklabels(tun, fontsize=8, rotation=35, ha="right")
    ax.set_ylabel("NDCG@10 given up (points)")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fusion_transfer_loss.png")
    plt.close(fig)


def fig_sample_efficiency():
    files = [(ds, RESULTS / f"{ds}_sample_efficiency.json") for ds in DATASETS]
    files = [(ds, p) for ds, p in files if p.exists()]
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(4.3 * len(files), 2.9),
                             squeeze=False)
    for ax, (ds, p) in zip(axes[0], files):
        d = json.load(open(p))
        for m, r in d["methods"].items():
            xs = [c["n"] for c in r["curve"]]
            ys = [100 * c["mean"] for c in r["curve"]]
            sd = [100 * c["std"] for c in r["curve"]]
            ax.plot(xs, ys, marker="o", ms=3, lw=1.1, label=m)
            ax.fill_between(xs, np.array(ys) - np.array(sd),
                            np.array(ys) + np.array(sd), alpha=0.12)
        ceil = 100 * max(r["ceiling_on_test"]["test"] for r in d["methods"].values())
        ax.axhline(ceil, color="#333333", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("labelled queries used to pick the parameter")
        ax.set_title(f"{NICE[ds]} (tuned on {d['tune_split']})")
    axes[0][0].set_ylabel("test NDCG@10 (x100)")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.suptitle("Dashed line: best any of these methods reaches on test", y=1.02,
                 fontsize=8)
    fig.savefig(FIG / "fig_fusion_sample_efficiency.png")
    plt.close(fig)


def fig_families():
    fams = ["score-based", "rank-based", "score+rank", "learned"]
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    w = 0.8 / len(DATASETS)
    x = np.arange(len(fams))
    for i, ds in enumerate(DATASETS):
        ms = methods(ds)
        base = max(nd(ds, "BM25 only"), nd(ds, "Dense only"))
        best = [max([r["metrics"]["NDCG@10"] for m, r in ms.items()
                     if family(m) == f] or [np.nan]) for f in fams]
        ax.bar(x + i * w - 0.4 + w / 2, [100 * (b - base) for b in best], w,
               label=NICE[ds])
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_ylabel("best in family, gain over the\nbetter single retriever (points)")
    ax.set_title("Best fusion function in each family")
    ax.legend(frameon=False, ncol=2)
    fig.savefig(FIG / "fig_fusion_families.png")
    plt.close(fig)


def write_md():
    L = ["# Fusion-function comparison", "",
         "Every number is NDCG@10 on the official test split. Tunable functions pick",
         "their parameter on a train/dev split and are then frozen; where a collection",
         "has no such split, the parameter tuned on SciFact is carried over unchanged.",
         "The `best on test` column is an upper bound no deployed system could reach and",
         "is there only to show what the frozen parameter gives up.", ""]
    for ds in DATASETS:
        d = DATA[ds]
        L += [f"## {NICE[ds]} ({d['setting']})", "",
              "| Fusion function | Family | NDCG@10 | param | best on test | gave up |",
              "|---|---|---|---|---|---|"]
        for m, r in sorted(d["methods"].items(),
                           key=lambda kv: -kv[1]["metrics"]["NDCG@10"]):
            p = show_param(r.get("param"))
            bt = f"{r['best_ndcg_on_test']:.4f}" if r["kind"] == "tunable" else "-"
            gv = f"{100 * r['loss_vs_best']:.2f}" if r["kind"] == "tunable" else "-"
            L.append(f"| {m} | {family(m)} | {r['metrics']['NDCG@10']:.4f} | "
                     f"{p} | {bt} | {gv} |")
        L.append("")
    (ROOT / "FUSION_RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    for ds in DATASETS:
        fig_ranking(ds)
    fig_normalisation()
    fig_sensitivity()
    fig_transfer_loss()
    fig_sample_efficiency()
    fig_families()
    write_md()
    print(f"figures + FUSION_RESULTS.md written for {len(DATASETS)} datasets")
