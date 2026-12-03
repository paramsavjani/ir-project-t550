import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

from deck_data import *  # noqa: F401,F403
from deck_data import (DS, FIG, M, MAIN, NICE, OOD, bm, dn, has, score,
                       show_param, word)

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x5A, 0x5A, 0x5A)
BLUE = RGBColor(0x00, 0x72, 0xB2)
GREEN = RGBColor(0x00, 0x9E, 0x73)
VERM = RGBColor(0xD5, 0x5E, 0x00)
PURPLE = RGBColor(0x8C, 0x6B, 0xB1)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = prs.slide_width


def slide(title=None, kicker=None):
    s = prs.slides.add_slide(BLANK)
    if title:
        box = s.shapes.add_textbox(Inches(0.75), Inches(0.45), W - Inches(1.5), Inches(0.9))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = Pt(30)
        r.font.bold = True
        r.font.color.rgb = INK
        if kicker:
            p2 = tf.add_paragraph()
            r2 = p2.add_run()
            r2.text = kicker
            r2.font.size = Pt(14)
            r2.font.color.rgb = MUTED
    return s


def body(s, lines, top=1.75, size=17, left=0.8, width=None, gap=10):
    box = s.shapes.add_textbox(Inches(left), Inches(top),
                               width or (W - Inches(1.6)), Inches(4.8))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        indent = line.startswith("  ")
        txt = line.strip()
        bullet = txt.startswith("- ")
        r = p.add_run()
        r.text = ("•  " if bullet else "") + (txt[2:] if bullet else txt)
        r.font.size = Pt(size - 2 if indent else size)
        r.font.color.rgb = MUTED if indent else INK
        p.space_after = Pt(gap)
        if indent:
            p.level = 1
    return box


def picture(s, name, top=1.7, height=5.1, max_width=11.8):
    if not (FIG / name).exists():
        return None
    pic = s.shapes.add_picture(str(FIG / name), Inches(0), Inches(top), height=Inches(height))
    if pic.width > Inches(max_width):
        scale = Inches(max_width) / pic.width
        pic.width = int(pic.width * scale)
        pic.height = int(pic.height * scale)
    pic.left = int((W - pic.width) / 2)
    return pic


def pooled_counts(pooled, ref):
    blk = pooled["references"].get(ref)
    if not blk:
        return "-", "-"
    return (sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0),
            sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] < 0))


def row_height(fs):
    return fs / 72.0 * 1.55 + 0.14


def table_bottom(headers, rows, top, fs):
    rh = row_height(fs)
    hdr = rh + (0.20 if any("\n" in str(x) for x in headers) else 0.0)
    cell = rh + (0.20 if any("\n" in str(v) for r in rows for v in r) else 0.0)
    return top + hdr + cell * len(rows)


def table(s, headers, rows, top=1.9, left=1.1, width=11.1, height=None, fs=14, col_w=None):
    n_r, n_c = len(rows) + 1, len(headers)
    h = height or (table_bottom(headers, rows, top, fs) - top)
    shape = s.shapes.add_table(n_r, n_c, Inches(left), Inches(top), Inches(width), Inches(h))
    t = shape.table
    if col_w:
        total = sum(col_w)
        for i, w in enumerate(col_w):
            t.columns[i].width = Emu(int(Inches(width) * w / total))
    for i, hd in enumerate(headers):
        c = t.cell(0, i)
        c.text = hd
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER if i else PP_ALIGN.LEFT
            for r in p.runs:
                r.font.size = Pt(fs - 1)
                r.font.bold = True
    for ri, row in enumerate(rows, start=1):
        for ci, v in enumerate(row):
            c = t.cell(ri, ci)
            c.text = str(v)
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if ci else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(fs)
    return table_bottom(headers, rows, top, fs)


def big_numbers(s, items, top=2.4):
    n = len(items)
    w = (W - Inches(1.6)) / n
    for i, (val, lab, col) in enumerate(items):
        box = s.shapes.add_textbox(Inches(0.8) + int(w * i), Inches(top), int(w), Inches(2.0))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = val
        r.font.size = Pt(50)
        r.font.bold = True
        r.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = lab
        r2.font.size = Pt(14)
        r2.font.color.rgb = MUTED


s = prs.slides.add_slide(BLANK)
box = s.shapes.add_textbox(Inches(1.0), Inches(2.3), W - Inches(2.0), Inches(2.6))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run()
r.text = "Which fusion function should a hybrid retriever use?"
r.font.size = Pt(40)
r.font.bold = True
r.font.color.rgb = INK
p2 = tf.add_paragraph()
r2 = p2.add_run()
r2.text = (f"A controlled comparison of {n_methods} score, rank and learned fusion "
           f"functions on BEIR and BRIGHT")
r2.font.size = Pt(19)
r2.font.color.rgb = MUTED
p3 = tf.add_paragraph()
p3.space_before = Pt(26)
r3 = p3.add_run()
r3.text = f"IT550 Information Retrieval   |   {AUTHORS}"
r3.font.size = Pt(15)
r3.font.color.rgb = MUTED

s = slide("A hybrid retriever has to merge two lists",
          "and the merge rule is almost always left at a library default")
body(s, [
    "BM25 matches words. A dense encoder matches meaning. They fail on different queries,",
    "so modern first-stage retrieval runs both and merges the two ranked lists.",
    "",
    "- The merge is one line of code with one parameter.",
    "- Almost everyone uses reciprocal rank fusion with k = 60, or a weighted sum of",
    "  min-max normalised scores, because that is what the library shipped with.",
    "- Nobody checks whether that was the right choice for their data.",
    "",
    f"This project makes the merge the object of study: {n_methods} fusion functions, "
    f"one fixed protocol, {len(DS)} collections.",
], top=1.8, size=17)

s = slide("What we reproduce, and what we add",
          "Bruch, Gai and Ingber, An Analysis of Fusion Functions for Hybrid Retrieval, "
          "ACM TOIS 2023")
body(s, [
    "Their claims, which we test:",
    "  - a convex combination of normalised scores beats reciprocal rank fusion",
    "  - reciprocal rank fusion is sensitive to its parameter, despite its reputation",
    "  - ordinary min-max throws information away; a theoretical min-max variant is better",
    "  - the convex weight is sample efficient",
    "",
    "What we add:",
    f"  - {n_methods} functions in four families instead of a handful, including "
    f"two-parameter families and a learned tree model",
    "  - a family that uses score and rank together, which contains both standard choices "
    "as special cases",
    f"  - BRIGHT (2024), {word(len(DS) - 3)} subset{'' if len(DS) - 3 == 1 else 's'}, where both retrievers are weak, as a stress test",
    "  - per-query significance tests against the two defaults people actually deploy",
], top=1.9, size=15, gap=7)

s = slide("Setup: the inputs are held fixed",
          "so every difference in the results comes from the fusion rule alone")
rows = []
for d in DS:
    ref = bm[d].get("paper_ndcg10")
    rows.append([NICE[d], "BEIR" if d in BEIR else "BRIGHT",
                 f"{bm[d]['metrics']['NDCG@10']:.4f}",
                 f"{ref:.3f}" if ref else "-",
                 f"{dn[d]['metrics']['NDCG@10']:.4f}",
                 "train" if d == "scifact" else ("dev" if d == "nfcorpus" else "none")])
tb = table(s, ["Collection", "Source", "Our BM25", "BEIR paper BM25", "Dense (bge-small)",
          "Tuning split"], rows, top=1.95, fs=14, col_w=[2.2, 1.0, 1.2, 1.4, 1.5, 1.2])
body(s, [
    f"- BM25 (k1 = 0.9, b = 0.4, Porter stemming) reproduces the published BEIR numbers to "
    f"within {100 * repro_max:.1f} points. bge-small-en-v1.5, zero-shot, exact cosine. "
    f"Nothing is fine-tuned and everything runs on one CPU.",
    "- The two runs are computed once per collection and saved, so every fusion function "
    "reads the same two files.",
    f"- A function with parameters searches its grid on a train or dev split, is frozen, and "
    f"is applied once to test. {', '.join(NICE[d] for d in OOD)} have no tuning split, so "
    f"the parameter tuned on SciFact is carried over - the out-of-domain setting.",
    "- Paired bootstrap over per-query NDCG@10, 10,000 resamples, Bonferroni corrected.",
], top=tb + 0.3, size=13, gap=5)

s = slide(f"The {n_methods} fusion functions", "four families")
tb = table(s, ["Family", "Functions", "Idea"], [
    ["score-based",
     "convex combination under 9 normalisations, gamma-sharpened CC,\n"
     "CombSUM / MNZ / ANZ / MAX / MIN / MED, weighted CombMNZ",
     "put both score lists on a\ncomparable scale, then add"],
    ["rank-based",
     "RRF (fixed k, tuned k, tuned weight and k), RBC (phi, weight and phi),\n"
     "inverse square rank, Borda count",
     "discard the scores,\nuse only the positions"],
    ["score+rank",
     "CC + reciprocal rank, with a mixing weight beta",
     "use both; contains the two\nstandard choices as special cases"],
    ["learned",
     "logistic regression and gradient-boosted trees over 10 features",
     "fit the rule instead of\nchoosing a formula"],
], top=2.0, fs=13, col_w=[1.2, 3.6, 2.0], height=4.0)
body(s, [
    "Every normalisation maps a retrieved document strictly above the stand-in value for an "
    "absent one, so a document a retriever returned can never be outranked by one it never "
    "saw. Getting that wrong is a silent bug: it breaks the convex combination's own "
    "endpoints, which is how we caught it.",
], top=6.15, size=13, gap=4)

s = slide("The short version", "the two single retrievers, the two deployed defaults, "
                               "and the best function we found")
rows = []
for d in DS:
    bm_, br_ = ranked_fusion(d)[0]
    rows.append([NICE[d], f"{score(d, 'BM25 only'):.4f}", f"{score(d, 'Dense only'):.4f}",
                 f"{score(d, 'RRF (k=60)'):.4f}", f"{score(d, 'CC (minmax)'):.4f}",
                 bm_, f"{score(d, bm_):.4f}",
                 f"{100 * (score(d, bm_) - max(score(d, 'RRF (k=60)'), score(d, 'CC (minmax)'))):+.2f}"])
tb = table(s, ["Collection", "BM25", "Dense", "RRF k=60", "CC min-max",
          "best function here", "its NDCG@10", "points over the\nbetter default"], rows,
      top=1.6, fs=12,
      col_w=[1.7, 0.85, 0.85, 0.9, 1.0, 2.1, 1.0, 1.3])
gains = [score(d, ranked_fusion(d)[0][0]) - max(score(d, "RRF (k=60)"), score(d, "CC (minmax)"))
         for d in DS]
no_gain = [d for d in DS if score(d, ranked_fusion(d)[0][0])
           <= max(score(d, "BM25 only"), score(d, "Dense only")) + 1e-9]
body(s, [
    f"- Searching the whole space is worth {100 * min(gains):.1f} to {100 * max(gains):.1f} "
    f"points over the better default, for no extra retrieval cost.",
    f"- That is smaller than the {100 * spread_main:.1f}-point gap between the best and the "
    f"worst rule. The upside of searching is modest; the downside of choosing badly is large.",
] + ([
    f"- On {', '.join(NICE[d] for d in no_gain)} no fusion function beats the better single "
    f"retriever at all. BM25 is too weak there, so there is nothing for a merge to add - a "
    f"fusion rule cannot manufacture signal that is not in its inputs.",
] if no_gain else []) + [
], top=tb + 0.3, size=14, gap=7)

s = slide(f"Every fusion function on {NICE[MAIN]}",
          f"best {winner} at {score(MAIN, winner):.4f}, against "
          f"{score(MAIN, 'BM25 only'):.4f} for BM25 alone and "
          f"{score(MAIN, 'Dense only'):.4f} for the dense retriever alone")
picture(s, f"fig_fusion_ranking_{MAIN}.png", top=1.55, height=5.5)

s = slide("Headline: the merge rule matters as much as the second retriever")
big_numbers(s, [
    (f"{n_methods}", "fusion functions compared", BLUE),
    (f"{100 * spread_main:.1f}", f"NDCG@10 points between the\nbest and the worst rule "
                            f"on {NICE[MAIN]}", VERM),
    (f"{100 * max(rrf_gap.values()):.1f}", "points lost on SciFact by\nleaving RRF at its default k=60",
     GREEN),
], top=2.3)
body(s, [
    f"Adding the dense retriever to BM25 at all is worth "
    f"{100 * (score(MAIN, 'Dense only') - score(MAIN, 'BM25 only')):.1f} points on {NICE[MAIN]} - "
    f"less than the spread between fusion rules. And changing the fusion rule is free.",
], top=5.0, size=17)

s = slide("Result 1: normalisation is not cosmetic")
rows = []
for d in DS:
    rows.append([NICE[d], f"{score(d, 'CombSUM (minmax)'):.4f}",
                 f"{score(d, 'CombSUM (raw, no norm)'):.4f}",
                 f"{100 * (score(d, 'CombSUM (raw, no norm)') - score(d, 'CombSUM (minmax)')):+.1f}",
                 f"{score(d, 'CC (minmax)'):.4f}",
                 f"{score(d, 'CC (raw, no norm)'):.4f}" if has(d, "CC (raw, no norm)") else "-",
                 show_param(M(d).get("CC (raw, no norm)", {}).get("param"))])
tb = table(s, ["Collection", "CombSUM\nmin-max", "CombSUM\nraw", "points", "CC\nmin-max",
          "CC\nraw", "weight the tuner\nchose for CC raw"], rows, top=1.9, fs=14,
      col_w=[2.0, 1.3, 1.1, 0.9, 1.2, 1.0, 1.9])
deg = [d for d in DS if show_param(M(d).get("CC (raw, no norm)", {}).get("param")) in ("0.0", "1.0")]
body(s, [
    "- BM25 scores and cosine similarities differ by an order of magnitude, so an "
    "unnormalised weighted sum is dominated by whichever scale is larger.",
    f"- The tuner escapes by choosing an extreme weight"
    + (f": on {', '.join(NICE[d] for d in deg)} it switches one retriever off completely, "
       f"so the hybrid is not a hybrid." if deg else "."),
    "- This is why rank-based fusion became the default. Not because ranks are better, but "
    "because ranks cannot be used wrongly.",
], top=tb + 0.3, size=14, gap=7)

s = slide("Result 2: there is no single right k for reciprocal rank fusion",
          "k = 60 is the value in the original paper and in essentially every library - it is too large on BEIR and too small on BRIGHT")
rows = []
for d in DS:
    if d not in rrf_gap:
        continue
    r = M(d)["RRF (tuned k)"]
    rows.append([NICE[d], f"{score(d, 'RRF (k=60)'):.4f}", show_param(r["param"]),
                 f"{score(d, 'RRF (tuned k)'):.4f}", f"{100 * rrf_gap[d]:+.1f}",
                 show_param(r["best_param_on_test"])])
tb = table(s, ["Collection", "RRF k = 60", "tuned k", "NDCG@10", "points",
          "best k on test\n(upper bound)"], rows, top=1.7, fs=13,
      col_w=[2.0, 1.3, 1.0, 1.2, 0.9, 1.8])
body(s, [
    "- k controls how fast the rank weight decays. With two lists of 100 documents, a large "
    "k flattens the weights until fusion is close to a vote on membership.",
    "- On the BEIR collections a small k is clearly right and tuning gains up to 0.9 points. "
    "On BRIGHT the finding reverses: the optimum runs to the far end of the grid, and the "
    "untuned k = 60 beats the k tuned on SciFact by up to 3.1 points.",
    "- Flattening the weights is the right move when both retrievers are weak, because all "
    "that survives is whether a document appeared in both lists at all - which is what a "
    "large k measures.",
    "- Concrete advice: tune k on the collection you will actually serve. If you cannot, "
    "leave it at 60 rather than importing a value tuned somewhere else.",
], top=tb + 0.25, size=13, gap=5)

fams = ["score-based", "rank-based", "score+rank", "learned"]
wins = {f: 0 for f in fams}
for d in DS:
    wins[max(fams, key=lambda f: family_best(d, f)[1])] += 1
order = sorted(fams, key=lambda f: -wins[f])
losses = {f: sum(1 for d in DS if family_best(d, f)[1] == min(family_best(d, g)[1] for g in fams))
          for f in fams}
betas = {}
for d in DS:
    r = M(d).get("CC+RR (score-rank)")
    if r and r.get("param"):
        try:
            betas[d] = float(show_param(r["param"]).strip("()").split(",")[1])
        except (ValueError, IndexError):
            pass

s = slide(f"Result 3: {order[0]} fusion wins, and generalising does not help")
rows = []
for d in DS:
    rows.append([NICE[d]] + [f"{family_best(d, f)[1]:.4f}" for f in fams]
                + [f"{max(score(d, 'BM25 only'), score(d, 'Dense only')):.4f}"])
tb = table(s, ["Collection"] + fams + ["best single\nretriever"], rows, top=1.7, fs=13,
      col_w=[2.0, 1.3, 1.3, 1.3, 1.2, 1.4])
body(s, [
    f"- {order[0].capitalize()} fusion is best on {wins[order[0]]} of {len(DS)} collections. "
    f"The weakest family is {max(losses, key=losses.get)}, which is what library defaults use.",
    f"- The score-and-rank family contains the convex combination (beta = 1) and weighted "
    f"RRF (beta = 0) as special cases, so at its optimum it cannot be worse than either - "
    f"and it still wins on only {wins['score+rank']} of {len(DS)}. The tuner lands on an "
    f"endpoint: the extra degree of freedom adds variance to the selection and buys nothing.",
    f"- Learned fusion did not pay off either. Ten features and a tree model, small tuning "
    f"splits, and the features are what the formulas already use.",
    f"- Lesson: a more general fusion function has to be searched on the same small tuning "
    f"split. Generality is not free.",
], top=tb + 0.25, size=12, gap=4)

cc_loss = [M(d)["CC (minmax)"]["loss_vs_best"] for d in OOD if has(d, "CC (minmax)")]
rrf_loss = [M(d)["RRF (tuned k)"]["loss_vs_best"] for d in OOD if has(d, "RRF (tuned k)")]
if cc_loss and rrf_loss:
    s = slide("Transfer is cheap inside BEIR, and expensive outside it")
    big_numbers(s, [
        (f"{100 * sum(cc_loss) / len(cc_loss):.2f}",
         "points given up by the convex\ncombination with a transferred weight", BLUE),
        (f"{100 * sum(rrf_loss) / len(rrf_loss):.2f}",
         "points given up by RRF\nwith a transferred k", VERM),
    ], top=2.5)
    body(s, [
        "Within BEIR a transferred parameter does not have to be right, only to land "
        "somewhere in the flat region around the optimum.",
        "On BRIGHT it is not free at all: the optimum sits at the opposite end of the grid, "
        "so the transferred parameter lands outside the flat region and the parameter-free "
        "rules win. A rule with nothing to transfer has nothing to get wrong.",
    ], top=4.9, size=16)

if any(sigf.values()):
    s = slide("Which differences are actually real",
              "paired bootstrap over per-query NDCG@10, 10,000 resamples, Bonferroni corrected")
    def nq(ds):
        q = RES / f"{ds}_bm25_run.json"
        return len(json.load(open(q))) if q.exists() else 0

    def counts(d, ref):
        blk = sigf[d]["references"].get(ref)
        if not blk:
            return "-", "-"
        return (sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0),
                sum(1 for r in blk["rows"] if r["significant"] and r["mean_diff"] < 0))

    rows = []
    for d in DS:
        if not sigf.get(d):
            continue
        rb, rw = counts(d, "RRF (k=60)")
        cb, cw = counts(d, "CC (minmax)")
        rows.append([NICE[d], f"{nq(d):,}", rb, rw, cb, cw])
    if pooled:
        rb, rw = pooled_counts(pooled, "RRF (k=60)")
        cb, cw = pooled_counts(pooled, "CC (minmax)")
        rows.append(["BRIGHT, all 4 pooled", "392", rb, rw, cb, cw])
    tb = table(s, ["Collection", "queries", "beat\nRRF k=60", "lost to\nRRF k=60",
                   "beat\nCC min-max", "lost to\nCC min-max"], rows, top=1.55, fs=12,
          col_w=[2.2, 1.0, 1.3, 1.3, 1.3, 1.3])

    def _unused(ds):
        q = RES / f"{ds}_bm25_run.json"
        return len(json.load(open(q))) if q.exists() else 0

    big = max(DS, key=nq)
    blk = sigf[big]["references"].get("RRF (k=60)") if sigf.get(big) else None
    bul = []
    if blk:
        beat = sorted([r for r in blk["rows"] if r["significant"] and r["mean_diff"] > 0
                       and r["method"] not in BASELINES + CONTROLS],
                      key=lambda r: -r["mean_diff"])
        if beat:
            bul.append(
                f"- Power tracks query count. On {NICE[big]} ({nq(big):,} queries) "
                f"{len(beat)} of {len(blk['rows'])} functions beat the RRF default "
                f"significantly, led by {beat[0]['method']} at "
                f"{100 * beat[0]['mean_diff']:+.2f} points. The gap between normalised "
                f"score-based fusion and the rank-only default is real.")
    bul += [
        "- On the collections with a few hundred queries it reverses: almost nothing is "
        "significantly better than a sensible default, while the clearly bad choices are "
        "significantly worse.",
        "- So on small collections read the top of the ranking as a cluster. The reliable "
        "use of the tests there is to rule choices out, not to crown one.",
    ]
    if pooled and not any(r["significant"] and r["mean_diff"] > 0
                          for blk2 in pooled["references"].values()
                          for r in blk2["rows"]):
        bul.append(
            "- Pooling all four BRIGHT subsets into one 392-query test is the strongest "
            "result here: not one of the 35 functions beats either default significantly. "
            "On reasoning-intensive data, leave the fusion rule alone.")
    body(s, bul, top=tb + 0.22, size=11, gap=4)

s = slide("Two things that did not work", "reported because a bounded negative result is "
                                          "worth more than an unreported one")
body(s, [
    "Choosing the weight per query",
    "  A confidence heuristic, then a learned gate over sixteen features. Neither beat the "
    "single tuned weight on any collection, although a per-query oracle shows several points "
    "of headroom. The idea is sound; the missing piece is a signal that predicts which "
    "retriever to trust before seeing the labels.",
    "",
    "Reranking the fused list",
    "  A cross-encoder on top of the fused ranking made it worse at every setting, by three "
    "to four points. The reranker is small and out of domain, and the ranking it is asked to "
    "improve is already good, so its mistakes cost more than its corrections gain. Varying "
    "the depth and the sequence length did not change the sign.",
], top=1.9, size=16, gap=10)

s = slide("What to take away")
body(s, [
    "- Normalise the scores. Without it CombSUM loses several points and the convex "
    "combination degenerates into using one retriever. Which normalisation matters much less "
    "than picking one.",
    f"- RRF's k is not a constant. A small k is better on BEIR, worth up to "
    f"{100 * max(rrf_gap.values()):.1f} points; where both retrievers are weak the optimum "
    f"moves to the other end of the grid and the default k = 60 beats everything tuned "
    f"elsewhere. Tune it on the collection you will serve, or leave it alone.",
    "- Do not reach for a more general fusion function just because it contains the simple "
    "one. The score-and-rank family subsumes both standard choices and still does not beat "
    "them: the extra parameter has to be chosen on the same small tuning split.",
    "- Learned fusion did not pay off at this data scale either.",
    "- Read the top of the ranking as a cluster. The tests identify bad choices far more "
    "reliably than a single winner.",
    "- On an unfamiliar collection, prefer a parameter-free rule over a parameter tuned "
    "somewhere else.",
    "",
    f"Limitations: {word(len(DS))} English collections, around a hundred queries on the "
    f"BRIGHT subset{'' if len(BRIGHT_DS) == 1 else 's'}, one dense model, and all "
    f"out-of-domain parameters transferred from SciFact.",
], top=1.8, size=16, gap=12)

out = OUT / "IR_Project_Slides.pptx"
prs.save(out)
print("wrote", out)
