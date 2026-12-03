#!/usr/bin/env bash
# Runs the whole project end to end. Stages are ordered so that each one only
# needs the run files the previous ones have already written.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

BEIR="scifact nfcorpus scidocs"
BRIGHT="bright_pony bright_theoremqa_theorems bright_economics bright_psychology"

echo "== 0. fetch BRIGHT and convert to BEIR layout"; $PY src/fetch_bright.py

echo "== 1. BM25 baseline";             $PY src/stage1_bm25.py $BEIR $BRIGHT
echo "== 1b. BM25 parameter tuning";    $PY src/stage1b_bm25_tuning.py
echo "== 2. dense retrieval, BEIR";     $PY src/stage2_dense.py $BEIR
echo "== 2. dense retrieval, BRIGHT";   MODELS=bge $PY src/stage2_dense.py $BRIGHT
echo "== 3. score fusion";              $PY src/stage3_hybrid.py $BEIR
echo "== 4. adaptive fusion";           $PY src/stage4_adaptive.py
echo "== 7. learned gate";              $PY src/stage7_gate.py
echo "== 5. reranking";                 $PY src/stage5_rerank.py
echo "== 5b. reranking ablation";       $PY src/stage5b_rerank_ablation.py
echo "== 10. weight transfer";          $PY src/stage10_transfer.py
echo "== 8. significance";              $PY src/stage8_significance.py $BEIR
echo "== 9. diagnostics";               $PY src/stage9_diagnostics.py $BEIR
echo "== 6. hybrid results and figures"; $PY src/stage6_report.py

# --- the fusion-function study, which is the main contribution ---------------
echo "== 11. compare every fusion function"
$PY src/stage11_fusion_compare.py $BEIR $BRIGHT
echo "== 12. significance across fusion functions"
$PY src/stage12_fusion_significance.py $BEIR $BRIGHT
echo "== 13. sample efficiency of parameter selection"
$PY src/stage13_sample_efficiency.py scifact nfcorpus
echo "== 14. fusion tables and figures"
$PY src/stage14_fusion_figures.py

echo "== report, presentation and slides"
$PY report/make_slide_figures.py
$PY report/make_report.py
$PY report/make_beamer.py
$PY report/make_slides.py
if command -v soffice >/dev/null; then
  soffice --headless --convert-to pdf report/IR_Project_Slides.pptx --outdir report >/dev/null
fi
echo "done. see FUSION_RESULTS.md, results/RESULTS.md and report/"
