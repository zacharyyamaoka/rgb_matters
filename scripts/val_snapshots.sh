#!/bin/bash
# Checkpoint selection on the VALIDATION split: as each snapshot of a run lands,
# score it with heatmap_eval.py (label MSE + top-20 cell precision) on held-out
# scenes and append to <run_dir>/val_heatmap.jsonl. Never reads test scenes.
# WHY top-20 precision: on rs_rgb_upstream_20261203 it fell monotonically with
# grasp-bench AP (test_seen 0.707/0.656/0.606/0.568 at 20k/40k/60k/120k vs AP
# 21.3/20.8/20.0/18.8), while the training loss kept dropping.
# Runs on the GPU by default (RGBM_EVAL_DEVICE): forward-only, ~1 GB, and keeps
# CPU-only work off the shared host (RAM request, 2026-12-03).
# Usage: val_snapshots.sh <run_dir> <val scenes e.g. 90-99> <frames_per_scene> <iter> [<iter> ...]
set -u
RUN_DIR=$1; VAL=$2; FPS=$3; shift 3
PY=${RGBM_PY:-/home/bam/.local/share/rgbm_train/venv/bin/python}
cd "$(dirname "$0")/.." || exit 1
for IT in "$@"; do
  CKPT=$RUN_DIR/rgbd_resnet_iter_$IT.pth
  grep -q "iter_$IT.pth\"" "$RUN_DIR/val_heatmap.jsonl" 2>/dev/null && continue
  until [ -f "$CKPT" ]; do [ -f "$RUN_DIR/STOP" ] && exit 0; sleep 60; done
  "$PY" scripts/heatmap_eval.py --ckpt "$CKPT" --set "val=$VAL" --frames_per_scene "$FPS" --device "${RGBM_EVAL_DEVICE:-cuda}" --out "$RUN_DIR/val_heatmap.jsonl" 2>/dev/null
done
