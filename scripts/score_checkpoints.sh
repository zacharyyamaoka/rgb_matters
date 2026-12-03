#!/bin/bash
# Score a training run's snapshots with grasp-bench as they land, and copy each
# scored snapshot to the archive. Idempotent: a snapshot with a .scored marker
# is skipped, so the script can be relaunched at any time.
#
# Usage: score_checkpoints.sh <run_dir> <archive_dir> <grasp_bench_dir> <iter> [<iter> ...]
# The grasp-bench rgb_matters worker takes the shared GPU lock itself
# (/home/bam/.local/state/bam-gpu.lock), so eval never fights another eval;
# training does not hold that lock.

set -u
RUN_DIR=$1; ARCHIVE=$2; GB=$3; shift 3
CELLS=${RGBM_SCORE_CELLS:-"M4.rgb_matters.rs_upstream@graspnet1b/seen/realsense M4.rgb_matters.rs_upstream+gtseg@graspnet1b/seen/realsense"}
# worker python: an NVMe copy of the rgb_matters venv starts in seconds (the
# stock one on /archive took 10+ min to import torch under load)
export RGBM_PYTHON=${RGBM_PYTHON:-/home/bam/.local/share/rgbm_train/venv/bin/python}
mkdir -p "$ARCHIVE"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$RUN_DIR/score.log"; }

for IT in "$@"; do
  CKPT=$RUN_DIR/rgbd_resnet_iter_$IT.pth
  [ -f "$CKPT.scored" ] && continue
  until [ -f "$CKPT" ]; do
    [ -f "$RUN_DIR/STOP" ] && { log "STOP - exiting"; exit 0; }
    sleep 120
  done
  sleep 30   # the snapshot is renamed into place whole; give the run a moment anyway
  log "iter $IT: archiving $CKPT"
  ionice -c3 cp -p "$CKPT" "$ARCHIVE/" || log "archive copy failed (kept going)"
  for CELL in $CELLS; do
    log "iter $IT: scoring $CELL"
    (cd "$GB" && env -u VIRTUAL_ENV RGBM_UPSTREAM_CHECKPOINT="$CKPT" .venv/bin/grasp-bench run \
        --cell "$CELL" --notes "rs_rgb_upstream_20261203 iter $IT $CKPT") >> "$RUN_DIR/score.log" 2>&1
    log "iter $IT: $CELL rc=$?"
  done
  touch "$CKPT.scored"
done
log "all requested iterations scored"
