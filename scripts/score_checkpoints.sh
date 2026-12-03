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
# rs_upstream = the stock (published-protocol) extraction, +gtseg = the July/paper
# GT-segmentation workspace, candidate.v4 = the extraction lane's best (v4) decode
CELLS=${RGBM_SCORE_CELLS:-"M4.rgb_matters.rs_upstream@graspnet1b/seen/realsense M4.rgb_matters.rs_upstream+gtseg@graspnet1b/seen/realsense M4.rgb_matters.candidate.v4@graspnet1b/seen/realsense"}
# worker python: an NVMe copy of the rgb_matters venv starts in seconds (the
# stock one on /archive took 10+ min to import torch under load)
export RGBM_PYTHON=${RGBM_PYTHON:-/home/bam/.local/share/rgbm_train/venv/bin/python}
export GRASP_BENCH_RGB_MATTERS_PYTHON=${GRASP_BENCH_RGB_MATTERS_PYTHON:-$RGBM_PYTHON}  # the stock factories' override
# the GraspNet judge workers run the same venv (fork graspnetAPI, same bytes); on
# /archive they sat in IO wait for 20+ min per judge under load
export GRASP_BENCH_GRASPNET_PYTHON=${GRASP_BENCH_GRASPNET_PYTHON:-$RGBM_PYTHON}
# the training run holds ~7 GB of the GPU: smaller collision-check chunks (exact)
export GRASP_BENCH_DETECT_ELEMENT_BUDGET=${GRASP_BENCH_DETECT_ELEMENT_BUDGET:-5e7}
mkdir -p "$ARCHIVE"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$RUN_DIR/score.log"; }

for IT in "$@"; do
  CKPT=$RUN_DIR/rgbd_resnet_iter_$IT.pth
  # skip only when every requested cell already has its .ok marker
  TODO=0
  for CELL in $CELLS; do [ -f "$CKPT.$(echo "$CELL" | tr '/@+' '___').ok" ] || TODO=1; done
  [ "$TODO" -eq 0 ] && continue
  until [ -f "$CKPT" ]; do
    [ -f "$RUN_DIR/STOP" ] && { log "STOP - exiting"; exit 0; }
    sleep 120
  done
  sleep 30   # the snapshot is renamed into place whole; give the run a moment anyway
  log "iter $IT: archiving $CKPT"
  ionice -c3 cp -p "$CKPT" "$ARCHIVE/" || log "archive copy failed (kept going)"
  ALL_OK=1
  for CELL in $CELLS; do
    MARK="$CKPT.$(echo "$CELL" | tr '/@+' '___').ok"
    [ -f "$MARK" ] && continue
    log "iter $IT: scoring $CELL"
    (cd "$GB" && env -u VIRTUAL_ENV RGBM_UPSTREAM_CHECKPOINT="$CKPT" GRASP_BENCH_RGB_MATTERS_CHECKPOINT="$CKPT" .venv/bin/grasp-bench run \
        --cell "$CELL" --notes "rs_rgb_upstream_20261203 iter $IT $CKPT") >> "$RUN_DIR/score.log" 2>&1
    RC=$?
    log "iter $IT: $CELL rc=$RC"
    if [ "$RC" -eq 0 ]; then touch "$MARK"; else ALL_OK=0; fi
    "$RGBM_PYTHON" "$(dirname "$0")/ap_vs_iter.py" "$RUN_DIR" > /dev/null 2>> "$RUN_DIR/score.log"
  done
  # a failed cell exits non-zero so systemd restarts the scorer and retries it
  [ "$ALL_OK" -eq 1 ] || { log "iter $IT: a cell failed - exiting for a retry"; exit 1; }
  touch "$CKPT.scored"
done
log "all requested iterations scored"
