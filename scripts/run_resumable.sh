#!/bin/bash
# Crash-resume training: launch train.py with --resume auto, watch the ledger,
# kill on stall, relaunch, until the run's target iteration is reached.
# Prior art: /home/bam/bam_grasping/scripts/run_training.sh (July 2026), which
# relaunched with net-only checkpoints - lr and Adam reset on every relaunch.
# Now latest.pth carries net + optimizer + lr + iteration (train_state.py).
#
# Usage: run_resumable.sh <cfg name, no .yaml> <run_dir> <target_iter>
# Stop:  touch <run_dir>/STOP    (the wrapper exits 0; a service stays stopped)
# Env:   RGBM_PY (python), RGBM_WORKERS (dataloader workers, default 6),
#        RGBM_STALL_SEC (default 1200)

set -u
CFG=$1
RUN_DIR=$2
TARGET_ITER=$3
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${RGBM_PY:-$REPO/.venv/bin/python}
WORKERS=${RGBM_WORKERS:-6}
STALL_SEC=${RGBM_STALL_SEC:-1200}
mkdir -p "$RUN_DIR"
LOG=$RUN_DIR/train.log
WLOG=$RUN_DIR/watchdog.log
LEDGER=$RUN_DIR/ledger.jsonl

cd "$REPO" || exit 1
wlog() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$WLOG"; }
last_iter() { tail -1 "$LEDGER" 2>/dev/null | grep -oE '"iter": [0-9]+' | tr -dc 0-9; }
progress_mark() { stat -c %Y "$LOG" "$LEDGER" 2>/dev/null | sort -n | tail -1; }

while true; do
  [ -f "$RUN_DIR/STOP" ] && { wlog "STOP present - exiting"; exit 0; }
  CUR=$(last_iter); CUR=${CUR:-0}
  if [ "$CUR" -ge "$TARGET_ITER" ] && [ -f "$RUN_DIR/DONE" ]; then
    wlog "target $TARGET_ITER reached - done"; exit 0
  fi
  wlog "launching train.py cfg=$CFG (ledger iter $CUR)"
  # setsid: train.py and its dataloader workers form one process group, so a
  # stall kill takes the workers too (by recorded pgid, never by pattern)
  setsid "$PY" train.py --cfg "$CFG.yaml" --run_dir "$RUN_DIR" --resume auto \
    --max_iter "$TARGET_ITER" --num_workers "$WORKERS" >> "$LOG" 2>&1 &
  TPID=$!
  echo "$TPID" > "$RUN_DIR/train.pid"
  LAST=$(date +%s); MARK=$(progress_mark)
  while kill -0 "$TPID" 2>/dev/null; do
    sleep 30
    if [ -f "$RUN_DIR/STOP" ]; then
      wlog "STOP - killing pgid $TPID"; kill -TERM -- "-$TPID"; sleep 20; kill -KILL -- "-$TPID" 2>/dev/null; exit 0
    fi
    NOW_MARK=$(progress_mark)
    if [ "$NOW_MARK" != "$MARK" ]; then
      MARK=$NOW_MARK; LAST=$(date +%s)
    elif [ $(( $(date +%s) - LAST )) -gt "$STALL_SEC" ]; then
      wlog "STALL: no log/ledger write for ${STALL_SEC}s at iter $(last_iter) - killing pgid $TPID"
      kill -TERM -- "-$TPID"; sleep 20; kill -KILL -- "-$TPID" 2>/dev/null
      break
    fi
  done
  wait "$TPID"; RC=$?
  wlog "train.py exited rc=$RC at ledger iter $(last_iter)"
  if [ "$RC" -eq 0 ] && [ "$(last_iter)" -ge "$TARGET_ITER" ] 2>/dev/null; then
    touch "$RUN_DIR/DONE"; wlog "target $TARGET_ITER reached - done"; exit 0
  fi
  sleep 30
done
