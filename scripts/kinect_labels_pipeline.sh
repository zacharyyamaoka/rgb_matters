#!/bin/bash
# Kinect labels for training scenes 0-89 into the archive cache, gated on the
# generator reproducing the RealSense cache byte-for-byte on 2 scenes:
#   1. RealSense scene 0 vs the existing RealSense cache  (identical up to 1e-4 of cells)
#   2. Kinect scenes 0-9 (the two-camera pilot's frozen manifest S)
#   3. RealSense scene 50 vs the existing RealSense cache (same tolerance)
#   4. Kinect scenes 10-89
# Each step is idempotent (finished scenes are skipped), so a restart resumes.
set -eu
cd "$(dirname "$0")/.."
PY=/home/bam/.local/share/rgbm_train/venv/bin/python
OUT=/archive/datasets/grasp_3dof_race/claude/rgbm_cache_kinect
CHECK=/home/bam/.cache/rgbm_label_check_fast2
REF=/home/bam/.local/share/rgbm_cache
"$PY" gen_label_cache.py --camera realsense --scenes 0 --cache_dir "$CHECK" --compare_cache "$REF"
"$PY" gen_label_cache.py --camera kinect --start 0 --end 10 --cache_dir "$OUT"
"$PY" gen_label_cache.py --camera realsense --scenes 50 --cache_dir "$CHECK" --compare_cache "$REF"
"$PY" gen_label_cache.py --camera kinect --start 10 --end 90 --cache_dir "$OUT"
echo "kinect labels 0-89 done"
