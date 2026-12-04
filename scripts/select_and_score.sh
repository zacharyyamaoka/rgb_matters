#!/bin/bash
# Early stopping on the VALIDATION split, then the test_seen verdict for the pick
# only: val_snapshots.sh scores every snapshot on held-out scenes, the argmax of
# top-20 precision is written to <run_dir>/selected.json and scored with grasp-bench.
# Usage: select_and_score.sh <run_dir> <archive_dir> <grasp_bench_dir> <val scenes> <iter> [<iter> ...]
set -u
RUN_DIR=$1; ARCHIVE=$2; GB=$3; VAL=$4; shift 4
HERE=$(dirname "$0")
"$HERE/val_snapshots.sh" "$RUN_DIR" "$VAL" 16 "$@" || exit 1
PICK=$(python3 - "$RUN_DIR" "$@" <<'PY'
import json, sys
run, iters = sys.argv[1], {int(i) for i in sys.argv[2:]}
rows = [json.loads(l) for l in open(f"{run}/val_heatmap.jsonl")]
rows = [r for r in rows if r["iter"] in iters]
best = max(rows, key=lambda r: r["top20_precision"])
json.dump({"rule": "argmax val top20_precision", "picked": best["iter"], "rows": rows},
          open(f"{run}/selected.json", "w"), indent=1)
print(best["iter"])
PY
) || exit 1
echo "selected iter $PICK"
exec "$HERE/score_checkpoints.sh" "$RUN_DIR" "$ARCHIVE" "$GB" "$PICK"
