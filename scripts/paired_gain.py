"""Paired AP difference B - A over test scenes from two grasp-bench run_ids.

Per scene: mean episode AP of each run; the gain is the mean per-scene
difference with a t-interval over scenes (pairing removes scene difficulty), plus
a 10k-resample bootstrap interval as a check.

    paired_gain.py <run_id A (control)> <run_id B (treatment)>
    paired_gain.py <A1,A2,...> <B1,B2,...>   (seed replicates: each arm's per-scene
        AP is averaged over its runs first, so seed noise lands in the interval)
"""

import json
import math
import random
import sys
from collections import defaultdict
from statistics import mean, stdev

LEDGER = "/home/bam/.local/share/grasp_bench/out/ledger/episodes"
T975 = {29: 2.045, 28: 2.048, 9: 2.262}


def per_scene(run_id):
    d = defaultdict(list)
    for line in open(f"{LEDGER}/{run_id}.jsonl"):
        r = json.loads(line)
        if r.get("ap") is not None:
            d[r["detail"]["scene"]].append(r["ap"])
    return {s: mean(v) for s, v in d.items()}


def arm(ids):
    runs = [per_scene(r) for r in ids.split(",")]
    common = set.intersection(*(set(r) for r in runs))
    return {s: mean(r[s] for r in runs) for s in common}


a, b = arm(sys.argv[1]), arm(sys.argv[2])
scenes = sorted(set(a) & set(b))
diff = [b[s] - a[s] for s in scenes]
n = len(diff)
m, sd = mean(diff), stdev(diff)
t = T975.get(n - 1, 1.96)
rng = random.Random(0)
boots = sorted(mean(rng.choice(diff) for _ in range(n)) for _ in range(10000))
print(json.dumps({"A": sys.argv[1], "B": sys.argv[2], "scenes": n,
                  "A_mean_scene_ap": round(mean(a[s] for s in scenes), 2),
                  "B_mean_scene_ap": round(mean(b[s] for s in scenes), 2),
                  "gain": round(m, 2), "t95": [round(m - t * sd / math.sqrt(n), 2), round(m + t * sd / math.sqrt(n), 2)],
                  "boot95": [round(boots[250], 2), round(boots[9749], 2)],
                  "scenes_B_better": sum(x > 0 for x in diff)}))
