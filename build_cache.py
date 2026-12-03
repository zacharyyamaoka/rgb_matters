"""Build the NVMe training cache (rgb_matters/data/cache.py) for some scenes.

    .venv/bin/python build_cache.py --camera realsense --start 0 --end 130 --workers 6
"""

import argparse
import time
from multiprocessing import Pool

from rgb_matters.constant import GRASPNET_ROOT, LABEL_DIR
from rgb_matters.data.cache import build_scene

DEFAULT_CACHE = "/home/bam/.local/share/rgbm_cache"


def _one(job):
    t0 = time.time()
    out = build_scene(*job)
    return out, time.time() - t0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="realsense", choices=["realsense", "kinect"])
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=130, type=int, help="one past the last scene id")
    parser.add_argument("--cache_dir", default=DEFAULT_CACHE)
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    jobs = [
        (GRASPNET_ROOT, LABEL_DIR, args.camera, s, args.cache_dir)
        for s in range(args.start, args.end)
    ]
    with Pool(args.workers) as pool:
        for n, (out, dt) in enumerate(pool.imap_unordered(_one, jobs), 1):
            print(f"[{n}/{len(jobs)}] {out} {dt:.0f}s", flush=True)
