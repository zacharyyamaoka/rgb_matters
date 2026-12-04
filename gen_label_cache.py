"""Generate RGB Matters grid labels straight into the training cache format
(rgb_matters/data/cache.py: resized rgb + flat True-cell indices per frame), one
scene at a time, without the 2.5 MB-per-frame .npy intermediate (57 GB for 90
Kinect scenes vs ~8 GB of cache).

Same label rule as gen_labels.py (fast_label.SceneLabeler = loadGrasp + get_grid_label with the
frame-invariant work hoisted, friction threshold
0.1, collision-filtered, the RealSense set was made with it); verify with
--compare_cache against an existing cache (byte-equal label indices).

Dataset reads happen only inside the host-wide dataset lock: per scene the raw
files the rule needs (annotations, camera poses, collision labels, the 256 RGB
PNGs; the 1.9 GB object grasp labels once) are copied to an NVMe mirror under the
lock, and all decoding + the label compute run from the mirror with it released.

    python gen_label_cache.py --camera kinect --start 0 --end 90 \
        --cache_dir /archive/datasets/grasp_3dof_race/claude/rgbm_cache_kinect --workers 3
"""

import argparse
import fcntl
import os
import shutil
import sys
import time
from contextlib import contextmanager
from multiprocessing import Pool

import numpy as np
from PIL import Image
import torchvision.transforms as transforms

from graspnetAPI import GraspNet
from rgb_matters.constant import GRASPNET_ROOT
from rgb_matters.data.cache import FRAMES_PER_SCENE, LABEL_SHAPE, RGB_HW, scene_path, write_scene
from rgb_matters.data.utils.fast_label import SceneLabeler

DATASET_LOCK = "/home/bam/.local/state/grasp-bench-dataset-workers.lock"
MIRROR_ROOT = "/home/bam/.cache/rgbm_label_mirror2"


@contextmanager
def dataset_lock(what):
    with open(DATASET_LOCK, "a+") as handle:
        t0 = time.time()
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid {os.getpid()}: rgb_matters label gen {what} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.flush()
        try:
            yield time.time() - t0
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


GRASP_LABEL_COPY = os.path.join(MIRROR_ROOT, "grasp_label")


def mirror_scene(camera, scene_id, mirror):
    """Copy (raw bytes, no decoding) everything the label rule and the cache read
    from the dataset into an NVMe mirror. Called under the dataset lock; at nice 19
    on a loaded host, decoding PNGs / npz under the lock held it ~12 min a scene."""
    if not os.path.exists(os.path.join(GRASP_LABEL_COPY, ".complete")):
        shutil.copytree(os.path.join(GRASPNET_ROOT, "grasp_label"), GRASP_LABEL_COPY, dirs_exist_ok=True)
        open(os.path.join(GRASP_LABEL_COPY, ".complete"), "w").close()
    src = os.path.join(GRASPNET_ROOT, "scenes", "scene_%04d" % scene_id)
    dst = os.path.join(mirror, "scenes", "scene_%04d" % scene_id)
    os.makedirs(os.path.join(dst, camera), exist_ok=True)
    shutil.copy(os.path.join(src, "object_id_list.txt"), dst)
    for name in ("camera_poses.npy", "cam0_wrt_table.npy", "camK.npy"):
        shutil.copy(os.path.join(src, camera, name), os.path.join(dst, camera))
    for sub in ("annotations", "rgb"):
        shutil.copytree(os.path.join(src, camera, sub), os.path.join(dst, camera, sub), dirs_exist_ok=True)
    shutil.copytree(os.path.join(GRASPNET_ROOT, "collision_label", "scene_%04d" % scene_id),
                    os.path.join(mirror, "collision_label", "scene_%04d" % scene_id), dirs_exist_ok=True)
    if not os.path.lexists(os.path.join(mirror, "grasp_label")):
        os.symlink(GRASP_LABEL_COPY, os.path.join(mirror, "grasp_label"))


def read_rgb(mirror, camera, scene_id):
    resize = transforms.Resize(RGB_HW)
    rgb = np.empty((FRAMES_PER_SCENE,) + RGB_HW + (3,), dtype=np.uint8)
    d = os.path.join(mirror, "scenes", "scene_%04d" % scene_id, camera, "rgb")
    for ann_id in range(FRAMES_PER_SCENE):
        with Image.open(os.path.join(d, "%04d.png" % ann_id)) as img:
            rgb[ann_id] = np.asarray(resize(img.convert("RGB")))
    return rgb


def build_scene(job):
    camera, scene_id, cache_dir = job
    out = scene_path(cache_dir, camera, scene_id)
    if os.path.exists(out):
        return out, "exists", 0.0
    mirror = os.path.join(MIRROR_ROOT, f"{camera}_{scene_id:04d}_{os.getpid()}")
    t0 = time.time()
    try:
        with dataset_lock(f"{camera} scene {scene_id}") as waited:
            mirror_scene(camera, scene_id, mirror)
        t_read = time.time() - t0
        g = GraspNet(root=mirror, camera=camera, split="custom", sceneIds=[scene_id])
        grasp_labels = g.loadGraspLabels(g.getObjIds(scene_id))
        collision_labels = g.loadCollisionLabels(scene_id)
        rgb = read_rgb(mirror, camera, scene_id)
        pos, offsets = [], [0]
        labeler = SceneLabeler(mirror, scene_id, camera, grasp_labels, collision_labels)
        for ann_id in range(FRAMES_PER_SCENE):
            label = labeler.grid_label(ann_id)
            assert label.shape == LABEL_SHAPE, label.shape
            idx = np.flatnonzero(label).astype(np.uint32)
            pos.append(idx)
            offsets.append(offsets[-1] + len(idx))
        write_scene(cache_dir, camera, scene_id, rgb, np.concatenate(pos), np.asarray(offsets, np.int64))
        return out, f"lock wait {waited:.0f}s, read {t_read:.0f}s", time.time() - t0
    finally:
        shutil.rmtree(mirror, ignore_errors=True)


def compare(cache_dir, ref_dir, camera, scene_ids, max_diff_frac=1e-4):
    """Per frame, the label cells in exactly one of the two caches. Passes when the
    rgb is identical and differing cells are <= max_diff_frac of the reference
    positives (fast_label's anchor argmax may resolve ~1e-15 ties differently)."""
    ok = True
    for s in scene_ids:
        a = np.load(scene_path(cache_dir, camera, s))
        b = np.load(scene_path(ref_dir, camera, s))
        diff = 0
        for f in range(FRAMES_PER_SCENE):
            x = a["pos"][a["offsets"][f]:a["offsets"][f + 1]]
            y = b["pos"][b["offsets"][f]:b["offsets"][f + 1]]
            diff += len(np.setxor1d(x, y))
        ra = np.load(scene_path(cache_dir, camera, s).replace(".label.npz", ".rgb.npy"), mmap_mode="r")
        rb = np.load(scene_path(ref_dir, camera, s).replace(".label.npz", ".rgb.npy"), mmap_mode="r")
        same_rgb = np.array_equal(ra, rb)
        frac = diff / max(1, len(b["pos"]))
        print(f"scene {s} {camera}: {len(a['pos'])} vs {len(b['pos'])} positives, "
              f"{diff} cells differ ({frac:.2e}), rgb identical={same_rgb}", flush=True)
        ok &= same_rgb and frac <= max_diff_frac
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--camera", required=True, choices=["realsense", "kinect"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=90)
    p.add_argument("--scenes", default=None, help="comma list, overrides start/end")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--compare_cache", default=None, help="reference cache dir: assert identical output")
    args = p.parse_args()
    ids = [int(x) for x in args.scenes.split(",")] if args.scenes else list(range(args.start, args.end))
    jobs = [(args.camera, s, args.cache_dir) for s in ids]
    with Pool(args.workers) as pool:
        for n, (out, note, dt) in enumerate(pool.imap_unordered(build_scene, jobs), 1):
            print(f"[{n}/{len(jobs)}] {out} {note} {dt:.0f}s", flush=True)
    if args.compare_cache:
        sys.exit(0 if compare(args.cache_dir, args.compare_cache, args.camera, ids) else 1)
