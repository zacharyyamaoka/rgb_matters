"""A per-scene NVMe cache of exactly what training reads: the RGB image after
upstream's ``Resize((288, 384))`` (uint8) and the grid label as the flat
indices of its True cells.

WHY: GraspNet and its labels live on one /archive HDD shared with other jobs.
Upstream reads a 1280x720 PNG, a depth PNG (unused by training) and a 2.5 MB
label per sample - random reads on a disk with ~200 IOPS - and the July 2026
run hung for 5 h in its dataloader. The cache holds the same bytes the
network sees (test_cache.py asserts sample-for-sample equality with the
upstream loader), ~340 KB per frame, so training never touches the HDD.

Layout: <cache_dir>/<camera>/
  scene_XXXX.rgb.npy    uint8 (256, 288, 384, 3), memory-mapped by readers
  scene_XXXX.label.npz  pos     uint32 flat indices of label True cells, all frames
                        offsets int64 (257,), frame i is pos[offsets[i]:offsets[i+1]]
WHY two files: an .npz member cannot be memory-mapped - NpzFile re-reads the
whole 85 MB rgb array on every access (measured 0.95 s per sample).
"""

import os

import numpy as np
from PIL import Image
import torchvision.transforms as transforms

RGB_HW = (288, 384)
LABEL_SHAPE = (360, 72, 96)
FRAMES_PER_SCENE = 256


def scene_path(cache_dir, camera, scene_id):
    """The label file; it is written last, so its presence means the scene is complete."""
    return os.path.join(cache_dir, camera, "scene_%04d.label.npz" % scene_id)


def rgb_path(cache_dir, camera, scene_id):
    return os.path.join(cache_dir, camera, "scene_%04d.rgb.npy" % scene_id)


def write_scene(cache_dir, camera, scene_id, rgb, pos, offsets):
    out = scene_path(cache_dir, camera, scene_id)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = rgb_path(cache_dir, camera, scene_id) + ".tmp.npy"
    np.save(tmp, rgb)
    os.replace(tmp, rgb_path(cache_dir, camera, scene_id))
    tmp = out + ".tmp.npz"
    np.savez(tmp, pos=pos, offsets=offsets)
    os.replace(tmp, out)
    return out


def build_scene(graspnet_root, label_root, camera, scene_id, cache_dir):
    """Write one scene's cache file (atomic; skipped if it exists)."""
    out = scene_path(cache_dir, camera, scene_id)
    if os.path.exists(out):
        return out
    resize = transforms.Resize(RGB_HW)
    rgb = np.empty((FRAMES_PER_SCENE,) + RGB_HW + (3,), dtype=np.uint8)
    pos, offsets = [], [0]
    for ann_id in range(FRAMES_PER_SCENE):
        rgb_path = os.path.join(
            graspnet_root, "scenes", "scene_%04d" % scene_id, camera, "rgb", "%04d.png" % ann_id
        )
        with Image.open(rgb_path) as img:
            rgb[ann_id] = np.asarray(resize(img.convert("RGB")))
        label = np.load(
            os.path.join(label_root, "scene_%04d" % scene_id, camera, "%04d.npy" % ann_id)
        )
        assert label.shape == LABEL_SHAPE, (scene_id, ann_id, label.shape)
        idx = np.flatnonzero(label).astype(np.uint32)
        pos.append(idx)
        offsets.append(offsets[-1] + len(idx))
    return write_scene(
        cache_dir, camera, scene_id, rgb, np.concatenate(pos), np.asarray(offsets, np.int64)
    )


class SceneCache:
    """Read side; one per dataloader worker (opened lazily, memory-mapped)."""

    def __init__(self, cache_dir, camera):
        self.cache_dir = cache_dir
        self.camera = camera
        self._scenes = {}

    def has(self, scene_id):
        return self.cache_dir is not None and os.path.exists(
            scene_path(self.cache_dir, self.camera, scene_id)
        )

    def _scene(self, scene_id):
        if scene_id not in self._scenes:
            with np.load(scene_path(self.cache_dir, self.camera, scene_id)) as labels:
                pos, offsets = labels["pos"], labels["offsets"]
            rgb = np.load(rgb_path(self.cache_dir, self.camera, scene_id), mmap_mode="r")
            self._scenes[scene_id] = {"rgb": rgb, "pos": pos, "offsets": offsets}
        return self._scenes[scene_id]

    def rgb_pil(self, scene_id, ann_id):
        return Image.fromarray(np.array(self._scene(scene_id)["rgb"][ann_id]))

    def label(self, scene_id, ann_id):
        scene = self._scene(scene_id)
        offsets = scene["offsets"]
        idx = scene["pos"][offsets[ann_id] : offsets[ann_id + 1]]
        flat = np.zeros(int(np.prod(LABEL_SHAPE)), dtype=bool)
        flat[idx] = True
        return flat.reshape(LABEL_SHAPE)
