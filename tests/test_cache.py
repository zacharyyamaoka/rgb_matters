"""The NVMe cache must hand the network the exact tensors the upstream disk
loader does (rgb after Resize + ToTensor + Normalize, and the label).

Runs against the real cache (RGBM_CACHE_DIR, default the training cache) and
the real dataset; skips when either is missing.
"""

import os
import random
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rgb_matters.constant import GRASPNET_ROOT, LABEL_DIR  # noqa: E402
from rgb_matters.data import GraspNetDataset  # noqa: E402
from rgb_matters.data.cache import scene_path  # noqa: E402

CACHE_DIR = os.environ.get("RGBM_CACHE_DIR", "/home/bam/.local/share/rgbm_cache")
CAMERA = "realsense"


def cached_scenes():
    return [s for s in range(190) if os.path.exists(scene_path(CACHE_DIR, CAMERA, s))]


@pytest.mark.skipif(not os.path.isdir(GRASPNET_ROOT), reason="no GraspNet dataset")
def test_cached_samples_equal_disk_samples():
    scenes = cached_scenes()
    if not scenes:
        pytest.skip(f"no cache under {CACHE_DIR}")
    kwargs = dict(
        graspnet_root=GRASPNET_ROOT,
        label_root=LABEL_DIR,
        use_normal=False,
        camera=CAMERA,
        split="custom",
        scene_ids=scenes,
    )
    disk = GraspNetDataset(**kwargs)
    cached = GraspNetDataset(cache_dir=CACHE_DIR, **kwargs)
    rng = random.Random(0)
    picks = [0, len(disk) - 1] + rng.sample(range(len(disk)), 6)
    for i in picks:
        rgb_d, _, label_d, _ = disk[i]
        rgb_c, depth_c, label_c, _ = cached[i]
        torch.testing.assert_close(rgb_c, rgb_d, rtol=0, atol=0)
        assert label_c.dtype == torch.bool
        torch.testing.assert_close(label_c.float(), label_d, rtol=0, atol=0)
        assert depth_c.numel() == 0
