"""nearest_resize (bool-safe random-crop resize) == F.interpolate nearest."""

import random

import torch
import torch.nn.functional as F

from rgb_matters.data.graspnet import nearest_resize


def test_nearest_resize_matches_interpolate():
    rng = random.Random(0)
    for _ in range(200):
        c = rng.randint(1, 4)
        h, w = rng.randint(1, 72), rng.randint(1, 96)
        oh, ow = rng.choice([72, h, rng.randint(1, 100)]), rng.choice([96, w, rng.randint(1, 120)])
        t = torch.rand(c, h, w) > 0.5
        want = F.interpolate(t.float().unsqueeze(0), (oh, ow))[0]
        got = nearest_resize(t, oh, ow)
        assert got.dtype == torch.bool
        assert torch.equal(got.float(), want), (c, h, w, oh, ow)


def test_label_crop_shapes_match_the_cropped_rgb():
    # the shapes random_crop produces for the (360, 72, 96) label grid
    t = torch.rand(360, 72, 96) > 0.99
    for new_size in (0.5, 0.73, 0.999):
        h, w = round(72 * new_size), round(96 * new_size)
        crop = t[:, :h, :w]
        assert torch.equal(
            nearest_resize(crop, 72, 96).float(),
            F.interpolate(crop.float().unsqueeze(0), (72, 96))[0],
        )
