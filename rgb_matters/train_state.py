"""Training state for train.py: the upstream lr schedule, the optimizer and a
checkpoint that resumes all of it.

The schedule is upstream's, unchanged: Adam at ``lr``; at the top of every
step whose iteration is a multiple of ``decay_every`` (and > ``decay_after``),
``lr *= lr_decay`` and a FRESH Adam is built (upstream resets Adam's moments at
each decay - kept on purpose, it is part of the published recipe).

WHY a resumable state: the July 2026 run relaunched ~10 times from net-only
checkpoints; each relaunch restarted lr at 4e-4 and threw Adam's moments away,
so the run never followed the schedule it was configured with. A checkpoint
now carries net + optimizer + lr + iteration (+ the eval bests), and a resume
reproduces the uninterrupted run bit-for-bit (tests/test_resume.py).
"""

__author__ = "Minghao Gou"

import os

import torch
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Sampler


class TrainState:
    def __init__(
        self,
        net,
        lr,
        lr_decay,
        grad_clip,
        loss_fn,
        decay_every=20000,
        decay_after=100,
    ):
        self.net = net
        self.base_lr = float(lr)
        self.lr = float(lr)
        self.lr_decay = float(lr_decay)
        self.grad_clip = float(grad_clip)
        self.loss_fn = loss_fn
        self.decay_every = int(decay_every)
        self.decay_after = int(decay_after)
        self.num_iter = 0
        self.extra = {}  # small JSON-able bookkeeping (eval bests) carried across resumes
        self.optimizer = optim.Adam(net.parameters(), lr=self.lr)

    def lr_before(self, num_iter):
        """lr in effect just before the decay check of iteration num_iter
        (decays already applied for every multiple of decay_every < num_iter)."""
        decays = sum(
            1
            for it in range(self.decay_every, num_iter, self.decay_every)
            if it > self.decay_after
        )
        return self.base_lr * self.lr_decay**decays

    def maybe_decay(self):
        """Upstream's decay rule, applied at the top of the step for num_iter."""
        if self.num_iter % self.decay_every == 0 and self.num_iter > self.decay_after:
            self.lr *= self.lr_decay
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)

    def step(self, inputs, label):
        """One training step at self.num_iter; returns the loss tensor."""
        self.maybe_decay()
        self.net.train()
        self.optimizer.zero_grad()
        prob_map = self.net(*inputs)
        loss = self.loss_fn(prob_map, label)
        loss.backward()
        if self.grad_clip > 0:
            clip_grad_norm_(self.net.parameters(), self.grad_clip)
        self.optimizer.step()
        self.num_iter += 1
        return loss

    def net_state_dict(self):
        net = self.net.module if hasattr(self.net, "module") else self.net
        return net.state_dict()

    def state_dict(self):
        return {
            "total_iter": self.num_iter,
            "net": self.net_state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr": self.lr,
            "base_lr": self.base_lr,
            "extra": dict(self.extra),
        }

    def load_state_dict(self, state_dict):
        net = self.net.module if hasattr(self.net, "module") else self.net
        net.load_state_dict(state_dict["net"])
        self.num_iter = int(state_dict["total_iter"])
        self.extra = dict(state_dict.get("extra", {}))
        if "optimizer" in state_dict:
            self.lr = float(state_dict["lr"])
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
            self.optimizer.load_state_dict(state_dict["optimizer"])
        else:
            # an old net-only checkpoint (upstream / July format): the schedule's
            # lr is recoverable, Adam's moments are not (fresh Adam, as upstream
            # does at every decay anyway)
            self.lr = self.lr_before(self.num_iter)
            self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)


def save_checkpoint(state_dict, path):
    """Atomic: write a sibling temp file, then rename over ``path`` - a crash
    mid-write leaves the previous checkpoint intact."""
    tmp = path + ".tmp"
    try:
        torch.save(state_dict, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


class ResumableShuffleSampler(Sampler):
    """An endless stream of per-epoch random permutations, epoch e seeded by
    ``seed + e``, started ``start_sample`` samples in. Resuming at iteration i
    with start_sample = i * batch_size continues the exact order of the
    uninterrupted run (upstream: DataLoader(shuffle=True), unseeded)."""

    def __init__(self, num_samples, seed=0, start_sample=0):
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.start_sample = int(start_sample)

    def __iter__(self):
        epoch, offset = divmod(self.start_sample, self.num_samples)
        while True:
            gen = torch.Generator().manual_seed(self.seed + epoch)
            perm = torch.randperm(self.num_samples, generator=gen).tolist()
            yield from perm[offset:]
            offset = 0
            epoch += 1
