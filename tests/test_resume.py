"""A crash + resume must reproduce the uninterrupted run: same lr at every
iteration (the July 2026 run reset lr to 4e-4 and lost Adam on each of ~10
relaunches), same Adam state, same data order, same final weights.

The schedule is shrunk (decay every 20 iterations instead of 20000) so the
whole thing runs on CPU in a second; the decay rule itself is upstream's.
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rgb_matters.train_state import (  # noqa: E402
    ResumableShuffleSampler,
    TrainState,
    load_checkpoint,
    save_checkpoint,
)

TOTAL = 130
DECAY_EVERY = 20
DECAY_AFTER = 10
SAVE_EVERY = 10
NUM_SAMPLES = 37  # not a multiple of the batch: epoch boundaries inside batches
BATCH = 4


def make_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))


def dataset():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(NUM_SAMPLES, 6, generator=gen)
    y = torch.randn(NUM_SAMPLES, 3, generator=gen)
    return x, y


def make_state(net):
    return TrainState(
        net,
        lr=4e-3,
        lr_decay=0.8,
        grad_clip=5.0,
        loss_fn=nn.MSELoss(),
        decay_every=DECAY_EVERY,
        decay_after=DECAY_AFTER,
    )


def run(state, stop_at, ckpt_path, record):
    """train.py's loop in miniature: batches from the resumable sampler."""
    x, y = dataset()
    sampler = iter(
        ResumableShuffleSampler(NUM_SAMPLES, seed=7, start_sample=state.num_iter * BATCH)
    )
    while state.num_iter < stop_at:
        idx = torch.tensor([next(sampler) for _ in range(BATCH)])
        it = state.num_iter
        state.step((x[idx],), y[idx])
        record[it] = (state.lr, idx.tolist())
        if state.num_iter % SAVE_EVERY == 0:
            save_checkpoint(state.state_dict(), ckpt_path)


def test_resume_reproduces_uninterrupted_run(tmp_path):
    ref = make_state(make_net())
    ref_record = {}
    run(ref, TOTAL, str(tmp_path / "ref.pth"), ref_record)

    # crash at 47 (last checkpoint 40), then two more crashes, one exactly on a
    # decay boundary (60) and one just after it (81 -> resumes at 80)
    ckpt = str(tmp_path / "latest.pth")
    got = {}
    first = make_state(make_net())
    run(first, 47, ckpt, got)
    for crash_at in (60, 81, TOTAL):
        state = make_state(make_net())
        state.load_state_dict(load_checkpoint(ckpt))
        run(state, crash_at, ckpt, got)

    lr_ref = [ref_record[i][0] for i in range(TOTAL)]
    lr_got = [got[i][0] for i in range(TOTAL)]
    assert lr_got == pytest.approx(lr_ref, rel=0, abs=0)
    assert [got[i][1] for i in range(TOTAL)] == [ref_record[i][1] for i in range(TOTAL)]
    for a, b in zip(ref.net.state_dict().values(), state.net.state_dict().values()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    ref_opt = ref.optimizer.state_dict()["state"]
    got_opt = state.optimizer.state_dict()["state"]
    assert ref_opt.keys() == got_opt.keys()
    for k in ref_opt:
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(ref_opt[k][name], got_opt[k][name], rtol=0, atol=0)


def test_lr_matches_upstream_schedule():
    """lr in effect at iteration i: base * decay ** #(multiples of 20k in (100, i])."""
    state = make_state(make_net())
    seen = {}
    x, y = dataset()
    while state.num_iter < 70:
        it = state.num_iter
        state.step((x[:BATCH],), y[:BATCH])
        seen[it] = state.lr
    assert seen[19] == pytest.approx(4e-3)
    assert seen[20] == pytest.approx(4e-3 * 0.8)
    assert seen[40] == pytest.approx(4e-3 * 0.8**2)
    assert seen[69] == pytest.approx(4e-3 * 0.8**3)


def test_sampler_resume_continues_the_same_order():
    full = ResumableShuffleSampler(NUM_SAMPLES, seed=3)
    it = iter(full)
    order = [next(it) for _ in range(5 * NUM_SAMPLES)]
    for start in (0, 1, NUM_SAMPLES - 1, NUM_SAMPLES, 2 * NUM_SAMPLES + 5):
        resumed = iter(ResumableShuffleSampler(NUM_SAMPLES, seed=3, start_sample=start))
        assert [next(resumed) for _ in range(NUM_SAMPLES)] == order[start : start + NUM_SAMPLES]
    # every epoch is a permutation
    assert sorted(order[:NUM_SAMPLES]) == list(range(NUM_SAMPLES))


def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    """A crash mid-save must leave the previous latest.pth loadable."""
    path = str(tmp_path / "latest.pth")
    save_checkpoint({"total_iter": 1}, path)

    def boom(*args, **kwargs):
        raise RuntimeError("killed mid-write")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(RuntimeError):
        save_checkpoint({"total_iter": 2}, path)
    monkeypatch.undo()
    assert load_checkpoint(path)["total_iter"] == 1
    assert os.listdir(tmp_path) == ["latest.pth"]


def test_net_only_checkpoint_resumes_on_the_schedule_lr():
    """An upstream/July net-only checkpoint has no optimizer: the lr must come
    from the schedule, not restart at the base lr."""
    state = make_state(make_net())
    state.load_state_dict({"total_iter": 47, "net": state.net_state_dict()})
    assert state.lr == pytest.approx(4e-3 * 0.8**2)  # decays at 20 and 40 applied
    state.load_state_dict({"total_iter": 40, "net": state.net_state_dict()})
    assert state.lr == pytest.approx(4e-3 * 0.8)  # 40's decay runs in step 40
