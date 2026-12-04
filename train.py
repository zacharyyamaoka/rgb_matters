__author__ = "Minghao Gou"
__version__ = "1.0"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_

from rgb_matters.data import GraspNetDataset
from rgb_matters.net.acc import Acc_v2
from rgb_matters.net.rgb_normal_net import RGBNormalNet
from rgb_matters.constant import GRASPNET_ROOT, LABEL_DIR
from rgb_matters.net.eval import eval_once
from rgb_matters.train_state import (
    ResumableShuffleSampler,
    TrainState,
    load_checkpoint,
    save_checkpoint,
)

import json
import time
import argparse
import os
import yaml


def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")


parser = argparse.ArgumentParser()
parser.add_argument("--cfg", default="v2.yaml", help="Yaml config file name")
parser.add_argument(
    "--cuda", default=True, type=str2bool, help="Use CUDA to train model"
)
parser.add_argument(
    "--num_workers", default=12, type=int, help="Number of workers used in data loading"
)
parser.add_argument(
    "--dataset_root", default=GRASPNET_ROOT, help="Dataset root directory path"
)
parser.add_argument("--save_folder", default="weights", help="Folder to save models")
parser.add_argument(
    "--kinect_label_root", default=LABEL_DIR, help="Root folder of kinect labels"
)
parser.add_argument(
    "--realsense_label_root",
    default=LABEL_DIR,
    help="Root folder of realsense labels",
)
parser.add_argument(
    "--resume",
    default=None,
    type=str,
    help="Checkpoint to resume from: a path (relative paths are under "
    "--save_folder), or 'auto' = <run_dir>/latest.pth if it exists",
)
parser.add_argument(
    "--run_dir",
    default=None,
    type=str,
    help="fixed output folder for checkpoints, tensorboard and ledger.jsonl "
    "(default: upstream's <save_folder>/<cfg>_<time> per launch)",
)
parser.add_argument(
    "--tb_log_dir", default="tb_log", help="Folder to save tensorboard logs"
)
parser.add_argument(
    "--basenet_type", default="resnet", help="Type of base network to use"
)
parser.add_argument(
    "--local_rank", default=0, type=int, help="node rank for distributed training"
)
parser.add_argument(
    "--max_iter",
    default=0,
    type=int,
    help="hard cap on total iterations (0 = start_iter + config iters); "
    "lets a resume-on-crash wrapper stop at the intended total",
)

args = parser.parse_args()
if not args.cuda:
    raise ValueError("\033[031mCUDA must be used now\033[0m")

with open(os.path.join("config", args.cfg)) as yaml_file:
    train_config = yaml.load(yaml_file.read(), Loader=yaml.FullLoader)
if args.local_rank == 0:
    print("\033[034mconfig:{}\033[0m".format(train_config))

batch_size = train_config["batch_size"]
eval_batch_size = train_config["eval_batch_size"]
eval_test_batch_num = train_config["eval_train_batch_num"]
eval_train_batch_num = train_config["eval_train_batch_num"]
train_camera = train_config["train_camera"]
test_camera = train_config["test_camera"]
num_layers = train_config["num_layers"]
lr = float(train_config["lr"])
iters = train_config["iters"]
use_normal = train_config["use_normal"]
normal_only = train_config["normal_only"]
lr_decay = train_config["lr_decay"]
grad_clip = train_config["grad_clip"]

grayscale = train_config["augmentation"]["grayscale"]
colorjitter_scale = train_config["augmentation"]["colorjitter_scale"]
random_crop = train_config["augmentation"]["random_crop"]
pos_weight = train_config["loss"]["pos"]
neg_weight = train_config["loss"]["neg"]
test_split = train_config["split"]["test_split"]
train_split = train_config["split"]["train_split"]
# fork-only optional keys (absent from upstream configs = upstream behaviour)
train_scene_ids = train_config["split"].get("train_scene_ids", [])
test_scene_ids = train_config["split"].get("test_scene_ids", [])
cache_dir = train_config.get("cache_dir")
seed = int(train_config.get("seed", 0))
save_latest_every = int(train_config.get("save_latest_every", 100))
save_iter_every = int(train_config.get("save_iter_every", 4000))
keep_iter_every = int(train_config.get("keep_iter_every", 0))
# paper recipe (RGB Matters sec. V): lr / 10 every 20k batches; upstream's
# configs use lr_decay 0.8 at the same 20k cadence. A rung compresses it.
decay_every = int(train_config.get("decay_every", 20000))
# WHY eval_fixed_subset: upstream's monitor evals draw 80 random test frames
# (noisy) and the first 80 train frames (= scene 0 only, augmented). A fixed,
# evenly spaced, un-augmented subset makes the val/train curves comparable
# across evals and runs (checkpoint selection reads them from ledger.jsonl).
eval_fixed_subset = bool(train_config.get("eval_fixed_subset", False))
torch.manual_seed(seed)

if args.local_rank == 0:
    print("\033[034mtraining args:{}\033[0m".format(args))
if torch.cuda.device_count() > 1:
    dist.init_process_group(backend="nccl")
torch.cuda.set_device(args.local_rank)

if train_camera == "realsense":
    train_label_root = args.realsense_label_root
elif train_camera == "kinect":
    train_label_root = args.kinect_label_root
else:
    raise ValueError('camera must be "realsense" or "kinect"')

if test_camera == "realsense":
    test_label_root = args.realsense_label_root
elif test_camera == "kinect":
    test_label_root = args.kinect_label_root
else:
    raise ValueError('camera must be "realsense" or "kinect"')

net = RGBNormalNet(
    num_layers=num_layers, use_normal=use_normal, normal_only=normal_only
)
net.train()

if args.cuda:
    net = net.cuda()

# config loss.pos/neg weights were parsed but never used upstream
# (rgb_matters_Loss is commented out); pos=neg=1 keeps released behavior.
mse = nn.MSELoss().cuda()


def criterion(prob_map, label):
    if pos_weight != 1.0 or neg_weight != 1.0:
        w = neg_weight + (pos_weight - neg_weight) * label
        return (w * (prob_map - label) ** 2).mean()
    return mse(prob_map, label)


train_state = TrainState(
    net,
    lr=lr,
    lr_decay=lr_decay,
    grad_clip=grad_clip,
    loss_fn=criterion,
    decay_every=decay_every,
)

if args.run_dir is not None:
    weights_folder = args.run_dir
    tb_dir = os.path.join(args.run_dir, "tb")
else:
    time_str = time.ctime().replace(":", "-").replace(" ", "-")
    weights_folder = os.path.join(
        args.save_folder, f'{args.cfg.replace(".yaml","")}_{time_str}'
    )
    tb_dir = args.tb_log_dir + "_" + time_str
os.makedirs(weights_folder, exist_ok=True)

resume_path = args.resume
if resume_path == "auto":
    candidate = os.path.join(weights_folder, "latest.pth")
    resume_path = candidate if os.path.exists(candidate) else None
elif resume_path is not None and not os.path.isabs(resume_path):
    resume_path = os.path.join(args.save_folder, resume_path)
if resume_path is not None:
    # net + optimizer + lr + iteration (TrainState.load_state_dict); an old
    # net-only checkpoint resumes on the schedule's lr with a fresh Adam
    train_state.load_state_dict(load_checkpoint(resume_path, map_location="cuda"))
    print(
        f"\033[034mresumed {resume_path} at iter {train_state.num_iter}, "
        f"lr {train_state.lr}\033[0m"
    )
# fork-only init_weights: start a NEW run (iteration 0, fresh Adam) from another
# model's net weights, e.g. the authors' released Kinect model for a RealSense
# fine-tune. Ignored once the run has its own latest.pth (a resume wins).
init_weights = train_config.get("init_weights")
if resume_path is None and init_weights:
    net_only = load_checkpoint(init_weights, map_location="cuda")["net"]
    # strict=False only for the released models' unused normal_net/post_conv
    # (an RGB-only net never builds them); every RGB-only key must load
    missing, unexpected = (net.module if hasattr(net, "module") else net).load_state_dict(
        net_only, strict=False
    )
    assert not missing, missing
    assert all(k.startswith(("normal_net.", "post_conv.")) for k in unexpected), unexpected
    print(f"\033[034minitialised net from {init_weights}\033[0m")
start_iter = train_state.num_iter

if torch.cuda.device_count() > 1:
    if args.local_rank == 0:
        print("## Using Multi GPU, Number: {} ##".format(torch.cuda.device_count()))
    net = torch.nn.parallel.DistributedDataParallel(
        net, device_ids=[args.local_rank], find_unused_parameters=True
    )
    train_state.net = net  # step through the DDP wrapper so gradients sync

graspnet_test = GraspNetDataset(
    graspnet_root=args.dataset_root,
    label_root=test_label_root,
    use_normal=use_normal,
    camera=test_camera,
    split=test_split,
    grayscale=grayscale,
    colorjitter_scale=0,
    random_crop=0,
    scene_ids=test_scene_ids,
    cache_dir=cache_dir,
)

graspnet_train = GraspNetDataset(
    graspnet_root=args.dataset_root,
    label_root=train_label_root,
    use_normal=use_normal,
    camera=train_camera,
    split=train_split,
    grayscale=grayscale,
    colorjitter_scale=colorjitter_scale,
    random_crop=random_crop,
    scene_ids=train_scene_ids,
    cache_dir=cache_dir,
)
# fork-only extra_train_cameras: also train on the same scenes seen by other
# cameras (frames from <cache_dir>/<camera>/), e.g. Kinect + RealSense. The
# monitor evals stay on train_camera / test_camera.
extra_train_cameras = list(train_config.get("extra_train_cameras", []))
if extra_train_cameras:
    graspnet_train = torch.utils.data.ConcatDataset(
        [graspnet_train]
        + [
            GraspNetDataset(
                graspnet_root=args.dataset_root,
                label_root=train_label_root,
                use_normal=use_normal,
                camera=cam,
                split=train_split,
                grayscale=grayscale,
                colorjitter_scale=colorjitter_scale,
                random_crop=random_crop,
                scene_ids=train_scene_ids,
                cache_dir=cache_dir,
            )
            for cam in extra_train_cameras
        ]
    )
    print(f"\033[034mtraining cameras: {[train_camera] + extra_train_cameras}, "
          f"{len(graspnet_train)} frames\033[0m")
if torch.cuda.device_count() > 1:
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=graspnet_train, shuffle=False
    )
    eval_test_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=graspnet_test, shuffle=True
    )
    eval_train_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=graspnet_train, shuffle=True
    )
if args.local_rank == 0:
    print("\033[034mdataset loaded\033[0m")
graspnet_train_eval = graspnet_train
if eval_fixed_subset:
    graspnet_train_eval = GraspNetDataset(
        graspnet_root=args.dataset_root,
        label_root=train_label_root,
        use_normal=use_normal,
        camera=train_camera,
        split=train_split,
        grayscale=grayscale,
        colorjitter_scale=0,
        random_crop=0,
        scene_ids=train_scene_ids,
        cache_dir=cache_dir,
    )


def _fixed_subset(dataset, count):
    step = max(1, len(dataset) // count)
    return torch.utils.data.Subset(dataset, list(range(0, len(dataset), step))[:count])


if torch.cuda.device_count() == 1:
    # persistent_workers: eval loaders are re-iterated every 400 iters; without
    # it every eval respawns worker processes (~100s of spawn cycles per run),
    # which is where the 2026-07-10 deadlock hung the whole training
    eval_test_dataloader = DataLoader(
        _fixed_subset(graspnet_test, eval_test_batch_num)
        if eval_fixed_subset
        else graspnet_test,
        shuffle=not eval_fixed_subset,
        batch_size=eval_batch_size,
        num_workers=2,  # eval loaders may read /archive (HDD shared with the arm)
        persistent_workers=True,
    )
    eval_train_dataloader = DataLoader(
        _fixed_subset(graspnet_train_eval, eval_train_batch_num)
        if eval_fixed_subset
        else graspnet_train,
        shuffle=False,
        batch_size=eval_batch_size,
        num_workers=2,  # eval loaders may read /archive (HDD shared with the arm)
        persistent_workers=True,
    )
    # WHY a resumable sampler instead of shuffle=True: a resume continues the
    # exact sample order of the uninterrupted run (one endless stream of
    # seeded per-epoch permutations, started at num_iter * batch_size)
    dataloader = DataLoader(
        graspnet_train,
        sampler=ResumableShuffleSampler(
            len(graspnet_train), seed=seed, start_sample=start_iter * batch_size
        ),
        batch_size=batch_size,
        num_workers=args.num_workers,
        persistent_workers=True,
        pin_memory=True,
    )
elif torch.cuda.device_count() > 1:
    eval_test_dataloader = DataLoader(
        graspnet_test,
        batch_size=eval_batch_size,
        sampler=eval_test_sampler,
        num_workers=args.num_workers,
    )
    eval_train_dataloader = DataLoader(
        graspnet_train,
        batch_size=eval_batch_size,
        sampler=eval_train_sampler,
        num_workers=args.num_workers,
    )
    dataloader = DataLoader(
        graspnet_train,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
    )
else:
    raise ValueError("CPU Training is not supported")

if args.local_rank == 0:
    print("\033[034mdataloader loaded\033[0m")

cal_accuracy_0_5 = Acc_v2(thresh=0.5)
cal_accuracy_0_5 = cal_accuracy_0_5.cuda()

cal_accuracy_0_8 = Acc_v2(thresh=0.8)
cal_accuracy_0_8 = cal_accuracy_0_8.cuda()

if args.local_rank == 0:
    writer = SummaryWriter(tb_dir)
    ledger = open(os.path.join(weights_folder, "ledger.jsonl"), "a")
else:
    writer = None

# WHY `iters` is the run total when --run_dir is set: upstream adds iters to
# the resumed iteration, so every crash-resume extended the run (July: 123,200)
end_iter = iters if args.run_dir is not None else start_iter + iters
if args.max_iter > 0:
    end_iter = min(end_iter, args.max_iter)


def save_iter_checkpoint(num_iter):
    """Net-only snapshot (upstream's format); prune non-kept older ones."""
    path = os.path.join(
        weights_folder, "rgbd_{}_iter_{}.pth".format(args.basenet_type, num_iter)
    )
    save_checkpoint(
        {"total_iter": num_iter, "net": train_state.net_state_dict()}, path
    )
    if keep_iter_every > 0:
        for name in os.listdir(weights_folder):
            prefix = "rgbd_{}_iter_".format(args.basenet_type)
            if name.startswith(prefix) and name.endswith(".pth"):
                it = int(name[len(prefix) : -4])
                if it < num_iter and it % keep_iter_every != 0:
                    os.remove(os.path.join(weights_folder, name))


# the monitor-eval bests survive a resume (else best_0_8_test.pth is overwritten
# by the first eval after every relaunch)
best_test_precision_0_8 = train_state.extra.get("best_test_precision_0_8", 0.0)
best_test_precision_0_5 = train_state.extra.get("best_test_precision_0_5", 0.0)
best_train_precision_0_8 = train_state.extra.get("best_train_precision_0_8", 0.0)
best_train_precision_0_5 = train_state.extra.get("best_train_precision_0_5", 0.0)

loss_window = []
t_last, iter_last = time.time(), start_iter
data_iter = iter(dataloader)
while train_state.num_iter < end_iter:
    num_iter = train_state.num_iter
    if num_iter % 400 == 0 and not num_iter == 0:
        test_stats, train_stats = {}, {}
        best_test_precision_0_5, best_test_precision_0_8 = eval_once(
            writer,
            args,
            weights_folder,
            num_iter,
            net,
            eval_test_dataloader,
            best_test_precision_0_5,
            best_test_precision_0_8,
            "test",
            cal_accuracy_0_5,
            cal_accuracy_0_8,
            total_batch_num=eval_test_batch_num,
            stats=test_stats,
        )
        best_train_precision_0_5, best_train_precision_0_8 = eval_once(
            writer,
            args,
            weights_folder,
            num_iter,
            net,
            eval_train_dataloader,
            best_train_precision_0_5,
            best_train_precision_0_8,
            "train",
            cal_accuracy_0_5,
            cal_accuracy_0_8,
            total_batch_num=eval_train_batch_num,
            stats=train_stats,
        )
        if args.local_rank == 0:
            for split_name, st in (("test", test_stats), ("train", train_stats)):
                ledger.write(
                    json.dumps({"eval": split_name, "iter": num_iter, **st}) + "\n"
                )
            ledger.flush()
        train_state.extra.update(
            best_test_precision_0_8=float(best_test_precision_0_8),
            best_test_precision_0_5=float(best_test_precision_0_5),
            best_train_precision_0_8=float(best_train_precision_0_8),
            best_train_precision_0_5=float(best_train_precision_0_5),
        )

    # load data
    rgb, _, label, normal = next(data_iter)
    rgb = rgb.cuda(non_blocking=True)
    normal = normal.cuda(non_blocking=True)
    label = label.cuda(non_blocking=True).float()

    # maybe_decay (upstream: lr *= lr_decay and a fresh Adam every 20000
    # iterations) + forward/backward/clip/step, then num_iter += 1
    loss = train_state.step((rgb, normal), label).item()
    loss_window.append(loss)

    if num_iter % 10 == 0:
        if args.local_rank == 0:
            print(f"iter:{num_iter}, lr:{train_state.lr:.3g}, loss:{loss}", flush=True)
            writer.add_scalar("loss_train/loss", loss, num_iter)
            writer.add_scalar("loss_train/lr", train_state.lr, num_iter)

    num_iter = train_state.num_iter
    if args.local_rank == 0:
        if num_iter % 100 == 0:
            now = time.time()
            ledger.write(
                json.dumps(
                    {
                        "iter": num_iter,
                        "loss_mean100": sum(loss_window) / len(loss_window),
                        "lr": train_state.lr,
                        "it_per_s": (num_iter - iter_last) / (now - t_last),
                        "time": now,
                    }
                )
                + "\n"
            )
            ledger.flush()
            loss_window, t_last, iter_last = [], now, num_iter
        if num_iter % save_latest_every == 0 or num_iter == end_iter:
            # net + optimizer + lr + iteration, written atomically
            save_checkpoint(
                train_state.state_dict(), os.path.join(weights_folder, "latest.pth")
            )
        if num_iter % save_iter_every == 0 or num_iter == end_iter:
            save_iter_checkpoint(num_iter)

num_iter = train_state.num_iter

eval_once(
    writer,
    args,
    weights_folder,
    num_iter,
    net,
    eval_test_dataloader,
    best_test_precision_0_5,
    best_test_precision_0_8,
    "test",
    cal_accuracy_0_5,
    cal_accuracy_0_8,
    total_batch_num=50,
)
eval_once(
    writer,
    args,
    weights_folder,
    num_iter,
    net,
    eval_train_dataloader,
    best_train_precision_0_5,
    best_train_precision_0_8,
    "train",
    cal_accuracy_0_5,
    cal_accuracy_0_8,
    total_batch_num=50,
)
