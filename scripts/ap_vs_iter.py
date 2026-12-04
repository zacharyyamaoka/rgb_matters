"""AP vs training iteration for a run, read from the grasp-bench ledger (and the
run's own training ledger for loss). Writes <run_dir>/ap_vs_iter.json, .md and
.png (matplotlib if importable).

    python3 scripts/ap_vs_iter.py <run_dir> [--ledger ~/.local/share/grasp_bench/out/ledger/runs.jsonl]

A ledger row belongs to the run when its train_summary checkpoint is one of the
run's rgbd_resnet_iter_<N>.pth snapshots (path match, archive copy included).
"""

import argparse
import json
import os
import re
from collections import defaultdict

LEDGER = os.path.expanduser("~/.local/share/grasp_bench/out/ledger/runs.jsonl")
ITER_RE = re.compile(r"rgbd_resnet_iter_(\d+)\.pth$")
# paper: Gou et al. ICRA 2021, Table I/II, trained+tested on RealSense, test_seen AP
PAPER_SEEN_RS = 27.98


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ledger", default=LEDGER)
    args = ap.parse_args()
    run_name = os.path.basename(os.path.normpath(args.run_dir))

    rows = defaultdict(dict)  # iter -> model -> row
    with open(args.ledger) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            ckpt = (r.get("train_summary") or {}).get("checkpoint") or ""
            m = ITER_RE.search(ckpt)
            if not m or run_name not in ckpt:
                continue
            if r.get("env") != "graspnet1b/seen/realsense":
                continue
            it = int(m.group(1))
            prev = rows[it].get(r["model"])
            if prev is None or r["started_at"] > prev["started_at"]:
                rows[it][r["model"]] = r

    loss = {}
    ledger = os.path.join(args.run_dir, "ledger.jsonl")
    if os.path.exists(ledger):
        for line in open(ledger):
            r = json.loads(line)
            if "loss_mean100" in r:  # eval rows (train.py eval_fixed_subset) carry no loss
                loss[r["iter"]] = r["loss_mean100"]  # last write wins (resumes rewrite)

    models = sorted({m for v in rows.values() for m in v})
    out = []
    for it in sorted(rows):
        entry = {"iter": it, "train_loss_mean100": loss.get(it)}
        for m in models:
            r = rows[it].get(m)
            if r:
                entry[m] = {"ap": r["ap"], "ci": [r["ap_ci_lo"], r["ap_ci_hi"]], "n": r["n"],
                            "run_id": r["run_id"]}
        out.append(entry)
    json.dump({"run": run_name, "paper_seen_rs_ap": PAPER_SEEN_RS, "rows": out},
              open(os.path.join(args.run_dir, "ap_vs_iter.json"), "w"), indent=1)

    lines = ["| iter | train loss (x1e-4) | " + " | ".join(models) + " |",
             "|---:|---:|" + "---:|" * len(models)]
    for e in out:
        cells = []
        for m in models:
            v = e.get(m)
            cells.append(f"{v['ap']:.1f} [{v['ci'][0]:.1f}-{v['ci'][1]:.1f}] n={v['n']}" if v else "-")
        lv = e["train_loss_mean100"]
        lines.append(f"| {e['iter']} | {lv * 1e4:.2f} | " if lv else f"| {e['iter']} | - | ")
        lines[-1] += " | ".join(cells) + " |"
    md = "\n".join(lines) + f"\n\nPaper (RealSense-trained, test_seen RealSense): {PAPER_SEEN_RS} AP\n"
    open(os.path.join(args.run_dir, "ap_vs_iter.md"), "w").write(md)
    print(md)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in models:
        pts = [(e["iter"], e[m]) for e in out if m in e]
        if not pts:
            continue
        xs = [p[0] / 1000 for p in pts]
        ys = [p[1]["ap"] for p in pts]
        lo = [p[1]["ap"] - p[1]["ci"][0] for p in pts]
        hi = [p[1]["ci"][1] - p[1]["ap"] for p in pts]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=m.replace("M4.rgb_matters.", ""))
    ax.axhline(PAPER_SEEN_RS, ls="--", c="gray", label=f"paper {PAPER_SEEN_RS}")
    ax.set_xlabel("iteration (k)")
    ax.set_ylabel("AP, test_seen RealSense (grasp-bench ts30x8)")
    ax.set_title(run_name)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.run_dir, "ap_vs_iter.png"), dpi=120)


if __name__ == "__main__":
    main()
