"""train ForestNet 2 and keep the version with the lowest validation loss

python -m ml2.train
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml.dataset import TREE
from ml2 import config
from ml2.dataset import NEVER, load_split, real_counts
from ml2.model import (NEVER_CLASS, ForestNet2, burn_histogram, count_parameters, counts_at,
                       encode_grids, save_model)

IGNORE = -100   # cells that are not trees have nothing to predict


def to_classes(grids, burn_steps):
    """the right answer for each cell: the number of its time interval, or "never" """
    classes = np.searchsorted(config.LAST_STEPS, burn_steps)
    classes = np.minimum(classes, NEVER_CLASS - 1)
    classes[burn_steps == NEVER] = NEVER_CLASS
    classes[grids != TREE] = IGNORE
    return torch.from_numpy(classes).long()


def make_batches(split, rng=None):
    """list of (size, simulation numbers); a batch has grids of one size. Shuffled if rng is given"""
    batches = []
    for size, (grids, _) in split.items():
        per_batch = int(np.clip(config.CELLS_PER_BATCH // (size[0] * size[1]), 1, config.MAX_BATCH))
        order = np.arange(len(grids)) if rng is None else rng.permutation(len(grids))
        batches += [(size, order[i:i + per_batch]) for i in range(0, len(order), per_batch)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def turn_and_mirror(rng, *arrays):
    """the same random rotation / mirroring for all arrays: a turned forest burns the same way"""
    turns, mirror = rng.integers(4), rng.random() < 0.5
    arrays = [np.rot90(a, turns, axes=(1, 2)) for a in arrays]
    if mirror:
        arrays = [a[:, :, ::-1] for a in arrays]
    return [a.copy() for a in arrays]


def get_loss(model, grids, burn_steps):
    """how surprised the network is by the real burning times of the trees"""
    scores = model(encode_grids(grids))
    return F.cross_entropy(scores, to_classes(grids, burn_steps), ignore_index=IGNORE)


def validate(model, split):
    """mean loss over the sizes and, per size, the mean TREE error in % of the cells"""
    model.eval()
    losses = {size: [] for size in split}
    errors = {size: [] for size in split}
    rng = np.random.default_rng(config.SEED)
    with torch.no_grad():
        for size, ids in make_batches(split):
            grids, burn_steps = split[size][0][ids], split[size][1][ids]
            if not (grids == TREE).any():
                continue
            losses[size].append(get_loss(model, grids, burn_steps).item())
            for g, b, h in zip(grids, burn_steps, burn_histogram(model, grids)):
                n = int(rng.integers(0, 2 * max(b.max(), 1) + 1))
                error = abs(counts_at(h, g, n) - real_counts(g, b, n))[TREE]
                errors[size].append(100 * error / g.size)
    loss = float(np.mean([np.mean(values) for values in losses.values()]))
    return loss, {f"{s[0]}x{s[1]}": float(np.mean(e)) for s, e in errors.items()}


def train(epochs, channels, model_path, history_path):
    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    train_split, val_split = load_split("train"), load_split("val")

    model = ForestNet2(channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)
    per_epoch = len(make_batches(train_split))
    # the learning rate rises briefly, then slowly goes down to 0: big corrections first, fine ones last
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, config.LR, epochs * per_epoch,
                                                   pct_start=0.1)
    print(f"channels {list(channels)}, {count_parameters(model)} parameters, "
          f"{per_epoch} batches per epoch", flush=True)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)

    history, best, start = [], float("inf"), time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for size, ids in make_batches(train_split, rng):
            ids = np.sort(ids)
            grids, burn_steps = turn_and_mirror(rng, train_split[size][0][ids], train_split[size][1][ids])
            if (grids == TREE).any():
                loss = get_loss(model, grids, burn_steps)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no too big corrections
                optimizer.step()
                losses.append(loss.item())
            schedule.step()
        val_loss, val_error = validate(model, val_split)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_tree_error_percent": val_error})
        note = ""
        if val_loss < best:
            best, note = val_loss, "  <- best, saved"
            save_model(model, channels, model_path)
        print(f"epoch {epoch:3d}  train loss {np.mean(losses):.4f}  val loss {val_loss:.4f}  "
              f"val TREE error {np.mean(list(val_error.values())):.2f}% of cells  "
              f"{(time.time() - start) / 60:.0f} min{note}", flush=True)
        Path(history_path).write_text(json.dumps(
            {"channels": list(channels), "parameters": count_parameters(model),
             "best_val_loss": best, "epochs": history}, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="train ForestNet 2")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--channels", type=int, nargs="+", default=config.CHANNELS)
    parser.add_argument("--tag", default="", help="added to the output file names, for comparisons")
    args = parser.parse_args()
    train(args.epochs, args.channels, config.MODEL_PATH.replace(".pt", f"{args.tag}.pt"),
          f"{config.RESULTS_DIR}/history{args.tag}.json")


if __name__ == "__main__":
    main()
