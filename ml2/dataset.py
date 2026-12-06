"""generate varied forests (sizes, densities, fires, shapes) and when each tree burns

python -m ml2.dataset
"""
import argparse
from pathlib import Path

import numpy as np

from cellab.engine import step
from ml.dataset import EMPTY, FIRE, TREE, load_forest_fire
from ml2 import config

NEVER = -1
SPLIT_NAMES = ("train", "val", "test")


# ---------- random forests ----------

def plain_trees(rng, size, density):
    """every cell is a tree with the same probability"""
    return rng.random(size) < density


def patchy_trees(rng, size, density):
    """groups of trees and clearings: random noise, blurred, keep the highest values"""
    noise = rng.random(size)
    for _ in range(rng.integers(1, 4)):
        p = np.pad(noise, 1, mode="edge")
        noise = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + p[1:-1, 1:-1]) / 5
    return noise > np.quantile(noise, 1 - density)


def trees_with_firebreaks(rng, size, density):
    """plain forest with 1-3 empty rows or columns"""
    trees = plain_trees(rng, size, density)
    for _ in range(rng.integers(1, 4)):
        if rng.random() < 0.5:
            trees[rng.integers(size[0]), :] = False
        else:
            trees[:, rng.integers(size[1])] = False
    return trees


def random_forest(rng, size):
    """random initial grid"""
    hard = rng.random() < config.HARD_SHARE
    density = rng.uniform(*(config.HARD_DENSITY_RANGE if hard else config.DENSITY_RANGE))
    kind = rng.choice([plain_trees, patchy_trees, trees_with_firebreaks], p=[0.6, 0.2, 0.2])
    grid = np.where(kind(rng, size, density), TREE, EMPTY).astype(np.int8)

    if rng.random() >= config.NO_FIRE_SHARE:
        # log scale: 1-3 fires are as frequent as 10-30 fires
        most = max(1.0, config.MAX_FIRE_SHARE * grid.size)
        k = round(np.exp(rng.uniform(0, np.log(most))))
        trees = np.flatnonzero(grid == TREE)
        grid.flat[rng.choice(trees, size=min(k, len(trees)), replace=False)] = FIRE
    return grid


# ---------- simulation ----------

def simulate_burn_steps(grid, automaton):
    """for each cell the step at which it is on FIRE (NEVER if it does not burn)"""
    burn_step = np.where(grid == FIRE, 0, NEVER).astype(np.int16)
    n = 0
    while True:
        new_grid = step(grid, automaton)
        if np.array_equal(new_grid, grid):
            return burn_step
        grid, n = new_grid, n + 1
        burn_step[grid == FIRE] = n  # a cell burns only once: it is EMPTY afterwards


def real_counts(grid, burn_step, n):
    """number of EMPTY, TREE and FIRE cells at step n, from the simulated burn steps"""
    fire = int((burn_step == n).sum())
    burned = int(((burn_step > 0) & (burn_step <= n)).sum())
    tree = int((grid == TREE).sum()) - burned
    return np.array([grid.size - tree - fire, tree, fire])


def check_burn_steps(grid, burn_step, automaton):
    """the counts must be the ones of the simulator at every step"""
    initial = grid
    for n in range(int(burn_step.max()) + 3):
        simulated = np.bincount(grid.ravel(), minlength=3)
        assert (real_counts(initial, burn_step, n) == simulated).all()
        grid = step(grid, automaton)


def generate(size, n_sims, seed):
    """n_sims random forests of one size: initial grids and burn steps"""
    automaton = load_forest_fire()
    grids = np.zeros((n_sims, *size), dtype=np.int8)
    burn_steps = np.zeros((n_sims, *size), dtype=np.int16)
    for i in range(n_sims):
        grids[i] = random_forest(np.random.default_rng([seed, *size, i]), size)
        burn_steps[i] = simulate_burn_steps(grids[i], automaton)
    for i in range(min(10, n_sims)):
        check_burn_steps(grids[i], burn_steps[i], automaton)
    return grids, burn_steps


# ---------- saving, loading ----------

def load_split(name):
    """{size: (grids, burn steps)} for "train", "val" or "test" """
    if not Path(config.DATASET_PATH).is_file():
        raise SystemExit(f"{config.DATASET_PATH} not found, run: python -m ml2.dataset")
    result = {}
    with np.load(config.DATASET_PATH) as file:
        for key in file.files:
            if not key.startswith("grids_"):
                continue
            size = tuple(int(n) for n in key[len("grids_"):].split("x"))
            grids, burn_steps = file[key], file[key.replace("grids_", "burn_")]
            a = int(config.SPLIT[0] * len(grids))
            b = a + int(config.SPLIT[1] * len(grids))
            part = {"train": slice(0, a), "val": slice(a, b), "test": slice(b, None)}[name]
            result[size] = grids[part].copy(), burn_steps[part].copy()
    return result


def main():
    parser = argparse.ArgumentParser(description="generate the varied Forest Fire dataset")
    parser.add_argument("--scale", type=float, default=1.0, help="0.1 = ten times fewer simulations")
    args = parser.parse_args()

    arrays = {}
    print("size        sims   fires (median, max)   last burn step (mean, max)")
    for size, n_sims in config.SIMS_PER_SIZE.items():
        grids, burn_steps = generate(size, int(n_sims * args.scale), config.SEED)
        name = f"{size[0]}x{size[1]}"
        arrays[f"grids_{name}"], arrays[f"burn_{name}"] = grids, burn_steps
        fires = (grids == FIRE).sum(axis=(1, 2))
        last = burn_steps.max(axis=(1, 2))
        print(f"{name:10}{len(grids):6}   {np.median(fires):6.0f} {fires.max():6}          "
              f"{last.mean():8.1f} {last.max():6}", flush=True)
    Path(config.DATASET_PATH).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.DATASET_PATH, **arrays)
    print(f"check ok: burn steps match the simulator\nsaved {config.DATASET_PATH}")


if __name__ == "__main__":
    main()
