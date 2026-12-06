"""generate the Forest Fire dataset and turn it into training instances

python -m ml.dataset --n-sims 10000
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cellab.engine import load_automaton, step
from ml import config

EMPTY, TREE, FIRE = range(config.N_STATES)
SPLIT_NAMES = ("train", "val", "test")


# ---------- generating simulations ----------

def load_forest_fire():
    """load the automaton and check that its states are in the order we use everywhere"""
    automaton = load_automaton(config.AUTOMATON_PATH)
    expected = {name: number for number, name in enumerate(config.STATE_NAMES)}
    if automaton["states"] != expected:
        raise ValueError(f"expected states {expected}, got {automaton['states']}")
    return automaton


def random_forest(rng, size):
    """random initial grid: trees with a random density, then 1-3 of them set on fire"""
    density = rng.uniform(*config.DENSITY_RANGE)
    grid = np.where(rng.random(size) < density, TREE, EMPTY).astype(np.int8)

    k = rng.integers(config.FIRES_RANGE[0], config.FIRES_RANGE[1] + 1)
    trees = np.flatnonzero(grid == TREE)
    burning = rng.choice(trees, size=min(k, len(trees)), replace=False)
    grid.flat[burning] = FIRE
    return grid, density, len(burning)


def count_states(grid):
    """number of EMPTY, TREE and FIRE cells in the grid"""
    return np.bincount(grid.ravel(), minlength=config.N_STATES)


def simulate_counts(grid, automaton, n_max):
    """simulate and return (counts for steps 0..n_max, first stable step, is it stable?)"""
    counts = np.zeros((n_max + 1, config.N_STATES), dtype=np.int16)
    counts[0] = count_states(grid)
    for n in range(1, n_max + 1):
        new_grid = step(grid, automaton)
        if np.array_equal(new_grid, grid):
            counts[n:] = counts[n - 1]  # nothing changes anymore
            return counts, n - 1, True
        grid = new_grid
        counts[n] = count_states(grid)
    return counts, n_max, False


def split_indices(n_sims):
    """shuffle the simulation numbers and cut them into train / val / test"""
    order = np.random.default_rng(config.SEED).permutation(n_sims)
    n_train = int(config.SPLIT[0] * n_sims)
    n_val = int(config.SPLIT[1] * n_sims)
    return {"train": order[:n_train],
            "val": order[n_train:n_train + n_val],
            "test": order[n_train + n_val:]}


def generate(n_sims, size=config.GRID_SIZE, first_seed=config.SEED):
    """run n_sims simulations, return a dictionary of arrays"""
    automaton = load_forest_fire()
    data = {
        "grids": np.zeros((n_sims, *size), dtype=np.int8),
        "counts": np.zeros((n_sims, config.N_MAX + 1, config.N_STATES), dtype=np.int16),
        "stable_step": np.zeros(n_sims, dtype=np.int16),
        "is_stable": np.zeros(n_sims, dtype=bool),
        "density": np.zeros(n_sims, dtype=np.float32),
        "n_fires": np.zeros(n_sims, dtype=np.int8),
        "seeds": first_seed + np.arange(n_sims, dtype=np.int64),
    }
    for i in range(n_sims):
        rng = np.random.default_rng(data["seeds"][i])
        grid, data["density"][i], data["n_fires"][i] = random_forest(rng, size)
        data["grids"][i] = grid
        data["counts"][i], data["stable_step"][i], data["is_stable"][i] = simulate_counts(
            grid, automaton, config.N_MAX)
    return data


# ---------- checks, saving, loading ----------

def check_data(data):
    """sanity checks: stop with an error if the dataset looks wrong"""
    counts, grids = data["counts"].astype(int), data["grids"]
    n_cells = grids[0].size
    assert (counts.sum(axis=2) == n_cells).all()
    print(f"check ok: the counts of every step sum to {n_cells} cells")

    initial = np.stack([(grids == s).sum(axis=(1, 2)) for s in range(config.N_STATES)], axis=1)
    assert (counts[:, 0] == initial).all()
    print("check ok: the counts of step 0 match the initial grids")

    change = np.diff(counts, axis=1)
    assert (change[:, :, TREE] <= 0).all() and (change[:, :, EMPTY] >= 0).all()
    print("check ok: TREE never increases, EMPTY never decreases")

    steps = np.arange(counts.shape[1])
    after_stable = (steps >= data["stable_step"][:, None]) & data["is_stable"][:, None]
    assert (counts[:, :, FIRE][after_stable] == 0).all()
    print("check ok: no FIRE after the stable step")


def check_split(split, n_sims):
    """every simulation must be in exactly one split"""
    together = np.concatenate([split[name] for name in SPLIT_NAMES])
    assert len(together) == n_sims and len(set(together.tolist())) == n_sims
    sizes = ", ".join(f"{name} {len(split[name])}" for name in SPLIT_NAMES)
    print(f"check ok: no simulation is in two splits ({sizes})")


def summarize(data, split):
    """config values and summary statistics, saved next to the dataset"""
    stable, final = data["stable_step"], data["counts"][:, -1]
    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "automaton": config.AUTOMATON_PATH, "n_sims": len(stable),
            "grid_size": list(data["grids"].shape[1:]), "density_range": config.DENSITY_RANGE,
            "fires_range": config.FIRES_RANGE, "n_max": config.N_MAX,
            "n_per_sim": config.N_PER_SIM, "split": config.SPLIT, "seed": config.SEED,
        },
        "split_sizes": {name: len(split[name]) for name in SPLIT_NAMES},
        "stable_step": {"mean": round(float(stable.mean()), 2),
                        "min": int(stable.min()), "max": int(stable.max())},
        "mean_final_count": {name: round(float(final[:, s].mean()), 2)
                             for s, name in enumerate(config.STATE_NAMES)},
        "percent_stable_before_n_max": round(100 * float(data["is_stable"].mean()), 2),
    }


def load_data():
    """load the saved dataset"""
    if not Path(config.DATASET_PATH).is_file():
        raise SystemExit(f"{config.DATASET_PATH} not found, run: python -m ml.dataset")
    with np.load(config.DATASET_PATH) as file:
        return {name: file[name] for name in file.files}


# ---------- instances for the network ----------

def encode_grid(grid):
    """grid of state numbers (H, W) -> one-hot tensor (3, H, W): one 0/1 layer per state"""
    grid = torch.as_tensor(np.asarray(grid))
    return F.one_hot(grid.long(), config.N_STATES).permute(2, 0, 1).float()


def encode_n(n):
    """N -> tensor with one number between 0 and 1"""
    return torch.tensor([n / config.N_MAX], dtype=torch.float32)


class ForestDataset(Dataset):
    """instances ((initial grid, N), fraction of cells in each state at step N)"""

    def __init__(self, data, split_name):
        self.grids = data["grids"]
        self.counts = data["counts"]
        sims = data[f"{split_name}_idx"]
        # N_PER_SIM random values of N per simulation, the same ones at every run
        rng = np.random.default_rng([config.SEED, SPLIT_NAMES.index(split_name)])
        self.sims = np.repeat(sims, config.N_PER_SIM)
        self.ns = rng.integers(0, config.N_MAX + 1, size=len(self.sims))

    def __len__(self):
        return len(self.sims)

    def __getitem__(self, i):
        sim, n = self.sims[i], self.ns[i]
        n_cells = self.grids[sim].size
        target = torch.tensor(self.counts[sim, n] / n_cells, dtype=torch.float32)
        return encode_grid(self.grids[sim]), encode_n(n), target


def main():
    parser = argparse.ArgumentParser(description="generate the Forest Fire dataset")
    parser.add_argument("--n-sims", type=int, default=config.N_SIMS)
    args = parser.parse_args()

    data = generate(args.n_sims)
    split = split_indices(args.n_sims)
    check_data(data)
    check_split(split, args.n_sims)

    Path(config.DATASET_PATH).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.DATASET_PATH, **data,
                        **{f"{name}_idx": split[name] for name in SPLIT_NAMES})
    info = json.dumps(summarize(data, split), indent=2)
    Path(config.DATASET_INFO_PATH).write_text(info + "\n", encoding="utf-8")
    print(info)
    print(f"saved {config.DATASET_PATH}")


if __name__ == "__main__":
    main()
