"""answer question 4: "how many cells of type X exist after N iterations?" """
import numpy as np
import torch

from cellab.engine import step
from ml import config
from ml.dataset import EMPTY, TREE, count_states, encode_grid, encode_n, load_forest_fire
from ml.model import load_model


def predict_counts(grid, n, model=None):
    """ForestNet's estimate of the counts at step n, as {"EMPTY": .., "TREE": .., "FIRE": ..}"""
    if model is None:
        model = load_model()
    # the network was trained on N = 0..N_MAX only. In all our simulations the fire is out
    # before N_MAX and the counts stay constant, so for a larger N we ask for N_MAX
    n = min(n, config.N_MAX)
    with torch.no_grad():
        fractions = model(encode_grid(grid).unsqueeze(0), encode_n(n).unsqueeze(0))[0]

    # round so that the three counts sum exactly to the number of cells
    total = grid.size
    empty = round(fractions[EMPTY].item() * total)
    tree = round(fractions[TREE].item() * total)
    fire = total - empty - tree
    if fire < 0:  # both were rounded up: take the extra cell from the larger one
        if empty > tree:
            empty += fire
        else:
            tree += fire
        fire = 0
    return dict(zip(config.STATE_NAMES, (empty, tree, fire)))


def simulate_exact(grid, automaton, n):
    """the exact counts at step n"""
    for _ in range(n):
        new_grid = step(grid, automaton)
        if np.array_equal(new_grid, grid):
            break  # nothing changes anymore
        grid = new_grid
    return dict(zip(config.STATE_NAMES, count_states(grid).tolist()))


def answer_question4(grid, automaton, n, state=None, exact_limit=config.N_MAX):
    """small n: exact simulation; large n: ForestNet

    returns {"method": ..., "answer": all counts, or only the count of `state`}
    """
    if automaton != load_forest_fire():
        raise ValueError("ForestNet was trained only on the Forest Fire automaton")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if state is not None and state not in config.STATE_NAMES:
        raise ValueError(f"unknown state {state!r} (known: {', '.join(config.STATE_NAMES)})")

    if n <= exact_limit:
        method, counts = "simulation", simulate_exact(grid, automaton, n)
    else:
        method, counts = "neural_network", predict_counts(grid, n)
    return {"method": method, "answer": counts if state is None else counts[state]}
