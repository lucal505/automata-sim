"""ForestNet 2's answer to question 4: "how many cells of type X exist after N iterations?" """
import numpy as np

from ml.config import STATE_NAMES
from ml2.model import burn_histogram, counts_at, load_model


def predict_counts(grid, n, model=None):
    """estimated counts at step n, as {"EMPTY": .., "TREE": .., "FIRE": ..}"""
    if model is None:
        model = load_model()
    histogram = burn_histogram(model, np.asarray(grid)[None])[0]
    _, tree, fire = counts_at(histogram, grid, n)
    tree, fire = round(tree), round(fire)
    if tree + fire > grid.size:   # both were rounded up
        tree -= 1
    return dict(zip(STATE_NAMES, (grid.size - tree - fire, tree, fire)))
