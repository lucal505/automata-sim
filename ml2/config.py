"""all constants of the improved network (ForestNet 2)"""

SEED = 42

# dataset: (rows, columns) -> number of simulations
SIMS_PER_SIZE = {
    (6, 6): 6000, (10, 10): 6000, (15, 15): 6000, (10, 25): 6000, (20, 20): 8000,
    (30, 30): 6000, (25, 50): 4000, (40, 40): 4000, (50, 50): 4000, (70, 70): 2500,
    (100, 100): 2000,
}
DENSITY_RANGE = (0.1, 1.0)        # fraction of TREE cells in the initial grid
HARD_DENSITY_RANGE = (0.5, 0.7)   # around the percolation threshold, the hardest forests
HARD_SHARE = 0.4                  # this part of the forests has a hard density
MAX_FIRE_SHARE = 0.3              # from 1 fire up to this part of the grid
NO_FIRE_SHARE = 0.03              # a few forests have no fire at all
SPLIT = (0.8, 0.1, 0.1)           # train / val / test, split BY SIMULATION

# the network guesses for each tree in which of these time intervals it catches fire, or never:
# step 1, 2, ..., 32, then intervals of 4, 16 and 64 steps. Each number is an interval's last step
LAST_STEPS = [*range(1, 33), *range(36, 97, 4), *range(112, 353, 16), *range(416, 801, 64)]

# training
CHANNELS = (32, 48, 64, 96, 128)  # one number per zoom level
EPOCHS = 40
LR = 2e-3
CELLS_PER_BATCH = 40_000          # large grids: fewer grids per batch
MAX_BATCH = 128

# files
DATASET_PATH = "data/forest_fire_dataset_v2.npz"
MODEL_PATH = "models/forest_net_v2.pt"
RESULTS_DIR = "results/ml2"
