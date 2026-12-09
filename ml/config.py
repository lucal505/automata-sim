"""all constants of the neural-network experiment (Deliverable 3)"""

AUTOMATON_PATH = "automata/forest_fire.json"
STATE_NAMES = ("EMPTY", "TREE", "FIRE")   # order of channels, outputs and count columns
N_STATES = 3

# dataset
GRID_SIZE = (20, 20)
N_SIMS = 10_000                 # number of simulations
DENSITY_RANGE = (0.3, 0.8)      # TREE density of the initial grid
FIRES_RANGE = (1, 3)            # number of initial FIRE cells (placed on TREE cells)
N_MAX = 100                     # max number of iterations per simulation
N_PER_SIM = 5                   # instances (random N values) taken from each simulation
SPLIT = (0.70, 0.15, 0.15)      # train / val / test, split BY SIMULATION
SEED = 42

# training
BATCH_SIZE = 64                 # number of instances the network sees each epoch before corrections
EPOCHS = 30
LR = 1e-3                       # learning rate - .001
CONV_CHANNELS = (16, 32, 32)
HIDDEN = 64                     # the size of the middle fully connected layer (33->64->3)

# files
DATASET_PATH = "data/forest_fire_dataset.npz"
DATASET_INFO_PATH = "data/forest_fire_dataset.json"
MODEL_PATH = "models/forest_net.pt"
HISTORY_PATH = "results/ml/history.json"
METRICS_PATH = "results/ml/metrics.json"
PLOTS_DIR = "results/ml/plots"
