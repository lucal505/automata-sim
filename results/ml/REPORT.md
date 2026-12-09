# Deliverable 3: predicting cell counts with a neural network

> This is the report of the **first** network. A much better second version is described in
> [ml2/REPORT.md](../ml2/REPORT.md).

## Goal
Question 4: *"How many cells of type X exist after N iterations?"* for the **Forest Fire** automaton.
Given the initial grid and N, a neural network (ForestNet) predicts how many EMPTY, TREE and FIRE
cells exist at step N, without simulating. We compare it with two simple baselines.

## How to run
To ask the trained network about a forest (no training needed; uses the second version):
```
python predict.py experiments/forest_fire_nn.json
```
To recreate everything from zero:

Run from the project folder. The first line installs the small CPU version of PyTorch:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m ml.dataset --n-sims 10000
python -m ml.train
python -m ml.evaluate
```
| Where | What |
|---|---|
| `data/` | the dataset (not in git, `python -m ml.dataset` recreates it) |
| `models/forest_net.pt` | the trained network |
| `results/ml/metrics.json`, `results/ml/history.json` | test results, loss per epoch |
| `results/ml/plots/` | the plots below |

## Dataset
- 10,000 simulations on 20×20 grids, made with the Deliverable 2 simulator (`automata/forest_fire.json`).
- Each initial grid has a random tree density (0.3 to 0.8) and 1 to 3 burning trees.
- We store the initial grid and the count of each state at steps 0 to 100. Every simulation
  stabilized: after 17.85 steps on average, 75 at most.
- Split **by simulation**, so a grid is never in two splits: 7,000 train / 1,500 validation / 1,500 test.
- Each simulation gives 5 instances with random N: 35,000 / 7,500 / 7,500 instances.

## Model
| Step | What it does |
|---|---|
| Input | 3 layers of 0/1 (EMPTY, TREE, FIRE), plus N / 100 |
| 3 convolutions 3×3 (16, 32, 32 channels) + ReLU | find local patterns in the grid |
| Global average pooling | how present each pattern is in the whole grid; works for any grid size |
| Fully connected (33 → 64 → 3) | combines the patterns with N |
| Softmax | every cell is in exactly one state, so the 3 fractions must sum to 1 |

The network has 16,707 parameters. Training: MSE loss on the fractions, Adam (learning rate 0.001),
batches of 64, 30 epochs, seed 42. We keep the epoch with the lowest validation loss (epoch 29).

## Results (test split)
Baselines: **mean** always predicts the average of the training targets; **linear** is
`a·density + b·N + c` for each state.

Each cell is **MAE in cells / R²**. MAE = average error (lower is better); R² = 1 is perfect, 0 is
as good as predicting the average.

| Method | EMPTY | TREE | FIRE | FIRE, still burning | Overall MAE |
|---|---|---|---|---|---|
| mean | 58.00 / 0.000 | 57.75 / 0.000 | 2.01 / 0.000 | 5.62 / -1.001 | 39.25 |
| linear | 47.94 / 0.284 | 47.35 / 0.287 | 1.57 / 0.333 | 4.04 / -0.154 | 32.29 |
| **ForestNet** | **14.92 / 0.864** | **14.87 / 0.860** | **1.14 / 0.577** | **3.57 / 0.203** | **10.31** |

"Still burning" = only the 1,370 of 7,500 instances where the fire is not out yet at step N. In all
the others FIRE is 0, which makes the normal FIRE error look small.

![predicted vs real](plots/pred_vs_real.png)
![error by density](plots/error_vs_density.png)
![counts over time](plots/counts_over_time.png)
![training curves](plots/training_curves.png)

## Interpretation
- ForestNet's overall error is about a third of the linear baseline's: 10.31 cells out of 400 instead
  of 32.29.
- Its error is largest for densities around 0.6, near the percolation threshold (≈ 0.59). There, one
  missing tree can decide if the fire crosses the whole forest. A likely reason: the 3 convolutions
  only see 7×7 windows, so the network cannot follow a long path of trees.
- FIRE is the weakest answer: while the fire burns, R² is only 0.203. The network learns the general
  trend of the fire, but not its ups and downs.
- The training loss ends well below the validation loss, so the network overfits somewhat.

**Bonus, 30×30 grids** (500 new simulations, no retraining): the error is 4.23% of the cells for EMPTY,
4.18% for TREE and 0.24% for FIRE, with R² of 0.853, 0.853 and 0.502. So the network also works on a
grid size it never saw.

## Use in the application
`python predict.py experiments/forest_fire_nn.json --model ml` shows ForestNet's guess next to the
exact answer of the simulator. Forest Fire always stabilizes, so for this automaton an exact simulation stays cheap for any N: it can
stop when the grid no longer changes. The network is a demonstration of the method here, and its
answers are estimates. For N > 100 we ask it for N = 100, the largest value it was trained on.
