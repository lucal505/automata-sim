# ForestNet 2: the improved network

The first network (`ml/`, see [the first report](../ml/REPORT.md)) only worked on 20×20 forests with 1-3
fires. This second version (`ml2/`) answers the same question, "how many cells of type X exist after
N iterations?", for many sizes, numbers of fires and values of N.

## How to run
```
python predict.py experiments/forest_fire_nn.json     (ask the trained network)

python -m ml2.dataset                                 (recreate everything: 1 minute)
python -m ml2.train                                   (1 hour 40 minutes on a laptop CPU)
python -m ml2.evaluate                                (1 minute)
```

## What was wrong and what changed
| | ForestNet 1 | ForestNet 2 |
|---|---|---|
| **Guesses** | 3 totals, for one N | for each tree, when it catches fire (or never) |
| **Sees** | 7×7 windows, then averages them: the positions are lost | a wide area around each cell (U-Net: zooms out, then back in) |
| **Large N** | trained up to N = 100 | any N: count the trees that burn before step N |
| **Forests** | 10,000, all 20×20 | 54,500 in 11 sizes, from 6×6 to 100×100 |
| **Fires** | 1-3 | from none to 30% of the cells |
| **Parameters** | 16,707 | 1,465,320 |

The network looks at the forest **once** and does not simulate step by step. It learned only from the
generations of our simulator.

**Training:** 80% of the forests to learn, 10% to choose the best version, 10% for the final test. Loss:
cross-entropy (each tree belongs to one class: burns in time interval 1, 2, 3, ... or never). 40 epochs;
we keep the best one (epoch 38). We first compared three designs for 4 epochs each, on validation
forests only; the one with three convolutions per level was the best.

## Results
**Same test for both networks** (the test forests of the first version: 20×20, 1-3 fires, 7,500 questions).
Each cell is the average error in % of the cells / R²:

| | EMPTY | TREE | FIRE | FIRE, still burning |
|---|---|---|---|---|
| ForestNet 1 | 3.73 / 0.864 | 3.72 / 0.860 | 0.28 / 0.577 | 0.89 / 0.203 |
| **ForestNet 2** | **0.04 / 1.000** | **0.04 / 1.000** | **0.01 / 0.995** | **0.07 / 0.989** |

On TREE this means 0.18 cells out of 400, instead of 14.87.

**All sizes and numbers of fires** (16,350 questions): ForestNet 2 has a TREE error of 0.02%, a linear
regression 12.73%. ForestNet 1 has 22.85%, but it was never trained on such forests.

![by size](plots/error_by_size.png)
![by number of fires](plots/error_by_fires.png)
![predicted vs real](plots/pred_vs_real.png)
![counts over time](plots/counts_over_time.png)
![by density](plots/error_vs_density.png)
![training](plots/training_curves.png)

## Limits
- **Large forests with a single fire.** The fire follows long paths, and one missing tree can stop it.
  For 1 fire and 55-65% trees, the average TREE error is:

| Size | 20×20 | 50×50 | 100×100 | 150×150 | 200×200 |
|---|---|---|---|---|---|
| ForestNet 2 | 0.09% | 0.39% | 1.20% | 4.74% | 5.98% |

  The network was trained up to 100×100, so the last two sizes are new to it.

![hard forests](plots/error_hard_forests.png)

- **Mazes.** If the trees form one long winding corridor, the network is wrong: it thinks that the fire
  stops too early. It never saw such forests.
- **Speed.** The network is **slower** than our simulator for these sizes: 2.1 ms instead of 0.4 ms for
  20×20, and 7.4 ms instead of 1.6 ms for 100×100. Forest Fire burns out quickly, so simulating it is
  cheap. The experiment shows that a network can learn how fire spreads just from examples; it does not
  replace the simulator.
- **Only Forest Fire.** Other automata need their own training. This design also needs cells that change
  only once, like trees that burn.
