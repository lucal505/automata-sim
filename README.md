# automata-sim #
**HW:** Potential technical solutions

## 1\. Team Identification

| Team Member Name |
| :---- |
| Leonte Luca |
| Tofan Anastasia |
| Pirvan Ana Maria |
| Zuzu Laura Ioana |

&nbsp;

For collaboration we’ll use GitHub and Trello.

## 2\. General Architecture and Technologies

Both the backend and the frontend will be developed entirely in Python. We will use some of the following libraries:

1. NumPy  
2. PyTorch  
3. Streamlit

The cellular automaton can be described in JSON format. The JSON file will then be used in a simulator that will parse it and generate the next states. The data provided by the simulator will be then used to train a RN model or for smaller input will be used to answer some of the 5 questions. Based on the dataset RN models will be trained to answer the questions.&nbsp;

Using this approach we can easily implement/add new cellular automaton described in natural language.

## 3\. Proposed Technical Solutions by Component

### A. Generalized Automaton Encoding

To cover a wide range of cellular automata (1D/2D, deterministic, probabilistic, or agent-based), any validated description will be translated into a JSON file.

* **Initial state.**  
* **Grid dimensions and topology:** 1D or 2D representation.  
* **Set of states.**  
* **Neighborhood configuration:** The arrangement of adjacent cells that influence the current state (e.g., 4 neighbors, 8 neighbors, left-right).  
* **Transition rules:** Logical conditions and others.

### B. Hybrid Approach for Answering Queries (Simulation \+ AI)

Because step-by-step simulation becomes computationally inefficient for very large values of $N$, the system will employ a hybrid strategy:

1. **Deterministic Approach (for small $N$):**  
   * Exact execution of transition rules from one generation to the next.  
   * Provides exact answers to user queries.  
   * Uses state hashing to quickly detect whether the system has reached a stable state or entered a cycle.  
2. **Machine Learning Approach – NN / RL (for large $N$):**

   * **Data Collection:** The deterministic simulator is used to generate a dataset of instances (recording the evolution of the automaton over the first $k$ steps from various initial configurations).  
   * **Neural Networks (NN):** Training models on the initial simulated generations to approximate answers for distant iterations with minimal error (e.g., estimating the count of type $X$ cells at step $N$, predicting the final state, or classifying the automaton's behavior as stable, cyclic, or chaotic). The five questions will be coupled (if possible – such as Q1 & Q3) and for each group a NN will be trained.  
   * **Reinforcement Learning (RL):** Another approach we considered is using RL, a solution suited either for modeling automata that involve mobile entities or for efficiently searching for an initial configuration that leads to a specific target pattern on the grid.

### C. Natural Language Processing (NLP)

All processing will be performed strictly locally, without relying on external APIs. The input text will be translated into specific JSON text that represents the described automaton. The data will be validated both by the user and code.

---

# How to use the project

Add `-h` to any of the project's commands to see all its options, for example `python run.py -h`.

## Install

```
python -m venv .venv
source .venv/bin/activate        # fish: activate.fish, Windows: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Simulate an automaton

```
python run.py experiments/forest_fire_random.json
python run.py --resume runs/forest_fire_random.json --generations 5
```

- `--resume FILE`: continue a saved run
- `--generations N`: how many generations to add (only with `--resume`)

## Ask the neural network (only Forest Fire)

```
python predict.py experiments/forest_fire_nn.json
```

- `--generations N`: use this N instead of the one in the file
- `--model ml` or `--model ml2`: the first network or the improved one (default)

## Train again (optional, the networks are already trained)

```
python -m ml2.dataset
python -m ml2.train
python -m ml2.evaluate
```

For the first network, use `ml` instead of `ml2`. `ml2.evaluate` also needs the dataset from `ml.dataset`.

| Command | Options |
|---|---|
| `ml.dataset` | `--n-sims N`: number of forests |
| `ml2.dataset` | `--scale X`: dataset size (0.1 = ten times smaller) |
| `ml.train`, `ml2.train` | `--epochs N`, `--channels A B C` (layer sizes), `--tag TEXT` (save under another name) |
| `ml.evaluate` | `--split val` or `test`, `--model FILE` |

Results: `results/ml/REPORT.md` (first network) and `results/ml2/REPORT.md` (improved network).
