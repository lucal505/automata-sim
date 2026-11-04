# Task for Claude Code — CelLab, Deliverable 2

You are helping a team of 4 Computer Science students build a university AI course project.
Read this whole file before writing any code. **First reply with a short plan (files + build
order) and wait for my OK.** Then build it step by step. After each part, run the example
experiments from §5 and check the output matches.

---

## 1. Project context

**CelLab**: a system where a user describes a cellular automaton (a grid, a set of cell types,
and rules for how the grid evolves). The system simulates N generations, stores them, and later
answers questions such as: state after N iterations, when a stable state is reached, whether a
configuration occurs, how many cells of type X exist after N steps, whether it enters a cycle.

The project is built in stages (lab deliverables):
- Deliverable 2 (**this task**): model automata in the system — world state and rules,
  experiment parameters, state storage and recovery — and show it working on 3 automata
  (read the current generation, apply the rules, produce the next generation).
- Deliverable 3 (later): build a dataset of generations and train a neural network on it.
- Deliverable 4 (later): parse a natural-language description into an automaton JSON.
- Final: graphical interface.

**Only build Deliverable 2.** No GUI, no neural networks, no natural-language parsing, no
answering the 5 questions yet, **no automated tests** (no pytest, no `tests/` folder). But
design things so the later stages can be added.

## 2. Technical decisions (already made by the team — follow them)
- **Python 3.10+.**
- **NumPy** for grids (`np.ndarray` of ints). Standard library for everything else (`json`,
  `pathlib`, `argparse`, `hashlib`). No other dependencies. (Later stages will add PyTorch and
  Streamlit — do not add them now.)
- Every automaton is described by a **JSON file**. One **generic simulator** reads any such JSON
  and computes the next generation. No automaton-specific classes and no
  `if name == "Forest Fire"` branches anywhere.
- The natural-language parser (Deliverable 4) will later *generate* these JSON files, so the
  format must be simple, explicit, and strictly validated.
- Hard project rule: **the final system must not call any AI/LLM** (online or offline).

## 3. Code style
- Simple and readable: 4 students must understand and present every file. Clear code over
  clever code, short docstrings, no unnecessary abstractions or design patterns.
- `step(grid, automaton) -> new_grid` is a pure function: never mutate the input grid.
  All cells update simultaneously (compute the whole new grid from the old one).
- Grids store states as integers; the JSON maps state names to integers.
- New condition types and boundary types must be addable in **one place** each (a small dict
  mapping type → function is fine).

---

## 4. What to build

### Project layout
```
cellab/
  __init__.py
  engine.py        # load + validate automaton JSON, boundaries, neighborhoods, step(), grid_hash()
  experiment.py    # load + validate experiment JSON, build initial grid, run N generations
  storage.py       # save_run(), load_run(), resume_run()
  textgrid.py      # convert grids <-> text using the automaton's symbols
automata/
  brians_brain.json
  forest_fire.json
  crystal_growth.json
experiments/
  brians_brain_example.json
  forest_fire_example.json
  crystal_growth_example.json
  forest_fire_random.json     # same automaton, random initial state
runs/              # run outputs (add to .gitignore)
run.py             # command-line entry point
requirements.txt   # numpy
.gitignore         # .venv/, __pycache__/, runs/
README.md
```
`engine.py` = what an automaton is and how one step works (knows nothing about runs, sizes,
initial states or files of runs). `experiment.py` = one concrete run; it calls `engine.step()`
in a loop. `experiment.py` imports `engine.py`, never the other way around.

### 4.1 Automaton JSON — field reference (world, states, rules)

Example (Brian's Brain):
```json
{
  "name": "Brian's Brain",
  "dimensions": 2,
  "neighborhood": "moore",
  "boundary": {"type": "constant", "value": "OFF"},
  "states": {"OFF": 0, "FIRING": 1, "DYING": 2},
  "symbols": {"OFF": ".", "FIRING": "F", "DYING": "D"},
  "rules": [
    {"current_state": "FIRING", "condition": {"type": "always"}, "next_state": "DYING"},
    {"current_state": "DYING",  "condition": {"type": "always"}, "next_state": "OFF"},
    {"current_state": "OFF",
     "condition": {"type": "neighbor_count", "target_state": "FIRING", "operator": "==", "value": 2},
     "next_state": "FIRING"}
  ]
}
```

All fields and **every allowed value**:

| Field | Required | Allowed values | Meaning |
|---|---|---|---|
| `name` | yes | any non-empty string | Display name; stored in run files. |
| `dimensions` | yes | `2` (`1` only for the optional Rule 30, §7) | Shape of the world. `2` = grid of rows × columns. |
| `neighborhood` | yes | `"moore"`, `"von_neumann"` (`"left_right"` only for Rule 30, §7) | `moore` = the 8 surrounding cells incl. diagonals. `von_neumann` = 4 cells: up, down, left, right. |
| `boundary` | yes | `{"type": "none"}`, `{"type": "constant", "value": "<STATE_NAME>"}`, `{"type": "wrap"}` | What happens at the edges of the grid — see the boundary table below. |
| `states` | yes | object `{"NAME": int, ...}`, at least 2 entries, unique names, unique non-negative ints | The cell types. Names are used in rules; ints are stored in the grid. |
| `symbols` | no | object `{"NAME": "c", ...}`, one single character per state, unique | Used to print grids and to write grids as text in experiment files. If missing, print the integers. |
| `rules` | yes | non-empty list of rule objects (below) | How each cell's next state is decided. |

**Boundary types** — the grid itself **never grows**; it always keeps the size given in the
experiment. Any border used to compute neighbors is temporary and never stored:

| `type` | Extra fields | Meaning |
|---|---|---|
| `"none"` | — | No wrap, no padding. A cell only counts neighbors that **actually exist inside the grid**. E.g. a cell on row 0 has no neighbors above it, only to its sides and below; a corner cell has 3 neighbors with `moore`, 2 with `von_neumann`. |
| `"constant"` | `value`: a state name from `states` | Cells outside the grid are treated as that state (e.g. OFF / EMPTY / DEAD). Implement as a 1-cell border filled with that state's integer (e.g. `np.pad(..., mode="constant")`), used only to apply the rules — the result is cut back to the original size. |
| `"wrap"` | — | The grid is a torus: the left edge neighbors the right edge, the top neighbors the bottom. Implement as a 1-cell border copied from the opposite edges (`np.pad(..., mode="wrap")`), used only to apply the rules. |

**Rule object:**

| Field | Required | Allowed values | Meaning |
|---|---|---|---|
| `current_state` | yes | a state name | The rule applies only to cells currently in this state. |
| `condition` | yes | condition object (below) | When the rule fires. |
| `next_state` | yes | a state name | The cell's new state if the condition is true. |

**Condition types:**

| `type` | Extra fields | True when |
|---|---|---|
| `"always"` | — | Always (the cell changes unconditionally). |
| `"neighbor_count"` | `target_state` (state name), `operator`, `value` (int ≥ 0) | The number of neighbors in `target_state` compared with `value` using `operator` is true. |
| `"rule_table"` | `table` | Only for Rule 30 (§7) — do not implement until asked. |

**Operators** for `neighbor_count`: `"=="` exactly, `"!="` not equal, `">="` at least,
`"<="` at most, `">"` more than, `"<"` fewer than.

**How rules are applied:**
1. Every new cell value is computed from the **old** grid (all cells change at once).
2. For each cell, rules are checked **in order**; the **first** rule whose `current_state`
   matches and whose condition is true gives the new state.
3. If **no rule matches**, the cell **keeps its state**.

**Validation** (in the loader) must reject, with a clear message naming the problem: missing
required fields; unknown fields; unknown state names anywhere; duplicate state integers;
values not in the allowed lists above; `constant` boundary without a valid `value`; non-integer
or negative `value`; symbols that are not single characters or are duplicated.

### 4.2 The 3 automata (create these JSON files)

**Brian's Brain** — exactly the JSON above (`moore`, boundary `constant` OFF).

**Forest Fire (deterministic)** — `von_neumann`, boundary `{"type": "none"}`
- states EMPTY=0 (`.`), TREE=1 (`T`), FIRE=2 (`F`)
- FIRE → EMPTY (always)
- TREE → FIRE if at least 1 neighbor is FIRE
- EMPTY stays EMPTY (no rule needed — default "keep state")

**Crystal Growth** — `von_neumann`, boundary `{"type": "none"}`
- states EMPTY=0 (`.`), CRYSTAL=1 (`C`)
- EMPTY → CRYSTAL if exactly 1 neighbor is CRYSTAL

### 4.3 Experiment JSON — field reference (experiment parameters)

Example:
```json
{
  "automaton": "automata/forest_fire.json",
  "size": [4, 5],
  "initial_state": {
    "mode": "manual",
    "grid": ["TTTT.", "TT.TT", ".TFTT", "TTTTT"]
  },
  "generations": 10,
  "store_intermediate": true,
  "output": "runs/forest_fire_run1.json"
}
```

| Field | Required | Allowed values | Meaning |
|---|---|---|---|
| `automaton` | yes | path to an automaton JSON | Which automaton to simulate. |
| `size` | yes | `[rows, cols]`, both ints ≥ 1 | Grid size. Stays fixed for the whole run. |
| `initial_state` | yes | object with `mode` (below) | Generation 0. |
| `generations` | yes | int ≥ 0 | How many steps to simulate (0 = only the initial state). |
| `store_intermediate` | yes | `true` / `false` | `true` = store every generation; `false` = store only generation 0 and the last one. |
| `output` | yes | file path ending in `.json` | Where the run file is saved. |

**Initial state modes:**

| `mode` | Extra fields | Meaning |
|---|---|---|
| `"manual"` | `grid` | The grid written by hand: a list of strings using the automaton's `symbols` (spaces ignored), **or** a list of lists of ints. Must match `size` and contain only known states. |
| `"random"` | `seed` (int), `probabilities` (`{"STATE_NAME": float, ...}`) | Each cell gets a random state with the given probabilities (each between 0 and 1, sum = 1, only known state names; missing states get 0). Same seed ⇒ same grid (`np.random.default_rng(seed)`). |

Validate the experiment JSON as strictly as the automaton JSON.

Also add `grid_hash(grid) -> str` in `engine.py` (e.g. SHA-1 of the bytes + shape). Not used yet;
later it will detect stable states and cycles.

### 4.4 Storage and recovery — run file
`save_run()` writes one JSON file:
```json
{
  "automaton_name": "Forest Fire",
  "automaton_path": "automata/forest_fire.json",
  "experiment": { "...the full experiment parameters..." },
  "generations": [
    {"generation": 0, "grid": [[1,1,1,1,0], "..."]},
    {"generation": 1, "grid": ["..."]}
  ]
}
```
- `load_run(path)` returns the run, with grids as NumPy arrays.
- `resume_run(path, extra_generations)` loads the run, takes the **last stored generation**,
  continues simulating with the same automaton, appends the new generations (respecting
  `store_intermediate`) and saves the run file again.
- Resuming must give exactly the same result as an uninterrupted run (e.g. 10 + 10 generations
  = one run of 20).

### 4.5 Command line (`run.py`)
```
python run.py experiments/forest_fire_example.json
python run.py --resume runs/forest_fire_run1.json --generations 5
```
Print each stored generation as text using `symbols` (only the first ~10 if there are many),
then the path of the saved run file. Validation errors are printed as one readable line, not a
traceback.

---

## 5. Example experiments and expected results
Create these experiment files with `"generations": 1`, run them, and make sure generation 1 is
exactly as shown. Put the same examples in the README so the team can show them at the lab.

**`brians_brain_example.json`** (moore, constant OFF), size `[3, 5]`:
```
generation 0     generation 1
. . F . .        . F D F .
. F . F .        . D . D .
. . . . .        . . F . .
```
**`forest_fire_example.json`** (von_neumann, none), size `[4, 5]`:
```
T T T T .        T T T T .
T T . T T        T T . T T
. T F T T        . F . F T
T T T T T        T T F T T
```
**`crystal_growth_example.json`** (von_neumann, none), size `[5, 5]`, manual grid with one
crystal in the center:
```
. . . . .        . . . . .
. . . . .        . . C . .
. . C . .        . C C C .
. . . . .        . . C . .
. . . . .        . . . . .
```
**`forest_fire_random.json`**: same automaton, size `[20, 20]`, `random` mode, seed 42,
probabilities TREE 0.6 / FIRE 0.05 / EMPTY 0.35, 15 generations, `store_intermediate: true`.
Running it twice must give identical run files.

Also check resume by hand: run `forest_fire_random.json` with 10 generations, resume for 5,
and compare with a fresh run of 15 — the last grids must be identical.

## 6. Done when
- The 4 example experiments run from the command line and write run files; `--resume` works.
- A deliberately broken automaton JSON (e.g. unknown state name in a rule) gives a clear error.
- `README.md` explains: setup (venv + `pip install -r requirements.txt`), the automaton JSON
  format and the experiment JSON format (with the field tables from this file), the run file
  format, the commands, and the expected results from §5.
- Then **stop and summarize** what was built.

## 7. Optional — only when I ask for it after §6 is done
Add **Rule 30** (1D elementary automaton):
- `"dimensions": 1`, `"neighborhood": "left_right"` (the cell's left and right neighbor),
  `"boundary": {"type": "constant", "value": "DEAD"}` — the cells beyond both ends are treated as
  0 only to apply the rule; the row keeps its length.
- New condition type `rule_table`: `"table"` maps the pattern `left,current,right` written as a
  string (e.g. `"100"`) to the next state name:
  `{"111":"DEAD","110":"DEAD","101":"DEAD","100":"ALIVE","011":"ALIVE","010":"ALIVE","001":"ALIVE","000":"DEAD"}`.
  The table must contain all 8 patterns.
- `rule_table` needs a value on both sides of every cell, so validation must reject it with
  boundary `none`.
- For 1D, `size` is `[length]` and a manual grid is a single string, e.g. `"0000001000000"`.
- Expected: `0000001000000` → `0000011100000`.
