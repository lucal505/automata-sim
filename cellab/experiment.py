import numpy as np

from cellab.engine import check_fields, is_int, load_automaton, read_json, step
from cellab.textgrid import text_to_rows

EXPERIMENT_FIELDS = {"automaton", "size", "initial_state", "generations",
                     "store_intermediate", "output"}
INITIAL_MODES = {"manual": {"grid"}, "random": {"seed", "probabilities"}}


def validate_experiment(data, where="experiment"):
    """check the experiments fields and types"""
    check_fields(data, EXPERIMENT_FIELDS, EXPERIMENT_FIELDS, where)

    if not isinstance(data["automaton"], str) or not data["automaton"]:
        raise ValueError(f"{where}: automaton must be a path to an automaton JSON file")

    size = data["size"]
    if (not isinstance(size, list) or len(size) not in (1, 2)
            or not all(is_int(n) and n >= 1 for n in size)):
        raise ValueError(f"{where}: size must be [rows, cols] (2D) or [length] (1D), "
                         f"integers >= 1, got {size!r}")

    generations = data["generations"]
    if not is_int(generations) or generations < 0:
        raise ValueError(f"{where}: generations must be an integer >= 0, got {generations!r}")

    if not isinstance(data["store_intermediate"], bool):
        raise ValueError(f"{where}: store_intermediate must be true or false")

    output = data["output"]
    if not isinstance(output, str) or not output.endswith(".json") or output == ".json":
        raise ValueError(f"{where}: output must be a file path ending in .json, got {output!r}")

    init = data["initial_state"]
    init_where = f"{where}: initial_state"
    if not isinstance(init, dict) or "mode" not in init:
        raise ValueError(f"{init_where}: must be an object with a 'mode' field")
    if init["mode"] not in INITIAL_MODES:
        raise ValueError(f"{init_where}: mode {init['mode']!r} is not allowed "
                         f"(allowed: {', '.join(repr(m) for m in INITIAL_MODES)})")
    fields = {"mode", *INITIAL_MODES[init["mode"]]}
    check_fields(init, fields, fields, f"{init_where} ({init['mode']})")


def load_experiment(path):
    """read and validate an experiment file and its automaton"""
    experiment = read_json(path)
    validate_experiment(experiment, where=str(path))
    automaton = load_automaton(experiment["automaton"])
    if len(experiment["size"]) != automaton["dimensions"]:
        raise ValueError(f"{path}: size {experiment['size']} does not match the automaton's "
                         f"dimensions ({automaton['dimensions']})")
    grid0 = initial_grid(experiment, automaton, where=f"{path}: initial_state")
    return experiment, automaton, grid0


def initial_grid(experiment, automaton, where="initial_state"):
    """build generation 0 random or manual"""
    init = experiment["initial_state"]
    size = experiment["size"]
    # a 1D world of length L is stored as a grid with one row: shape (1, L)
    rows, cols = (1, size[0]) if len(size) == 1 else size
    if init["mode"] == "manual":
        lines = init["grid"]
        if len(size) == 1:
            lines = [lines]  # "0001000" or [0, 0, 1, ...] is the single row
        return manual_grid(lines, automaton, rows, cols, where)
    return random_grid(init["seed"], init["probabilities"], automaton, rows, cols, where)


def manual_grid(lines, automaton, rows, cols, where):
    """converts manual initial grid lines to a numpy array"""
    if not isinstance(lines, list) or not lines:
        raise ValueError(f"{where}.grid: must be a non-empty list")

    if all(isinstance(line, str) for line in lines):
        try:
            cells = text_to_rows(lines, automaton)
        except ValueError as e:
            raise ValueError(f"{where}.grid: {e}")
    elif all(isinstance(line, list) for line in lines):
        cells = lines
        known = set(automaton["states"].values())
        for i, row in enumerate(cells, start=1):
            for value in row:
                if not is_int(value) or value not in known:
                    raise ValueError(f"{where}.grid: row {i}: {value!r} is not a state integer "
                                     f"(known: {sorted(known)})")
    else:
        raise ValueError(f"{where}.grid: must be a list of strings or a list of lists of ints")

    if len(cells) != rows:
        raise ValueError(f"{where}.grid: has {len(cells)} rows, size says {rows}")
    for i, row in enumerate(cells, start=1):
        if len(row) != cols:
            raise ValueError(f"{where}.grid: row {i} has {len(row)} cells, size says {cols}")
    return np.array(cells, dtype=int)


def random_grid(seed, probabilities, automaton, rows, cols, where):
    """builds a random initial grid using the automaton's states and probabilities"""
    if not is_int(seed):
        raise ValueError(f"{where}.seed: must be an integer, got {seed!r}")
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError(f"{where}.probabilities: must be a non-empty object {{\"STATE\": p}}")

    states = automaton["states"]
    for name, p in probabilities.items():
        if name not in states:
            raise ValueError(f"{where}.probabilities: unknown state {name!r} "
                             f"(known: {', '.join(states)})")
        if not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1:
            raise ValueError(f"{where}.probabilities.{name}: must be a number between 0 and 1, "
                             f"got {p!r}")
    total = sum(probabilities.values())
    if abs(total - 1) > 1e-6:  # small error for float rounding
        raise ValueError(f"{where}.probabilities: must sum to 1, got {total}")

    values = list(states.values())
    p = np.array([probabilities.get(name, 0) for name in states], dtype=float)
    rng = np.random.default_rng(seed)
    return rng.choice(values, size=(rows, cols), p=p / p.sum()).astype(int)


def run_generations(grid, automaton, start_generation, count, store_intermediate):
    """simulate `count` steps after `grid`"""
    stored = []
    last = start_generation + count
    for generation in range(start_generation + 1, last + 1):
        grid = step(grid, automaton)
        if store_intermediate or generation == last:
            stored.append({"generation": generation, "grid": grid})
    return stored


def run_experiment(experiment, automaton, grid0):
    """generation 0 plus the simulated generations"""
    return [{"generation": 0, "grid": grid0}] + run_generations(
        grid0, automaton, 0, experiment["generations"], experiment["store_intermediate"])
