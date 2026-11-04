"""Convert grids to text and back, using the automaton's `symbols`."""


def grid_to_text(grid, automaton):
    """Return the grid as lines of symbols separated by spaces (integers if there are no symbols)."""
    symbols = automaton.get("symbols")
    if symbols:
        number_to_symbol = {automaton["states"][name]: s for name, s in symbols.items()}
        cell_text = lambda value: number_to_symbol[int(value)]
    else:
        cell_text = lambda value: str(int(value))
    return "\n".join(" ".join(cell_text(v) for v in row) for row in grid)


def text_to_rows(lines, automaton):
    """Turn a list of strings like "T T . F" into a list of lists of state integers.

    Spaces are ignored. Raises ValueError on an unknown symbol.
    """
    symbols = automaton.get("symbols")
    if not symbols:
        raise ValueError("the automaton has no symbols, so the grid must be a list of lists of ints")
    symbol_to_number = {s: automaton["states"][name] for name, s in symbols.items()}

    rows = []
    for i, line in enumerate(lines, start=1):
        row = []
        for char in line.replace(" ", ""):
            if char not in symbol_to_number:
                raise ValueError(f"row {i}: unknown symbol {char!r} "
                                 f"(known: {', '.join(symbol_to_number)})")
            row.append(symbol_to_number[char])
        rows.append(row)
    return rows
