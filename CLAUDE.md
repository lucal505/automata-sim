# CelLab — project context for Claude Code

## What this project is
University AI course project (team of 4). A system where a user describes a cellular
automaton (grid, cell types, rules), the system simulates N generations, stores them, and
answers questions about the evolution (state after N steps, stable state, cycles, cell counts,
whether a configuration occurs).

The project is built in stages (lab deliverables). **Only work on the current deliverable** —
see `docs/PROMPT_deliverable2.md`. Do not build the GUI, the neural network part, or the
natural-language parser unless asked.

## Technical decisions (already made by the team — follow them)
- Language: **Python 3.10+**, both backend and (later) frontend.
- Libraries: **NumPy** for grids. Later stages will use PyTorch (NN) and Streamlit (GUI) —
  not needed now. Use only the standard library + NumPy for now. No automated tests (no pytest).
- Every automaton is described by a **JSON file** (world + states + neighborhood + rules).
  One generic simulator reads any such JSON and computes the next generation.
  No automaton-specific Python classes or `if name == "Forest Fire"` branches.
- Later, the natural-language parser will produce these same JSON files, so the JSON format
  must stay simple, explicit and validatable.
- Hard project rule: **the final system must not call any AI/LLM (online or offline).**

## Code conventions
- Keep it simple and readable — this is a student project that 4 people must understand and
  present. Prefer clear code over clever code; short docstrings; no unnecessary abstractions.
- Pure functions where possible (`step(grid, automaton) -> new_grid`), never mutate the input grid.
- States are stored as integers in the grid; names map to integers in the JSON `states` field.
- The grid never grows: any border used to compute neighbors (constant / wrap boundary) is
  temporary and only used to apply the rules.
- Check work by running the example experiments and comparing with the expected results in
  the deliverable file.
