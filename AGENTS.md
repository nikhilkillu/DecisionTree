# AGENTS.md

## Cursor Cloud specific instructions

This repository is a small, self-contained **ID3 Decision Tree** learning program written in
**Python 2** (see `README`). There is no package manager manifest, no build system, no test suite,
no database, and no long-running service — it is a one-shot CLI.

### Runtime
- It MUST run under **Python 2.7** (uses `print "..."` statements, `dict.has_key()`, and
  `dict.keys()[0]` indexing — it will not run under Python 3). The interpreter is invoked as
  `python2.7` (there is no `python`/`python2` alias).
- Python 2.7 is not in Ubuntu 24.04's repos; the startup update script installs it from the Jammy
  `.deb` archive when missing. No other dependencies are required (standard library only).

### How to run (the "hello world" flow)
The scripts read CSV data from the **current working directory**, so run from `src/` (the only
copy that ships the CSV data files):

```bash
cd src
python2.7 main.py      # builds the ID3 tree, code-generates program.py
python2.7 program.py   # runs the learned tree on the test CSV, prints a prediction per entry
```

- By default `main.py` is wired to the Soybean dataset (`SoybeanTraining.csv` / `Soybean.csv`,
  target attribute `class`). Output matches the "Soybean.csv" block in `README`.
- To use another dataset, edit `main.py`: training file (`open(...)`, ~line 8), target attribute
  (~line 12), and test file (the generated `open(...)` string, ~line 31). Note the Weather dataset's
  target attribute is `play` (not `class`); Vote's target is `class`.
- `src/program.py` is a generated artifact and is overwritten every time `main.py` runs.

### Lint / test / build
- **Lint:** none configured.
- **Tests:** no automated test suite. Verification is manual: run the two commands above and compare
  console output to the expected results documented in `README`.
- **Build:** none. "Building" the tree is simply `python2.7 main.py` generating `program.py`.

### Notes
- `src/` and `sna2111_DecisionTree/` are duplicate copies of the source; only `src/` contains the
  CSV data, so run there. `sna2111_DecisionTree.tar.gz` is an archive of that duplicate.
- `src/ProgramGenerator.py` is empty (0 bytes) and unused.
