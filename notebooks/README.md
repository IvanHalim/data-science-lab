# Notebook reading order

Open `00_orientation.ipynb` and proceed through `07_end_to_end.ipynb`.
Every notebook has its own setup cell and can run from a fresh kernel.

Included outputs use the clearly labeled synthetic demo. To run your downloaded data,
set `DSLAB_DATA_DIR` before launching Jupyter. Relative paths are resolved from the
project root. Notebook examples select at most 12 stores; full CLI runs use all stores.

Install from the project root with `python -m pip install -e '.[notebooks]'`.
Run `python -m jupyterlab`, then select your environment's Python kernel.

The full suite can be executed with `python scripts/execute_notebooks.py`.
For hosts that prohibit local socket binding, use `--engine inprocess`.
See `VALIDATION.md` for the actual release verification scope.
