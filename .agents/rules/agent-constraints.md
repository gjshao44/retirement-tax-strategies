# Agent Constraints
* Work sequentially. Do not start background subagents or open-ended execution loops unless explicitly requested.
* Keep code in the existing modules: `tax_strategies_app.py` (UI), `engine.py` (federal simulation), `state_tax.py` (state estimates), `config.py` (text).
* Tax figures belong in data files, not code: `data/federal.json` (by tax year) and `data/states/*.json`. Include a source for every figure.
* When changing tax logic or figures, add or update tests in `tests/` and run them once: `.venv/bin/python -m unittest discover tests`.
