# CocktailIQ
A dual‑track project to build a **Molecular Mixology AI**: a research‑grade flavor engine with a demoable product shell.

## Structure
- `docs/` — Blueprints & master plans
- `data/` — `raw/`, `interim/`, `processed/`, and curated `gold/` sets
- `src/` — Python packages for data, models, generator, API
- `notebooks/` — analysis & experiments
- `eval/` — benchmarks and evaluation fixtures
- `tests/` — unit tests

## Quickstart
1. Create a virtual env and install deps:
   ```bash
   uv venv && source .venv/bin/activate  # or python -m venv
   pip install -r requirements.txt
   ```
2. Run the baseline data ingest notebook: `notebooks/01_data_quality.ipynb`
3. Train embeddings: `notebooks/02_embeddings_baseline.ipynb`
4. (Research) Train technique transforms: `notebooks/03_technique_transforms.ipynb`
5. (Product) Run API: `uvicorn src.api.main:app --reload`

See `docs/CocktailIQ_Dual_Track_Master_Plan.md` for strategy.
