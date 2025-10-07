.PHONY: help venv install api notebooks test dvc-init dvc-status dvc-push dvc-pull clean zip

help:
	@echo "Targets:"
	@echo "  venv        - create virtual environment (.venv)"
	@echo "  install     - install Python requirements"
	@echo "  api         - run FastAPI dev server"
	@echo "  notebooks   - launch Jupyter"
	@echo "  test        - run pytest"
	@echo "  dvc-init    - initialize DVC (local)"
	@echo "  dvc-status  - show DVC status"
	@echo "  dvc-push    - push DVC data to remote (configure first)"
	@echo "  dvc-pull    - pull DVC data from remote"
	@echo "  zip         - create CocktailIQ.zip archive"
	@echo "  clean       - remove caches and build artifacts"

venv:
	python -m venv .venv

install: venv
	. .venv/bin/activate || . .venv/Scripts/activate; pip install -r requirements.txt

api:
	. .venv/bin/activate || . .venv/Scripts/activate; uvicorn src.api.main:app --reload --port 8000

notebooks:
	. .venv/bin/activate || . .venv/Scripts/activate; jupyter notebook

test:
	. .venv/bin/activate || . .venv/Scripts/activate; pytest -q || echo "pytest not set up yet"

dvc-init:
	@echo "Initializing DVC locally..."
	@dvc init -q || true
	@echo "/data/raw" >> .dvcignore || true
	@echo "/data/interim" >> .dvcignore || true
	@echo "/data/processed" >> .dvcignore || true
	@echo "/data/gold" >> .dvcignore || true
	@echo "DVC initialized. Configure a remote with: dvc remote add -d origin <remote-url>"

dvc-status:
	@dvc status || echo "Run 'make dvc-init' first"

dvc-push:
	@dvc push || echo "Configure a remote with 'dvc remote add -d origin <url>'"

dvc-pull:
	@dvc pull || echo "Configure a remote with 'dvc remote add -d origin <url>'"

zip:
	@cd .. && zip -r CocktailIQ.zip CocktailIQ -x "*/__pycache__/*" -x "*/.venv/*" -x "*/.git/*" -x "*/.dvc/cache/*"
	@echo "Created ../CocktailIQ.zip"

clean:
	rm -rf .pytest_cache .ipynb_checkpoints **/__pycache__ build dist .dvc/tmp || true
