# Development environment (uv), README (Quarto) and the documentation site (docs/, Astro + Starlight).
# Notebook tool: starlight-notebooks, from @max-models/maxpages (docs/node_modules).
PYTHON ?= .venv/bin/python
NOTEBOOKS = cd docs && $(DOCS_ENV) npx starlight-notebooks
DOCS_ENV = DOCS_PYTHON=$(shell $(PYTHON) -c "import sys; print(sys.executable)")
FORCE ?=

.PHONY: help install test verify lint readme readme-check docs-install docs-notebooks docs-hero docs-figures docs-examples profiling docs-dev docs-build docs-preview docs-clean

help:  ## list the targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## uv sync with the dev extra, and the pre-commit hooks
	uv sync --extra dev
	uv run pre-commit install

test:  ## pytest with coverage
	uv run pytest --cov .

verify:  ## check the Dafny proofs in verification/ (needs dafny on the PATH)
	dafny verify verification/*.dfy

lint:  ## the pre-commit hooks on every file, and pyright, as in CI
	uvx pre-commit run --all-files
	uv run pyright src/

readme:  ## render README.md from README.qmd with quarto
	quarto render README.qmd --to gfm

readme-check:  ## fail if README.md is out of date with README.qmd
	$(MAKE) readme
	git diff --exit-code README.md

docs-install:  ## Python docs extra and the npm packages
	uv sync --extra docs
	cd docs && npm ci

docs-notebooks:  ## execute the changed notebooks and convert all of them (FORCE=1 reruns all)
	$(NOTEBOOKS) execute $(if $(FORCE),--force,)
	$(NOTEBOOKS) convert

docs-hero:  ## redraw the home page figure (docs/src/assets/hero.svg)
	$(PYTHON) docs/hero.py

docs-figures:  ## redraw the figures of the MPI communication guide (docs/public/figures/mpi)
	$(PYTHON) docs/mpi_figures.py

docs-examples:  ## run the field example scripts and generate their pages
	$(PYTHON) docs/tools/examples.py

profiling:  ## fetch the profiling runs and write the Profiling section of the docs
	bash profiling/fetch_data.sh
	$(PYTHON) -m scope_profiler site profiling/profiling.yaml -o docs --section profiling

docs-dev: profiling  ## live preview at http://localhost:4321/patchwork/
	$(NOTEBOOKS) convert
	$(PYTHON) docs/tools/examples.py
	cd docs && $(DOCS_ENV) DOCS_VALIDATE_LINKS=false npm run dev

docs-build: profiling  ## the static site in docs/dist, as in CI
	$(NOTEBOOKS) convert
	$(PYTHON) docs/tools/examples.py
	cd docs && npm run check:mdx && $(DOCS_ENV) npm run build

docs-preview:  ## serve docs/dist
	cd docs && npm run preview

docs-clean:  ## remove generated pages, assets and build output
	$(NOTEBOOKS) clean
	rm -rf docs/dist docs/.astro docs/src/content/docs/profiling docs/public/profiling docs/src/components/scope-profiler profiling/data
	rm -rf docs/src/content/docs/example-scripts docs/public/example-scripts
