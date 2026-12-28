---
title: Building the docs
description: How this documentation site is built from Markdown pages, notebooks and docstrings.
---

The site in `docs/` is built with [Astro](https://astro.build/) and
[Starlight](https://starlight.astro.build/). It has three kinds of pages:

- **Hand-written pages** in `docs/src/content/docs/`, as Markdown or MDX. An MDX page can
  use a component from `docs/src/components/`: the [MPI communication](/patchwork/guides/mpi-communication/)
  guide embeds `HaloExplorer.astro`, an interactive figure written in plain JavaScript, and
  its static figures are drawn by `docs/mpi_figures.py` into `docs/public/figures/mpi/`
  (`make docs-figures`).
- **Examples**, converted from the Jupyter notebooks in `tutorials/` by `starlight-notebooks`
  (the `section` setting in `docs/package.json` publishes them under `examples/`). Each
  notebook is executed and its outputs (text, images, tables) are written into an MDX page.
- **API reference**, generated from the docstrings by
  [starlight-pydocs](https://ewels.github.io/starlight-pydocs/), one page per module.

The configuration (`defineDocs` in `docs/astro.config.mjs`), the look, the header, the notebook
tool and the build workflow come from the shared
[maxpages](https://github.com/max-models/maxpages) of the max-models projects;
change them there, and update the version in `docs/package.json` and
`.github/workflows/docs.yml` to pick up a new release.

## Requirements

- Node 22 or newer.
- The package installed with the `docs` extra: `uv sync --extra docs`.

## Commands

```bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/**/*.ipynb and convert them to pages
make docs-figures     # redraw the figures of the MPI communication guide
make docs-dev         # live preview at http://localhost:4321/patchwork/
make docs-build       # the static site in docs/dist, as in CI
make docs-preview     # serve docs/dist
make docs-clean       # remove generated pages and build output
```

`make docs-notebooks` only reruns a notebook whose cells changed since the last run; pass
`FORCE=1` to rerun all of them.

## Writing example notebooks

Put a notebook in the folder of its topic in `tutorials/`, e.g. `tutorials/solvers/`. The folders are the
categories of the sidebar, the [Examples](/patchwork/examples/) page and the home page; their names, order
and descriptions are in `groups` in `docs/package.json`. The address of a page does not depend on its
folder. The first `# Heading` of a notebook becomes the page title and the first
paragraph its description. Cell tags control the output:

| Tag                | Effect                                   |
| ------------------ | ---------------------------------------- |
| `remove-cell`      | the cell is left out of the page         |
| `hide-input`       | the code is hidden, the outputs are kept |
| `fold-input`       | the code is in a closed "Show code" box  |
| `remove-output`    | the outputs are left out                 |
| `raises-exception` | an error output is shown, not a failure  |

The notebooks of `tutorials/showcase/` make the [Showcase](/patchwork/showcase/) page and the films on the home page.
Each has an animation of plasma-plots as its first figure, made with `to_xarray(composite=True)` and `corners()` of the
mesh; its card plays it as a small film. A new notebook gets its card from its title and first paragraph.
The films of the category marked `"lead": true` in `docs/package.json`, plasma, come first on the home page.

Math in `$...$` and `$$...$$` is rendered with KaTeX.
