# samples

**Build intelligible apps by assembling code bricks.**

The example bricks, in Python and R, and the sample dagboards of [dagboard.ai](https://dagboard.ai/?ref=github): data apps you can open, read and change in your browser.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/micro-quant/samples?label=release)](https://github.com/micro-quant/samples/releases/latest)
[![CI](https://github.com/micro-quant/samples/actions/workflows/ci.yml/badge.svg?branch=aimain)](https://github.com/micro-quant/samples/actions/workflows/ci.yml)
[![Discord](https://img.shields.io/badge/Discord-join%20us-5865F2?logo=discord&logoColor=white)](https://discord.gg/JAra84ZFuR)

**[Browse the samples](https://dagboard.ai/samples/?ref=github)** · **[Open one: CO2 at Mauna Loa](https://dagboard.ai/samples/co2-at-mauna-loa)** · **[The dagboard.ai app's repository](https://github.com/micro-quant/dagboard)**

The example bricks and the sample dagboards of dagboard.ai and microQuant.
A brick is a plain Python or R function that a dagboard runs as one of its nodes, and a dagboard is a data app built from bricks.
The dagboard.ai app loads this repo as one of its default sources, and shows its samples in its gallery.

The repo is a dagboard.ai workspace in format 4, the layout the app reads a workspace, a source or a library from:

| Path | What |
|---|---|
| `settings.json` | The workspace's settings: its name, its version, which is the libraries', and its libraries' names, `examples` and `rexamples` |
| `pyenv.json` | What the Python library needs of the app's managed Python environment: its release, Python, the packages its bricks import with their floors, and the modules a browser can't run (`browserExclude`) |
| `renv.json` | What the R library needs of the app's webR environment: its release, R and the packages its bricks load |
| [`logicbricks/python/examples/`](logicbricks/python/examples/README.md) | The example bricks in Python: package `examples`, distribution `microquant-examples` |
| [`logicbricks/r/rexamples/`](logicbricks/r/rexamples/README.md) | The example bricks in R, which the app runs in webR: R package `rexamples` |
| [`dagboards/`](dagboards/README.md) | The sample dagboards, each a `.dgb` file, and their index |
| `answers/` | The recorded answers of the web APIs that some samples' bricks call, which their tests replay |
| `requirements.in`, `requirements.txt` | The packages the Python library's bricks import, with their floors, and their pins, which CPython installs |

A brick's id is its library's name and its module path: `logicbricks/python/examples/stats/ols.py` is `examples.stats.ols`, and `logicbricks/r/rexamples/inst/bricks/ts/stl.R` is `rexamples.ts.stl`.
The folders are named after the libraries, so a module's import name is its path from `logicbricks/python/`.

## Test

From the repo's root, whose `conftest.py` puts `logicbricks/python` on `sys.path`:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt pytest
python -m pytest -m "not slow"
```

It runs the Python library's tests, `pyenv_test.py`, which checks that `pyenv.json` agrees with `requirements.in` and the bricks' imports, `renv_test.py`, which checks that the R library's `DESCRIPTION` agrees with `settings.json` and `renv.json`, `samples_test.py`, which checks the samples' uses in `dagboards/index.json`, and the release script's tests.
The R library's tests run in webR, through the dagboard.ai workspace's R bridge.

## Releases

A release is the commit tagged `vX.Y.Z`, whose GitHub release holds the Python library's wheel and the `requirements.txt` it's installed with, the R library's source package, the samples in `samples.zip`, the repo as a source in `source.zip`, and a manifest of what changed.
The release workflow tags and publishes each one, and proposes the next version when bricks change ([`release/`](release/README.md)).
Its commit holds the Python library's bricks' description at `.dagboard/libraries/examples.json`, which the app lists them from at the release's tag.

## Licence

The libraries and the sample dagboards are under the Apache License 2.0: see [`LICENSE`](LICENSE).
The recorded answers in `answers/` stay under their sources' own terms: see [`NOTICE`](NOTICE).
