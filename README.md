# samples

The example bricks and the sample dagboards of dagboard.ai and microQuant.
A brick is a plain Python or R function that a dagboard runs as one of its nodes, and a dagboard is a data app built from bricks.
The dagboard.ai app loads this repo as one of its default sources, and shows its samples in its gallery.

| Folder | What |
|---|---|
| [`py/`](py/README.md) | The example bricks in Python: package `examples`, distribution `microquant-examples` |
| [`r/`](r/README.md) | The example bricks in R, which the app runs in webR: R package `rexamples` |
| [`dagboards/`](dagboards/README.md) | The sample dagboards, each a `.dgb` file, and their index |
| `answers/` | The recorded answers of the web APIs that some samples' bricks call, which their tests replay |

## Test

The Python library, from `py/`:

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt pytest
python -m pytest -m "not slow"
```

The R library's tests run in webR, through the dagboard.ai workspace's R bridge.

## Releases

A release is the commit tagged `vX.Y.Z`, whose GitHub release holds the Python library's wheel, the R library's source package, the samples in `samples.zip` and a manifest of what changed.
The release workflow tags and publishes each one, and proposes the next version when bricks change ([`release/`](release/README.md)).
Its commit holds the Python library's bricks' description at `.dagboard/libraries/examples.json`, which the app lists them from at the release's tag.

## Licence

The libraries and the sample dagboards are under the Apache License 2.0: see [`LICENSE`](LICENSE).
The recorded answers in `answers/` stay under their sources' own terms: see [`NOTICE`](NOTICE).
