# Licence texts for builds

`rcad.licenses.collect` copies these into a build for packages whose wheels don't carry their own
licence text (see `TEXTS` in `rcad/licenses.py`). Where each came from (5 December 2026):

| File | For | Source |
|---|---|---|
| `LGPL-3.0-only.txt`, `LGPL-2.1-only.txt`, `Apache-2.0.txt`, `MPL-2.0.txt` | Qt for Python, OpenCascade, OCP, certifi | The SPDX licence texts |
| `OCCT-exception-1.0.txt` | OpenCascade | `OCCT_LGPL_EXCEPTION.txt` in github.com/Open-Cascade-SAS/OCCT |
| `bd-materials-LICENSE.txt` | bd-materials (Apache-2.0) | `LICENSE` in github.com/bernhard-42/bd_materials (its wheel has none) |
| `PyOpenGL-license.txt` | PyOpenGL (BSD) | `license.txt` in the PyOpenGL 3.1.10 source distribution on PyPI (the 4.0.0 wheel carries its own copy, with the same terms) |

The GPL-3.0 text is rCad's own `LICENSE`.
