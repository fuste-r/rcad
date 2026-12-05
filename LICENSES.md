# Licensing review

Reviewed 5 December 2026 against the packages installed for rCad 0.1.0 (Python 3, Linux wheels).
`python -m rcad.licenses` lists every package rCad needs, as installed, with its licence, and
names anything not reviewed here; `tests/test_licenses.py` fails when one turns up, so a new
dependency (or a dependency that changes its licence) gets looked at before it ships.

This is an engineering review, not legal advice.

## What it comes to

- **rCad has no licence yet.** There is no `LICENSE` file and no `license` in `pyproject.toml`, so
  nobody else may copy or redistribute it. One has to be chosen before builds are distributed.
- **The sketch solver is GPL-3.0.** `rcad/sketch.py` imports `py_slvs` (SolveSpace's libslvs) on
  every start, and every sketch is solved with it. A distributed rCad that includes it is one work
  with GPL-3.0 code in it, so the whole has to be distributable under the GPL-3.0's terms.
- **Everything else is compatible with that.** The rest is permissive (Apache-2.0, BSD, MIT, ISC,
  PSF) or weak copyleft (LGPL-3.0 for Qt/PySide6, LGPL-2.1 with an exception for OpenCascade,
  MPL-2.0 for certifi). All of these can go into a GPL-3.0 program.
- **One package states no licence.** `bd-materials` (pulled in and imported by build123d) has no
  licence in its metadata and no licence file. Check its repository
  (github.com/bernhard-42/bd_materials) or ask its author before shipping it.

## Choosing rCad's licence

| Option | What it means | Fits the dependencies as they are? |
|---|---|---|
| **GPL-3.0-or-later** (recommended) | rCad and the solver under the same terms; anyone may share and change it, and changed versions they distribute stay open | Yes, with nothing to replace |
| MIT or Apache-2.0 for rCad's own files | Others may reuse rCad's code freely, but any build that includes py-slvs is still distributed under the GPL-3.0 as a whole; the two licences have to be explained side by side | Yes, but confusing; the GPL still governs every build you ship |
| Permissive throughout | Needs a sketch solver under a permissive licence (written or found) to replace libslvs: a large change to the core of sketching | No |
| Proprietary / commercial | Not possible while libslvs is used, unless SolveSpace's copyright holders license it otherwise | No |

Once chosen: add a `LICENSE` file with the full text, `license = "…"` (an SPDX expression) in
`pyproject.toml`, and a line in the README.

## Dependencies by kind

### Strong copyleft

| Package | Licence | Notes |
|---|---|---|
| py-slvs 1.0.6 (SolveSpace libslvs) | GPL-3.0 | The constraint solver; imported by `rcad/sketch.py` |

### Weak copyleft

| Package | Licence | Notes |
|---|---|---|
| PySide6, Shiboken6 6.12 (Qt 6) | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | A GPL-3.0 rCad can use them under the GPL-3.0; under the LGPL, Qt's libraries must stay replaceable |
| OpenCascade 8.0.1 (inside cadquery-ocp-novtk) | LGPL-2.1 with the OCCT exception | The wheel's own licence (Apache-2.0) covers only the OCP bindings |
| certifi | MPL-2.0 | Ship it unchanged and say where its source is |

### Permissive

build123d, cadquery-ocp-novtk and cadquery-ocp-proxy (the bindings), ocp-gordon, ocpsvg, anytree, asttokens,
requests, threejs-materials (Apache-2.0); packaging (Apache-2.0 OR BSD-2-Clause); numpy
(BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0); PyOpenGL, scipy, sympy, mpmath, lib3mf,
prompt-toolkit, ipython-pygments-lexers (BSD); scikit-learn, ipython, traitlets, matplotlib-inline,
joblib, threadpoolctl, idna, webcolors, cloudpickle, colorama, psutil (BSD-3-Clause); pygments,
wrapt (BSD-2-Clause); pexpect, ptyprocess (ISC); pillow (MIT-CMU); typing-extensions (PSF-2.0);
ezdxf, fonttools, svgpathtools, svgelements, svgwrite, trianglesolver, typing-inspect,
mypy-extensions, marshmallow, dataclasses-json, deprecated, pygltflib, platformdirs,
charset-normalizer, urllib3, narwhals, jedi, parso, executing, pure-eval, stack-data, wcwidth,
pyparsing (MIT).

### Not stated

| Package | Notes |
|---|---|
| bd-materials 0.2.4 | No licence in the package. Needed by build123d and loaded at start, so a build would ship it |

### Native libraries inside the OpenCascade wheel

The cadquery-ocp-novtk wheel carries its own copies of these, which a bundled build ships too. They
were identified from the wheel's software bill of materials, and their licences are the upstream
projects' own:

| Library | Licence |
|---|---|
| FreeImage 3.17 | GPL-2.0 or GPL-3.0 or the FreeImage Public Licence (choose GPL-3.0 with a GPL rCad) |
| LibRaw 0.19 | LGPL-2.1 or CDDL-1.0 |
| libgomp (GCC 8) | GPL-3.0 with the GCC Runtime Library Exception |
| FreeType 2.9 | FreeType Licence or GPL-2.0 |
| OpenEXR / IlmBase 2.2, libwebp, libuuid | BSD-3-Clause |
| OpenJPEG 2.4 | BSD-2-Clause |
| libjpeg-turbo, libpng, libtiff, bzip2, JasPer, Little CMS 2, fontconfig, fmt, jxrlib | Permissive (their own licences: IJG/BSD, libpng, libtiff, bzip2, JasPer, MIT, MIT-like, MIT, BSD-2-Clause) |
| xz (liblzma) | Public domain / 0BSD |

Tools used only for development and tests (pytest and its dependencies) are not shipped.

## When distributing builds

These apply whichever licence rCad gets, as long as libslvs, Qt and OpenCascade are in it:

1. Give the complete source of rCad and of libslvs (py-slvs) with each build, or a written offer of
   it (GPL-3.0 §6).
2. Include the licence texts: GPL-3.0, LGPL-3.0, LGPL-2.1 with the OCCT exception, MPL-2.0,
   Apache-2.0, and the BSD, MIT and ISC notices of the packages above. A `licenses/` folder in the
   build, collected from each package's metadata, will do it.
3. Keep Qt and OpenCascade as shared libraries the user can replace. A one-folder PyInstaller-style
   build does this; don't link them statically.
4. Say in the app or its documentation that it uses Qt, OpenCascade and SolveSpace, under which
   licences, and where their source is.
5. Settle bd-materials first: find its licence, or have the author add one.
