# Licensing review

Reviewed 5 December 2026 against the packages installed for rCad 0.1.0 (Python 3, Linux wheels);
cadquery-ocp-novtk 8.0.1.2.0 (Linux and Windows wheels) and PyOpenGL 4.0.0 on 28 December 2026.
`python -m rcad.licenses` lists every package rCad needs, as installed, with its licence, and
names anything not reviewed here; `tests/test_licenses.py` fails when one turns up, so a new
dependency (or a dependency that changes its licence) gets looked at before it ships.

This is an engineering review, not legal advice.

## What it comes to

- **rCad is GPL-3.0-or-later.** The full text is in `LICENSE`, and `pyproject.toml` says
  `license = "GPL-3.0-or-later"`.
- **The sketch solver is GPL-3.0.** `rcad/sketch.py` imports `py_slvs` (SolveSpace's libslvs) on
  every start, and every sketch is solved with it. A distributed rCad that includes it is one work
  with GPL-3.0 code in it, so the whole has to be distributable under the GPL-3.0's terms.
- **Everything else is compatible with that.** The rest is permissive (Apache-2.0, BSD, MIT, ISC,
  PSF) or weak copyleft (LGPL-3.0 for Qt/PySide6, LGPL-2.1 with an exception for OpenCascade,
  MPL-2.0 for certifi). All of these can go into a GPL-3.0 program.
- **One package states no licence in its wheel.** `bd-materials` (pulled in and imported by
  build123d) has none in its metadata and no licence file, but its repository
  (github.com/bernhard-42/bd_materials) is Apache-2.0 with a LICENSE file; builds carry that file.

## Choosing rCad's licence

GPL-3.0-or-later was chosen (5 December 2026). The options that were weighed:

| Option | What it means | Fits the dependencies as they are? |
|---|---|---|
| **GPL-3.0-or-later** (recommended) | rCad and the solver under the same terms; anyone may share and change it, and changed versions they distribute stay open | Yes, with nothing to replace |
| MIT or Apache-2.0 for rCad's own files | Others may reuse rCad's code freely, but any build that includes py-slvs is still distributed under the GPL-3.0 as a whole; the two licences have to be explained side by side | Yes, but confusing; the GPL still governs every build you ship |
| Permissive throughout | Needs a sketch solver under a permissive licence (written or found) to replace libslvs: a large change to the core of sketching | No |
| Proprietary / commercial | Not possible while libslvs is used, unless SolveSpace's copyright holders license it otherwise | No |

## Dependencies by kind

### Strong copyleft

| Package | Licence | Notes |
|---|---|---|
| py-slvs 1.0.6 (SolveSpace libslvs) | GPL-3.0 | The constraint solver; imported by `rcad/sketch.py` |

### Weak copyleft

| Package | Licence | Notes |
|---|---|---|
| PySide6, Shiboken6 6.12 (Qt 6; with pyside6-essentials, pyside6-addons, pyside6-pdf and pyside6-webengine from PyPI) | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | A GPL-3.0 rCad can use them under the GPL-3.0; under the LGPL, Qt's libraries must stay replaceable |
| OpenCascade 8.0.1 (inside cadquery-ocp-novtk) | LGPL-2.1 with the OCCT exception | The OCP bindings around it are Apache-2.0. Since 8.0.1.2.0 the wheel states both (Apache-2.0 AND LGPL-2.1-only WITH OCCT-exception-1.0); before, only Apache-2.0. What it contains is the same |
| certifi | MPL-2.0 | Ship it unchanged and say where its source is |

### Permissive

build123d, cadquery-ocp-proxy, ocp-gordon, ocpsvg, anytree, asttokens,
requests, threejs-materials (Apache-2.0); packaging (Apache-2.0 OR BSD-2-Clause); numpy
(BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0; 2.6 without the Zlib part, libdivide); PyOpenGL (4.0.0 states BSD-3-Clause;
its terms are those of 3.1.10), scipy, sympy, mpmath, lib3mf,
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
| bd-materials 0.2.4 | (0.2.6 states Apache-2.0 itself.) No licence in the 0.2.4 package; its repository's LICENSE is Apache-2.0 (copied into `packaging/licenses/`, and into builds) |

### Native libraries inside the OpenCascade wheel

The cadquery-ocp-novtk wheel carries its own copies of these, which a bundled build ships too. They
were identified from the wheel's software bill of materials, and their licences are the upstream
projects' own. From 8.0.1.2.0 the wheel also carries their licence texts, a `THIRD-PARTY-NOTICES.txt`
and a `CORRESPONDING-SOURCE.txt` (where the source of each is); builds copy them all.

In the Linux wheel:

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

In the Windows wheel (8.0.1.2.0):

| Library | Licence |
|---|---|
| FreeImage 3.18 | GPL-2.0 or GPL-3.0 or the FreeImage Public Licence (choose GPL-3.0 with a GPL rCad) |
| LibRaw 0.22 | LGPL-2.1 |
| FreeType 2.12 | FreeType Licence or GPL-2.0 |
| Lerc | Apache-2.0 |
| OpenEXR 3.5, Imath, libwebp, zstd | BSD-3-Clause |
| OpenJPEG 2.5, OpenJPH | BSD-2-Clause |
| libjpeg-turbo, libpng, libtiff, zlib, libdeflate, Little CMS 2, xz (liblzma) | Permissive (their own licences: IJG/BSD/zlib, libpng, libtiff, zlib, MIT, MIT, 0BSD) |
| msvcp140, vcomp140 (Microsoft Visual C++ runtime) | Microsoft's own terms, not open source. Relied on as compiler runtime under the GPL-3.0's System Libraries exception (§1); ship them unchanged |

Compiled into both: RapidJSON (MIT; its JSON-licensed test files aren't part of what is compiled) and
pybind11 (BSD-3-Clause).

Tools used only for development and tests (pytest and its dependencies) are not shipped.

## When distributing builds

`packaging/build.py` (see the README) does most of this: it collects the licence texts into the
build's `licenses/` folder (rCad's, each package's own files, and from `packaging/licenses/` the
standard LGPL-3.0, LGPL-2.1, Apache-2.0 and MPL-2.0 texts for packages whose wheels carry none),
writes `THIRD-PARTY.txt` and `SOURCE.txt`, keeps Qt and OpenCascade as separate libraries (a
one-folder build), and the app's ℹ About window names them. A release build stops while any text is
missing. None is missing now: the texts the wheels leave out (the Open CASCADE exception,
bd-materials' Apache-2.0 LICENSE, PyOpenGL's BSD notice) were taken from their sources into
`packaging/licenses/` (its README says from where).

Publish each build next to the source it was made from (a release on the same tag): that is how
`SOURCE.txt` offers the source (GPL-3.0 §6(d)).

These apply to every build that includes libslvs, Qt and OpenCascade:

1. Give the complete source of rCad and of libslvs (py-slvs) with each build, or a written offer of
   it (GPL-3.0 §6).
2. Include the licence texts: GPL-3.0, LGPL-3.0, LGPL-2.1 with the OCCT exception, MPL-2.0,
   Apache-2.0, and the BSD, MIT and ISC notices of the packages above. A `licenses/` folder in the
   build, collected from each package's metadata, will do it.
3. Keep Qt and OpenCascade as shared libraries the user can replace. A one-folder PyInstaller-style
   build does this; don't link them statically.
4. Say in the app or its documentation that it uses Qt, OpenCascade and SolveSpace, under which
   licences, and where their source is.
5. The Open CASCADE exception asks for a prominent notice that rCad uses Open CASCADE Technology:
   the About window and the README say so.
