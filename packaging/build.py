"""Build rCad as a folder that runs without Python: dist/rcad/ with the program (rcad, or rcad.exe on
Windows), the libraries beside it, and licenses/ with every licence text it has to carry
(see LICENSES.md). Build on Linux for Linux and on Windows for Windows.

    pip install -e .[build]
    python packaging/build.py            a release build: stops if a licence text is missing
    python packaging/build.py --dev      a build to try out: says what is missing, and goes on

It then runs the build's self-test (rcad --self-test: the sketch solver, OpenCascade, the background
rebuild and Qt) and packs the folder as dist/rcad-VERSION-PLATFORM.tar.gz (.zip on Windows).
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from rcad import licenses  # noqa: E402


HOST_QT = ("QT_PLUGIN_PATH", "QML2_IMPORT_PATH", "QML_IMPORT_PATH", "QT_QPA_PLATFORMTHEME", "QT_STYLE_OVERRIDE")


def version() -> str:
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)["project"]["version"]


def platform_name() -> str:
    system = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}.get(platform.system(), platform.system().lower())
    return f"{system}-{platform.machine().lower()}"


def qt_from_wheel() -> str:
    """"" when PySide6 carries its own Qt (the wheel from PyPI); else why the build would take in the
    system's Qt instead (a Linux distribution's PySide6, seen through a venv with system packages),
    and with it the desktop's Qt plugins and their libraries."""
    import PySide6
    here = os.path.dirname(PySide6.__file__)
    if os.path.isdir(os.path.join(here, "Qt")) or os.name == "nt" and os.path.exists(os.path.join(here, "Qt6Core.dll")):
        return ""
    return (f"PySide6 here ({here}) uses the system's Qt, so the build would carry the system's Qt, its plugins "
            "and their libraries: build in a venv without system site packages, with PySide6 from PyPI")


def check_licences(dev: bool) -> list[str]:
    """Problems with the licences: unreviewed packages and missing texts (checked into a scratch
    folder before the long build). A release build stops on any."""
    problems = [f"not reviewed: {m}" for m in licenses.unreviewed()]
    with tempfile.TemporaryDirectory() as scratch:
        problems += [f"missing: {m}" for m in licenses.collect(scratch, ROOT)]
    if problems:
        print("Licences:\n  " + "\n  ".join(problems), flush=True)
        if not dev:
            print("A release build needs these settled first (see LICENSES.md); --dev builds anyway.")
    return problems


def build(dev: bool = False) -> int:
    problems = check_licences(dev)
    qt = qt_from_wheel()
    if qt:
        print(f"Qt: {qt}.", flush=True)
        problems.append(qt)
    if problems and not dev:
        return 2
    dist, work = os.path.join(ROOT, "dist"), os.path.join(ROOT, "build", "pyinstaller")
    # only Qt for Python's own Qt goes in: a desktop's settings (KDE sets QT_PLUGIN_PATH) would bring the
    # system's Qt plugins, and with them the system's Qt, GTK and image libraries
    clean = {k: v for k, v in os.environ.items() if k not in HOST_QT}
    subprocess.run([sys.executable, "-m", "PyInstaller", os.path.join(ROOT, "packaging", "rcad.spec"), "--noconfirm",
                    "--clean", "--distpath", dist, "--workpath", work], check=True, cwd=ROOT, env=clean)
    folder = os.path.join(dist, "rcad")
    licenses.collect(os.path.join(folder, "licenses"), ROOT)
    shutil.copyfile(os.path.join(ROOT, "LICENSE"), os.path.join(folder, "LICENSE.txt"))
    if problems:
        with open(os.path.join(folder, "licenses", "MISSING.txt"), "w", encoding="utf-8") as fh:
            fh.write("A development build: these licence texts are still to be added before it is passed on.\n\n"
                     + "\n".join(problems) + "\n")
    exe = os.path.join(folder, "rcad.exe" if os.name == "nt" else "rcad")
    log = os.path.join(work, "self-test.log")
    if os.path.exists(log):
        os.remove(log)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    test = subprocess.run([exe, "--self-test", log], env=env, timeout=600)
    said = open(log, encoding="utf-8").read().strip() if os.path.exists(log) else "(nothing said)"
    print(said, flush=True)
    if test.returncode != 0:
        print(f"The build's self-test failed (exit {test.returncode}).")
        return 1
    name = f"rcad-{version()}-{platform_name()}{'-dev' if problems else ''}"
    packed = shutil.make_archive(os.path.join(dist, name), "zip" if os.name == "nt" else "gztar", dist, "rcad")
    size = sum(os.path.getsize(p) for d, _s, fs in os.walk(folder) for p in (os.path.join(d, f) for f in fs)
               if not os.path.islink(p))  # (PyInstaller links some libraries to others)
    print(f"Built {folder} ({size / 1e6:.0f} MB) and {packed} ({os.path.getsize(packed) / 1e6:.0f} MB).")
    return 0


if __name__ == "__main__":
    sys.exit(build(dev="--dev" in sys.argv))
