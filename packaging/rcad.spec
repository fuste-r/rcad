# PyInstaller spec for a one-folder rCad build (Linux or Windows; built on each, for each).
# Run through packaging/build.py, which also puts the licence texts in and checks the build.
import os
import subprocess

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas, binaries, hidden = [], [], []
for package in ("OCP", "build123d", "bd_materials", "threejs_materials", "ocpsvg", "ocp_gordon", "py_slvs",
                "ezdxf", "lib3mf", "svgpathtools", "svgelements", "trianglesolver", "anytree", "pygltflib"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hidden += h
binaries += collect_dynamic_libs("OCP")
hidden += ["rcad.worker", "scipy.sparse.csgraph", "OpenGL.platform.glx", "OpenGL.platform.egl", "OpenGL.platform.win32",
           "OpenGL.arrays.numpymodule", "OpenGL.arrays.ctypesarrays"]

# which commit it is made from, for the About window and bug reports (see rcad/about.py)
try:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short=9", "HEAD") + ("+" if git("status", "--porcelain", "--untracked-files=no") else "")
except (OSError, subprocess.CalledProcessError):  # (not from a git copy)
    commit = os.environ.get("GITHUB_SHA", "")[:9]
if commit:
    noted = os.path.join(workpath, "commit.txt")
    os.makedirs(workpath, exist_ok=True)
    with open(noted, "w", encoding="utf-8") as fh:
        fh.write(commit)
    datas.append((noted, "rcad"))

a = Analysis(
    [os.path.join(SPECPATH, "launch.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "pytest", "PyInstaller", "PySide6.QtWebEngineCore", "PySide6.Qt3DCore",
              "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtMultimedia"],
    noarchive=False,
)
# Qt's GTK theme plugin would bring GTK, cairo, glib and more of the system with it; Qt draws its own
# style without it (and nothing else here needs those)
GTK_ONLY = ("libgtk-3", "libgdk-3", "libcairo", "libpango", "libatk", "libgdk_pixbuf", "libepoxy", "libglycin",
            "libtinysparql", "libcloudproviders", "libcanberra", "libatspi")
a.binaries = [b for b in a.binaries if "platformthemes/libqgtk3" not in b[0].replace(os.sep, "/")
              and not os.path.basename(b[0]).startswith(GTK_ONLY)]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,  # one folder: Qt and OpenCascade stay separate, replaceable libraries
    name="rcad",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="rcad")
