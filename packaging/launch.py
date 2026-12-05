"""What an installed rCad build runs (packaging/rcad.spec builds it with PyInstaller).

    rcad                 the app
    rcad --self-test [LOG]   checks the build works without a screen: solves a sketch (SolveSpace),
                             builds and exports a part (OpenCascade), rebuilds in the background
                             process, and makes a window offscreen (Qt); says "rCad self-test: ok"
                             (also into the file LOG: a Windows build has no console) and exits 0
"""
import multiprocessing
import os
import sys
import tempfile
import time


LOG = None


def say(text: str):
    if sys.stdout is not None:
        print(text)
    if LOG:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")


def self_test() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from rcad.kernel import Document, Feature
    from rcad.sketch import Constraint, Sketch, standard_plane
    from rcad.worker import RebuildWorker

    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 20, 10)
    sk.constraints.append(Constraint("fixed", [0]))
    if not sk.solve():
        say(f"rCad self-test: the sketch solver failed ({sk.status})")
        return 1
    doc = Document([Feature("sketch", "Base", sketch=sk), Feature("extrude", sketch_ref=0, value=5.0)])
    doc.rebuild()
    if doc.errors or doc.part is None or abs(doc.part.volume - 1000.0) > 1e-6:
        say(f"rCad self-test: the part wasn't built ({doc.errors})")
        return 1
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "part.step")
        doc.export(path)
        if os.path.getsize(path) < 1000:
            say("rCad self-test: the STEP file is empty")
            return 1
    worker = RebuildWorker()
    worker.submit(doc.to_dict())
    end = time.time() + 120
    got = None
    while got is None and time.time() < end:
        got = worker.poll()
        time.sleep(0.05)
    worker.close()
    if not got or got[0] != "ok":
        say(f"rCad self-test: the background rebuild failed ({got})")
        return 1
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from rcad.app import MainWindow
    w = MainWindow()
    w.doc = doc
    w.rebuild()
    if w.doc.part is None:
        say("rCad self-test: the window didn't show the part")
        return 1
    say("rCad self-test: ok")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()  # (the background rebuild process starts this program again)
    if "--self-test" in sys.argv:
        k = sys.argv.index("--self-test")
        LOG = sys.argv[k + 1] if k + 1 < len(sys.argv) else None
        try:
            code = self_test()
        except Exception as e:  # (a library missing from the build, most likely)
            import traceback
            say(f"rCad self-test: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            code = 1
        if sys.stdout is not None:
            sys.stdout.flush()
        os._exit(code)  # (not waiting on Qt and OpenGL to tear down)
    from rcad.app import main
    main()
