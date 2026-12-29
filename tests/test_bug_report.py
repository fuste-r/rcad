"""The log of unexpected errors and crashes, the notice, and File → Report a bug."""
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rcad import bug_report, errors
from rcad.about import version
from rcad.kernel import Feature
from rcad.sketch import Sketch, standard_plane

ROOT = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def log():
    def clean():
        errors.closed()
        errors.listener = None
        errors._seen.clear()
        for f in errors.folder().glob("*"):
            f.unlink()
    clean()
    yield
    clean()


@pytest.fixture
def win(monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    from rcad.app import MainWindow
    w = MainWindow()
    w.resize(1000, 700)
    return w


def boom(text="kaput"):
    try:
        raise RuntimeError(text)
    except RuntimeError:
        errors._hook(*sys.exc_info())


HOME = os.path.expanduser("~")


@pytest.mark.parametrize("text, left", [
    (f"can't open '{HOME}/3D Models/My part.rcad'", "can't open '<file>'"),
    (f"can't open {HOME}/3D Models/My part.rcad: denied", "can't open <file>: denied"),
    ("no such file: C:\\Users\\Someone\\My Parts\\a.step", "no such file: <file>"),
    ("[Errno 2] No such file: 'C:\\\\Users\\\\Someone\\\\x'", "[Errno 2] No such file: '<file>'"),
    ("read \\\\server\\share\\thing.stl", "read <file>"),
    ("at /media/usb/things/deep here", "at <file> here"),
    ("the file 'Secret plan.stl' is empty", "the file '<file>' is empty"),
    ("half = width / 2 + a/b", "half = width / 2 + a/b"),
    ("Fillet radius 3.5 mm is too large", "Fillet radius 3.5 mm is too large"),
    (f'  File "{ROOT}/rcad/app.py", line 12, in go', '  File "rcad/app.py", line 12, in go'),
    ('  File "C:\\Users\\Me\\env\\Lib\\site-packages\\build123d\\topo.py", line 1, in f',
     '  File "build123d/topo.py", line 1, in f'),
    ('  File "/usr/lib/python3.14/json/decoder.py", line 3 in g', '  File "json/decoder.py", line 3 in g'),
    ('  File "/home/x/my scripts/a.py", line 3 in g', '  File "<file>", line 3 in g'),
    ('  Binary file "/home/x/venv/lib/libTKernel.so.8.0", at Foo+0x1f [0x7f]', '  Binary file "libTKernel.so.8.0", at Foo+0x1f [0x7f]'),
])
def test_folders_and_file_names_are_left_out(text, left):
    assert errors.scrub(text) == left


def test_the_same_error_is_written_once_and_counted(monkeypatch):
    heard = []
    errors.listener = heard.append
    errors.install("1.2")
    monkeypatch.setattr(errors, "_previous", (lambda *a: None, lambda *a: None))
    for _ in range(100):
        boom()
    boom("other")
    got = errors.entries()
    assert len(got) == 2 == len(heard) and got[0]["version"] == "1.2" and errors.times(got[0]) == 100
    assert "RuntimeError: kaput" in got[0]["text"] and HOME not in got[0]["text"]


def test_the_log_stays_small_and_a_broken_line_is_passed_over(monkeypatch):
    monkeypatch.setattr(errors, "MAX_BYTES", 20_000)
    monkeypatch.setattr(errors, "MAX_KINDS", 1000)
    for k in range(300):
        errors.record("error", f"{k} " + "x" * 200)
    assert errors.log_file().stat().st_size < 25_000 and errors.entries()[-1]["text"].startswith("299 ")
    with open(errors.log_file(), "a") as fh:
        fh.write('{"time": 1, "te\n')
    assert errors.entries()[-1]["text"].startswith("299 ")
    start = time.perf_counter()
    for long in ("y" * 500_000, "/a b" * 100_000, "'/" * 100_000, "word " * 100_000, ("z" * 900 + "\n") * 2000):
        assert len(errors.record("error", long)["text"]) < errors.MAX_TEXT + 20
    assert time.perf_counter() - start < 2


def test_closing_properly_leaves_no_crash():
    hooks = sys.excepthook
    assert errors.install() is None and list(errors.folder().glob("crash-*"))
    errors.closed()
    assert not list(errors.folder().glob("crash-*")) and sys.excepthook is hooks


# -- in processes of their own
def run(code: str, tmp_path, **env):
    e = {**os.environ, "XDG_DATA_HOME": str(tmp_path), "PYTHONPATH": str(ROOT), **env}
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=e, capture_output=True, text=True, timeout=40)


def test_a_crash_is_found_at_the_next_start(tmp_path, monkeypatch):
    p = run("""
        import faulthandler
        from rcad import errors
        errors.install("1")
        faulthandler._sigsegv()
    """, tmp_path)
    assert p.returncode != 0
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    crash = errors.install("1")
    assert crash["kind"] == "crash" and "Segmentation fault" in crash["text"] and str(ROOT) not in crash["text"]
    errors.closed()
    assert errors.install("1") is None  # told once


def test_a_run_ended_from_outside_isnt_a_crash(tmp_path, monkeypatch):
    run("import os; from rcad import errors; errors.install('1'); os.kill(os.getpid(), 9)", tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert list(errors.folder().glob("crash-*")) and errors.install("1") is None
    assert [f.name for f in errors.folder().glob("crash-*")] == [f"crash-{os.getpid()}.txt"]


def test_errors_in_buttons_drawing_and_threads_are_caught_by_the_real_app(tmp_path):
    p = run("""
        import sys, threading
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication, QPushButton
        from rcad import app, errors
        def go():
            w = next(x for x in QApplication.topLevelWidgets() if isinstance(x, app.MainWindow))
            b = QPushButton(w); b.clicked.connect(lambda: 1 / 0); b.click()
            class Bad(QPushButton):
                def paintEvent(self, e): raise KeyError("paint")
            bad = Bad(w); bad.show()
            t = threading.Thread(target=lambda: [][1]); t.start(); t.join()
            def look():
                print("NOTICE", w.bugs.notice.isVisible(), w.bugs.notice.text.text())
                print("KINDS", [e["text"].splitlines()[-1] for e in errors.entries()])
                w.dirty = False
                w.close()
                QApplication.quit()
            QTimer.singleShot(300, look)
        app.MainWindow.start_fresh = lambda self: QTimer.singleShot(300, go)  # (once the app is running)
        sys.argv = ["rcad"]
        app.main()
    """, tmp_path, RCAD_INLINE_REBUILD="1")
    assert "NOTICE True Something went wrong in rCad" in p.stdout, p.stdout + p.stderr
    for what in ("ZeroDivisionError", "KeyError: 'paint'", "IndexError"):
        assert what in p.stdout
    assert p.returncode == 0 and not list(tmp_path.glob("rcad/logs/crash-*"))


def test_a_window_that_cant_be_made_is_reported(tmp_path):
    p = run("""
        import sys
        from rcad import app, bug_report, errors
        def bad(self): raise OSError("no window")
        app.MainWindow.__init__ = bad
        bug_report.BugReport.exec = lambda self: print("SHOWN", "no window" in self.details.toPlainText())
        app.main()
    """, tmp_path)
    assert "SHOWN True" in p.stdout and p.returncode == 1, p.stdout + p.stderr


def test_the_rebuild_process_failing_is_logged(win, monkeypatch):
    w = win
    errors.install("1")
    monkeypatch.setattr(type(w), "background_rebuilds", True)
    sk = Sketch(standard_plane("XY"))
    sk.add_rect(0, 0, 20, 10)
    w.doc.add(Feature("sketch", "Base", sketch=sk))
    w.doc.add(Feature("extrude", sketch_ref=0, value=5.0))
    assert w.rebuild() and not errors.entries()
    w._worker.delay = 30
    QTimer.singleShot(200, lambda: os.kill(w._worker._proc.pid, 11))  # it crashes in the middle of one
    w.doc.features[1].value = 6.0
    w.doc.features[1].version += 1
    assert w.rebuild() and w.doc.part.volume == pytest.approx(1200)  # done here instead
    e, = errors.entries()
    assert e["kind"] == "rebuild" and "the rebuild process ended" in e["text"] and "Segmentation fault" in e["text"]
    w._worker.delay = 0
    w._worker.close()
    assert not list(errors.folder().glob("rebuild-*"))


# -- the notice and the report
def test_the_notice_opens_the_report(win):
    w = win
    w.show()
    e = errors.record("error", "Traceback…\nRuntimeError: kaput")
    QTest.qWait(20)
    n = w.bugs.notice
    assert n.isVisible() and n.y() + n.height() <= w.view.height()
    w.recovery.notice.text.setText("Unsaved work")
    w.recovery.notice.show()
    w.recovery.notice._place()
    QTest.qWait(20)
    assert not n.geometry().intersects(w.recovery.notice.geometry())
    QTest.mouseClick(n.report, Qt.LeftButton)
    d = w.bugs.dialog
    assert d.isVisible() and not n.isVisible() and "RuntimeError: kaput" in d.details.toPlainText()
    d.happened.setPlainText("I clicked")
    assert w.bugs.open(e) is d and d.happened.toPlainText() == "I clicked"  # what was written stays
    d.close()
    assert w.bugs.open() is not d


def test_what_the_report_says(win):
    w = win
    w.path = "/somewhere/Secret Invention.rcad"
    w.doc.features[:] = [Feature("extrude", "My secret step", sketch_ref=-1)]
    w.doc.errors = {0: "no profile in Secret Invention"}
    old = errors.record("error", "an older one")
    text = bug_report.details(w)
    for part in (f"rCad: {version()}, from source", "System: ", "PySide6 ", "build123d ", "Graphics: ", "Model: 1 extrude",
                 "- extrude: no profile in <file>", old["text"]):
        assert part in text
    assert "ecret" not in text and "unknown (" not in text and HOME not in text
    assert re.search(r"at [0-9a-f]{9}\n", text) or not (ROOT / ".git").is_dir()
    assert text.count("an older one") == bug_report.details(w, old).count("an older one") == 1


def test_the_link_fills_in_the_issue_form(win, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: opened.append(bytes(u.toEncoded()).decode()) or True)
    d = win.bugs.open()
    d.title.setText("Fillet & chamfer #1 fails + more")
    d.happened.setPlainText("1. Ø 5 hole\n2. 100% broken?")
    d.open_issue()
    q = parse_qs(urlsplit(opened[0]).query)
    assert opened[0].startswith("https://github.com/fuste-r/rcad/issues/new?") and q["template"] == ["bug_report.yml"]
    assert q["title"] == ["Fillet & chamfer #1 fails + more"] and q["happened"] == ["1. Ø 5 hole\n2. 100% broken?"]
    assert q["details"] == [d.details.toPlainText().strip()]
    form = (ROOT / ".github/ISSUE_TEMPLATE/bug_report.yml").read_text(encoding="utf-8")
    assert all(f"id: {k}\n" in form for k in q if k not in ("template", "title"))


@pytest.mark.parametrize("happened, info", [("short", "Ø long " * 3000), ("Ø long " * 3000, "info"), ("é" * 9000, "é" * 9000)])
def test_too_long_for_a_link(win, monkeypatch, happened, info):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: opened.append(u) or True)
    url, whole = bug_report.issue_url("t" * 500, happened, info)
    assert not whole and len(url) <= bug_report.MAX_URL and "shortened" in url
    d = win.bugs.open()
    d.happened.setPlainText(happened)
    d.details.setPlainText(info)
    d.open_issue()
    assert "shortened" in d.said.text() and info.strip() in QGuiApplication.clipboard().text()


def test_no_browser(win, monkeypatch):
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: False)
    d = win.bugs.open()
    d.open_issue()
    assert "didn't open" in d.said.text() and "rCad: " in QGuiApplication.clipboard().text()


def test_its_in_the_file_menu(win):
    a = next(a for a in win.ribbon.file_menu.actions() if a.text() == "Report a bug…")
    assert not a.icon().isNull()
    a.trigger()
    assert win.bugs.dialog.isVisible()
