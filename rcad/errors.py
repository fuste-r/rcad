"""rCad's own errors, kept in a log on this computer (nothing here sends anything): the ones no code
expected, crashes (written by faulthandler as the program goes down, and found at the next start), and the
rebuild process failing. File → Report a bug shows them (see bug_report).

The log (errors.log in rCad's data folder, one JSON object a line) leaves out folders and file names."""
from __future__ import annotations

import faulthandler
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

KEEP = 50  # entries left when the log is cut back
MAX_BYTES = 300_000  # of log, before it is
MAX_TEXT = 6000  # characters of one entry
MAX_LINE = 1000  # characters of one line of it (a script in one line, say)
MAX_KINDS = 50  # different errors written in one run

listener = None  # called with each new entry (from whatever thread it happened in)
_version = ""
_seen: dict[str, int] = {}  # what was written in this run -> how often it happened
_crash_file = None  # open while rCad runs: faulthandler writes in it
_previous = None  # the hooks before install
_lock = threading.RLock()


def folder() -> Path:
    from PySide6.QtCore import QStandardPaths  # (not needed by the rebuild process)
    base = QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation) or os.path.expanduser("~")
    d = Path(base) / "rcad" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_file() -> Path:
    return folder() / "errors.log"


# -- leaving out what is private
_FILES = r"\.(?:rcad(?:\.bak|-recovery)?|step|stp|iges|igs|brep|stl|3mf|dxf|svg|pdf|png|jpe?g|csv|bak)\b"
_START = r"(?:/|~/|[A-Za-z]:[\\/]|\\\\)"
_FRAME = re.compile(r'^(\s*(?:Binary file|File) )"([^"\n]+)"', re.IGNORECASE)
_RULES = [
    (re.compile(rf"""(["']){_START}[^"'\n]+\1"""), r"\1<file>\1"),
    (re.compile(rf"""(["'])[^"'\n]*{_FILES}\1""", re.IGNORECASE), r"\1<file>\1"),
    (re.compile(rf"""(?<![\w.<]){_START}(?=[\w.])[^"'\n]*?{_FILES}""", re.IGNORECASE), "<file>"),
    (re.compile(rf"""(?<![\w.<:/]){_START}(?:[\w.+@~-]+[\\/])+[^\s"':,;)]*"""), "<file>"),
    (re.compile(rf"""(?<![\w.+()-])[\w.+()-]{{1,200}}{_FILES}""", re.IGNORECASE), "<file>"),
]


def _code_place(path: str) -> str:
    """A code file as said in a traceback, from its package on: rcad/app.py."""
    p = path.replace("\\", "/")
    own = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"
    if p.startswith(own):
        return "rcad/" + p[len(own):]
    for mark in (r".*/(?:site|dist)-packages/", r".*/_internal/", r".*/lib/python[\d.]+t?/"):
        rest = re.sub("^" + mark, "", p, flags=re.IGNORECASE)
        if rest != p:
            return rest
    if re.match(_START, path):
        name = p.rsplit("/", 1)[-1]
        return name if re.search(r"\.(so[\d.]*|dll|pyd|exe)$", name, re.IGNORECASE) else "<file>"
    return path


def scrub(text: str, names=()) -> str:
    """The text without folders and file names. names: more to leave out (the open project's, say)."""
    home = os.path.expanduser("~")
    out = []
    for line in text.split("\n"):
        frame = _FRAME.match(line)
        head = ""
        if frame:
            head, line = f'{frame[1]}"{_code_place(frame[2])}"', line[frame.end():]
        for name in sorted((n for n in names if n), key=len, reverse=True):
            line = line.replace(name, "<file>")
        for rule, new in _RULES[:2]:
            line = rule.sub(new, line)
        if len(home) > 3:
            line = re.sub(re.escape(home) + r"""(?![\w-])[^"'\n:;,]*""", "<file>", line)
        for rule, new in _RULES[2:]:
            line = rule.sub(new, line)
        out.append(head + line)
    return "\n".join(out)


# -- the log
def record(kind: str, text: str) -> dict | None:
    """Write an error in the log and tell the listener. kind: "error", "crash" or "rebuild". The same one
    again in this run is only counted (one in the drawing code can come sixty times a second)."""
    lines = text.strip().split("\n")
    if len(lines) > 400:
        lines = lines[:50] + ["[…]"] + lines[-350:]
    text = scrub("\n".join(ln if len(ln) <= MAX_LINE else ln[:MAX_LINE] + "…" for ln in lines))
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT // 6] + "\n[…]\n" + text[-(MAX_TEXT - MAX_TEXT // 6):]
    with _lock:
        if text in _seen:
            _seen[text] += 1
            return None
        if len(_seen) >= MAX_KINDS:
            return None
        _seen[text] = 1
        entry = {"time": time.time(), "version": _version, "kind": kind, "text": text}
        try:
            file = log_file()
            if file.exists() and file.stat().st_size > MAX_BYTES:
                file.write_text("".join(json.dumps(e) + "\n" for e in entries()[-KEEP:]), encoding="utf-8")
            with open(file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError:
            pass  # (a full disk: it can still be reported from here)
    if listener is not None:
        listener(entry)
    return entry


def entries() -> list[dict]:
    """What is in the log, oldest first."""
    try:
        lines = log_file().read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            e = json.loads(line)
            if isinstance(e["text"], str) and isinstance(e["time"], (int, float)):
                out.append(e)
        except (ValueError, KeyError, TypeError):
            continue  # (a line cut short)
    return out


def times(entry: dict) -> int:
    """How often it happened in this run."""
    return _seen.get(entry["text"], 1)


# -- catching them
def _hook(cls, value, tb):
    if issubclass(cls, Exception):
        try:
            record("error", "".join(traceback.format_exception(cls, value, tb)))
        except Exception:
            pass  # (never an error about an error)
    _previous[0](cls, value, tb)


def _thread_hook(args):
    if args.exc_type is not None and issubclass(args.exc_type, Exception):
        try:
            record("error", "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))
        except Exception:
            pass
    _previous[1](args)


def install(version: str = "") -> dict | None:
    """Start keeping the log. Returns the entry of a crash that ended an earlier run, if there was one."""
    global _version, _previous, _crash_file
    _version = version
    if _previous is None:
        _previous = sys.excepthook, threading.excepthook
        sys.excepthook, threading.excepthook = _hook, _thread_hook
    try:
        crash = _find_crash()
        if _crash_file is None:
            _crash_file = open(folder() / f"crash-{os.getpid()}.txt", "w", encoding="utf-8")
            faulthandler.enable(_crash_file)
    except OSError:
        return None  # (nowhere to write: the errors can still be shown)
    return crash


def closed():
    """rCad is closing as it should: it didn't crash."""
    global _previous, _crash_file
    if _crash_file is not None:
        faulthandler.disable()
        name = _crash_file.name
        _crash_file.close()
        _crash_file = None
        _remove(Path(name))
    if _previous is not None:
        sys.excepthook, threading.excepthook = _previous
        _previous = None


def _remove(file: Path) -> bool:
    try:
        file.unlink()
        return True
    except OSError:
        return False


def _find_crash() -> dict | None:
    """Log what faulthandler wrote for runs that are over. (A run just ended from outside wrote nothing.)"""
    from .recovery import _alive
    found = None
    for file in sorted(folder().glob("*-*.txt")):
        what, _, pid = file.stem.partition("-")
        if what not in ("crash", "rebuild") or not pid.isdigit():
            continue
        if int(pid) == os.getpid():
            if _crash_file is not None:
                continue
        elif os.name != "nt" and _alive(int(pid)):  # (Windows: a file still in use can't be removed)
            continue
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _remove(file) and what == "crash" and text.strip():
            found = record("crash", text) or found
    return found


# -- the rebuild process
def rebuild_file() -> str | None:
    """Where the rebuild process writes what went wrong in it (None when no log is kept)."""
    return str(folder() / f"rebuild-{os.getpid()}.txt") if _crash_file is not None else None


def rebuild_failed(why: str):
    """The rebuild process failed or ended by itself."""
    file, trace = rebuild_file(), ""
    if file is None:
        return
    try:
        trace = Path(file).read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    try:
        record("rebuild", f"Background rebuild: {why}\n{trace}")
    except Exception:
        pass


def forget_rebuild_file():
    file = rebuild_file()
    if file is not None:
        _remove(Path(file))
