"""Autosaved recovery copies of unsaved work, and finding them again after a crash.

Recovery copies live in rCad's data folder, never beside or in place of the project. Each one
names its project (or none, for an untitled one), when it was written, and the process that
wrote it, so a copy belonging to another rCad that is still running is never offered. A copy left
by a crash is never written over: work on the same project after it is copied beside it."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QStandardPaths

from .kernel import Document, atomic_write

SUFFIX = ".rcad-recovery"
KEEP_DAYS = 30  # how long a copy is kept once it has been offered


def recovery_dir() -> Path:
    base = QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation) or os.path.expanduser("~")
    d = Path(base) / "rcad" / "recovery"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Recovery:
    file: Path
    project: str | None  # the project file it belongs to, or None if it was never saved
    saved_at: float
    data: dict  # the document
    dismissed: bool = False  # offered, and put away
    superseded: bool = False  # the project has been saved, differently, since

    @property
    def name(self) -> str:
        return os.path.basename(self.project) if self.project else "an untitled project"

    def document(self) -> Document:
        return Document.from_dict(self.data, rebuild=False)  # rebuilt when it is opened

    def mark_offered(self, dismissed: bool = False):
        """Note in the copy that it has been offered (its days are counted from the first time), and
        whether it was put away."""
        try:
            payload = json.loads(self.file.read_text(encoding="utf-8"))
            if "offered_at" in payload and payload.get("dismissed", False) >= dismissed:
                return
            payload.setdefault("offered_at", time.time())
            payload["dismissed"] = payload.get("dismissed", False) or dismissed
            atomic_write(str(self.file), json.dumps(payload))
        except (OSError, ValueError):
            pass  # (it is offered again next time)

    def discard(self):
        try:
            self.file.unlink()
        except OSError:
            pass


class Autosaver:
    """Writes the recovery copy for one window's document and removes it when it is not needed."""

    def __init__(self):
        self.file: Path | None = None
        self._untitled = uuid.uuid4().hex[:12]

    def _file_for(self, project: str | None) -> Path:
        if project:
            key = hashlib.sha1(os.path.abspath(project).encode()).hexdigest()[:12]
            stem = Path(project).stem
        else:
            key, stem = self._untitled, "untitled"
        return recovery_dir() / f"{stem}-{key}{SUFFIX}"

    def write(self, doc: Document, project: str | None) -> Path:
        target = self._file_for(project)
        if self.file != target:
            _set_aside(target)
        payload = {"rcad_recovery": 1, "project": os.path.abspath(project) if project else None,
                   "saved_at": time.time(), "pid": os.getpid(), "document": doc.to_dict()}
        atomic_write(str(target), json.dumps(payload))
        if self.file != target:
            self.clear()  # the project was renamed or replaced: drop the old copy
        self.file = target
        return target

    def adopt(self, rec: Recovery):
        """Carry on with a restored recovery copy (it is rewritten under this process at the next autosave)."""
        self.file = rec.file

    def clear(self):
        if self.file is not None:
            try:
                self.file.unlink()
            except OSError:
                pass
        self.file = None


def _alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _set_aside(file: Path):
    """Rename a copy left there by an rCad that crashed, so it isn't written over."""
    try:
        if not _alive(int(json.loads(file.read_text(encoding="utf-8"))["pid"])):
            os.replace(file, file.with_name(f"{file.name[:-len(SUFFIX)]}-{uuid.uuid4().hex[:8]}{SUFFIX}"))
    except (OSError, ValueError, KeyError, TypeError):
        pass  # none there, or nothing in it to keep


def _same_as_file(data: dict, project: str) -> bool:
    try:
        with open(project, encoding="utf-8") as fh:
            return json.load(fh) == data
    except (OSError, ValueError):
        return False


def find_recoveries() -> list[Recovery]:
    """Recovery copies left by an rCad that is no longer running, newest first. Removed: copies
    whose project file holds the same work, those first offered over KEEP_DAYS ago, all but the
    newest of identical ones, and unreadable ones."""
    out = []
    for f in recovery_dir().glob(f"*{SUFFIX}"):
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
            project, saved_at, pid = payload.get("project"), float(payload["saved_at"]), int(payload["pid"])
            data, offered = payload["document"], float(payload.get("offered_at", time.time()))
        except (OSError, ValueError, KeyError, TypeError):
            f.unlink(missing_ok=True)
            continue
        if _alive(pid):
            continue  # another rCad (or this one) is still working on it
        since = bool(project and os.path.exists(project) and os.path.getmtime(project) >= saved_at)
        if (since and _same_as_file(data, project)) or time.time() - offered > KEEP_DAYS * 86400:
            f.unlink(missing_ok=True)  # saved after all, or offered long enough
            continue
        out.append(Recovery(f, project, saved_at, data, bool(payload.get("dismissed")), since))
    kept, seen = [], set()
    for r in sorted(out, key=lambda r: r.saved_at, reverse=True):
        same = r.project, json.dumps(r.data, sort_keys=True)
        if same in seen:
            r.discard()  # a newer copy holds exactly this
            continue
        seen.add(same)
        kept.append(r)
    return kept
