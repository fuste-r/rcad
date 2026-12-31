"""Saved views: name the way the model is being looked at and come back to it from ☰ under the view
cube. They are kept in the project."""
from __future__ import annotations

from PySide6.QtWidgets import QInputDialog, QMenu


class SavedViewsMixin:
    """Mixed into MainWindow."""

    def show_views_menu(self, pos):
        menu = QMenu(self)
        menu.addAction("Save this view…", self.ask_save_view)
        views = self.doc.views
        if views:
            menu.addSeparator()
            for name in views:
                menu.addAction(f"👁 {name}", lambda n=name: self.go_to_view(n))
            gone = menu.addMenu("Delete a view")
            for name in views:
                gone.addAction(name, lambda n=name: self.delete_view(n))
        menu.exec(pos)

    def ask_save_view(self):
        n = len(self.doc.views) + 1
        while f"View {n}" in self.doc.views:
            n += 1
        name, ok = QInputDialog.getText(self, "Save view", "Name:", text=f"View {n}")
        if ok and name.strip():
            self.save_view(name.strip())

    def save_view(self, name: str):
        """Keep the current view under name (replacing one of that name)."""
        self.doc.views[name] = self.view.camera.state()
        self.mark_dirty()
        self.statusBar().showMessage(f"Saved the view as “{name}”: ☰ under the view cube goes back to it.", 6000)

    def go_to_view(self, name: str):
        state = self.doc.views.get(name)
        if state is None:
            return
        self.view.glide(lambda: self.view.camera.set_state(state))
        self.view.update()
        self.statusBar().showMessage(f"View “{name}”.", 3000)

    def delete_view(self, name: str):
        if self.doc.views.pop(name, None) is not None:
            self.mark_dirty()
