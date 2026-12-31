"""How rCad's widgets look, in one place: the colours of the light and dark interface (`Ui`), the window's
style sheet made from them, and the look of what floats over the 3D view (the settings bar, quick buttons,
notices, cards), which is dark in both themes so that it reads on any model.

Combo boxes, check boxes and spin boxes are left to Qt's Fusion style, which takes its colours from the
palette (theme.qt_palette, made from the same `Ui`)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ui:
    window: str  # behind everything: the header, dialogs
    panel: str  # the ribbon's tools and the side panels
    field: str  # what is typed in
    line: str  # the thin lines between areas
    text: str
    sub: str  # quieter text: captions, details
    faint: str  # disabled
    hover: str
    accent: str
    on_accent: str
    selected: str  # the picked row or tool
    pressed: str


LIGHT_UI = Ui(window="#eceef2", panel="#fafbfc", field="#ffffff", line="#d8dce3", text="#1f2329", sub="#626b79",
              faint="#a3a9b3", hover="#e6ebf4", accent="#2f6fe0", on_accent="#ffffff", selected="#d6e4fc", pressed="#c3d6f8")
DARK_UI = Ui(window="#1d1f24", panel="#26292f", field="#1a1c20", line="#383c45", text="#e6e8ec", sub="#9aa2af",
             faint="#6b717c", hover="#343841", accent="#4c8dff", on_accent="#ffffff", selected="#2c4a7c", pressed="#365a96")

WARNING = "#e0574f"  # a step that failed

# over the 3D view
CARD, CARD_LINE, CARD_TEXT, CARD_SUB = "rgba(27,29,34,240)", "rgba(255,255,255,38)", "#eceef2", "#a4abb8"
CARD_BUTTON, CARD_HOVER = "rgba(255,255,255,24)", "rgba(255,255,255,48)"
RADIUS = 10


def ui(dark: bool) -> Ui:
    return DARK_UI if dark else LIGHT_UI


def card(name: str) -> str:
    """The look of a card over the view (a notice, the tutorial, the settings bar): the widget with this
    object name and what is in it. A button named "primary" is the one Enter would press."""
    w = f"#{name}"
    return f"""
{w} {{ background: {CARD}; border: 1px solid {CARD_LINE}; border-radius: {RADIUS}px; }}
{w} QLabel {{ color: {CARD_TEXT}; background: transparent; }}
{w} QLabel#title {{ font-weight: 600; }}
{w} QLabel#more, {w} QLabel#tip, {w} QLabel#count {{ color: {CARD_SUB}; font-size: 11px; }}
{w} QLabel#error {{ color: #ff8078; }}
{w} QPushButton {{ color: {CARD_TEXT}; background: {CARD_BUTTON}; border: 1px solid {CARD_LINE};
    border-radius: 6px; padding: 4px 10px; min-height: 0; }}
{w} QPushButton:hover {{ background: {CARD_HOVER}; }}
{w} QPushButton:pressed {{ background: {DARK_UI.selected}; }}
{w} QPushButton#primary:enabled {{ background: {DARK_UI.accent}; border-color: {DARK_UI.accent}; color: #ffffff; }}
{w} QPushButton#primary:enabled:hover {{ background: #6aa0ff; }}
{w} QPushButton:disabled {{ color: rgba(255,255,255,90); }}
{w} QPushButton::menu-indicator {{ image: none; width: 0; }}
{w} QLineEdit {{ color: {CARD_TEXT}; background: rgba(0,0,0,90); border: 1px solid {CARD_LINE};
    border-radius: 6px; padding: 4px 6px; selection-background-color: {DARK_UI.accent}; }}
{w} QLineEdit:focus {{ border-color: {DARK_UI.accent}; }}
{w} QToolButton {{ color: {CARD_TEXT}; background: transparent; border: none; border-radius: 6px; padding: 4px 6px; }}
{w} QToolButton:hover {{ background: {CARD_HOVER}; }}
{w} QToolButton:disabled {{ color: rgba(255,255,255,70); }}
{w} QToolButton#primary {{ background: {DARK_UI.accent}; }}
{w} QToolButton#primary:hover {{ background: #6aa0ff; }}
{w} QToolButton#primary:disabled {{ background: rgba(255,255,255,20); }}
"""


PILL = f"color: {CARD_TEXT}; background: {CARD}; border: 1px solid {CARD_LINE}; border-radius: 11px; padding: 3px 11px;"

QUICK = f"""
#quickButtons {{ background: transparent; }}
#quickButtons QToolButton {{ color: {CARD_TEXT}; background: {CARD}; border: 1px solid {CARD_LINE};
    border-radius: 14px; padding: 4px 12px 4px 9px; }}
#quickButtons QToolButton:hover {{ background: {DARK_UI.accent}; border-color: {DARK_UI.accent}; }}
#quickButtons QToolButton#delete:hover {{ background: #cc4a45; border-color: #cc4a45; }}
#quickButtons QToolButton::menu-indicator {{ image: none; width: 0; }}
"""


def sheet(dark: bool) -> str:
    """The window's style sheet (its dialogs have it too)."""
    c = ui(dark)
    return f"""
QToolTip {{ color: {c.text}; background: {c.panel}; border: 1px solid {c.line}; padding: 5px 7px; }}
QMenu {{ background: {c.panel}; color: {c.text}; border: 1px solid {c.line}; padding: 5px; }}
QMenu::item {{ padding: 6px 26px 6px 10px; border-radius: 5px; margin: 1px 0; }}
QMenu::icon {{ padding-left: 8px; }}
QMenu::item:selected {{ background: {c.selected}; color: {c.text}; }}
QMenu::item:disabled {{ color: {c.faint}; }}
QMenu::separator {{ height: 1px; background: {c.line}; margin: 5px 8px; }}
QDialog {{ background: {c.window}; }}
QPushButton {{ color: {c.text}; background: {c.panel}; border: 1px solid {c.line}; border-radius: 6px;
    padding: 5px 14px; }}
QPushButton:hover {{ background: {c.hover}; }}
QPushButton:pressed, QPushButton:checked {{ background: {c.pressed}; }}
QPushButton:focus {{ border-color: {c.accent}; }}
QPushButton:default {{ background: {c.accent}; border-color: {c.accent}; color: {c.on_accent}; }}
QPushButton:disabled {{ color: {c.faint}; background: transparent; border-color: {c.line}; }}
QLineEdit {{ color: {c.text}; background: {c.field}; border: 1px solid {c.line}; border-radius: 6px;
    padding: 4px 7px; selection-background-color: {c.accent}; selection-color: {c.on_accent}; }}
QLineEdit:hover {{ border-color: {c.sub}; }}
QLineEdit:focus {{ border-color: {c.accent}; }}
QLineEdit:disabled {{ color: {c.faint}; background: transparent; }}
QAbstractSpinBox QLineEdit, QComboBox QLineEdit, QAbstractItemView QLineEdit {{ border: none; border-radius: 0; padding: 0 2px; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {c.line}; border-radius: 3px; margin: 2px 4px 2px 2px; }}
QScrollBar::handle:horizontal {{ margin: 2px 2px 4px 2px; min-width: 28px; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:hover {{ background: {c.faint}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none;
    width: 0; height: 0; }}

#ribbon, #ribbonHead {{ background: {c.window}; }}
#ribbonHolder {{ background: {c.window}; border: none; padding: 0; spacing: 0; }}
#ribbonBody {{ background: {c.panel}; border-top: 1px solid {c.line}; border-bottom: 1px solid {c.line}; }}
#ribbonBody QScrollArea, #ribbonBody QStackedWidget, #ribbonBody QStackedWidget > QWidget {{ background: transparent; }}
#ribbonTabs::tab {{ background: transparent; color: {c.sub}; padding: 7px 13px 7px 13px; border: none;
    border-bottom: 2px solid transparent; }}
#ribbonTabs::tab:selected {{ color: {c.text}; font-weight: 600; border-bottom: 2px solid {c.accent}; }}
#ribbonTabs::tab:hover:!selected {{ color: {c.text}; background: {c.hover}; }}
#ribbon QToolButton {{ color: {c.text}; border: 1px solid transparent; border-radius: 6px; padding: 2px 6px; }}
#ribbon QToolButton:hover {{ background: {c.hover}; }}
#ribbon QToolButton:pressed {{ background: {c.pressed}; }}
#ribbon QToolButton:checked {{ background: {c.selected}; }}
#ribbon QToolButton:disabled {{ color: {c.faint}; }}
#ribbon QToolButton[big="true"] {{ padding: 6px 8px 5px 8px; }}
#ribbon QToolButton[hint="true"] {{ border: 2px solid #f0a030; background: {c.hover}; }}
#ribbon QToolButton::menu-indicator {{ image: none; width: 0; }}
#ribbon QToolButton[popupMode="1"] {{ padding-right: 20px; }}
#ribbon QToolButton::menu-button {{ border: none; border-left: 1px solid transparent; width: 16px; border-top-right-radius: 6px;
    border-bottom-right-radius: 6px; }}
#ribbon QToolButton::menu-button:hover {{ background: {c.pressed}; }}
#fileButton {{ font-weight: 600; padding: 4px 10px; }}
#ribbonRule {{ color: {c.line}; }}
#panelCaption {{ color: {c.sub}; font-size: 8pt; }}

QMainWindow::separator {{ background: {c.line}; width: 1px; height: 1px; }}
QMainWindow::separator:hover {{ background: {c.accent}; }}
QDockWidget {{ color: {c.text}; font-weight: 600; }}
QDockWidget::title {{ background: {c.panel}; padding: 8px 10px; border-bottom: 1px solid {c.line}; }}
QDockWidget > QWidget {{ background: {c.panel}; }}
QDockWidget QListWidget, QDockWidget QTreeWidget {{ background: {c.panel}; color: {c.text}; border: none; outline: none; padding: 4px; }}
QDockWidget QListWidget::item, QDockWidget QTreeWidget::item {{ padding: 5px 5px; border-radius: 5px; font-weight: 400; }}
QDockWidget QListWidget::item:hover, QDockWidget QTreeWidget::item:hover {{ background: {c.hover}; }}
QDockWidget QListWidget::item:selected, QDockWidget QTreeWidget::item:selected {{ background: {c.selected}; }}
QMainWindow > QTabBar {{ background: {c.panel}; qproperty-drawBase: 0; }}
QMainWindow > QTabBar::tab {{ background: {c.panel}; color: {c.sub}; border: none; border-bottom: 2px solid {c.line};
    padding: 8px 18px; }}
QMainWindow > QTabBar::tab:selected {{ color: {c.text}; border-bottom: 2px solid {c.accent}; }}
QMainWindow > QTabBar::tab:hover:!selected {{ color: {c.text}; background: {c.hover}; }}
QStatusBar {{ color: {c.sub}; background: {c.window}; }}
QStatusBar::item {{ border: none; }}
#stepInfo {{ background: {c.panel}; color: {c.text}; border-top: 1px solid {c.line}; padding: 10px 12px; font-weight: 400; }}
#sketchStatus {{ color: {c.sub}; padding: 8px 10px 4px 10px; font-weight: 400; }}
"""
