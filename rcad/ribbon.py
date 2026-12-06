"""The ribbon along the top of the window: tabs of tools, each tool a button with its icon and name, so
every tool is one click away. Its pages are the model's tabs and the sketch's (shown while
sketching); a few things stay at the right of every tab of a page (the sketch's snap step and ✓ Exit
sketch). The header row holds ☰ File, Save / Undo / Redo, the tabs, and on the right the project's
variables, units, theme and mouse settings.

It is built the way the old tool line along the bottom of the view was (add_page, add_group,
add_action, add_widget, add_separator), and each tab keeps a menu of its tools (`groups[(page,
name)].menu()`) for the tools' hover previews and for tests. In a tab's list, None starts a new panel
and a string starts a panel with that caption; a panel of more than PANEL_BIG tools shows them small,
three to a column (a tab added with small=True shows any panel of two or more that way). A tab too wide
for the window shows its small tools by their icons alone (the name stays in the tooltip) rather than
scrolling."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QAction, QFont, QFontMetrics
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu, QScrollArea, QSizePolicy,
                               QStackedWidget, QTabBar, QToolButton, QVBoxLayout, QWidget)

from . import icons

PANEL_BIG = 4  # a panel with more tools than this shows them small, three to a column
BIG, SMALL = 26, 18  # icon sizes


class Group:
    """A tab of tools: its menu of them (as the old tool line's group button had) and its name."""

    def __init__(self, name: str, menu: QMenu, body: QWidget):
        self.name, self._menu, self.body = name, menu, body
        self._text = name

    def menu(self) -> QMenu:
        return self._menu

    def text(self) -> str:
        return self._text

    def setText(self, text: str):
        self._text = text


def dress(action: QAction):
    """Give a tool its drawn icon and its name without the emoji (menus keep the name as it was)."""
    key = icons.for_action(action.text())
    if key is not None:
        action.setIcon(icons.icon(key))
        action.setIconVisibleInMenu(False)
        action.setProperty("icon_key", key)
    action.setIconText(icons.label(action.text()))


class _Tabs(QTabBar):
    """The ribbon's tab bar, asking for room for the open tab's name in bold (Qt measures every tab in
    the plain font); it can still shrink to its scroll arrows when the window is narrow."""
    extra = 0

    def sizeHint(self) -> QSize:
        h = super().sizeHint()
        return QSize(h.width() + self.extra, h.height())


class Ribbon(QWidget):
    page_changed = Signal(str)
    left = Signal()  # the pointer left a tool's button (its hover preview ends)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("ribbon")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.pages: dict[str, QWidget] = {}  # page -> its pinned area (on the right of each of its tabs)
        self.groups: dict[tuple[str, str], Group] = {}
        self.tabs_of: dict[str, list[str]] = {}
        self.page: str | None = None
        self._current: dict[str, int] = {}  # the tab last open on each page
        self._suppressed = False
        self._buttons: list[QToolButton] = []
        self.compact = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget(self)
        head.setObjectName("ribbonHead")
        self.head = QHBoxLayout(head)
        self.head.setContentsMargins(6, 4, 8, 0)
        self.head.setSpacing(4)
        self.file_button = QToolButton(head)
        self.file_button.setObjectName("fileButton")
        self.file_button.setText("File")
        self.file_button.setPopupMode(QToolButton.InstantPopup)
        self.file_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.file_menu = QMenu(self.file_button)
        self.file_button.setMenu(self.file_menu)
        self.head.addWidget(self.file_button)
        self.quick = QHBoxLayout()
        self.quick.setSpacing(0)
        self.head.addLayout(self.quick)
        self.tab_bar = _Tabs(head)
        self.tab_bar.setObjectName("ribbonTabs")
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setExpanding(False)
        self.tab_bar.setElideMode(Qt.ElideNone)
        self.tab_bar.setUsesScrollButtons(True)  # (only when the window is too narrow for every tab)
        self.tab_bar.currentChanged.connect(self._tab_changed)
        self.head.addWidget(self.tab_bar)
        self.head.addStretch(1)
        self.corner = QHBoxLayout()
        self.corner.setSpacing(6)
        self.head.addLayout(self.corner)
        outer.addWidget(head)
        body = QFrame(self)
        body.setObjectName("ribbonBody")
        row = QHBoxLayout(body)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(0)
        self.stack = QStackedWidget(body)
        scroll = QScrollArea(body)
        scroll.setWidget(self.stack)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setObjectName("ribbonScroll")
        row.addWidget(scroll, 1)
        self.scroll = scroll
        self.pinned = QStackedWidget(body)
        self.pinned.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        row.addWidget(self.pinned)
        outer.addWidget(body)
        self.body = body
        self._pinned_index: dict[str, int] = {}
        self._stack_index: dict[tuple[str, str], int] = {}

    # -- the header
    def add_file_action(self, action: QAction | None):
        if action is None:
            self.file_menu.addSeparator()
        else:
            self.file_menu.addAction(action)

    def add_quick(self, action: QAction, key: str):
        """An icon-only button by ☰ File (Save, Undo, Redo)."""
        b = QToolButton(self)
        b.setDefaultAction(action)
        b.setProperty("icon_key", key)
        b.setIcon(icons.icon(key))
        b.setToolButtonStyle(Qt.ToolButtonIconOnly)
        b.setIconSize(QSize(SMALL, SMALL))
        b.setAutoRaise(True)
        b.setToolTip(action.toolTip())
        self.quick.addWidget(b)
        self._buttons.append(b)
        return b

    def addWidget(self, widget: QWidget):
        """A widget on the right of the header (the variables, units, theme, mouse settings)."""
        self.corner.addWidget(widget)
        return widget

    # -- pages and tabs (as the old tool line was built)
    def add_page(self, name: str) -> QWidget:
        area = QWidget()
        lay = QHBoxLayout(area)
        lay.setContentsMargins(8, 0, 4, 0)
        lay.setSpacing(4)
        self._pinned_index[name] = self.pinned.addWidget(area)
        self.pages[name] = area
        self.tabs_of[name] = []
        return area

    def add_group(self, page: str, name: str, actions: list, title: str | None = None, small: bool = False) -> Group:
        """A tab of `actions` (None: a new panel; a string: a new panel with that caption; small: panels
        of two or more tools show them small)."""
        if page not in self.pages:
            self.add_page(page)
        menu = QMenu(self)
        panels: list[tuple[str, list[QAction]]] = [("", [])]
        for a in actions:
            if a is None or isinstance(a, str):
                if isinstance(a, str):
                    menu.addSection(a)
                else:
                    menu.addSeparator()
                if panels[-1][1] or isinstance(a, str):
                    panels.append((a or "", []))
                continue
            dress(a)
            menu.addAction(a)
            panels[-1][1].append(a)
        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        first = True
        for caption, acts in panels:
            if not acts:
                continue
            if not first:
                row.addWidget(self._rule())
            first = False
            row.addWidget(self._panel(caption, acts, small))
        row.addStretch(1)
        self._stack_index[(page, name)] = self.stack.addWidget(body)
        group = Group(title or name, menu, body)
        self.groups[(page, name)] = group
        self.tabs_of[page].append(name)
        if self.page == page:
            self.set_page(page)
        return group

    def _rule(self) -> QFrame:
        sep = QFrame()
        sep.setObjectName("ribbonRule")
        sep.setFrameShape(QFrame.VLine)
        sep.setFixedWidth(9)
        return sep

    def _button(self, a: QAction, big: bool) -> QToolButton:
        b = QToolButton()
        b.setDefaultAction(a)
        b.setAutoRaise(True)
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon if big else Qt.ToolButtonTextBesideIcon)
        b.setIconSize(QSize(BIG, BIG) if big else QSize(SMALL, SMALL))
        b.setProperty("big", big)
        b.ensurePolished()
        b.setMinimumWidth(max(b.sizeHint().width(), 54 if big else 0))  # (never squeezed to "Pa…rn")
        if big:
            b.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        if a.menu() is not None:
            b.setPopupMode(QToolButton.InstantPopup)
        b.installEventFilter(self)
        self._buttons.append(b)
        return b

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Leave:
            self.left.emit()
        return False

    def _panel(self, caption: str, acts: list[QAction], small: bool = False) -> QWidget:
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        if len(acts) <= (1 if small else PANEL_BIG):
            row = QHBoxLayout()
            row.setSpacing(1)
            for a in acts:
                row.addWidget(self._button(a, True))
            col.addLayout(row, 1)
        else:
            grid = QGridLayout()
            grid.setHorizontalSpacing(2)
            grid.setVerticalSpacing(0)
            for k, a in enumerate(acts):
                b = self._button(a, False)
                b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                grid.addWidget(b, k % 3, k // 3)
            col.addLayout(grid, 1)
        if caption:
            cap = QLabel(caption)
            cap.setObjectName("panelCaption")
            cap.setAlignment(Qt.AlignHCenter)
            col.addWidget(cap)
        return panel

    def add_action(self, page: str, action: QAction) -> QToolButton:
        """A tool at the right of every tab of the page (big when it has an icon)."""
        dress(action)
        b = self._button(action, True)
        self.pages[page].layout().addWidget(b)
        return b

    def add_widget(self, page: str, widget: QWidget):
        self.pages[page].layout().addWidget(widget)

    def add_separator(self, page: str):
        self.pages[page].layout().addWidget(self._rule())

    # -- showing
    def set_page(self, name: str):
        """Show a page's tabs (the model's, or the sketch's), on the tab last open there."""
        if self.page is not None and self.page in self.tabs_of and self.page != name:
            self._current[self.page] = max(self.tab_bar.currentIndex(), 0)
        self.page = name
        self.tab_bar.blockSignals(True)
        while self.tab_bar.count():
            self.tab_bar.removeTab(0)
        for t in self.tabs_of.get(name, []):
            g = self.groups[(name, t)]
            self.tab_bar.addTab(g.name)
            self.tab_bar.setTabToolTip(self.tab_bar.count() - 1, f"{g.name} tools")
        self.tab_bar.blockSignals(False)
        self._size_tabs()
        k = min(self._current.get(name, 0), max(self.tab_bar.count() - 1, 0))
        self.tab_bar.setCurrentIndex(k)
        self._tab_changed(k)
        if name in self._pinned_index:  # (sized to this page's own: the model's has nothing there)
            shown = self._pinned_index[name]
            for j in range(self.pinned.count()):
                pol = QSizePolicy.Preferred if j == shown else QSizePolicy.Ignored
                self.pinned.widget(j).setSizePolicy(pol, pol)
            self.pinned.setCurrentIndex(shown)
            self.pinned.setVisible(self.pinned.widget(shown).layout().count() > 0)
            self.pinned.adjustSize()
        self.page_changed.emit(name)

    def _size_tabs(self):
        """Room for every tab with the open one in bold (the bar measures them all in the plain font)."""
        bar = self.tab_bar
        bold = QFont(bar.font())
        bold.setWeight(QFont.DemiBold)
        plain, wide = QFontMetrics(bar.font()), QFontMetrics(bold)
        extra = max((wide.horizontalAdvance(bar.tabText(k)) - plain.horizontalAdvance(bar.tabText(k))
                     for k in range(bar.count())), default=0)
        bar.extra = extra + 4
        bar.updateGeometry()

    def show_tab(self, name: str):
        """Open one of this page's tabs by its name."""
        tabs = self.tabs_of.get(self.page, [])
        if name in tabs:
            self.tab_bar.setCurrentIndex(tabs.index(name))

    def current_tab(self) -> str | None:
        tabs = self.tabs_of.get(self.page, [])
        k = self.tab_bar.currentIndex()
        return tabs[k] if 0 <= k < len(tabs) else None

    def body_height(self) -> int:
        """Room for three rows of small tools and a panel's caption."""
        small = [b for b in self._buttons if b.property("big") is False]
        row = max((b.sizeHint().height() for b in small), default=26)
        cap = QLabel("Ag")
        cap.setObjectName("panelCaption")
        cap.ensurePolished()
        return 3 * row + cap.sizeHint().height() + 2

    def showEvent(self, event):
        super().showEvent(event)
        h = self.body_height()
        self.stack.setFixedHeight(h)
        self.scroll.setFixedHeight(h + 2)

    def _tab_changed(self, k: int):
        tabs = self.tabs_of.get(self.page, [])
        if 0 <= k < len(tabs):
            shown = self._stack_index[(self.page, tabs[k])]
            for j in range(self.stack.count()):  # (sized to the open tab, not the widest: no needless scrollbar)
                pol = QSizePolicy.Preferred if j == shown else QSizePolicy.Ignored
                self.stack.widget(j).setSizePolicy(pol, pol)
            self.stack.setCurrentIndex(shown)
            self.tab_bar.updateGeometry()  # (its hint moves with the bold tab)
            self._fit()
            self.stack.adjustSize()

    def _fit(self):
        """The open tab's small tools with their names if it fits, by their icons alone if not."""
        body = self.stack.currentWidget()
        if body is None:
            return
        small = [b for b in body.findChildren(QToolButton) if b.property("big") is False]
        self._set_names(small, True)
        room = self.scroll.viewport().width()
        if room > 0 and body.minimumSizeHint().width() > room:
            self._set_names(small, False)
        self.compact = bool(small) and small[0].toolButtonStyle() == Qt.ToolButtonIconOnly

    @staticmethod
    def _set_names(buttons: list[QToolButton], named: bool):
        style = Qt.ToolButtonTextBesideIcon if named else Qt.ToolButtonIconOnly
        for b in buttons:
            if b.toolButtonStyle() != style:
                b.setToolButtonStyle(style)
                b.setMinimumWidth(0)
                b.setMinimumWidth(b.sizeHint().width())
        for b in buttons:
            p = b.parentWidget()
            if p is not None and p.layout() is not None:
                p.layout().activate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def find_button(self, page: str, tab: str, name: str) -> QToolButton | None:
        """The button of the tool shown as `name` in a tab of the page (tab "": at its right)."""
        group = self.groups.get((page, tab))
        area = group.body if group is not None else None if tab else self.pages.get(page)
        if area is None:
            return None
        return next((b for b in area.findChildren(QToolButton) if b.defaultAction() is not None
                     and b.defaultAction().iconText() == name), None)

    def hint(self, where: tuple[str, str, str] | None):
        """Light up one tool's button (a tutorial's step names it): (page, tab, name), or None for none."""
        b = self.find_button(*where) if where is not None else None
        old = getattr(self, "_hinted", None)
        if old is b:
            return
        for x in (old, b):
            if x is not None:
                x.setProperty("hint", x is b)
                x.style().unpolish(x)
                x.style().polish(x)
        self._hinted = b

    def set_suppressed(self, suppressed: bool):
        """(The old tool line hid while a settings bar was open; the ribbon stays.)"""
        self._suppressed = suppressed

    def restyle(self):
        """Draw the icons again in the theme's colours."""
        seen = set()
        for b in self._buttons:
            a = b.defaultAction()
            key = (a.property("icon_key") if a is not None else None) or b.property("icon_key")
            if key:
                ic = icons.icon(key)
                if a is not None and id(a) not in seen:
                    a.setIcon(ic)
                    seen.add(id(a))
                b.setIcon(ic)
        self.file_button.setIcon(icons.icon("menu"))


def style_sheet(dark: bool) -> str:
    """The ribbon's look in the light or dark theme."""
    if dark:
        head, body, line, text, hover, checked, tab = "#23252a", "#2d3036", "#3c4048", "#e3e5ea", "#3a3e46", "#2f5f9e", "#2d3036"
        sub = "#9aa0aa"
    else:
        head, body, line, text, hover, checked, tab = "#e4e7ec", "#f7f8fa", "#d4d8de", "#24272d", "#e2e7f0", "#cfe0f7", "#f7f8fa"
        sub = "#6b717b"
    return f"""
#ribbon {{ background: {head}; }}
#ribbonHolder {{ background: {head}; border: none; padding: 0; spacing: 0; }}
#ribbonHead {{ background: {head}; }}
#ribbonBody {{ background: {body}; border-top: 1px solid {line}; border-bottom: 1px solid {line}; }}
#ribbonBody QScrollArea, #ribbonBody QStackedWidget, #ribbonBody QStackedWidget > QWidget {{ background: transparent; }}
#ribbonTabs::tab {{ background: transparent; color: {text}; padding: 6px 14px 7px 14px; border: none;
    border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }}
#ribbonTabs::tab:selected {{ background: {tab}; font-weight: 600; }}
#ribbonTabs::tab:hover:!selected {{ background: {hover}; }}
#ribbon QToolButton {{ color: {text}; border: 1px solid transparent; border-radius: 6px; padding: 2px 5px; }}
#ribbon QToolButton:hover {{ background: {hover}; }}
#ribbon QToolButton:checked {{ background: {checked}; border-color: {checked}; }}
#ribbon QToolButton[big="true"] {{ padding: 3px 6px 2px 6px; }}
#ribbon QToolButton[hint="true"] {{ border: 2px solid #f0a030; background: {hover}; }}
#ribbon QToolButton::menu-indicator {{ image: none; width: 0; }}
#fileButton {{ font-weight: 600; padding: 4px 10px; }}
#ribbonRule {{ color: {line}; }}
#panelCaption {{ color: {sub}; font-size: 8pt; }}
"""


def panel_style(dark: bool) -> str:
    """The window's docks (History, Items, constraints) and their lists."""
    if dark:
        bg, base, line, text, sub, sel, hover = "#2a2c31", "#23252a", "#3c4048", "#e3e5ea", "#9aa0aa", "#2f5f9e", "#33363d"
    else:
        bg, base, line, text, sub, sel, hover = "#eceef1", "#ffffff", "#d4d8de", "#24272d", "#6b717b", "#cfe0f7", "#eef2f8"
    return f"""
QMainWindow::separator {{ background: {line}; width: 1px; height: 1px; }}
QDockWidget {{ color: {text}; font-weight: 600; }}
QDockWidget::title {{ background: {bg}; padding: 6px 8px; border-bottom: 1px solid {line}; }}
QDockWidget QListWidget, QDockWidget QTreeWidget {{ background: {base}; border: none; outline: none; }}
QDockWidget QListWidget::item, QDockWidget QTreeWidget::item {{ padding: 3px 4px; border-radius: 4px; color: {text}; font-weight: 400; }}
QDockWidget QListWidget::item:hover, QDockWidget QTreeWidget::item:hover {{ background: {hover}; }}
QDockWidget QListWidget::item:selected, QDockWidget QTreeWidget::item:selected {{ background: {sel}; color: {text}; }}
QTabBar#dockTabs::tab, QMainWindow > QTabBar::tab {{ padding: 5px 14px; }}
QStatusBar {{ color: {sub}; }}
#stepInfo {{ background: {bg}; color: {text}; border-top: 1px solid {line}; padding: 8px 10px; font-weight: 400; }}
"""
