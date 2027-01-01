"""rCad's main window: layout, menus, sketch and model modes, undo and redo."""
from __future__ import annotations

import sys

import numpy as np
from PySide6.QtCore import QEvent, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence, QShortcut, QSurfaceFormat
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDockWidget,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .constraints import CONSTRAINT_LABELS, ConstraintEditor
from .dialogs import VariablesDialog
from .files import FilesMixin
from .kernel import Document, Feature
from .model_tools import ModelTools
from .quick_buttons import QuickButtons
from .recent import RecentProjects
from .recovery import Autosaver
from .recovery_notice import RecoveryTool
from .selection import Selection
from .sessions import ToolSessions
from .construction_tools import ConstructionMixin
from .looks import LooksMixin
from .shortcuts import ShortcutsMixin
from .sketch import end_direction, Sketch, SketchPlane, standard_plane
from .sketch_editor import SketchEditor
from .theme import apply_choice, CHOICES
from .tool_bar import ToolSettingsBar
from . import errors, icons, mouse_hints, shortcuts, sketch_face, picks, windows
from .tool_search import ToolSearch
from .ribbon import Ribbon
from . import step_rows, style
from .units import MM, UNITS
from .rebuilding import RebuildMixin
from .spline_tool import SplineTool
from .chamfer_tool import ChamferTool
from .split_tool import SplitTool
from .mirror_tool import MirrorTool, ASK_LINE
from .mass_dialog import MassTool
from .drive_tool import DriveTool
from .variants_dialog import VariantsTool
from .about import show_about, version
from .bug_report import BugTool, cant_start
from .materials_dialog import MaterialsTool
from .analysis_tool import AnalysisTool
from .console import ConsoleTool
from .library_tool import LibraryTool
from .script_tool import ScriptTool
from . import settings_dialog
from .sheet_tool import SheetTool
from .saved_views import SavedViewsMixin
from .onboarding import OnboardingMixin
from .navigation import NavigationMixin
from .display import DisplayMixin
from .hover_preview import HoverPreviewMixin
from .variable_tags import VariableTagsMixin
from .tutorial import TutorialMixin
from .gimbal import GimbalMixin
from .items_panel import ItemsPanelMixin
from .sketch_text import SketchTextMixin
from .reference_images import ReferenceImagesMixin
from .drawing_dialog import DrawingMixin
from .assembly import Assembly
from .history_panel import HistoryPanelMixin, FOLLOW_FACE, LEAVE_FACE
from .section_view import SectionMixin
from .sketch_transform_tools import SketchTransformMixin
from .value_box import FieldSet, NumberField
from .viewport import Viewport

# names other code and tests reach through rcad.app
__all__ = ['MainWindow', 'main', 'Document', 'VariablesDialog']


class MainWindow(SectionMixin, SketchTransformMixin, FilesMixin,
                 ConstructionMixin, ShortcutsMixin, LooksMixin, RebuildMixin, HistoryPanelMixin, SavedViewsMixin, OnboardingMixin, NavigationMixin, DisplayMixin,
                 HoverPreviewMixin, VariableTagsMixin, TutorialMixin, GimbalMixin, ItemsPanelMixin, SketchTextMixin,
                 ReferenceImagesMixin, DrawingMixin, QMainWindow):
    # the sketch editor's tool and first click: the other tools look at them too
    tool = property(lambda self: self.sketcher.tool, lambda self, v: setattr(self.sketcher, "tool", v))
    pending = property(lambda self: self.sketcher.pending, lambda self, v: setattr(self.sketcher, "pending", v))

    # the sketch editor's commands (menus, keys and the tools beside the selection call them here)
    def on_sketch_mouse(self, phase, x, y):
        return self.sketcher.on_sketch_mouse(phase, x, y)

    def offset_selection(self):
        return self.sketcher.offset_selection()

    def toggle_construction(self):
        return self.sketcher.toggle_construction()

    def delete_selection(self):
        return self.sketcher.delete_selection()

    def sketch_fillet(self):
        return self.sketcher.sketch_fillet()

    # the constraint editor's: its commands, and the last dimension menu
    CONSTRAINT_LABELS = CONSTRAINT_LABELS
    dimension_menu = property(lambda self: self.constraint_editor.menu)

    def add_constraint(self, kind):
        return self.constraint_editor.add_constraint(kind)

    def edit_constraint(self, item):
        return self.constraint_editor.edit_constraint(item)

    def edit_dimension(self, i: int):
        return self.constraint_editor.edit_dimension(i)

    def delete_dimension(self, i: int):
        return self.constraint_editor.delete_dimension(i)

    def select_constraint(self, i: int):
        return self.constraint_editor.select_constraint(i)

    def delete_constraint(self):
        return self.constraint_editor.delete_constraint()

    # the spline, chamfer and split tools' commands (each an object of its own)
    def finish_spline(self) -> bool:
        return self.spline_tool.finish()

    def finish_shape(self) -> bool:
        """Enter: finish the spline being drawn, or add the mirror images picked."""
        return self.mirror_tool.accept() if self.tool == "mirror" else self.finish_spline()

    def sketch_chamfer(self):
        return self.chamfer_tool.start()

    def sketch_split(self):
        return self.split_tool.start()

    def mass_properties(self):
        getattr(self, "tutorial_note", lambda _n: None)("mass")
        return self.mass_tool.show()

    def analyse(self, kind: str = "draft") -> bool:
        return self.analysis_tool.start(kind)

    def sheet_metal(self) -> bool:
        return self.sheet_tool.start()

    def add_flange(self, mids=None) -> bool:
        return self.sheet_tool.flange(mids)

    def save_flat_pattern(self, path: str | None = None) -> str | None:
        saved = self.sheet_tool.save_flat(path)
        if saved:
            getattr(self, "tutorial_note", lambda _n: None)("flat_pattern")
        return saved

    def open_console(self):
        return self.console.show()

    def run_macro(self, name: str) -> bool:
        return self.console.run_macro(name)

    # the assembly's commands (see assembly.Assembly, `self.assembly`)
    def insert_component(self, path: str | None = None) -> bool:
        return self.assembly.insert_component(path)

    def update_components(self) -> list[str]:
        return self.assembly.update_components()

    def body_names(self) -> list[tuple[str, str]]:
        return self.assembly.body_names()

    def add_joint(self):
        return self.assembly.add_joint()

    def mate_kind(self) -> str | None:
        return self.assembly.mate_kind()

    def mate_faces(self):
        return self.assembly.mate_faces()

    mate = mate_faces

    def explode(self):
        return self.assembly.explode()

    def unexplode(self) -> bool:
        return self.assembly.unexplode()

    def exploded_mesh(self, spread: float, along: str | None = None):
        return self.assembly.exploded_mesh(spread, along)

    def check_interference(self) -> list[tuple[int, int, float]]:
        getattr(self, "tutorial_note", lambda _n: None)("interference")
        return self.assembly.check_interference()

    @property
    def exploded(self) -> float:
        """💥 Explode's spread (kept with the project: doc.exploded), 0 when it isn't exploded."""
        doc = getattr(self, "doc", None)
        return doc.exploded if doc is not None else 0.0

    @exploded.setter
    def exploded(self, spread: float):
        self.doc.exploded = float(spread)

    def drive_joint(self, i: int | None = None) -> bool:
        started = self.drive_tool.start(i)
        if started:
            getattr(self, "tutorial_note", lambda _n: None)("drive")
        return started

    def __init__(self):
        super().__init__()
        self.sessions = ToolSessions(self)  # the tool settings bar's previewed edits (see sessions)
        self.selector = Selection(self)  # picking, the selection and its menu and tag (see selection)
        self.model_tools = ModelTools(self)  # the modelling tools: extrude, fillet, shell... (see model_tools)
        self.sketcher = SketchEditor(self)  # drawing in a sketch (see sketch_editor)
        self.constraint_editor = ConstraintEditor(self)  # its constraints and dimensions (see constraints)
        self.spline_tool = SplineTool(self)  # the spline being drawn (see spline_tool)
        self.chamfer_tool = ChamferTool(self)  # bevelling sketch corners (see chamfer_tool)
        self.split_tool = SplitTool(self)  # splitting sketch curves (see split_tool)
        self.mirror_tool = MirrorTool(self)  # mirroring sketch items (see mirror_tool)
        self.mass_tool = MassTool(self)  # the ⚖ Mass window (see mass_dialog)
        self.assembly = Assembly(self)  # components, joints, mates, exploding (see assembly)
        self.materials_tool = MaterialsTool(self)  # the project's own materials (see materials_dialog)
        self.drive_tool = DriveTool(self)  # ▶ Drive: moving a joint through its range (see drive_tool)
        self.variants_tool = VariantsTool(self)  # the part's variants (see variants_dialog)
        self.analysis_tool = AnalysisTool(self)  # draft and overhang colouring (see analysis_tool)
        self.console = ConsoleTool(self)  # 🐍 Python and the project's macros (see console, scripting)
        self.sheet_tool = SheetTool(self)  # sheet metal: plates, flanges, flat patterns (see sheet_tool)
        self.script_tool = ScriptTool(self)  # script steps: shapes a Python script makes (see script_tool)
        self.library_tool = LibraryTool(self)  # standard parts: screws, nuts, washers, pins, bearings
        self.doc = Document(units=settings_dialog.new_units())
        self._init_rebuilding()
        self.path: str | None = None
        self.autosaver = Autosaver()
        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(self.AUTOSAVE_MS)
        self.autosave_timer.timeout.connect(self.autosave)
        self.autosave_timer.start()
        self.dirty = False
        self.mode = "model"  # or "sketch"
        self.sketch_index = -1
        self.hover_region = None  # (sketch feature index, region index) under the cursor
        self.region_sketch = -1  # sketch whose regions were highlighted last

        self.view = Viewport()
        self.setCentralWidget(self.view)
        self.view.clicked.connect(self.on_click)
        self.view.double_clicked.connect(self.on_double_click)
        self.view.views_menu.connect(self.show_views_menu)
        self.view.box_selected.connect(self.on_box_select)
        self.view.hovered.connect(self.on_hover)
        self.view.scrolled.connect(self.on_wheel_adjust)
        self.view.extrude_commit.connect(self.on_extrude_commit)
        self.view.offset_commit.connect(self.on_offset_commit)
        self.view.region_extrude.connect(self.on_region_extrude)
        self.view.region_arrow_clicked.connect(self.on_region_arrow_click)
        self.view.operation_chosen.connect(self.set_extrude_operation)
        self.view.region_drag = self._region_drag_target
        self.view.planes_toggled.connect(self._on_planes_toggled)
        self.view.construction_key.connect(self.toggle_construction)
        self.view.dim_clicked.connect(self.edit_dimension)
        self.view.dim_menu.connect(self.constraint_editor.dimension_menu_at)
        self.view.mark_clicked.connect(self.select_constraint)
        self.view.delete_key.connect(self.delete_selection)
        self.view.fillet_commit.connect(self.on_fillet_commit)
        self.view.fillet_preview.connect(self.on_fillet_preview)
        self.view.fillet_cancel.connect(self.on_fillet_cancel)
        self.view.value_edit.connect(self.on_value_edit)
        self.view.variables_source = lambda: self.doc.variables
        self.view.value_scrub.connect(self.on_value_scrub)
        self.view.section_dragged.connect(self.drag_section)
        self._value_feature = None  # feature made by the last drag; its value box can retype it
        self._scrub_prev = None  # (feature, value before the scrub) while its value box is scrubbed
        # Sizes typed while drawing in a sketch (rectangle W/H, line length/angle, circle Ø)
        self.fields = FieldSet(self.view, lambda: self.unit, lambda: self.doc.variables)
        self.view.fields = self.fields
        self.fields.changed.connect(self.sketcher.fields_changed)
        self.fields.accepted.connect(self.sketcher.fields_accepted)
        self.fields.cancelled.connect(self.cancel)
        self._last_pattern = {"type": "linear", "count": 3.0, "spacing": 20.0, "direction": 0.0, "total": 360.0}
        self._last_hole = ("M3", "plain")  # hole size and type used last
        self._last_shell = 2.0  # shell wall / thicken thickness used last (mm)
        self._last_rib = 3.0  # rib thickness used last (mm)
        self._last_lettering: dict = {}  # lettering text, size, depth, raised or cut used last
        self._face_click = None  # (face, world point) of the last click on a model face
        # Settings bar for the active feature tool; the feature previews live while it is open
        self.tool_bar = ToolSettingsBar(self.view, lambda: self.unit, lambda: self.doc.variables)
        self.picks = picks.PickCard(self)  # what a tool needs picked before it can start (see picks)
        self.tool_bar.active_changed.connect(lambda on: self.picks.close_card() if on else None)
        self._session = None  # {"feature", "new", "snapshot", "apply", "done"} while the bar edits a feature
        self._last_extrude = 10.0  # extrude starts at the last distance used
        self.view.sketch_mouse.connect(self.sketcher.on_sketch_mouse)

        self.features = QListWidget()
        self.features.itemDoubleClicked.connect(self.edit_feature)
        self.features.itemChanged.connect(self.toggle_layer)
        self.features.setMouseTracking(True)  # hovering a step outlines what it made
        self.features.itemEntered.connect(lambda item: self.show_step(self._step_of(item)))
        self.features.viewport().installEventFilter(self)
        # drag a step to reorder the history; F2 or the right-click menu renames it
        self.features.setDragDropMode(QAbstractItemView.InternalMove)
        self.features.setSelectionMode(QAbstractItemView.ExtendedSelection)  # Shift/Ctrl-click to group
        self.features.model().rowsMoved.connect(self._rows_moved)
        self.features.setEditTriggers(QAbstractItemView.NoEditTriggers)  # rename_feature opens the editor
        self.features.setItemDelegate(step_rows.StepDelegate(self.features))
        self.features.itemDelegate().closeEditor.connect(self._finish_rename)
        self._renaming = None  # row whose name is being edited in the panel
        self.step_actions = []
        for text, key, slot in (("Rename", "F2", lambda: self.rename_feature()),
                                ("Move up", "Ctrl+Up", lambda: self.move_feature_by(-1)),
                                ("Move down", "Ctrl+Down", lambda: self.move_feature_by(1)),
                                ("Group into folder", "Ctrl+G", lambda: self.group_steps()),
                                ("Ungroup", "Ctrl+Shift+G", lambda: self.ungroup_folder()),
                                ("Pattern this step…", "", lambda: self.pattern(self._current_step())),
                                ("Mirror this step…", "", lambda: self.mirror_step(self._current_step())),
                                ("Sketch on this plane", "", lambda: self.sketch_on_step(self._current_step())),
                                (FOLLOW_FACE, "", lambda: self.follow_face(self._current_step())),
                                (LEAVE_FACE, "", lambda: self.leave_face(self._current_step())),
                                ("Export as DXF…", "", lambda: self.export_sketch_dxf(self._current_step())),
                                ("Roll back to here", "", self.roll_to_current),
                                ("Roll to end", "", lambda: self.roll_to(None)),
                                ("Delete", "Delete", self.delete_feature)):
            a = QAction(text, self.features)
            a.setShortcut(QKeySequence(key))
            a.setShortcutContext(Qt.WidgetShortcut)
            a.triggered.connect(slot)
            self.features.addAction(a)
            self.step_actions.append(a)
        self.features.setContextMenuPolicy(Qt.CustomContextMenu)
        self.features.customContextMenuRequested.connect(self._step_menu)
        # whole step names (wrapped, never cut off), a kind's icon on each, and the picked step's details below
        self.features.setWordWrap(True)
        self.features.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.features.setIconSize(QSize(18, 18))
        self.features.setSpacing(0)
        self.features.setUniformItemSizes(False)
        self.step_info = QLabel()
        self.step_info.setObjectName("stepInfo")
        self.step_info.setWordWrap(True)
        self.step_info.setTextFormat(Qt.RichText)
        self.step_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.features.currentRowChanged.connect(lambda _row: self.show_step_info())
        history = QWidget()
        hl = QVBoxLayout(history)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(0)
        hl.addWidget(self.features, 1)
        hl.addWidget(self.step_info)
        dock = QDockWidget("History", self)
        dock.setObjectName("historyDock")
        dock.setWidget(history)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.history_dock = dock
        self.items_dock = QDockWidget("Items", self)  # bodies, sketches, planes and folders, shown or hidden
        self.items_dock.setObjectName("itemsDock")
        self.items_dock.setWidget(self._init_items_panel())
        self.addDockWidget(Qt.RightDockWidgetArea, self.items_dock)
        self.tabifyDockWidget(self.history_dock, self.items_dock)
        self.setTabPosition(Qt.RightDockWidgetArea, QTabWidget.North)
        for d in (self.history_dock, self.items_dock):  # (their tabs name them; a title bar only once pulled out)
            bare_dock(d)
        self.history_dock.raise_()
        self.resizeDocks([self.history_dock], [320], Qt.Horizontal)

        self.constraints = QListWidget()
        self.constraints.itemDoubleClicked.connect(self.edit_constraint)
        self.constraints.itemClicked.connect(self._constraint_clicked)
        self.constraints.setIconSize(QSize(18, 18))
        self.constraints.setItemDelegate(step_rows.StepDelegate(self.constraints))
        self.sketch_status = QLabel()
        self.sketch_status.setObjectName("sketchStatus")
        holder = QWidget()
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.sketch_status)
        lay.addWidget(self.constraints)
        self.constraint_dock = QDockWidget("Constraints", self)
        self.constraint_dock.setWidget(holder)
        self.constraint_dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.RightDockWidgetArea, self.constraint_dock)

        self._build_actions()
        self._init_shortcuts()
        settings_dialog.apply_menu_keys(self)
        self.autosave_timer.setInterval(settings_dialog.autosave_minutes() * 60_000)
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._restoring = False
        self.selection_menu = None  # the last right-click tools menu
        self._sketch_undo: dict[int, list[dict]] = {}
        self._sketch_redo: dict[int, list[dict]] = {}
        self._sketch_restoring = False
        self._fillet_live_idx = None
        self._fillet_preview_r = None
        self._fillet_is_mod = False  # current drag edits an existing fillet
        self._fillet_mod_prev = None  # fillet radius before the modify drag
        self._fillet_mod_prev_kind = None  # its kind before the drag (a pull turns it into a chamfer)
        self._fillet_preview_kind = None  # kind at the last live rebuild
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.cancel)
        QShortcut(QKeySequence.SelectAll, self, self.select_all)
        self.resize(1300, 800)
        self.set_mode("model")
        self._apply_units()
        saved = str(QSettings("rcad", "rcad").value("theme", "system"))
        self.set_theme(saved if saved in CHOICES else "system", save=False)
        self.mouse_hints = mouse_hints.MouseHints(self)  # what the mouse does now, in the status bar

    mouse_hints = None  # (until the window is built)

    # ---- UI construction
    def _act(self, text, slot, tip="", shortcut=None, checkable=False):
        a = QAction(text, self)
        a.setToolTip(tip or text)
        a.setCheckable(checkable)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        return a

    def _build_actions(self):
        self._build_file_toolbar()
        self._build_tool_line()

    def _build_file_toolbar(self):
        """The ribbon's header: ☰ File, Save / Undo / Redo, and on the right the variables, units, theme
        and mouse settings."""
        rb = self.tool_line = self.ribbon = Ribbon(self)
        # (in a fixed toolbar across the top, over the side panels: not the menu bar's place, which some
        # desktops take over for a global menu, deleting what was there)
        holder = QToolBar("Ribbon", self)
        holder.setObjectName("ribbonHolder")
        holder.setMovable(False)
        holder.setFloatable(False)
        holder.toggleViewAction().setVisible(False)
        holder.setContextMenuPolicy(Qt.PreventContextMenu)
        holder.layout().setContentsMargins(0, 0, 0, 0)
        holder.layout().setSpacing(0)
        holder.addWidget(rb)
        self.addToolBar(Qt.TopToolBarArea, holder)
        file_actions = {}
        self.key_actions = {}  # the window's Ctrl shortcuts: name -> (action, its own key), see settings_dialog
        for entry in [
                ("new", "New project", self.file_new, QKeySequence.New, "A new project"),
                ("open", "Open…", self.file_open, QKeySequence.Open, "Open a project"),
                ("save", "Save", self.file_save, QKeySequence.Save, "Save the project"),
                ("save_as", "Save as…", self.file_save_as, QKeySequence.SaveAs, "Save the project as another file"),
                None,
                ("import", "Import…", self.file_import, QKeySequence("Ctrl+I"),
                 "Import a part (STEP, IGES, BREP, or an STL or 3MF mesh made solid), or a DXF or SVG drawing into a sketch (Ctrl+I)"),
                ("export", "Export…", self.file_export, None, "Export the model as STEP, STL or 3MF (bodies kept apart, in their colours)"),
                ("drawing", "2D drawing…", self.open_drawing, QKeySequence("Ctrl+D"),
                 "2D drawing: the model's views with hidden lines and dimensions, saved as PDF, SVG or DXF (Ctrl+D)"),
                None,
                ("settings", "Settings…", lambda: self.open_settings(), QKeySequence("Ctrl+,"),
                 "rCad's settings: the theme, units for new projects, autosave, and the keyboard shortcuts (Ctrl+,)"),
                ("report", "Report a bug…", lambda: self.bugs.open(), None,
                 "Put together a report of something that went wrong, to read and send yourself (nothing is sent by itself)"),
                ("about", "About rCad", lambda: show_about(self), None,
                 "About rCad: its version, its licence (GPL-3.0-or-later) and the libraries it uses")]:
            if entry is None:
                rb.add_file_action(None)
                continue
            key, text, slot, sc, tip = entry
            a = self._act(text, slot, tip, shortcut=sc)
            a.setIcon(icons.icon(key))
            a.setProperty("icon_key", key)
            rb.add_file_action(a)
            self.addAction(a)
            file_actions[key] = a
            if sc is not None:
                self.key_actions[text.rstrip("…")] = (a, a.shortcut().toString())
        self.recent = RecentProjects(self, file_actions["save"])  # File → Open recent (see recent)
        undo_a = self._act("Undo", self.undo, "Undo (Ctrl+Z)", shortcut=QKeySequence.Undo)
        redo_a = self._act("Redo", self.redo, "Redo (Ctrl+Shift+Z)", shortcut=QKeySequence.Redo)
        self.key_actions["Undo"] = (undo_a, undo_a.shortcut().toString())
        self.key_actions["Redo"] = (redo_a, redo_a.shortcut().toString())
        self.addAction(undo_a)
        self.addAction(redo_a)
        rb.add_quick(file_actions["save"], "save")
        rb.add_quick(undo_a, "undo")
        rb.add_quick(redo_a, "redo")
        find = self._act("🔍 Find a tool", lambda: self.find_tool(), "Type a tool's name, or what it does, and press Enter "
                         "(Ctrl+F, or / in the view)", shortcut="Ctrl+F")
        self.addAction(find)
        self.key_actions["Find a tool"] = (find, find.shortcut().toString())
        fb = QToolButton()
        fb.setDefaultAction(find)
        fb.setProperty("icon_key", "search")
        fb.setIcon(icons.icon("search"))
        fb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        fb.setAutoRaise(True)
        rb.addWidget(fb)
        rb._buttons.append(fb)
        v_btn = self._act("Variables", self._edit_variables, "Edit parametric variables and expressions (Ctrl+Shift+V)",
                          shortcut="Ctrl+Shift+V")
        self.addAction(v_btn)
        self.key_actions["Variables"] = (v_btn, v_btn.shortcut().toString())
        vb = QToolButton()
        vb.setDefaultAction(v_btn)
        vb.setProperty("icon_key", "variables")
        vb.setIcon(icons.icon("variables"))
        vb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        vb.setAutoRaise(True)
        rb.addWidget(vb)
        rb._buttons.append(vb)
        variants = self._act("Variants…", lambda: self.variants_tool.show(),
                             "Named sets of the variables' values (M6 / M8 / M10…): add, change, use and export each")
        wb = QToolButton()
        wb.setDefaultAction(variants)
        wb.setProperty("icon_key", "variants")
        wb.setIcon(icons.icon("variants"))
        wb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        wb.setAutoRaise(True)
        rb.addWidget(wb)
        rb._buttons.append(wb)
        rb.addWidget(self.variants_tool.make_pick())
        self.unit_combo = QComboBox()
        self.unit_combo.addItems(list(UNITS))
        self.unit_combo.setToolTip("Display and input units (geometry is stored in mm)")
        self.unit_combo.currentTextChanged.connect(self.set_units)
        rb.addWidget(self.unit_combo)
        self.theme_button = QToolButton()  # the look: as the desktop has it, light or dark
        self.theme_button.setToolTip("Light or dark, or as the desktop has it")
        self.theme_button.setProperty("icon_key", "theme")
        self.theme_button.setAutoRaise(True)
        self.theme_button.setPopupMode(QToolButton.InstantPopup)
        looks, one = QMenu(self.theme_button), QActionGroup(self.theme_button)
        self.theme_actions = {}
        for name in CHOICES:
            a = looks.addAction("As the desktop" if name == "system" else name.title(),
                                lambda n=name: self.set_theme(n))
            a.setCheckable(True)
            one.addAction(a)
            self.theme_actions[name] = a
        self.theme_button.setMenu(looks)
        rb.addWidget(self.theme_button)
        rb._buttons.append(self.theme_button)
        self._build_nav_button(rb)

    def find_tool(self):
        """Ctrl+F or /: the tools by name (see tool_search)."""
        self.tool_search.open()

    def refresh_tips(self):
        """Every tool's tooltip: its name, the key it has now, and what it does."""
        for page, _where, a in self.ribbon.tools():
            if a.property("tip") is None:
                a.setProperty("tip", a.toolTip())
            name = icons.label(a.text())
            a.setToolTip(shortcuts.tip(name, a.shortcut().toString() or shortcuts.key_of(page, name), a.property("tip")))

    def _build_tool_line(self):
        """Every modelling tool in one grouped line along the bottom of the view."""
        line = self.tool_line
        act = self._act

        # model page
        line.add_page("model")
        # The plane choice behind the Sketch list (also set directly by tests and scripts)
        self.plane_combo = QComboBox(self)
        self.plane_combo.addItems(["XY", "XZ", "YZ", "Selected face"])
        self.plane_combo.hide()

        def sketch_on(plane):
            return lambda _=False: (self.plane_combo.setCurrentText(plane), self.new_sketch())
        self.sketch_action = act("✏️ Sketch", lambda: self.shortcut_sketch(), "Draw on the selected flat face or plane "
                                 "(with nothing selected, on the floor); the arrow picks another plane")
        planes = QMenu(self)
        self.sketch_planes = [
            act("✏️ On XY (floor)", sketch_on("XY"), "Start a sketch on the XY plane"),
            act("✏️ On XZ (front)", sketch_on("XZ"), "Start a sketch on the XZ plane"),
            act("✏️ On YZ (side)", sketch_on("YZ"), "Start a sketch on the YZ plane"),
            act("✏️ On selected face", sketch_on("Selected face"), "Start a sketch on the selected planar face")]
        for a in self.sketch_planes:
            planes.addAction(a)
        self.sketch_action.setMenu(planes)
        self.sketch_action.setProperty("split", True)
        # Home: what most parts are made with, in the order it is used; each is also on its own tab, with the
        # rest of its kind
        extrude = act("⇈ Extrude", lambda: self.extrude(), "Extrude the selected (or last) sketch")
        cut = act("⇊ Cut", lambda: self.extrude_cut(), "Extrude the selected (or last) sketch and take it away from the bodies: "
                  "all it meets, or only the ones you pick")
        revolve = act("⟳ Revolve", self.revolve, "Revolve the selected (or last) sketch")
        pushpull = act("↕️ Push/Pull", self.pushpull, "Move the selected face along its normal (a curved one out or in "
                       "everywhere)")
        fillet = act("◐ Fillet", self.fillet, "Round the selected edges")
        chamfer = act("◺ Chamfer", self.chamfer, "Bevel the selected edges")
        hole = act("⊚ Hole", self.hole, "A screw hole (ISO M2 to M12) where you clicked on the selected face")
        shell = act("◫ Shell", self.shell, "Hollow the body out, leaving the selected faces open")
        pattern = act("▦ Pattern", lambda: self.pattern(), "Repeat a step (the one that made the selected face, or "
                      "the one picked in History) in a row, a grid or around an axis")
        mirror = act("⇋ Mirror step", lambda: self.mirror_step(), "Mirror a step (the one that made the selected "
                     "face, or the one picked in History) across a plane")
        plane = act("▱ Plane", self.construct_plane, "A construction plane: offset from the selected plane or flat "
                    "face, midway between two flat faces, or turned about a straight edge")
        line.add_group("model", "Home", [
            "Draw", self.sketch_action,
            "Make", extrude, cut, revolve,
            "Shape", pushpull, fillet, chamfer, hole,
            "Repeat", pattern, mirror,
            "Guides", plane])
        line.add_group("model", "Create", [
            "Solid",
            extrude, cut, revolve,
            act("↝ Sweep", self.sweep, "Sweep a sketch profile along a sketch path"),
            act("⌁ Loft", self.loft, "Loft between sketch sections"),
            "Detail",
            act("⟋ Rib", self.rib, "A web from the selected (or last) sketch's line: it fills the gap the line closes "
                "off against the part (an inside corner, between two walls), as thick as you set"),
            act("𝐀 Lettering", self.lettering, "Text raised on or cut into the selected face: flat, or round the "
                "outside of a rod"),
            "Sheet metal",
            act("▭ Sheet metal", lambda: self.sheet_metal(), "The selected (or last) sketch's outline as a metal "
                "plate: its thickness and bend radius"),
            act("⊓ Flange", lambda: self.add_flange(), "Bend flanges up or down on the selected straight edges "
                "of a sheet metal part"),
            act("📄 Flat pattern…", lambda: self.save_flat_pattern(), "The sheet metal part unfolded, saved as DXF "
                "to cut (with its bend lines)"),
            "Insert",
            act("🔩 Standard part…", lambda: self.library_tool.open(), "An ISO screw, nut, washer, dowel pin or ball "
                "bearing as a component (into the selected hole's round edge, if one is)"),
            act("⌨ Script step…", lambda: self.script_tool.open(), "A step whose shape a Python script makes, run "
                "again whenever the model rebuilds (so it follows the variables it names)"),
        ])
        line.add_group("model", "Modify", [
            "Shape",
            pushpull, fillet, chamfer, hole, shell,
            act("⇡ Thicken", self.thicken, "Grow the selected faces (flat or curved) by a thickness"),
            act("🔩 Thread", self.thread, "An ISO metric thread on the selected round face: outside on a "
                "rod, inside a hole"),
            "Repeat",
            pattern, mirror,
            "Faces",
            act("⇱ Offset face", self.offset_faces, "Move the selected faces (flat or curved) out or in; the faces "
                "around them stretch to follow"),
            act("⟀ Tilt face", self.tilt_face, "Turn the selected flat face about one of its edges (with the "
                "edge selected too: that one) or a construction axis on it; the faces around it follow"),
            act("⇶ Flush face", self.flush_face, "Line the selected flat face up with another selected flat face "
                "or a construction plane, a gap off it if you like; the faces around it follow"),
            act("⇆ Slide face", self.slide_face, "Slide the selected flat face across its plane with the boss "
                "it tops or the pocket it floors"),
            act("◠ Curve face", self.curve_face, "Make the selected flat face a dome or a barrel of a given "
                "radius, bulging out or dished in"),
            act("⌫ Delete face", self.delete_faces, "Remove the selected faces (a fillet, chamfer, hole or "
                "boss); the faces around them extend to close the gap"),
            "Bodies",
            act("✥ Move body", self.move_bodies, "Move or rotate the selected bodies (double-click selects one)"),
            act("⇋ Mirror body", self.mirror_bodies, "Mirror the selected bodies across a plane (or a flat face "
                "selected with them)"),
            act("⫽ Split body", self.split_bodies, "Cut the selected bodies in two along a plane (or a flat "
                "face selected with them)"),
            act("⊕ Combine bodies", lambda: self.combine_bodies(), "Union, subtract or intersect the selected "
                "bodies"),
            "History",
            act("🗑 Delete feature", self.delete_feature, "Delete the highlighted feature"),
        ])
        line.add_group("model", "Construct", [
            plane,
            act("⟋ Axis", self.construct_axis, "A construction axis: of a round edge or face, along a straight "
                "edge, where two flat faces meet, or through the centres of two round edges"),
            act("✏️ Sketch on plane", lambda: self.sketch_on_step(), "Start a sketch on the selected "
                "construction plane"),
        ])
        line.add_group("model", "Assemble", [
            act("⊕ Component…", lambda: self.insert_component(), "Put another rCad project or a STEP, IGES, BREP "
                "or STL part in as bodies of its own, placed with arrows and rings"),
            act("⚙ Joint", self.add_joint, "Join the selected body to another: a hinge or slider on a "
                "construction axis (or fixed); it moves with the body it hangs on"),
            act("⧉ Mate", self.mate_faces, "Put the body of one selected flat face onto the other selected "
                "flat face (face to face or flush, a gap apart), or line up two round faces or edges (a pin "
                "in a hole)"),
            act("▶ Drive", lambda: self.drive_joint(), "Move the selected body's hinge or slider (or the last "
                "one) through its range with a slider, play it to and fro, and sweep it for overlaps"),
            act("💥 Explode", self.explode, "Spread the bodies out to see how they go together (display only)"),
            act("⟳ Update components", lambda: self.update_components(), "Read the components' files again"),
        ])
        display = self.display_actions()  # (the styles, then smooth shading and tags, the analyses, a picture)
        styles = display[:len(self.display_style_actions)]
        line.add_group("model", "Inspect", [
            act("⚠ Interference", lambda: self.check_interference(), "Which bodies overlap, and by how much"),
            act("⚖ Mass", self.mass_properties, "Each body's mass from its material (or a density of its own), and "
                "the mass, centre of gravity and moments of inertia of them all or of the selected bodies"),
            "Manufacture", self.draft_action, self.overhang_action, self.thickness_action, self.clearance_action,
        ])
        line.add_group("model", "View", [
            act("⛶ Fit", lambda: self.view.glide(self.view.frame_all), "Fit the model in view (Home)"),
            act("◧ Section", self.section_view, "Cut the model open on screen along a plane (the selected plane "
                "or flat face, or XY, XZ, YZ); display only"),
            "Style", *styles,
            "Show", self.smooth_action, self.flat_lines_action, self.show_lines_action, self.var_tags_action,
            self.save_image_action,
        ])
        line.add_group("model", "Tools", [
            act("🐍 Console", lambda: self.open_console(), "Python with the model at hand, and the project's "
                "macros: scripts kept with it, run in one undo step"),
            "Help",
            act("⌨ Keys", lambda: self.cheat_sheet.show_for(self.mode), "The keyboard shortcuts (? or F1)"),
            act("⚙ Settings…", lambda: self.open_settings(), "The theme, units for new projects, autosave, and "
                "changing the keyboard shortcuts (Ctrl+,)"),
            act("🎓 Tutorials…", self.open_tutorials, "Step-by-step walks through a first part and each of rCad's "
                "major features (each starts a new project)"),
        ])

        # sketch page
        line.add_page("sketch")
        group = QActionGroup(self)
        self.tool_actions = {}
        draw = []
        for name, text in [("select", "⌖ Select"), ("line", "╱ Line"), ("rect", "⬜ Rectangle"),
                           ("circle", "◯ Circle"), ("polygon", "⬡ Polygon"), ("arc", "◠ Arc"),
                           ("tarc", "◡ Tangent arc"), ("spline", "⌒ Spline"), ("ellipse", "⬭ Ellipse"),
                           ("freehand", "✎ Freehand"), ("text", "𝐓 Text"), ("fillet", "◜ Fillet"), ("chamfer", "◸ Chamfer"), ("trim", "✂ Trim"),
                           ("split", "⋮ Split"), ("mirror", "⇋ Mirror"),
                           ("project", "⬚ Project")]:
            a = act(text, (lambda _=False: self.sketch_fillet()) if name == "fillet"
                    else (lambda _=False: self.sketch_chamfer()) if name == "chamfer"
                    else (lambda _=False: self.sketch_split()) if name == "split"
                    else (lambda _=False, n=name: self.set_tool(n)), checkable=True)
            group.addAction(a)
            a.setChecked(name == "select")
            self.tool_actions[name] = a
            draw.append(a)
        by = {a.text(): a for a in draw}
        self.draw_button = line.add_group("sketch", "Draw", [
            by["⌖ Select"], "Shapes", *[by[t] for t in ("╱ Line", "⬜ Rectangle", "◯ Circle", "⬡ Polygon", "◠ Arc",
                                                        "◡ Tangent arc", "⌒ Spline", "⬭ Ellipse", "✎ Freehand", "𝐓 Text")],
            "Edit", *[by[t] for t in ("◜ Fillet", "◸ Chamfer", "✂ Trim", "⋮ Split", "⇋ Mirror", "⬚ Project")]])
        tips = {"Symmetry": "Hold two points symmetric about a line (select all three); otherwise starts Mirror"}
        constraints = []
        for item in [
                "Relations", ("Horizontal", "horizontal"), ("Vertical", "vertical"), ("Coincident", "coincident"),
                ("Parallel", "parallel"), ("Perpendicular", "perpendicular"), ("Equal", "equal"),
                ("Equal radius", "equal_radius"), ("Tangent", "tangent"), ("Concentric", "concentric"),
                "Dimensions", ("Distance", "distance"), ("Spacing", "spacing"), ("Diameter", "diameter"),
                ("Radius", "radius"), ("Angle", "angle"), ("Expression", "expression"),
                "Placement", ("Symmetry", "symmetry"), ("Fixed", "fixed"), ("Point on line", "point_on_line")]:
            if not isinstance(item, tuple):
                constraints.append(item)
                continue
            text, kind = item
            constraints.append(act(text, lambda _=False, k=kind: self.add_constraint(k),
                                   tips.get(text, f"Add a {kind} constraint to the selection")))
        self.marks_action = act("👁 Show constraint marks", self.constraint_editor.toggle_marks,
                                "Small symbols beside the geometry each constraint holds", checkable=True)
        self.marks_action.setChecked(True)
        constraints += [None, self.marks_action]
        line.add_group("sketch", "Constrain", constraints, small=True)
        self.model_snap_action = act("⌗ Snap to model", self.sketcher.toggle_model_snap,
                                     "Drawing snaps to the model's corners, middles, centres and edges, and is held to them",
                                     checkable=True)
        self.model_snap_action.setChecked(self.sketcher.snap_to_model)
        line.add_group("sketch", "Modify", [
            act("┄ Construction (Q)", self.toggle_construction,
                "Make the selected lines, circles and arcs reference geometry (or normal again): dashed, "
                "used for snapping and constraints, never part of a region"),
            self.model_snap_action,
            act("⧉ Offset", self.offset_selection,
                "A parallel copy of the selected lines, arcs and circles, kept at a distance"),
            act("✥ Move / rotate / scale (M)", self.move_sketch_selection,
                "Move, turn or scale the selected sketch items about their middle"),
            act("⁂ Pattern (Shift+P)", self.pattern_sketch_selection,
                "Copies of the selected sketch items in a row or round a point, tied to the original"),
            act("🖼 Reference image… (I)", lambda: self.add_reference_image(),
                "Lay a photo, scan or drawing on the sketch plane to trace over (never part of the model)"),
            act("📥 Import drawing…", lambda: self.import_drawing(),
                "Bring the lines, circles and arcs of a DXF or SVG drawing into this sketch"),
            act("🗑 Delete selection", self.delete_selection, "Delete selected sketch items"),
            act("🗑 Delete constraint", self.delete_constraint, "Delete the constraint highlighted in the list"),
        ])
        line.add_separator("sketch")
        self.snap = NumberField(1.0, "length", MM, lo=0.0, hi=1e4)
        self.snap.setFixedWidth(80)
        self.snap.HINT = "Grid snap step when zoomed in; zooming out scales it up (0 = off). " + NumberField.HINT
        self.snap.setToolTip(self.snap.HINT)
        snap_label = QLabel(" Snap ")
        line.add_widget("sketch", snap_label)
        line.add_widget("sketch", self.snap)
        line.add_separator("sketch")
        line.add_action("sketch", act("⇈ Extrude", lambda: self.extrude_from_sketch(),
                                      "Extrude the highlighted regions (Select tool: click a region to highlight it)"))
        line.add_action("sketch", act("⇊ Cut", lambda: self.cut_from_sketch(), "Extrude the highlighted regions and take them "
                                      "away from the bodies"))
        line.add_action("sketch", act("✓ Exit sketch", self.finish_sketch, "Finish the sketch"))
        line.add_group("sketch", "Tools", [
            "Help",
            act("⌨ Keys", lambda: self.cheat_sheet.show_for(self.mode), "The keyboard shortcuts (? or F1)"),
            act("🎓 Tutorials…", self.open_tutorials, "Step-by-step walks through a first part and each of rCad's "
                "major features (each starts a new project)"),
        ])

        # a tool's settings bar takes the line's place while it is open
        self.tool_bar.active_changed.connect(line.set_suppressed)

        # quick buttons beside the selection
        self.quick = QuickButtons(self.view)
        self.quick.tip_for = lambda label, tip: shortcuts.tip(
            icons.label(label) if any(c.isalnum() for c in label) else "Delete",
            shortcuts.key_of(self.mode, icons.label(label)) if any(c.isalnum() for c in label) else "Delete", tip)
        self.tool_search = ToolSearch(self)
        self.refresh_tips()
        self._init_hover_preview()
        self._init_variable_tags()
        self._init_tutorial()
        self._init_gimbal()
        self.quick.hovered.connect(self.hover_tool)
        for (page, _), b in line.groups.items():  # the model's tools preview too, under the pointer
            if page == "model":
                for a in b.menu().actions():
                    if a.text() and not a.property("previewed"):  # (a tool can be on two tabs)
                        a.setProperty("previewed", True)
                        a.hovered.connect(lambda a=a: self.hover_tool(a.text()))
        line.left.connect(lambda: self.hover_tool(""))
        self._region_anchor = None  # world centre of the highlighted region (set in _update_regions)
        self.view.paint_hooks.append(self._place_quick)
        self.tool_bar.active_changed.connect(lambda _active: self._refresh_quick())
        self.recovery = RecoveryTool(self)  # unsaved work left by a crash (see recovery_notice)
        self.bugs = BugTool(self)  # a notice when something went wrong, and the report (see bug_report)
        # a tag at the top of the view naming what is selected
        self.sel_tag = QLabel(self.view)
        self.sel_tag.setObjectName("selTag")
        self.sel_tag.setStyleSheet(f"#selTag {{ {style.PILL} }}")
        self.sel_tag.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.sel_tag.hide()
        self.view.paint_hooks.append(self._place_tag)

    # ---- units
    @property
    def unit(self):
        return UNITS[self.doc.units]

    def _apply_units(self):
        u = self.unit
        self.unit_combo.blockSignals(True)
        self.unit_combo.setCurrentText(u.name)
        self.unit_combo.blockSignals(False)
        self.snap.unit = u
        self.snap.set_value(u.snap * u.mm)
        self.view.unit_mm = u.mm
        self.view.unit = u
        self.refresh()

    def open_settings(self):
        self._settle_session()
        if getattr(self, "settings_window", None) is None:
            self.settings_window = settings_dialog.SettingsDialog(self)
        self.settings_window.show()
        self.settings_window.raise_()
        return self.settings_window

    def set_units(self, name: str):
        if name in UNITS and name != self.doc.units:
            self.doc.units = name
            self.mark_dirty()
            self._apply_units()

    def set_theme(self, name: str, save: bool = True):
        self.view.theme = apply_choice(name)
        dark = self.view.theme.name == "dark"
        icons.set_colours(*icons.colours_for(dark))
        self.ribbon.restyle()
        self._restyle_panels(dark)
        self.view.restyle()  # (the sketch's marks and the cube's buttons read on the new background)
        self.theme_actions[name].setChecked(True)
        if save:
            QSettings("rcad", "rcad").setValue("theme", name)
        self.view.update()

    def _restyle_panels(self, dark: bool):
        """The side panels, the settings bar and the tags over the view, in the theme's colours."""
        self.setStyleSheet(style.sheet(dark) + windows.sheet(dark))
        windows.recolour(self)
        step_rows.StepDelegate.quiet = QColor(style.ui(dark).sub)
        step_rows.CheckDelegate.colours = style.ui(dark)
        if self.mouse_hints is not None:
            self.mouse_hints.soon()
        refresh = getattr(self, "refresh_history_icons", None)
        if refresh is not None:
            refresh()

    # ---- variables / expressions
    def _edit_variables(self):
        dialog = VariablesDialog(self, self.doc.variables)
        if not dialog.exec():
            return
        self.set_variables(dialog.variables())

    def set_variables(self, variables: dict[str, float]) -> bool:
        """New variable values: the dimensions and step sizes typed with them follow. One undo step.
        False (nothing changed, the reason in a message) if a sketch can't be solved with them."""
        self._settle_session()
        before = self.doc.to_dict()
        try:
            self.doc.follow_variables(dict(variables))
        except ValueError as error:
            self.picks.tell("Invalid variables", str(error))
            return False
        v = self.doc.variant  # (still that variant only if the values are its own)
        if v and (v not in self.doc.variants or self.doc.variant_values(v) != self.doc.variables):
            self.doc.variant = ""
        self._undo.append(before)
        self._redo.clear()
        self.rebuild()
        return True

    def use_variant(self, name: str) -> bool:
        """Set the variables to a variant's values (one undo step), and rebuild."""
        if name not in self.doc.variants:
            return False
        if not self.set_variables(self.doc.variant_values(name)):
            return False
        self.doc.variant = name
        self.variants_tool.refresh()
        self.statusBar().showMessage(f"Variant {name}.", 4000)
        return True

    # ---- state / refresh
    def set_mode(self, mode):
        self._settle_session()
        self.picks.close_card()
        if self.spline_tool.drawing and self.mode == "sketch":
            self.finish_spline()
        self.mirror_tool.finish()  # leaving the sketch keeps the mirror images shown
        self.fields.stop()
        self.mode = mode
        sketching = mode == "sketch"
        self.tool_line.set_page("sketch" if sketching else "model")
        self.constraint_dock.setVisible(sketching)
        self.view.left_orbits = not sketching
        self.view.camera.ortho = sketching
        self.view.sketch = self.doc.features[self.sketch_index].sketch if sketching else None
        self.view.sketch_sel.clear()
        self.view.preview = []
        self.sketcher.drop_pending()
        self.view.snap_mark = None
        self.hover_region = None
        self._update_regions()
        self.refresh_items()  # (a sketch has its own choice of reference planes)

    def mark_dirty(self, dirty=True):
        self.dirty = dirty
        if dirty and hasattr(self, "recovery"):
            self.recovery.notice.fade()  # at work: out of the way
        name = self.path or "untitled"
        self.setWindowTitle(f"rCad - {name}{' *' if dirty else ''}")

    def refresh_constraints(self):
        self.constraints.clear()
        if self.mode != "sketch":
            return
        sk = self.sketch
        for i, c in enumerate(sk.constraints):
            name = CONSTRAINT_LABELS.get(c.kind, c.kind.replace("_", " ").capitalize())
            shown = c.label(self.unit).partition(" = ")[2]  # its size, and the formula if it has one
            item = QListWidgetItem(name + (step_rows.SEP + shown if shown else ""))
            key = icons.for_action(name)
            if key:
                item.setIcon(icons.icon(key))
            item.setToolTip("Click to see what it holds; double-click to change its size; Delete removes it")
            self.constraints.addItem(item)
        self.sketch_status.setText(self._sketch_says(sk))

    @staticmethod
    def _sketch_says(sk: Sketch) -> str:
        """How far the sketch is pinned down, and what is in it."""
        free = sk.status.split(" ")[0] if sk.status.endswith("DOF") else ""
        how = ("Fully defined" if sk.status == "fully constrained" else f"Can still move {free} way{'s' if free != '1' else ''}" if free
               else sk.status[:1].upper() + sk.status[1:])
        kinds = [(len(sk.lines), "line"), (len(sk.circles), "circle"), (len(sk.arcs), "arc"),
                 (len(sk.splines), "spline"), (len(sk.ellipses), "ellipse")]
        return "\n".join(t for t in (how, ", ".join(f"{n} {k}{'s' if n != 1 else ''}" for n, k in kinds if n)) if t)

    def _constraint_clicked(self, item):
        """A click on a constraint in the list lights up what it holds."""
        i = self.constraints.row(item)
        if self.view.sel_constraint != i:
            self.select_constraint(i)

    @property
    def sketch(self) -> Sketch:
        return self.doc.features[self.sketch_index].sketch

    def _push_undo(self):
        if self._restoring:
            return
        self.picks.let_go()
        self._settle_session()  # another change: keep (or drop, if failing) the open tool's feature
        self._undo.append(self.doc.to_dict())
        self._redo.clear()

    def _push_sketch_undo(self):
        self._settle_session()
        if self._sketch_restoring or self.mode != "sketch":
            return
        self._sketch_undo.setdefault(self.sketch_index, []).append(self.sketch.to_dict())
        self._sketch_redo.pop(self.sketch_index, None)

    def _restore_sketch(self, d, index):
        sk = self.doc.features[index].sketch
        restored = Sketch.from_dict(d)
        self.mirror_tool.reset()  # what it had picked may be gone
        for name in ("plane", "points", "lines", "circles", "arcs", "splines", "ellipses", "texts", "images", "construction", "constraints", "selection",
                     "projected"):
            setattr(sk, name, getattr(restored, name))
        sk.solve()
        self.sketcher.drop_pending()
        self.view.snap_mark = None
        self.view.preview = []
        self.view.sketch_sel.clear()
        self.hover_region = None
        self._update_regions()
        self.refresh()

    def undo_sketch(self):
        self._settle_session()
        self.fields.stop()  # the shape the boxes were on may be gone
        history = self._sketch_undo.get(self.sketch_index, [])
        if not history:
            return False
        self._sketch_restoring = True
        self._sketch_redo.setdefault(self.sketch_index, []).append(self.sketch.to_dict())
        self._restore_sketch(history.pop(), self.sketch_index)
        self._sketch_restoring = False
        return True

    def redo_sketch(self):
        self._settle_session()
        self.fields.stop()
        history = self._sketch_redo.get(self.sketch_index, [])
        if not history:
            return False
        self._sketch_restoring = True
        self._sketch_undo.setdefault(self.sketch_index, []).append(self.sketch.to_dict())
        self._restore_sketch(history.pop(), self.sketch_index)
        self._sketch_restoring = False
        return True

    def _clear_sketch_history(self):
        self._sketch_undo.clear()
        self._sketch_redo.clear()

    def undo(self):
        self._settle_session()
        if self.mode == "sketch" and self.mirror_tool.undo_pick():
            return
        if self.mode == "sketch" and self.undo_sketch():
            return
        if not self._undo:
            return
        self._restoring = True
        self._redo.append(self.doc.to_dict())
        d = self._undo.pop()
        self._restore_doc(d)
        self._clear_sketch_history()
        self.sketch_index = -1
        self.set_mode("model")
        self._run_rebuild()
        self.mark_dirty()
        self._apply_units()
        self.refresh()
        self._restoring = False

    def _restore_doc(self, d: dict):
        """The document as undo or redo left it. Saved views, drawing sheets and the exploded view aren't
        steps to undo: they stay as they are (and so do the macros)."""
        views, drawings, macros = self.doc.views, self.doc.drawings, self.doc.macros
        exploded = self.doc.exploded, self.doc.explode_along
        self.doc = Document([Feature.from_dict(f) for f in d["features"]], units=d.get("units", "mm"))
        self.doc.variables = d.get("variables", {})
        self.doc.set_variants(d.get("variants"), d.get("variant"))
        self.doc.set_materials(d.get("materials"))
        self.doc.looks = [dict(lk) for lk in d.get("looks", [])]
        self.doc.set_muted(d.get("muted_lines"))
        self.doc.set_rollback(d.get("rollback"))
        self.doc.set_folders(d.get("folders"))
        self.doc.views, self.doc.drawings, self.doc.macros = views, drawings, macros
        self.doc.exploded, self.doc.explode_along = exploded

    def redo(self):
        self._settle_session()
        if self.mode == "sketch" and self.redo_sketch():
            return
        if not self._redo:
            return
        self._restoring = True
        self._undo.append(self.doc.to_dict())
        d = self._redo.pop()
        self._restore_doc(d)
        self._clear_sketch_history()
        self.sketch_index = -1
        self.set_mode("model")
        self._run_rebuild()
        self.mark_dirty()
        self._apply_units()
        self.refresh()
        self._restoring = False

    def show_step(self, i: int | None):
        """Outline in the model the faces and edges history step i made, and (green, dashed) what it
        is built from (None: clear both)."""
        faces, edges, uses = set(), set(), {}
        if i is not None and self.mode == "model":
            if self.doc.mesh is not None:
                faces, edges = self.doc.step_outline(i)
            uses = self.step_uses(i)
        v = self.view
        if (faces, edges) != (v.step_faces, v.step_edges) or uses or v.step_uses:
            v.step_faces, v.step_edges, v.step_uses = faces, edges, uses
            v.update()

    def step_uses(self, i: int) -> dict:
        """What history step i is built from, for the view to draw: the faces, edges, corners and
        bodies picked for it, its sketches, the construction planes and axes it uses, and the
        steps a pattern repeats. Empty when it is built from nothing shown."""
        doc, v = self.doc, self.view
        if not 0 <= i < doc.applied:
            return {}
        picked = doc.step_inputs(i)
        lines, points, sketches = list(picked["lines"]), list(picked["points"]), []
        for r in doc.uses(i):
            g = doc.features[r]
            at = (g.datum or {}).get("at")
            if g.kind == "sketch":
                sketches.append(g.sketch)
            elif g.kind == "plane" and f"#{r}" in v.construction_planes:
                c = v._corners(f"#{r}")
                lines.append([tuple(p) for p in c] + [tuple(c[0])])
            elif g.kind == "axis" and at is not None and g.visible and r not in doc.errors:
                p, d = np.asarray(at["point"], float), np.asarray(at["dir"], float)
                half = v._datum_half * 0.8
                lines.append([tuple(p - d * half), tuple(p + d * half)])
            elif doc.mesh is not None:  # a step a pattern repeats: what it made
                m = doc.mesh
                lines += [[tuple(q) for q in m.edges[e].polyline] for e in sorted(doc.step_outline(r)[1])]
        if not (lines or points or sketches):
            return {}
        return {"lines": lines, "points": points, "sketches": sketches}

    def eventFilter(self, obj, event):
        if obj is not None and obj is getattr(self, "_var_editor", None):
            if event.type() == QEvent.KeyPress and self._variable_editor_key(event):
                return True
            if event.type() == QEvent.FocusOut:
                self.close_variable_editor()
            return False
        if obj is self.features.viewport() and event.type() == QEvent.Leave:
            self.show_step(None)
        return super().eventFilter(obj, event)

    def rebuild(self) -> bool:
        """Rebuild the model and show it. False if the rebuild was stopped (the change is undone)."""
        if not self._run_rebuild():
            return False
        self.mark_dirty()
        self.refresh()
        self._refresh_fillet_result_edges()
        self._settled()
        if self.doc.errors:
            i, msg = next(iter(self.doc.errors.items()))
            more = len(self.doc.errors) - 1
            also = f" (and {more} more step{'s' if more > 1 else ''})" if more else ""
            self.statusBar().showMessage(f"Step {i} failed and is skipped{also}: {msg}", 8000)
        return True

    def commit(self, feature: Feature) -> bool:
        """Add a feature (at the rollback marker); drop it again if the kernel rejects it."""
        self._push_undo()
        idx = self.doc.add(feature)
        if not self.rebuild():
            return False  # stopped: it is undone
        if idx in self.doc.errors:
            msg = self.doc.errors[idx]
            self.doc.delete(idx)
            self.rebuild()
            self.statusBar().clearMessage()  # (it isn't skipped: it is gone)
            self.picks.tell(f"{feature.name or feature.kind.replace('_', ' ').capitalize()} didn't work", msg)
            return False
        return True

    # ---- sketch mode
    def new_sketch(self):
        choice, on = self.plane_combo.currentText(), []
        if choice == "Selected face":
            if len(self.view.sel_faces) != 1:
                self.picks.ask("Sketch", "Click the flat face to draw on", picks.FLAT_FACE, self._sketch_on_selected_face)
                return
            k = next(iter(self.view.sel_faces))
            info = self.doc.mesh.faces[k]
            if info.normal is None:
                self.picks.ask("Sketch", "A sketch needs a flat face: click one", picks.FLAT_FACE, self._sketch_on_selected_face)
                return
            n = info.normal
            helper = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
            x = np.cross(helper, n)
            x /= np.linalg.norm(x)
            plane = SketchPlane(tuple(map(float, info.center)), tuple(map(float, x)), tuple(map(float, n)))
            if k < len(self.doc.mesh._face_shapes):  # (it goes where the face goes)
                on = [sketch_face.signature(self.doc.part, self.doc.mesh._face_shapes[k])]
        else:
            plane = standard_plane(choice)
        self._push_undo()
        n_sketch = sum(1 for f in self.doc.features if f.kind == "sketch") + 1
        self.enter_sketch(self.doc.add(Feature("sketch", f"Sketch {n_sketch}", sketch=Sketch(plane), ref_sigs=on)))

    def enter_sketch(self, index):
        self._push_undo()
        self.sketch_index = index
        self.set_mode("sketch")
        pl = self.sketch.plane
        self.view.glide(lambda: self.view.camera.look_at_plane(pl.origin, pl.normal, pl.xdir,
                                                               max(self.view.camera.dist, 60)))
        self.sketch.solve()
        self.refresh()

    def finish_sketch(self):
        index = self.sketch_index
        self.view.finish_swing()
        drop, face_on = self._leaving_sketch()
        self.set_mode("model")
        self._after_leaving_sketch(index, drop, face_on)
        self._run_rebuild()
        self.mark_dirty(bool(self.doc.features) or self.path is not None)
        self.refresh()

    def set_tool(self, name):
        # switching between Line and Tangent arc mid-chain carries on from the chain's end
        chain = self.pending[0] if (self.pending is not None and self.mode == "sketch" and name != self.tool
                                    and {self.tool, name} <= {"line", "tarc"}) else None
        if chain is None:
            self.sketcher._chain_item = None
        if self.spline_tool.drawing and self.mode == "sketch":
            self.finish_spline()  # another tool: the spline drawn so far is kept
        self.mirror_tool.finish()  # (and so are the mirror images shown)
        self.tool_actions[name].setChecked(True)
        self.draw_button.setText(f"Draw: {self.tool_actions[name].text().split(' ', 1)[1]} ▾")
        self.tool = name
        self.view.marks_clickable = name == "select"
        self.view.trim_preview = []
        self.sketcher._trim_stroke = []
        self.sketcher._freehand = []
        self.sketcher.drop_pending()
        self.view.snap_mark = None
        self.fields.stop()
        self.hover_region = None
        self.view.preview = []
        self.view.sketch_sel.clear()
        self._update_regions()
        if chain is not None:
            self._resume_chain(chain)
        if name == "mirror":
            self.statusBar().showMessage(ASK_LINE, 0)

    def _resume_chain(self, p: int):
        """Go on drawing from point p with the current tool (a tangent arc follows the chain's last curve)."""
        if self.tool == "tarc":
            self.sketcher._tarc_from = end_direction(self.sketch, p, prefer=self.sketcher._chain_item)
            if self.sketcher._tarc_from is None:
                return
        self.pending = (p, tuple(self.sketch.points[p]))
        self.sketcher.start_fields()
        self.statusBar().showMessage("Carrying on from the end of the chain.", 3000)

    def cancel(self):
        if not self.cheat_sheet.isHidden():  # Esc closes the shortcut list first
            self.cheat_sheet.hide()
            return
        if self.picks.asking:  # then what a tool was waiting for
            self.picks.close_card()
            return
        self.picks.close_card()
        v = self.view
        nothing_picked = not (v.sel_faces or v.sel_edges or v.sel_verts or v.sel_plane)
        if self.isolated is not None and self.mode == "model" and self._session is None and nothing_picked:
            self.show_all_bodies()  # with nothing selected, Esc ends isolating
            return
        if self.exploded and self.mode == "model" and self._session is None and nothing_picked:
            self.unexplode()  # then exploding
            self.statusBar().showMessage("Put back together.", 3000)
            return
        if self.view.section is not None and self.mode == "model" and self._session is None and nothing_picked:
            self.section_off()  # then the section view
            self.statusBar().showMessage("Section off.", 3000)
            return
        if self.cancel_image_scale():
            return
        if self._session is not None:  # Esc: the open tool is cancelled and the feature put back
            self._cancel_session()
            return
        if self.mode == "sketch" and self.spline_tool.drawing:
            self.finish_spline()  # Esc ends a spline, keeping what was drawn
            return
        if self.mode == "sketch" and self.mirror_tool.picking:
            self.mirror_tool.reset()  # Esc drops what was picked; again leaves the tool
            self.statusBar().showMessage("Mirror dropped. " + ASK_LINE, 6000)
            return
        if self.mode == "sketch" and self.pending is None and self.tool != "select":
            self.set_tool("select")  # Esc with nothing in progress leaves the drawing tool
            return
        ending_chain = self.mode == "sketch" and self.tool == "line" and self.pending is not None
        self.sketcher.drop_pending()
        self.view.snap_mark = None
        self.fields.stop()
        self.view.preview = []
        self.view.sketch_sel.clear()
        self.view.sel_faces.clear()
        self.view.sel_edges.clear()
        self.view.sel_verts.clear()
        self.view.sel_plane = None
        self.view.sel_constraint = None
        self.view.conflicts = set()
        for f in self.doc.features:
            if f.kind == "sketch" and (self.mode == "model" or f is self.doc.features[self.sketch_index]):
                f.sketch.selection = []
        # A held drag is reverted to the pre-drag positions before re-solving
        if self.sketcher._sketch_drag_active and self.sketcher._sketch_drag_orig is not None:
            for pi, (u, v) in self.sketcher._sketch_drag_orig.items():
                self.sketch.points[pi] = [u, v]
            self.sketcher._sketch_drag_active = False
            self.sketcher._sketch_press_uv = None
            self.sketcher._sketch_press_hit = None
            self.sketcher._sketch_drag_orig = None
            self.sketcher.solve()
        if ending_chain:  # Esc ends a line chain: keep the last segment's sizes on it
            self.sketcher.show_last_segment()
        self._update_regions()

    def _delete_feature_at(self, i: int):
        if not 0 <= i < len(self.doc.features):
            return
        self._push_undo()
        self.doc.delete(i)
        self._clear_sketch_history()
        self.rebuild()

    def edit_feature(self, item):
        if self._folder_of(item) is not None:  # a folder's row: fold or unfold it
            self.toggle_folder(self._folder_of(item))
            return
        i = self._step_of(item)
        if i is None:
            return  # the rollback bar
        f = self.doc.features[i]
        if i >= self.doc.applied and f.kind != "sketch":
            self.roll_to(i + 1)  # a rolled-back step: roll forward to it, to see what is edited
        if f.kind == "sketch":
            self.enter_sketch(i)
            return
        if f.kind == "extrude":
            self._extrude_session(f, "Edit extrude", new=False)
            return
        if f.kind == "revolve":
            self._revolve_session(f, "Edit revolve", new=False)
            return
        if f.kind == "pushpull":
            self._value_session(f, "Edit push/pull", "Distance (+ out)", new=False, lo=-1e5, hi=1e5, nonzero=True)
            return
        if f.kind in ("fillet", "chamfer"):
            self._value_session(f, f"Edit {f.kind}", "Radius" if f.kind == "fillet" else "Size",
                                new=False, lo=1e-4, hi=1e4)
            return
        if f.kind == "move":
            self._move_session(f, "Edit move", new=False)
            return
        if f.kind == "mirror":
            self._mirror_session(f, "Edit mirror", new=False)
            return
        if f.kind == "split":
            self._split_session(f, "Edit split", new=False)
            return
        if f.kind == "combine":
            self._combine_session(f, "Edit combine", new=False)
            return
        if f.kind == "hole":
            self._hole_session(f, "Edit hole", new=False)
            return
        if f.kind == "delete_face":
            self._begin_session("Delete face", [], f, False, lambda f, v: None)
            return
        if f.kind == "thread":
            self._thread_session(f, "Edit thread", new=False)
            return
        if f.kind == "tilt_face":
            self._tilt_session(f, "Edit tilt face", new=False)
            return
        if f.kind == "flush_face":
            self._flush_session(f, "Edit flush face", new=False)
            return
        if f.kind == "component":
            self.assembly._component_session(f, "Edit component", new=False)
            return
        if f.kind == "joint" and (f.joint or {}).get("type") == "mate":
            self.assembly._mate_session(f, "Edit mate", new=False)
            return
        if f.kind == "joint":
            self.assembly._joint_session(f, "Edit joint", new=False)
            return
        if f.kind == "sheet":
            self.sheet_tool.session(f, "Edit sheet metal", new=False)
            return
        if f.kind == "script":
            self.script_tool.open(i)
            return
        if f.kind == "rib":
            self._rib_session(f, "Edit rib", new=False)
            return
        if f.kind == "lettering":
            self._lettering_session(f, "Edit lettering", new=False)
            return
        if f.kind == "slide_face":
            self._slide_session(f, "Edit slide face", new=False)
            return
        if f.kind == "curve_face":
            self._curve_session(f, "Edit curve face", new=False)
            return
        if f.kind == "offset_face":
            self._value_session(f, "Edit offset face", "Distance (+ out)", new=False, lo=-1e5, hi=1e5, nonzero=True)
            return
        if f.kind in ("shell", "thicken"):
            self._shell_session(f, f"Edit {f.kind}", new=False)
            return
        if f.kind == "pattern" and f.pattern["type"] == "mirror":
            self._mirror_step_session(f, "Edit mirror", new=False)
            return
        if f.kind == "pattern":
            self._pattern_session(f, "Edit pattern", new=False)
            return
        if f.kind == "import":
            self._import_session(f)
            return
        if f.kind == "plane":
            self._plane_session(f, "Edit plane", new=False)
            return
        if f.kind == "axis":
            self._axis_session(f, "Edit axis", new=False)
            return
        if f.kind == "sweep":
            self._sweep_session(f, "Edit sweep", new=False)
            return
        if f.kind == "loft":
            self._loft_session(f, "Edit loft", new=False)
            return

def bare_dock(dock: QDockWidget):
    """A dock without a title bar while it is in its place (it gets it back when floating)."""
    none = QWidget(dock)
    none.setFixedHeight(0)
    dock.setTitleBarWidget(none)
    dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
    dock.topLevelChanged.connect(lambda out: dock.setTitleBarWidget(None if out else none))


def _forward(holder: str, names: str):
    """The window's one-line calls to an object of its own: window.<name>(...) is
    window.<holder>.<name>(...), for the menus, keys, other tools and tests that call them on the window."""
    for name in names.split():
        def call(self, *args, _name=name, **kw):
            return getattr(getattr(self, holder), _name)(*args, **kw)
        call.__name__ = call.__qualname__ = name
        setattr(MainWindow, name, call)


_forward("sessions", """_value_session _shell_session _pattern_session _hole_session _import_session _begin_session _open_session _session_changed
_cancel_session _settle_session""")
_forward("selector", """_update_regions _quick_spec _refresh_quick _place_quick _picking_regions_of _pick_region on_click
_clear_model_selection _body_faces _selected_bodies on_double_click select_tangent_chain select_loop
select_all on_box_select _selection_text _refresh_tag _place_tag _feature_for_edge on_hover""")
_forward("model_tools", """_sketch_on_plane _on_planes_toggled _sketch_on_selected_face _region_drag_target on_region_extrude
on_region_arrow_click set_extrude_operation on_wheel_adjust extrude extrude_cut extrude_from_sketch cut_from_sketch
_extrude_sketch _extrude_session _revolve_session _bodies_and_face move_bodies mirror_bodies
split_bodies combine_bodies _combine_session _split_session _move_session _mirror_session
mirror_step _mirror_step_session revolve sweep _sweep_session loft _loft_session hole pattern
_picked_face_sigs shell thicken offset_faces tilt_face _tilt_session default_curve_radius slide_face
_slide_session curve_face _curve_session flush_face _flush_session delete_faces thread
_thread_session rib _rib_session lettering _lettering_session pushpull on_extrude_commit on_offset_commit on_value_edit on_value_scrub
on_fillet_cancel _fillet_edge_dirs _fillet_edge_refs _fillet_result_edges
_refresh_fillet_result_edges _find_fillet_by_edge on_fillet_commit on_fillet_preview fillet chamfer""")



def main():
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)  # the section view's caps
    QSurfaceFormat.setDefaultFormat(fmt)
    crash = errors.install(version())
    app = QApplication(sys.argv)
    try:
        w = MainWindow()
        w.show()
    except Exception:
        sys.excepthook(*sys.exc_info())  # (into the log)
        cant_start()
        errors.closed()
        sys.exit(1)
    QTimer.singleShot(0, lambda: (w.start_fresh(), w.recovery.offer(), w.bugs.show_notice(crash)))
    code = app.exec()
    errors.closed()
    sys.exit(code)
