"""Ventana principal: barra lateral, paginas y panel de asistencia."""

from __future__ import annotations

import traceback

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .._version import APP_NAME, __version__
from . import theme
from .pages import PAGES, load_page
from .state import AppState
from .widgets.assist import AssistPanel
from .widgets.common import faint

NAV = [
    ("home", "Inicio", "1"),
    ("designer", "Disenador", "2"),
    ("animation", "Estudio de animaciones", "3"),
    ("editor", "Pixel Art Editor", "4"),
    ("sheet", "Sprite Sheet Player", "5"),
    ("comparator", "Comparador", "6"),
    ("library", "Biblioteca", "7"),
    ("projects", "Proyectos", "8"),
    ("settings", "Configuracion", "9"),
]


class MainWindow(QMainWindow):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._pages: dict[str, QWidget] = {}
        self._buttons: dict[str, QPushButton] = {}
        self._current = ""

        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1440, 900)
        self.setMinimumSize(1120, 720)
        self.setStyleSheet(theme.stylesheet())

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_sidebar())

        main_area = QWidget()
        area = QVBoxLayout(main_area)
        area.setContentsMargins(0, 0, 0, 0)
        area.setSpacing(0)
        self.stack = QStackedWidget()
        area.addWidget(self.stack, 1)
        root.addWidget(main_area, 1)

        self.assist = AssistPanel(state)
        root.addWidget(self.assist)
        self.setCentralWidget(central)

        self._build_statusbar()

        state.status_message.connect(self._on_status)
        state.toast.connect(self.show_toast)
        state.models_changed.connect(self.refresh_status)
        state.project_changed.connect(self.refresh_status)
        state.character_changed.connect(self.refresh_status)
        state.animation_changed.connect(self.refresh_status)
        state.task_progress.connect(self._on_status)

        self._install_shortcuts()
        start = (
            state.settings.last_page if state.settings.last_page in PAGES else "home"
        )
        QTimer.singleShot(0, lambda: self.navigate(start))
        self.refresh_status()

    # ------------------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("Sidebar")
        bar.setFixedWidth(232)
        layout = QVBoxLayout(bar)
        layout.setContentsMargins(14, 18, 14, 14)
        layout.setSpacing(6)

        brand = QLabel("PIXEL ART STUDIO")
        brand.setObjectName("BrandTitle")
        sub = QLabel("IA LOCAL · MOTOR PROPIO")
        sub.setObjectName("BrandSub")
        layout.addWidget(brand)
        layout.addWidget(sub)
        layout.addSpacing(14)

        for key, label, hint in NAV:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"{label}  ·  Ctrl+{hint}")
            btn.clicked.connect(lambda _=False, k=key: self.navigate(k))
            self._buttons[key] = btn
            layout.addWidget(btn)

        layout.addStretch(1)

        footer = QFrame()
        footer.setObjectName("SidebarFooter")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(10, 9, 10, 9)
        footer_layout.setSpacing(5)

        self.side_status = QLabel("Ollama: comprobando")
        self.side_status.setWordWrap(True)
        footer_layout.addWidget(self.side_status)

        self.side_project = QLabel("proyecto: —")
        self.side_project.setObjectName("Faint")
        self.side_project.setWordWrap(True)
        footer_layout.addWidget(self.side_project)

        self.side_model = QLabel("modelo: —")
        self.side_model.setObjectName("Faint")
        self.side_model.setWordWrap(True)
        footer_layout.addWidget(self.side_model)

        layout.addWidget(footer)
        return bar

    def _build_statusbar(self) -> None:
        bar = QStatusBar()
        bar.setSizeGripEnabled(False)
        self.setStatusBar(bar)

        self.status_message = QLabel("listo")
        self.status_message.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(self.status_message, 1)

        self.status_task = _status_label("sin tareas")
        self.status_project = _status_label("proyecto —")
        self.status_ollama = _status_label("ollama —")
        bar.addPermanentWidget(self.status_task)
        bar.addPermanentWidget(self.status_project)
        bar.addPermanentWidget(self.status_ollama)

    def _install_shortcuts(self) -> None:
        for key, _label, hint in NAV:
            shortcut = QShortcut(QKeySequence(f"Ctrl+{hint}"), self)
            shortcut.activated.connect(lambda k=key: self.navigate(k))
        undo = QShortcut(QKeySequence.StandardKey.Undo, self)
        undo.activated.connect(self._undo)
        redo = QShortcut(QKeySequence.StandardKey.Redo, self)
        redo.activated.connect(self._redo)

    # ------------------------------------------------------------------
    def navigate(self, key: str) -> None:
        if key not in PAGES:
            key = "home"
        page = self._pages.get(key)
        if page is None:
            try:
                page = load_page(key, self.state, self.navigate)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                page = _ErrorPage(key, exc)
            self._pages[key] = page
            self.stack.addWidget(page)
        self.stack.setCurrentWidget(page)
        self._current = key
        for name, btn in self._buttons.items():
            btn.setChecked(name == key)
        self.state.settings.last_page = key
        self.status_message.setText(f"{dict((k, l) for k, l, _ in NAV).get(key, key)}")
        # Avisar a las paginas que acaban de cargarse.
        if hasattr(page, "refresh"):
            try:
                page.refresh()
            except TypeError:
                pass
            except Exception:  # noqa: BLE001
                traceback.print_exc()

    def _undo(self) -> None:
        page = self._pages.get("editor")
        if page is not None and hasattr(page, "undo"):
            page.undo()

    def _redo(self) -> None:
        page = self._pages.get("editor")
        if page is not None and hasattr(page, "redo"):
            page.redo()

    # ------------------------------------------------------------------
    def refresh_status(self, *_) -> None:
        status = self.state.status
        online = bool(status.online)
        color = theme.COLORS["ok"] if online else theme.COLORS["error"]
        self.side_status.setText(
            ("Ollama conectado" if online else "Ollama sin conexion")
        )
        self.side_status.setStyleSheet(f"color: {color};")
        self.side_project.setText(f"proyecto: {self.state.project_name()}")
        self.side_model.setText(f"modelo: {self.state.main_model or '—'}")
        self.status_ollama.setText(
            f"ollama {status.version or ''}".strip() if online else "ollama offline"
        )
        self.status_project.setText(f"proyecto {self.state.project_name().lower()}")
        queue = self.state.tasks
        self.status_task.setText(
            f"tarea: {queue.current_name()}" if queue.busy() else "sin tareas"
        )

    def _on_status(self, message: str) -> None:
        self.status_message.setText(message)

    def show_toast(self, message: str) -> None:
        self.status_message.setText(message)

    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.state.shutdown()
        finally:
            super().closeEvent(event)


class _ErrorPage(QWidget):
    """Sustituto visible cuando una pagina falla al construirse."""

    def __init__(self, key: str, error: BaseException) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(10)
        title = QLabel(f"No se pudo cargar la pagina '{key}'")
        title.setObjectName("H2")
        layout.addWidget(title)
        layout.addWidget(faint(str(error)))
        layout.addStretch(1)


def _status_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Faint")
    label.setContentsMargins(8, 0, 8, 0)
    return label


__all__ = ["MainWindow"]
