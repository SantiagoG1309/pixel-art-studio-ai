"""Pagina de inicio: estado real, accesos rapidos y flujo de trabajo."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..state import AppState
from ..widgets.common import (
    PageHeader,
    ScrollPage,
    badge,
    button,
    card,
    faint,
    h2,
    h3,
    muted,
    pixmap_from_rgba,
    separator,
)

PHASES = [
    ("1. Base", "estructura, ajustes y carpetas"),
    ("2. Nucleo grafico", "RGBA, paletas, capas y deshacer"),
    ("3. Anatomia", "esqueletos por familia y validacion"),
    ("4. Personajes", "especificacion y rasterizado real"),
    ("5. Animacion", "plan de 10 puntos y poses"),
    ("6. Editor", "herramientas manuales por capa"),
    ("7. Hojas", "deteccion de rejilla y reproductor"),
    ("8. Comparador", "siluetas y metricas objetivas"),
    ("9. Exportacion", "Unity, Godot y GameMaker"),
    ("10. Biblioteca", "proyectos, versiones y ajustes"),
]


class HomePage(ScrollPage):
    def __init__(self, state: AppState, navigate: Callable[[str], None]) -> None:
        super().__init__(spacing=14)
        self.state = state
        self.navigate = navigate
        self._build()
        state.models_changed.connect(self.refresh)
        state.character_changed.connect(self.refresh)
        state.project_changed.connect(self.refresh)
        state.tasks_changed.connect(self.refresh)
        state.animation_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        header = PageHeader(
            "Inicio",
            "Estudio de pixel art con IA local. Todo lo que ves se calcula aqui: "
            "sin servicios externos y sin resultados simulados.",
        )
        header.add_action(
            button("Nuevo personaje", kind="Primary", on_click=self.new_character)
        )
        header.add_action(
            button(
                "Abrir editor", kind="Ghost", on_click=lambda: self.navigate("editor")
            )
        )
        self.body.addWidget(header)

        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.stat_cards: dict[str, QLabel] = {}
        for key, label in (
            ("proyectos", "Proyectos"),
            ("personajes", "Personajes"),
            ("animaciones", "Animaciones"),
            ("hojas", "Hojas"),
        ):
            frame, layout = card(padding=14, spacing=2)
            value = QLabel("0")
            value.setObjectName("H1")
            layout.addWidget(value)
            layout.addWidget(faint(label))
            stats.addWidget(frame)
            self.stat_cards[key] = value
        self.body.addLayout(stats)

        middle = QHBoxLayout()
        middle.setSpacing(12)
        middle.addWidget(self._build_continue(), 3)
        middle.addWidget(self._build_system(), 2)
        self.body.addLayout(middle)

        bottom = QHBoxLayout()
        bottom.setSpacing(12)
        bottom.addWidget(self._build_phases(), 3)
        bottom.addWidget(self._build_projects(), 2)
        self.body.addLayout(bottom)
        self.body.addStretch(1)

    def _build_continue(self) -> QWidget:
        frame, layout = card(padding=16, spacing=10)
        top = QHBoxLayout()
        top.addWidget(h2("Continuar"))
        top.addStretch(1)
        self.character_badge = badge("sin personaje")
        top.addWidget(self.character_badge)
        layout.addLayout(top)

        content = QHBoxLayout()
        content.setSpacing(14)
        self.preview = QLabel()
        self.preview.setFixedSize(168, 168)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet(
            "background: #0d0f14; border: 1px solid #2e3448; border-radius: 10px;"
        )
        content.addWidget(self.preview)

        info = QVBoxLayout()
        info.setSpacing(6)
        self.character_name = QLabel("—")
        self.character_name.setObjectName("H2")
        info.addWidget(self.character_name)
        self.character_species = muted("")
        info.addWidget(self.character_species)
        self.character_summary = faint("")
        info.addWidget(self.character_summary)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(button("Disenador", on_click=lambda: self.navigate("designer")))
        row.addWidget(
            button(
                "Animacion", kind="Ghost", on_click=lambda: self.navigate("animation")
            )
        )
        row.addWidget(
            button("Editor", kind="Ghost", on_click=lambda: self.navigate("editor"))
        )
        info.addLayout(row)
        info.addStretch(1)
        content.addLayout(info, 1)
        layout.addLayout(content)

        layout.addWidget(separator())
        self.last_task = faint("sin actividad reciente")
        layout.addWidget(self.last_task)
        return frame

    def _build_system(self) -> QWidget:
        frame, layout = card(padding=16, spacing=8)
        layout.addWidget(h2("Sistema"))
        self.ollama_state = QLabel("comprobando...")
        self.ollama_state.setObjectName("H3")
        layout.addWidget(self.ollama_state)
        self.ollama_detail = muted("")
        layout.addWidget(self.ollama_detail)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.model_labels: dict[str, QLabel] = {}
        for row, (key, label) in enumerate(
            (
                ("main", "Modelo de texto"),
                ("vision", "Modelo de vision"),
                ("ram", "RAM en uso"),
                ("tasks", "Cola"),
            )
        ):
            grid.addWidget(faint(label), row, 0)
            value = QLabel("—")
            value.setWordWrap(True)
            grid.addWidget(value, row, 1)
            self.model_labels[key] = value
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        layout.addWidget(separator())
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(
            button("Refrescar", kind="Ghost", on_click=self.state.refresh_models)
        )
        row.addWidget(
            button(
                "Configuracion",
                kind="Ghost",
                on_click=lambda: self.navigate("settings"),
            )
        )
        layout.addLayout(row)
        layout.addStretch(1)
        return frame

    def _build_phases(self) -> QWidget:
        frame, layout = card(padding=16, spacing=8)
        layout.addWidget(h2("Flujo de trabajo"))
        layout.addWidget(faint("Las diez fases del estudio, cada una funcional."))
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, (title, detail) in enumerate(PHASES):
            box, box_layout = card(padding=8, spacing=1, soft=True)
            label = QLabel(title)
            label.setObjectName("H3")
            box_layout.addWidget(label)
            box_layout.addWidget(faint(detail))
            grid.addWidget(box, i // 2, i % 2)
        layout.addLayout(grid)
        return frame

    def _build_projects(self) -> QWidget:
        frame, layout = card(padding=16, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h2("Proyectos recientes"))
        top.addStretch(1)
        top.addWidget(
            button(
                "Ver todos", kind="Ghost", on_click=lambda: self.navigate("projects")
            )
        )
        layout.addLayout(top)
        self.projects = QListWidget()
        self.projects.itemDoubleClicked.connect(self.open_project)
        layout.addWidget(self.projects, 1)
        return frame

    # ------------------------------------------------------------------
    def refresh(self, *_) -> None:
        stats = self.state.library.stats()
        for key, label in self.stat_cards.items():
            label.setText(str(stats.get(key, 0)))

        status = self.state.status
        online = bool(status.online)
        self.ollama_state.setText(
            "Ollama conectado" if online else "Ollama no disponible"
        )
        self.ollama_state.setStyleSheet(
            f"color: {'#3ddc97' if online else '#ff6b81'}; font-weight: 600;"
        )
        if online:
            self.ollama_detail.setText(
                f"version {status.version or '?'} · {len(status.installed)} modelos instalados"
            )
        else:
            self.ollama_detail.setText(
                status.message or "arranca `ollama serve` para usar la IA"
            )
        self.model_labels["main"].setText(self.state.main_model or "sin asignar")
        vision = self.state.vision_model
        self.model_labels["vision"].setText(
            (vision or "sin asignar")
            + ("" if status.vision_supported or not vision else " (sin vision)")
        )
        if status.ram_total_mb:
            self.model_labels["ram"].setText(
                f"{status.memory_mb / 1024:.1f} / {status.ram_total_mb / 1024:.0f} GB"
            )
        else:
            self.model_labels["ram"].setText("sin datos")
        queue = self.state.tasks
        self.model_labels["tasks"].setText(
            f"{queue.current_name()} en curso" if queue.busy() else "inactiva"
        )

        self.projects.clear()
        for project in self.state.library.projects()[:8]:
            item = QListWidgetItem(f"{project['name']} · {project['kind']}")
            item.setData(Qt.UserRole, project["id"])
            self.projects.addItem(item)

        self._refresh_character()

        if queue.history:
            last = queue.history[-1]
            self.last_task.setText(
                f"ultima tarea: {last['name']} · {last['status']} · {last['seconds']}s"
            )
        else:
            self.last_task.setText("sin actividad de IA todavia")

    def _refresh_character(self) -> None:
        character = self.state.character
        image = self.state.character_image()
        self.character_badge.setText(character.source)
        self.character_name.setText(character.name)
        self.character_species.setText(character.spec.species_id)
        if character.document is not None:
            self.character_summary.setText(character.document.summary())
        else:
            self.character_summary.setText("sin documento · pulsa Nuevo personaje")
        if image is not None:
            pix = pixmap_from_rgba(image)
            self.preview.setText("")
            self.preview.setPixmap(
                pix.scaled(160, 160, Qt.KeepAspectRatio, Qt.FastTransformation)
            )
        else:
            self.preview.clear()
            self.preview.setText("sin vista previa\ncrea un personaje")

    def new_character(self) -> None:
        self.state.new_character()
        self.navigate("designer")

    def open_project(self, item: QListWidgetItem) -> None:
        project_id = item.data(Qt.UserRole)
        if project_id and self.state.open_project(project_id):
            self.navigate("library")
            self.refresh()
