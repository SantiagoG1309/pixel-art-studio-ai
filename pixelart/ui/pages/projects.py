"""Proyectos: gestion de la biblioteca y exportacion a motores de juego."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ...core.config import exports_dir
from ...export import (
    ExportResult,
    export_gamemaker,
    export_godot,
    export_manifest,
    export_unity,
)
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    ScrollPage,
    badge,
    button,
    card,
    faint,
    h3,
    icon_from_rgba,
    mono,
    muted,
    pixmap_from_rgba,
    separator,
)

FORMATS = [
    ("unity", "Unity (PNG + JSON + guia)"),
    ("godot", "Godot (SpriteFrames .tres)"),
    ("gamemaker", "GameMaker (tira + GML)"),
    ("manifest", "Manifiesto generico (JSON)"),
]


class ProjectsPage(ScrollPage):
    def __init__(self, state: AppState) -> None:
        super().__init__(spacing=14)
        self.state = state
        self._build()
        state.project_changed.connect(self.refresh)
        state.character_changed.connect(self.refresh)
        state.animation_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        header = PageHeader(
            "Proyectos y exportacion",
            "Cada proyecto es un conjunto independiente de personajes, animaciones y "
            "hojas. La exportacion conserva las dimensiones originales.",
        )
        header.add_action(
            button("Nuevo proyecto", kind="Primary", on_click=self.new_project)
        )
        header.add_action(button("Guardar todo", kind="Ghost", on_click=self.save_all))
        header.add_action(
            button("Abrir carpeta", kind="Ghost", on_click=self.open_data_folder)
        )
        self.body.addWidget(header)

        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self._build_current(), 2)
        top.addWidget(self._build_export(), 3)
        self.body.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setSpacing(12)
        bottom.addWidget(self._build_projects(), 3)
        bottom.addWidget(self._build_history(), 2)
        self.body.addLayout(bottom)

        self.status = faint("")
        self.body.addWidget(self.status)
        self.body.addStretch(1)

    # ------------------------------------------------------------------
    def _build_current(self) -> QWidget:
        frame, layout = card(padding=16, spacing=10)
        layout.addWidget(h3("Proyecto activo"))
        self.project_name = QLabel("—")
        self.project_name.setObjectName("H2")
        layout.addWidget(self.project_name)

        self.project_kind = badge("")
        layout.addWidget(self.project_kind)

        self.project_stats = mono("")
        layout.addWidget(self.project_stats)

        self.project_thumb = QLabel()
        self.project_thumb.setFixedSize(128, 128)
        self.project_thumb.setAlignment(Qt.AlignCenter)
        self.project_thumb.setStyleSheet(
            "background: #0d0f14; border: 1px solid #2e3448; border-radius: 10px;"
        )
        layout.addWidget(self.project_thumb)

        layout.addWidget(separator())
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(button("Renombrar", kind="Ghost", on_click=self.rename_project))
        row.addWidget(button("Eliminar", kind="Danger", on_click=self.delete_project))
        layout.addLayout(row)

        layout.addWidget(separator())
        layout.addWidget(faint("Personaje activo"))
        self.character_line = muted("sin personaje")
        self.character_line.setWordWrap(True)
        layout.addWidget(self.character_line)
        self.animation_line = muted("sin animacion")
        layout.addWidget(self.animation_line)
        layout.addStretch(1)
        return frame

    def _build_export(self) -> QWidget:
        frame, layout = card(padding=16, spacing=10)
        layout.addWidget(h3("Exportar a motor"))
        layout.addWidget(
            faint(
                "Se exporta la animacion activa (o el sprite del personaje si no hay "
                "animacion). Se escribe PNG, hoja de sprites y metadatos."
            )
        )

        self.format_combo = QComboBox()
        for key, label in FORMATS:
            self.format_combo.addItem(label, key)
        layout.addWidget(_field("Formato", self.format_combo))

        self.export_name = QLineEdit("sprite")
        layout.addWidget(_field("Nombre del recurso", self.export_name))

        row = QHBoxLayout()
        row.setSpacing(8)
        self.ppu = QSpinBox()
        self.ppu.setRange(1, 256)
        self.ppu.setValue(16)
        row.addWidget(_field("Pixels Per Unit", self.ppu), 1)
        self.export_fps = QSpinBox()
        self.export_fps.setRange(1, 60)
        self.export_fps.setValue(10)
        row.addWidget(_field("FPS", self.export_fps), 1)
        layout.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.export_folder = QLineEdit(str(exports_dir()))
        row2.addWidget(self.export_folder, 1)
        row2.addWidget(button("Elegir...", kind="Ghost", on_click=self.pick_folder))
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(6)
        row3.addWidget(button("Exportar", kind="Primary", on_click=self.export))
        row3.addWidget(
            button("Exportar todo (Unity)", kind="Ghost", on_click=self.export_all)
        )
        layout.addLayout(row3)

        layout.addWidget(separator())
        self.export_log = QPlainTextEdit()
        self.export_log.setReadOnly(True)
        self.export_log.setObjectName("Mono")
        self.export_log.setMaximumHeight(150)
        layout.addWidget(self.export_log, 1)
        return frame

    def _build_projects(self) -> QWidget:
        frame, layout = card(padding=16, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Todos los proyectos"))
        top.addStretch(1)
        top.addWidget(button("Refrescar", kind="Ghost", on_click=self.refresh))
        layout.addLayout(top)

        self.projects = QListWidget()
        self.projects.setViewMode(QListWidget.IconMode)
        self.projects.setIconSize(QSize(72, 72))
        self.projects.setSpacing(6)
        self.projects.setResizeMode(QListWidget.Adjust)
        self.projects.itemDoubleClicked.connect(self.open_item)
        layout.addWidget(self.projects, 1)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(
            button(
                "Abrir", on_click=lambda: self.open_item(self.projects.currentItem())
            )
        )
        row.addWidget(button("Nuevo", kind="Ghost", on_click=self.new_project))
        row.addWidget(button("Eliminar", kind="Danger", on_click=self.delete_selected))
        layout.addLayout(row)
        return frame

    def _build_history(self) -> QWidget:
        frame, layout = card(padding=16, spacing=8)
        layout.addWidget(h3("Historial de evaluaciones"))
        layout.addWidget(
            faint("Cada analisis de calidad queda registrado con su puntuacion real.")
        )
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(self.show_evaluation)
        layout.addWidget(self.history, 1)
        return frame

    # ------------------------------------------------------------------
    # Estado
    # ------------------------------------------------------------------
    def refresh(self, *_) -> None:
        project = self.state.library.project()
        if project:
            self.project_name.setText(str(project.get("name", "Sin titulo")))
            self.project_kind.setText(str(project.get("kind", "character")))
        else:
            self.project_name.setText("Sin proyecto")
            self.project_kind.setText("—")
        stats = self.state.library.stats()
        self.project_stats.setText(
            f"personajes {stats.get('personajes', 0)} · "
            f"animaciones {stats.get('animaciones', 0)} · "
            f"hojas {stats.get('hojas', 0)}"
        )
        thumbnail = self.state.library.project_thumbnail(
            self.state.library.project_id or ""
        )
        if thumbnail is not None:
            pix = pixmap_from_rgba(thumbnail)
            self.project_thumb.setPixmap(
                pix.scaled(120, 120, Qt.KeepAspectRatio, Qt.FastTransformation)
            )
        else:
            image = self.state.character_image()
            self.project_thumb.setPixmap(
                pixmap_from_rgba(image if image is not None else _empty())
            )

        character = self.state.character
        if character.document is not None:
            self.character_line.setText(
                f"{character.name} · {character.spec.species_id} · {character.source}"
            )
        else:
            self.character_line.setText("sin personaje")
        animation = self.state.animation
        if animation is not None:
            self.animation_line.setText(
                f"{self.state.animation_name or animation.plan.action} · "
                f"{len(animation)} fotogramas · {animation.fps} fps"
            )
            if (
                not self.export_name.text().strip()
                or self.export_name.text() == "sprite"
            ):
                self.export_name.setText(animation.plan.action)
            self.export_fps.setValue(animation.fps)
        else:
            self.animation_line.setText("sin animacion")

        self._refresh_project_list()
        self._refresh_history()

    def _refresh_project_list(self) -> None:
        current = self.state.library.project_id
        self.projects.clear()
        for project in self.state.library.projects():
            active = project["id"] == current
            label = f"{project['name']}\n{project.get('kind', '')}"
            if active:
                label = f"{project['name']}\nactivo"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, project["id"])
            thumb = self.state.library.project_thumbnail(str(project["id"]))
            if thumb is not None:
                item.setIcon(icon_from_rgba(thumb))
            if active:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.projects.addItem(item)

    def _refresh_history(self) -> None:
        self.history.clear()
        try:
            entries = self.state.library.evaluations(limit=40)
        except Exception:  # noqa: BLE001
            entries = []
        for entry in entries:
            item = QListWidgetItem(
                f"{entry.get('score', 0)}/100 · {entry.get('target', '')} · "
                f"{entry.get('verdict', '')}"
            )
            item.setToolTip(str(entry.get("created_at", "")))
            item.setData(Qt.UserRole, entry.get("report") or entry.get("data") or entry)
            self.history.addItem(item)

    # ------------------------------------------------------------------
    # Proyectos
    # ------------------------------------------------------------------
    def new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "Nuevo proyecto", "Nombre del proyecto")
        if not ok or not name.strip():
            return
        kind, ok = QInputDialog.getItem(
            self,
            "Tipo de proyecto",
            "Contenido principal",
            ["character", "enemy", "npc", "object", "spritesheet"],
            editable=False,
        )
        if not ok:
            return
        self.state.new_project(name.strip(), kind=kind)
        self.status.setText(f"proyecto '{name.strip()}' creado")
        self.refresh()

    def rename_project(self) -> None:
        project = self.state.library.project()
        if not project:
            return
        name, ok = QInputDialog.getText(
            self,
            "Renombrar proyecto",
            "Nuevo nombre",
            text=str(project.get("name", "")),
        )
        if ok and name.strip():
            self.state.library.db.update_project(str(project["id"]), name=name.strip())
            self.refresh()
            self.status.setText("proyecto renombrado")

    def delete_project(self) -> None:
        project = self.state.library.project()
        if not project:
            return
        if not _confirm(
            self,
            "Eliminar proyecto",
            f"Se borrara '{project.get('name')}' con sus personajes y animaciones.",
        ):
            return
        self.state.delete_project(str(project["id"]))
        self.state.ensure_project()
        self.refresh()
        self.status.setText("proyecto eliminado")

    def open_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        project_id = item.data(Qt.UserRole)
        if project_id and self.state.open_project(str(project_id)):
            self.status.setText("proyecto abierto")
            self.refresh()

    def delete_selected(self) -> None:
        item = self.projects.currentItem()
        if item is None:
            return
        project_id = item.data(Qt.UserRole)
        if not project_id:
            return
        if not _confirm(self, "Eliminar proyecto", "Se borraran sus datos asociados."):
            return
        self.state.delete_project(str(project_id))
        self.state.ensure_project()
        self.refresh()
        self.status.setText("proyecto eliminado")

    def save_all(self) -> None:
        parts = []
        character_id = self.state.save_character(note="guardado desde proyectos")
        if character_id:
            parts.append(f"personaje {character_id}")
        animation_id = self.state.save_animation()
        if animation_id:
            parts.append(f"animacion {animation_id}")
        sheet_id = self.state.save_sheet()
        if sheet_id:
            parts.append(f"hoja {sheet_id}")
        self.status.setText(
            "guardado: " + (", ".join(parts) if parts else "nada que guardar")
        )
        self.refresh()

    def open_data_folder(self) -> None:
        path = Path(self.state.library.db.path).parent
        path.mkdir(parents=True, exist_ok=True)
        _open_path(path)

    # ------------------------------------------------------------------
    # Exportacion
    # ------------------------------------------------------------------
    def _frames(self) -> tuple[list, str, int, bool]:
        animation = self.state.animation
        if animation is not None and len(animation) > 0:
            return (
                animation.frames(),
                animation.plan.action,
                animation.fps,
                bool(animation.plan.loop),
            )
        image = self.state.character_image()
        if image is not None:
            return (
                [image],
                self.state.character.name or "sprite",
                int(self.export_fps.value()),
                False,
            )
        return [], "sprite", int(self.export_fps.value()), False

    def export(self) -> None:
        frames, default_name, fps, loop = self._frames()
        if not frames:
            self.status.setText(
                "no hay nada que exportar: crea un personaje o una animacion"
            )
            return
        name = self.export_name.text().strip() or default_name
        folder = Path(self.export_folder.text().strip() or exports_dir())
        fmt = str(self.format_combo.currentData() or "unity")
        animations = [{"name": name, "count": len(frames), "fps": fps, "loop": loop}]
        try:
            result = _do_export(
                fmt, folder, frames, name, animations, int(self.ppu.value())
            )
        except Exception as exc:  # noqa: BLE001
            self.export_log.setPlainText(f"error al exportar: {exc}")
            self.status.setText("la exportacion fallo")
            return
        self._log_result(fmt, folder, result)

    def export_all(self) -> None:
        """Exporta personaje y cada animacion guardada como un paquete Unity."""
        folder = (
            Path(self.export_folder.text().strip() or exports_dir()) / "unity_bundle"
        )
        lines = []
        total = 0
        character = self.state.character_image()
        if character is not None:
            result = export_unity(
                folder / "character",
                [character],
                name=_safe(self.state.character.name or "character"),
                pixels_per_unit=int(self.ppu.value()),
            )
            total += len(result.files)
            lines.append(f"personaje: {result.summary()}")
        for entry in self.state.library.animations():
            row = self.state.library.load_animation(str(entry["id"]))
            if row is None:
                continue
            docs = row.get("documents") or []
            frames = [doc.composite() for doc in docs]
            if not frames:
                continue
            plan = row.get("plan_obj")
            name = _safe(str(row.get("name") or entry.get("name") or "anim"))
            result = export_unity(
                folder / name,
                frames,
                name=name,
                animations=[
                    {
                        "name": name,
                        "count": len(frames),
                        "fps": getattr(plan, "fps", int(self.export_fps.value())),
                        "loop": getattr(plan, "loop", True),
                    }
                ],
                pixels_per_unit=int(self.ppu.value()),
            )
            total += len(result.files)
            lines.append(f"{name}: {len(frames)} fotogramas")
        self.export_log.setPlainText(
            "\n".join(lines) + f"\n\n{total} archivos en {folder}"
            if lines
            else "nada que exportar"
        )
        self.status.setText(f"paquete Unity generado en {folder}")

    def pick_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Carpeta de exportacion", self.export_folder.text()
        )
        if path:
            self.export_folder.setText(path)

    def _log_result(self, fmt: str, folder: Path, result: ExportResult) -> None:
        if not result.ok:
            self.export_log.setPlainText(f"error: {result.error}")
            self.status.setText("la exportacion fallo")
            return
        lines = [f"formato: {fmt}", f"carpeta: {folder}", ""]
        for path in result.files:
            lines.append(f"- {path.name}")
        for note in result.notes:
            lines.append(f"· {note}")
        lines.append("")
        lines.append("abre la guia de importacion incluida para los pasos exactos.")
        self.export_log.setPlainText("\n".join(lines))
        self.status.setText(f"{len(result.files)} archivos escritos en {folder}")

    # ------------------------------------------------------------------
    def show_evaluation(self, item: QListWidgetItem) -> None:
        report = item.data(Qt.UserRole)
        if not isinstance(report, dict):
            return
        score = report.get("score", 0)
        issues = report.get("objective_issues") or []
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Evaluacion guardada")
        dialog.setText(f"Puntuacion {score}/100\n{report.get('verdict', '')}")
        if issues:
            dialog.setInformativeText("\n".join(f"• {issue}" for issue in issues[:10]))
        dialog.exec()


# ----------------------------------------------------------------------
def _do_export(
    fmt: str,
    folder: Path,
    frames: list,
    name: str,
    animations: list[dict],
    ppu: int,
) -> ExportResult:
    if fmt == "unity":
        return export_unity(
            folder, frames, name=name, animations=animations, pixels_per_unit=ppu
        )
    if fmt == "godot":
        return export_godot(folder, frames, name=name, animations=animations)
    if fmt == "gamemaker":
        return export_gamemaker(folder, frames, name=name, animations=animations)
    height = frames[0].shape[0]
    width = frames[0].shape[1]
    return export_manifest(
        folder,
        name=name,
        width=width,
        height=height,
        frames=frames,
        animations=animations,
        meta={"pixels_per_unit": ppu, "source": "pixel-art-studio-ai"},
    )


def _field(label: str, widget: QWidget) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    layout.addWidget(faint(label))
    layout.addWidget(widget)
    return holder


def _confirm(parent, title: str, text: str) -> bool:
    return (
        QMessageBox.question(parent, title, text, QMessageBox.Yes | QMessageBox.No)
        == QMessageBox.Yes
    )


def _safe(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
    return cleaned or "sprite"


def _open_path(path: Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        pass


def _empty():
    import numpy as np

    return np.zeros((1, 1, 4), dtype=np.uint8)
