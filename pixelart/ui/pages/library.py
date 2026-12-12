"""Biblioteca: proyectos, personajes, animaciones, hojas y referencias."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...core.image import load_png
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    ScrollPage,
    button,
    card,
    faint,
    icon_from_rgba,
    pixmap_from_rgba,
)


class LibraryPage(ScrollPage):
    def __init__(self, state: AppState, navigate: Callable[[str], None]) -> None:
        super().__init__(spacing=12)
        self.state = state
        self.navigate = navigate
        self._lists: dict[str, QListWidget] = {}
        self._build()
        state.project_changed.connect(self.refresh)
        state.character_changed.connect(self.refresh)
        state.animation_changed.connect(self.refresh)
        state.sheet_changed.connect(self.refresh)
        self.refresh()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        header = PageHeader(
            "Biblioteca",
            "Todo lo guardado vive en una base SQLite local, un proyecto por carpeta "
            "logica. Puedes abrir, versionar y eliminar sin salir del estudio.",
        )
        header.add_action(button("Refrescar", kind="Ghost", on_click=self.refresh))
        self.body.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(
            self._build_tab("Proyectos", self._open_project, self._project_actions),
            "Proyectos",
        )
        self.tabs.addTab(
            self._build_tab(
                "Personajes", self._open_character, self._character_actions
            ),
            "Personajes",
        )
        self.tabs.addTab(
            self._build_tab(
                "Animaciones", self._open_animation, self._animation_actions
            ),
            "Animaciones",
        )
        self.tabs.addTab(
            self._build_tab("Hojas", self._open_sheet, self._sheet_actions), "Hojas"
        )
        self.tabs.addTab(
            self._build_tab(
                "Referencias", self._open_reference, self._reference_actions
            ),
            "Referencias",
        )
        self.tabs.currentChanged.connect(lambda _: self.refresh())
        self.body.addWidget(self.tabs, 1)

        self.status = faint("")
        self.body.addWidget(self.status)

    def _build_tab(self, title: str, on_open, actions) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 10, 6, 6)
        layout.setSpacing(8)

        listing = QListWidget()
        listing.setViewMode(QListWidget.IconMode)
        listing.setIconSize(QSize(72, 72))
        listing.setGridSize(QSize(210, 118))
        listing.setWordWrap(True)
        listing.setSpacing(8)
        listing.setResizeMode(QListWidget.Adjust)
        listing.setMovement(QListWidget.Static)
        listing.itemDoubleClicked.connect(on_open)
        layout.addWidget(listing, 1)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        bar.addWidget(
            button(
                "Abrir", kind="Primary", on_click=lambda: on_open(listing.currentItem())
            )
        )
        for label, slot in actions():
            kind = "Danger" if label == "Eliminar" else "Ghost"
            bar.addWidget(button(label, kind=kind, on_click=lambda s=slot: s(listing)))
        bar.addStretch(1)
        layout.addLayout(bar)

        self._lists[title] = listing
        return page

    # ------------------------------------------------------------------
    def refresh(self, *_) -> None:
        if len(self._lists) < 5:
            return
        self._refresh_projects()
        self._refresh_characters()
        self._refresh_animations()
        self._refresh_sheets()
        self._refresh_references()

    def _refresh_projects(self) -> None:
        listing = self._lists["Proyectos"]
        listing.clear()
        for project in self.state.library.projects():
            thumb = self.state.library.project_thumbnail(str(project["id"]))
            icon = icon_from_rgba(thumb) if thumb is not None else QIcon()
            item = QListWidgetItem(icon, f"{project['name']}\n{project['kind']}")
            item.setData(Qt.UserRole, project["id"])
            if project["id"] == self.state.library.project_id:
                item.setBackground(Qt.transparent)
                item.setText(f"{project['name']}  ·  activo")
            listing.addItem(item)

    def _refresh_characters(self) -> None:
        listing = self._lists["Personajes"]
        listing.clear()
        for entry in self.state.library.characters():
            character = self.state.library.load_character(str(entry["id"]))
            icon = QIcon()
            if character and character.document is not None:
                icon = icon_from_rgba(character.document.composite())
            item = QListWidgetItem(icon, f"{entry['name']}\n{entry['species_id']}")
            item.setData(Qt.UserRole, entry["id"])
            listing.addItem(item)

    def _refresh_animations(self) -> None:
        listing = self._lists["Animaciones"]
        listing.clear()
        for entry in self.state.library.animations():
            meta = entry.get("meta") or {}
            icon = QIcon()
            item = QListWidgetItem(
                icon, f"{entry['name']}\n{entry['action']} · {meta.get('frames', '?')}f"
            )
            item.setData(Qt.UserRole, entry["id"])
            listing.addItem(item)

    def _refresh_sheets(self) -> None:
        listing = self._lists["Hojas"]
        listing.clear()
        for entry in self.state.library.sheets():
            icon = QIcon()
            item = QListWidgetItem(icon, f"{entry['name']}\nhoja de sprites")
            item.setData(Qt.UserRole, entry["id"])
            listing.addItem(item)

    def _refresh_references(self) -> None:
        listing = self._lists["Referencias"]
        listing.clear()
        for entry in self.state.library.references():
            icon = QIcon()
            image = self.state.library.reference_image(str(entry["id"]))
            if image is not None:
                icon = icon_from_rgba(image)
            item = QListWidgetItem(icon, f"{entry['name']}\n{entry.get('notes') or ''}")
            item.setData(Qt.UserRole, entry["id"])
            listing.addItem(item)

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------
    def _project_actions(self):
        return [
            ("Nuevo", self._new_project),
            ("Renombrar", self._rename_project),
            ("Eliminar", self._delete_project),
        ]

    def _character_actions(self):
        return [
            (
                "Guardar actual",
                lambda _l: self.state.save_character(note="desde biblioteca"),
            ),
            ("Versiones", self._show_versions),
            ("Eliminar", self._delete_character),
        ]

    def _animation_actions(self):
        return [
            ("Enviar al comparador", self._send_to_comparator),
            ("Eliminar", self._delete_animation),
        ]

    def _sheet_actions(self):
        return [
            ("Abrir en reproductor", self._open_sheet),
            ("Eliminar", self._delete_sheet),
        ]

    def _reference_actions(self):
        return [
            ("Anadir desde archivo", self._add_reference),
            ("Eliminar", self._delete_reference),
        ]

    def _current_id(self, listing: QListWidget) -> str | None:
        item = listing.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _new_project(self, _listing=None) -> None:
        name, ok = QInputDialog.getText(self, "Nuevo proyecto", "Nombre del proyecto")
        if ok and name.strip():
            self.state.new_project(name.strip())
            self.status.setText(f"proyecto '{name.strip()}' creado")
            self.refresh()

    def _rename_project(self, listing: QListWidget) -> None:
        project_id = self._current_id(listing)
        if not project_id:
            return
        name, ok = QInputDialog.getText(self, "Renombrar proyecto", "Nuevo nombre")
        if ok and name.strip():
            from ...db import ProjectDatabase

            self.state.library.db.update_project(project_id, name=name.strip())
            self.refresh()

    def _delete_project(self, listing: QListWidget) -> None:
        project_id = self._current_id(listing)
        if not project_id:
            return
        if not _confirm(
            self, "Eliminar proyecto", "Se borraran sus personajes y animaciones."
        ):
            return
        self.state.delete_project(project_id)
        self.refresh()

    def _open_project(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        project_id = item.data(Qt.UserRole)
        if project_id and self.state.open_project(project_id):
            self.status.setText("proyecto abierto")
            self.refresh()

    def _open_character(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        character_id = item.data(Qt.UserRole)
        if character_id and self.state.open_character(character_id):
            self.navigate("designer")
            self.status.setText("personaje abierto en el disenador")

    def _delete_character(self, listing: QListWidget) -> None:
        character_id = self._current_id(listing)
        if not character_id:
            return
        if not _confirm(
            self, "Eliminar personaje", "Esta accion borra tambien sus versiones."
        ):
            return
        self.state.library.delete_character(character_id)
        self.refresh()

    def _show_versions(self, listing: QListWidget) -> None:
        character_id = self._current_id(listing)
        if not character_id:
            return
        versions = self.state.library.versions(character_id)
        if not versions:
            self.status.setText("ese personaje no tiene versiones")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Versiones del personaje")
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            faint("Selecciona una version y restáurala como estado actual.")
        )
        version_list = QListWidget()
        for entry in versions:
            item = QListWidgetItem(
                f"v{entry['version']} · {entry['created_at']} · {entry.get('note') or ''}"
            )
            item.setData(Qt.UserRole, entry["version"])
            version_list.addItem(item)
        layout.addWidget(version_list)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(dialog.accept)
        box.rejected.connect(dialog.reject)
        layout.addWidget(box)
        if dialog.exec() != QDialog.Accepted:
            return
        item = version_list.currentItem()
        if item is None:
            return
        version = int(item.data(Qt.UserRole))
        restored = self.state.library.restore_version(character_id, version)
        if restored:
            self.state.open_character(character_id)
            self.status.setText(f"version {version} restaurada")
            self.refresh()

    def _open_animation(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        animation_id = item.data(Qt.UserRole)
        row = self.state.library.load_animation(animation_id)
        if row is None:
            return
        self.state.open_animation_row(row)
        self.navigate("animation")
        self.status.setText("animacion abierta en el estudio")

    def _send_to_comparator(self, listing: QListWidget) -> None:
        self._open_animation(listing.currentItem())
        self.navigate("comparator")

    def _delete_animation(self, listing: QListWidget) -> None:
        animation_id = self._current_id(listing)
        if not animation_id:
            return
        if not _confirm(self, "Eliminar animacion", "Se borrara de la biblioteca."):
            return
        self.state.library.delete_animation(animation_id)
        self.refresh()

    def _open_sheet(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        sheet_id = item.data(Qt.UserRole)
        row = self.state.library.load_sheet(sheet_id)
        if row is None or row.get("image_array") is None:
            return
        frames = row.get("frame_arrays") or []
        from ...core.spritesheet import SheetFrame

        sheet_frames = [
            SheetFrame(
                row=0, col=i, image=image, box=(0, 0, image.shape[1], image.shape[0])
            )
            for i, image in enumerate(frames)
        ]
        self.state.set_sheet(
            row["image_array"], row["grid_obj"], sheet_frames, name=str(row["name"])
        )
        self.navigate("sheet")
        self.status.setText("hoja abierta en el reproductor")

    def _delete_sheet(self, listing: QListWidget) -> None:
        sheet_id = self._current_id(listing)
        if not sheet_id:
            return
        if not _confirm(self, "Eliminar hoja", "Se borrara de la biblioteca."):
            return
        self.state.library.db._exec(
            "DELETE FROM spritesheets WHERE id = ?", (sheet_id,)
        )
        self.refresh()

    def _add_reference(self, _listing=None) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Anadir referencia", "", "Imagenes (*.png *.jpg *.bmp *.gif)"
        )
        if not path:
            return
        try:
            image = load_png(path)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"no se pudo cargar: {exc}")
            return
        name = path.rsplit("\\", 1)[-1]
        self.state.library.add_reference(name, path=path, image=image)
        self.refresh()
        self.status.setText("referencia anadida")

    def _open_reference(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        reference_id = item.data(Qt.UserRole)
        row = self.state.library.db.get_reference(reference_id)
        if not row:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Referencia · {row['name']}")
        layout = QVBoxLayout(dialog)
        image = row.get("image_array")
        if image is not None:
            label = QLabel()
            label.setPixmap(pixmap_from_rgba(image))
            layout.addWidget(label)
        layout.addWidget(faint(row.get("notes") or row.get("path") or ""))
        dialog.exec()

    def _delete_reference(self, listing: QListWidget) -> None:
        reference_id = self._current_id(listing)
        if not reference_id:
            return
        self.state.library.delete_reference(reference_id)
        self.refresh()


def _confirm(parent, title: str, text: str) -> bool:
    return (
        QMessageBox.question(parent, title, text, QMessageBox.Yes | QMessageBox.No)
        == QMessageBox.Yes
    )
