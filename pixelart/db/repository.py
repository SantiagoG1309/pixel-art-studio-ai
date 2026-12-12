"""Capa de alto nivel sobre la base de datos.

Convierte entre los objetos del programa (``CharacterSpec``, ``PixelDocument``,
``Animation``, ``SheetGrid``) y las filas de SQLite. La UI solo habla con esta
clase; nunca construye SQL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..anim.generator import Animation
from ..anim.plans import AnimationPlan
from ..core.document import PixelDocument
from ..core.image import montage
from ..core.palette import Palette
from ..core.spritesheet import SheetFrame, SheetGrid
from ..gfx.character import CharacterSpec
from .database import ProjectDatabase


@dataclass
class CharacterEntry:
    """Personaje guardado, ya materializado."""

    id: str
    project_id: str
    name: str
    spec: CharacterSpec
    document: PixelDocument
    ficha: str = ""


class Library:
    """Fachada unica de persistencia."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.db = ProjectDatabase(path)
        self.project_id: str | None = None

    # ------------------------------------------------------------------
    def close(self) -> None:
        self.db.close()

    # -- proyectos -----------------------------------------------------
    def ensure_project(
        self,
        name: str = "Estudio personal",
        *,
        kind: str = "character",
        settings: dict[str, Any] | None = None,
    ) -> str:
        """Devuelve el proyecto activo; crea uno si no hay ninguno."""
        if self.project_id and self.db.get_project(self.project_id):
            return self.project_id
        projects = self.db.list_projects()
        if projects:
            self.project_id = str(projects[0]["id"])
            return self.project_id
        self.project_id = self.db.create_project(name, kind=kind, settings=settings)
        return self.project_id

    def new_project(
        self, name: str, *, kind: str = "character", description: str = ""
    ) -> str:
        self.project_id = self.db.create_project(
            name, kind=kind, description=description
        )
        return self.project_id

    def open_project(self, project_id: str) -> bool:
        if not self.db.get_project(project_id):
            return False
        self.project_id = project_id
        return True

    def projects(self) -> list[dict[str, Any]]:
        return self.db.list_projects()

    def project(self) -> dict[str, Any] | None:
        return self.db.get_project(self.project_id) if self.project_id else None

    def rename_project(self, name: str) -> None:
        if self.project_id:
            self.db.update_project(self.project_id, name=name)

    def delete_project(self, project_id: str) -> None:
        self.db.delete_project(project_id)
        if self.project_id == project_id:
            self.project_id = None

    def project_thumbnail(self, project_id: str) -> np.ndarray | None:
        return self.db.project_thumbnail(project_id)

    # -- personajes ----------------------------------------------------
    def save_character(
        self,
        name: str,
        spec: CharacterSpec,
        document: PixelDocument,
        *,
        character_id: str | None = None,
        note: str = "",
        keep_versions: int = 25,
    ) -> str:
        pid = self.ensure_project()
        thumbnail = document.composite()
        self.db.update_project(self.project_id or pid, thumbnail=thumbnail)
        return self.db.save_character(
            pid,
            name,
            spec.to_dict(),
            document.to_dict(),
            ficha=spec.ficha(),
            character_id=character_id,
            keep_versions=keep_versions,
            note=note,
        )

    def load_character(self, character_id: str) -> CharacterEntry | None:
        row = self.db.get_character(character_id)
        if row is None:
            return None
        spec = CharacterSpec.from_dict(row.get("spec") or {})
        doc = PixelDocument.from_dict(row.get("document") or {})
        return CharacterEntry(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            name=str(row["name"]),
            spec=spec,
            document=doc,
            ficha=str(row.get("ficha") or ""),
        )

    def characters(self) -> list[dict[str, Any]]:
        if not self.project_id:
            return []
        return self.db.list_characters(self.project_id)

    def delete_character(self, character_id: str) -> None:
        self.db.delete_character(character_id)

    def versions(self, character_id: str) -> list[dict[str, Any]]:
        return self.db.character_versions(character_id)

    def restore_version(self, character_id: str, version: int) -> CharacterEntry | None:
        data = self.db.get_version(character_id, version)
        if data is None:
            return None
        row = self.db.get_character(character_id)
        if row is None:
            return None
        spec = CharacterSpec.from_dict(data.get("spec") or {})
        doc = PixelDocument.from_dict(data.get("document") or {})
        self.db.save_character(
            str(row["project_id"]),
            str(row["name"]),
            spec.to_dict(),
            doc.to_dict(),
            ficha=spec.ficha(),
            character_id=character_id,
            note=f"restaurada version {version}",
        )
        return CharacterEntry(
            id=character_id,
            project_id=str(row["project_id"]),
            name=str(row["name"]),
            spec=spec,
            document=doc,
            ficha=spec.ficha(),
        )

    # -- animaciones ---------------------------------------------------
    def save_animation(
        self,
        name: str,
        animation: Animation,
        *,
        character_id: str | None = None,
        animation_id: str | None = None,
    ) -> str:
        pid = self.ensure_project()
        frames = [doc.to_dict() for doc in animation.documents()]
        # Miniatura cuadrada: las primeras poses en 2x2 se leen mucho mejor
        # que una tira de 384x64 en las rejillas de proyectos y biblioteca.
        preview = animation.frames()[:4]
        cols = 2 if len(preview) >= 2 else 1
        sheet = montage(preview, cols=cols, bg=(0, 0, 0, 0))
        self.db.update_project(pid, thumbnail=sheet)
        return self.db.save_animation(
            pid,
            name,
            animation.plan.to_dict(),
            frames,
            animation.to_meta(),
            character_id=character_id,
            animation_id=animation_id,
        )

    def animations(self) -> list[dict[str, Any]]:
        if not self.project_id:
            return []
        return self.db.list_animations(self.project_id)

    def load_animation(self, animation_id: str) -> dict[str, Any] | None:
        row = self.db.get_animation(animation_id)
        if row is None:
            return None
        plan = AnimationPlan.from_dict(row.get("plan") or {})
        docs = [PixelDocument.from_dict(item) for item in row.get("frames") or []]
        row["plan_obj"] = plan
        row["documents"] = docs
        return row

    def delete_animation(self, animation_id: str) -> None:
        self.db.delete_animation(animation_id)

    # -- hojas ---------------------------------------------------------
    def save_sheet(
        self,
        name: str,
        image: np.ndarray,
        grid: SheetGrid,
        frames: Iterable[SheetFrame | np.ndarray],
        meta: dict[str, Any] | None = None,
        *,
        sheet_id: str | None = None,
    ) -> str:
        pid = self.ensure_project()
        arrays = [f.image if isinstance(f, SheetFrame) else f for f in frames]
        # Igual que en animaciones: miniatura 2x2 en vez de una tira plana.
        preview = arrays[:4]
        if preview:
            cols = 2 if len(preview) >= 2 else 1
            thumb = montage(preview, cols=cols, bg=(0, 0, 0, 0))
        else:
            thumb = image
        self.db.update_project(pid, thumbnail=thumb)
        return self.db.save_spritesheet(
            pid, name, image, grid.to_dict(), arrays, meta or {}, sheet_id=sheet_id
        )

    def sheets(self) -> list[dict[str, Any]]:
        if not self.project_id:
            return []
        return self.db.list_spritesheets(self.project_id)

    def load_sheet(self, sheet_id: str) -> dict[str, Any] | None:
        row = self.db.get_spritesheet(sheet_id)
        if row is None:
            return None
        row["grid_obj"] = SheetGrid.from_dict(row.get("grid") or {})
        return row

    # -- paletas -------------------------------------------------------
    def save_palette(self, palette: Palette, *, project_id: str | None = None) -> str:
        roles_out: dict[str, str] = {}
        for role, color in getattr(palette, "roles", {}).items():
            roles_out[role] = _hex(color)
        return self.db.save_palette(
            palette.name,
            [_hex(c) for c in palette.colors],
            roles_out,
            project_id=project_id,
        )

    def palettes(self) -> list[Palette]:
        rows = self.db.list_palettes(self.project_id)
        return [Palette.from_dict(row) for row in rows]

    # -- referencias ---------------------------------------------------
    def add_reference(
        self,
        name: str,
        *,
        path: str = "",
        image: np.ndarray | None = None,
        notes: str = "",
    ) -> str:
        pid = self.ensure_project()
        return self.db.add_reference(pid, name, path=path, image=image, notes=notes)

    def references(self) -> list[dict[str, Any]]:
        if not self.project_id:
            return []
        return self.db.list_references(self.project_id)

    def reference_image(self, reference_id: str) -> np.ndarray | None:
        row = self.db.get_reference(reference_id)
        return row.get("image_array") if row else None

    def delete_reference(self, reference_id: str) -> None:
        self.db.delete_reference(reference_id)

    # -- evaluaciones --------------------------------------------------
    def save_evaluation(self, target: str, report: dict[str, Any]) -> int:
        return self.db.save_evaluation(
            self.project_id,
            target,
            int(report.get("score", 0) or 0),
            str(report.get("verdict", "")),
            report,
        )

    def evaluations(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.db.list_evaluations(self.project_id, limit)

    # -- utilidades ----------------------------------------------------
    def stats(self) -> dict[str, int]:
        return self.db.stats()

    def set_setting(self, key: str, value: Any) -> None:
        self.db.set_setting(key, value)

    def get_setting(self, key: str, default: Any = None) -> Any:
        return self.db.get_setting(key, default)


def _hex(color: Any) -> str:
    if isinstance(color, str):
        return color
    values = [int(v) for v in list(color)[:3]]
    return "#%02x%02x%02x" % tuple(values)
