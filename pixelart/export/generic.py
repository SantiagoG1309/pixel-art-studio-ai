"""Exportacion generica y utilidades compartidas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..core.image import save_png
from ..core.spritesheet import SheetGrid, build_sheet


@dataclass
class ExportResult:
    """Resultado real de una exportacion (rutas escritas)."""

    files: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    ok: bool = True
    error: str = ""

    def add(self, path: Path) -> Path:
        self.files.append(path)
        return path

    def summary(self) -> str:
        if not self.ok:
            return f"error: {self.error}"
        names = ", ".join(p.name for p in self.files)
        return f"{len(self.files)} archivos: {names}"


# ----------------------------------------------------------------------
def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def sheet_from_frames(
    frames: list[np.ndarray],
    *,
    spacing: int = 0,
    margin: int = 0,
    cols: int | None = None,
) -> tuple[np.ndarray, SheetGrid]:
    return build_sheet(frames, cols=cols, spacing=spacing, margin=margin)


def animation_table(
    frames: list[np.ndarray], entries: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Normaliza la lista de animaciones con sus rangos de fotogramas."""
    table: list[dict[str, Any]] = []
    cursor = 0
    for entry in entries:
        count = int(entry.get("count", 1) or 1)
        table.append(
            {
                "name": str(entry.get("name", "anim")),
                "start": cursor,
                "count": count,
                "fps": int(entry.get("fps", 8) or 8),
                "loop": bool(entry.get("loop", True)),
            }
        )
        cursor += count
    return table


# ----------------------------------------------------------------------
def export_sprites(
    out_dir: Path,
    frames: list[np.ndarray],
    *,
    prefix: str = "sprite",
    attributes: dict[str, Any] | None = None,
) -> ExportResult:
    """Fotograma por fotograma + hoja montada + manifiesto."""
    result = ExportResult()
    _ensure_dir(out_dir)
    for i, frame in enumerate(frames):
        path = out_dir / f"{prefix}_{i:02d}.png"
        save_png(frame, path)
        result.add(path)
    if frames:
        sheet, grid = build_sheet(frames, cols=len(frames))
        result.add(save_png(sheet, out_dir / f"{prefix}_sheet.png"))
        result.add(
            write_json(
                out_dir / f"{prefix}_sheet.json",
                {"grid": grid.to_dict(), "frames": len(frames)},
            )
        )
    if attributes:
        result.add(write_json(out_dir / f"{prefix}_meta.json", attributes))
    return result


def export_manifest(
    out_dir: Path,
    *,
    name: str,
    width: int,
    height: int,
    frames: list[np.ndarray],
    animations: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> ExportResult:
    """Manifiesto neutral: un JSON con todo lo necesario para reimportar."""
    result = ExportResult()
    _ensure_dir(out_dir)
    normal = _with_starts(animations, len(frames))
    payload: dict[str, Any] = {
        "format": "pixel-art-studio-ai/manifest",
        "version": 1,
        "name": name,
        "frame_width": width,
        "frame_height": height,
        "frame_count": len(frames),
        "animations": normal,
    }
    if meta:
        payload["meta"] = meta
    if frames:
        sheet, grid = build_sheet(frames, cols=len(frames))
        save_png(sheet, out_dir / f"{name}_sheet.png")
        result.add(out_dir / f"{name}_sheet.png")
        payload["grid"] = grid.to_dict()
    result.add(write_json(out_dir / f"{name}.json", payload))
    return result


def _with_starts(
    animations: list[dict[str, Any]] | None, frame_count: int
) -> list[dict[str, Any]]:
    entries = animations or [
        {"name": "default", "count": frame_count, "fps": 8, "loop": True}
    ]
    out: list[dict[str, Any]] = []
    start = 0
    for entry in entries:
        count = max(1, int(entry.get("count", 1) or 1))
        out.append(
            {
                "name": str(entry.get("name", "anim")),
                "start": start,
                "count": count,
                "fps": int(entry.get("fps", 8) or 8),
                "loop": bool(entry.get("loop", True)),
            }
        )
        start += count
    return out
