"""Exportacion para Unity.

Escribe:

* ``<name>.png``             hoja de sprites con los fotogramas en una fila.
* ``<name>.json``            metadatos que un importador puede leer.
* ``<name>_import.md``       instrucciones exactas de importacion.

El JSON describe coordenadas de cada sprite, pivote, FPS, animaciones y
pixeles por unidad. Las recomendaciones de importacion (Filter Mode = Point,
Compression = None) se escriben como datos, no como promesas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.image import save_png
from ..core.spritesheet import build_sheet
from .generic import ExportResult, _ensure_dir, _with_starts, write_json


def export_unity(
    out_dir: Path,
    frames: list[np.ndarray],
    *,
    name: str = "character",
    animations: list[dict[str, Any]] | None = None,
    pixels_per_unit: int = 16,
    pivot: tuple[float, float] = (0.5, 0.0),
) -> ExportResult:
    result = ExportResult()
    if not frames:
        result.ok = False
        result.error = "no hay fotogramas para exportar"
        return result
    _ensure_dir(out_dir)
    sheet, grid = build_sheet(frames, cols=len(frames))
    png = out_dir / f"{name}.png"
    save_png(sheet, png)
    result.add(png)

    entries = _with_starts(animations, len(frames))
    sprites = []
    for index in range(len(frames)):
        col = index % grid.cols
        row = index // grid.cols
        sprites.append(
            {
                "name": f"{name}_{index:02d}",
                "index": index,
                "rect": {
                    "x": grid.margin_x + col * (grid.cell_width + grid.spacing_x),
                    "y": grid.margin_y + row * (grid.cell_height + grid.spacing_y),
                    "width": grid.cell_width,
                    "height": grid.cell_height,
                },
                "pivot": {"x": pivot[0], "y": pivot[1]},
            }
        )

    payload = {
        "format": "unity/sprite-sheet",
        "name": name,
        "texture": png.name,
        "texture_width": int(grid.cols * grid.cell_width),
        "texture_height": int(grid.rows * grid.cell_height),
        "pixels_per_unit": int(pixels_per_unit),
        "filter_mode": "Point",
        "compression": "None",
        "sprite_mode": "Multiple",
        "grid": grid.to_dict(),
        "sprites": sprites,
        "animations": entries,
        "import_notes": [
            "En Unity: Texture Type = Sprite (2D and UI).",
            "Sprite Mode = Multiple y pulsa 'Slice > Grid By Cell Size' con",
            f"  Cell Size = {grid.cell_width} x {grid.cell_height}.",
            "Filter Mode = Point (no filter) y Compression = None.",
            f"Pixels Per Unit = {pixels_per_unit}.",
        ],
    }
    result.add(write_json(out_dir / f"{name}.json", payload))
    md = out_dir / f"{name}_import.md"
    md.write_text(
        _unity_markdown(name, grid, entries, pixels_per_unit), encoding="utf-8"
    )
    result.add(md)
    result.notes.append("hoja exportada sin reescalado ni recompresion")
    return result


def _unity_markdown(name: str, grid, entries, ppu: int) -> str:
    lines = [
        f"# Importar {name} en Unity",
        "",
        f"1. Copia `{name}.png` y `{name}.json` al proyecto.",
        "2. Selecciona el PNG en el Project window.",
        "3. Texture Type = **Sprite (2D and UI)**.",
        "4. Sprite Mode = **Multiple**.",
        f"5. Slice > Grid By Cell Size: **{grid.cell_width} x {grid.cell_height}**.",
        "6. Filter Mode = **Point (no filter)**.",
        "7. Compression = **None**.",
        f"8. Pixels Per Unit = **{ppu}**.",
        "",
        "## Animaciones",
        "",
        "| Nombre | Inicio | Fotogramas | FPS | Bucle |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        lines.append(
            f"| {entry['name']} | {entry['start']} | {entry['count']} | "
            f"{entry['fps']} | {'si' if entry['loop'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"
