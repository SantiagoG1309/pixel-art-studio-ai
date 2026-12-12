"""Exportacion para GameMaker: hoja PNG + JSON de importacion.

GameMaker Studio 2 puede importar una tira de sprites; ademas se genera un
JSON con la rejilla y un GML de ayuda que crea las animaciones por codigo, para
que el usuario no tenga que hacer clic 40 veces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.image import save_png
from ..core.spritesheet import build_sheet
from .generic import ExportResult, _ensure_dir, _with_starts, write_json


def export_gamemaker(
    out_dir: Path,
    frames: list[np.ndarray],
    *,
    name: str = "character",
    animations: list[dict[str, Any]] | None = None,
    origin: tuple[int, int] | None = None,
) -> ExportResult:
    result = ExportResult()
    if not frames:
        result.ok = False
        result.error = "no hay fotogramas para exportar"
        return result
    _ensure_dir(out_dir)
    sheet, grid = build_sheet(frames, cols=len(frames))
    png = out_dir / f"{name}_strip.png"
    save_png(sheet, png)
    result.add(png)

    entries = _with_starts(animations, len(frames))
    if origin is None:
        origin = (grid.cell_width // 2, grid.cell_height)
    result.add(
        write_json(
            out_dir / f"{name}.json",
            {
                "format": "gamemaker/sprite-strip",
                "texture": png.name,
                "origin": list(origin),
                "grid": grid.to_dict(),
                "animations": entries,
                "import_notes": [
                    "New Sprite > Import, selecciona la tira.",
                    "Number of subimages = numero de fotogramas.",
                    "Origin = Custom, x=%d y=%d." % origin,
                    "Interpolate colours between pixels = OFF.",
                ],
            },
        )
    )
    gml = out_dir / f"{name}_setup.gml"
    gml.write_text(_gml(name, grid, entries, origin), encoding="utf-8")
    result.add(gml)
    return result


def _gml(name: str, grid, entries, origin) -> str:
    lines = [
        f"// Configuracion generada para '{name}'.",
        f"// sprite_index debe apuntar al sprite importado desde {name}_strip.png",
        f"// image_speed se controla por animacion.",
        "",
        "enum State { " + ", ".join(e["name"].upper() for e in entries) + " }",
        "",
        "// Rangos de fotogramas por animacion",
    ]
    for entry in entries:
        lo = entry["start"]
        hi = entry["start"] + entry["count"] - 1
        lines.append(
            f"#macro {entry['name'].upper()}_START {lo}\n"
            f"#macro {entry['name'].upper()}_END {hi}\n"
            f"#macro {entry['name'].upper()}_FPS {entry['fps']}"
        )
    lines += [
        "",
        "// Uso en Create:",
        "// state = State." + entries[0]["name"].upper() + ";",
        "// image_speed = " + str(entries[0]["fps"] / 30) + ";",
    ]
    return "\n".join(lines) + "\n"
