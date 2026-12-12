"""Exportacion para Godot 4: hoja PNG + SpriteFrames (.tres).

El recurso ``.tres`` se genera con la sintaxis real de Godot 4 (AtlasTexture
por fotograma). Si cambia el formato en una version futura del motor, el PNG
sigue siendo valido y el JSON conserva la rejilla.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.image import save_png
from ..core.spritesheet import build_sheet
from .generic import ExportResult, _ensure_dir, _with_starts, write_json


def export_godot(
    out_dir: Path,
    frames: list[np.ndarray],
    *,
    name: str = "character",
    animations: list[dict[str, Any]] | None = None,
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
    tres = out_dir / f"{name}_frames.tres"
    tres.write_text(_sprite_frames(name, grid, entries), encoding="utf-8")
    result.add(tres)
    result.add(
        write_json(
            out_dir / f"{name}.json",
            {
                "format": "godot/sprite-frames",
                "texture": png.name,
                "grid": grid.to_dict(),
                "animations": entries,
            },
        )
    )
    result.notes.append("arrastra el PNG a Godot para que importe la textura")
    return result


def _sprite_frames(name: str, grid, entries) -> str:
    # Se declaran todos los atlas como subrecursos numerados.
    lines = [
        '[gd_resource type="SpriteFrames" load_steps=%d format=3]' % (len(entries) + 1),
        "",
        f'[ext_resource type="Texture2D" path="res://{name}.png" id="1_tex"]',
        "",
    ]
    total = sum(e["count"] for e in entries)
    for index in range(total):
        col = index % grid.cols
        row = index // grid.cols
        x = grid.margin_x + col * (grid.cell_width + grid.spacing_x)
        y = grid.margin_y + row * (grid.cell_height + grid.spacing_y)
        lines += [
            '[sub_resource type="AtlasTexture" id="Atlas_%d"]' % index,
            f'atlas = ExtResource("1_tex")',
            f"region = Rect2({x}, {y}, {grid.cell_width}, {grid.cell_height})",
            "",
        ]
    lines.append("[resource]")
    lines.append("animations = [")
    for entry in entries:
        start = entry["start"]
        frame_ids = ", ".join(
            '{\n"duration": 1.0,\n"texture": SubResource("Atlas_%d")\n}' % i
            for i in range(start, start + entry["count"])
        )
        lines.append(
            '{\n"frames": [%s],\n"loop": %s,\n"name": &"%s",\n"speed": %s\n}'
            % (
                frame_ids,
                "true" if entry["loop"] else "false",
                entry["name"],
                entry["fps"],
            )
        )
    lines.append("]")
    return "\n".join(lines) + "\n"
