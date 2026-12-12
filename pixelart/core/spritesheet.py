"""Hojas de sprites: cortar, detectar rejilla, reordenar y montar.

El jugador de hojas necesita exactamente esto: separar una imagen grande en
fotogramas reales, con margenes y separaciones configurables, y volver a montar
lo que el usuario haya reordenado sin tocar un pixel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .image import (
    alpha_mask,
    crop,
    montage,
    new_image,
    trim,
)


@dataclass
class SheetGrid:
    """Rejilla de una hoja de sprites."""

    rows: int = 1
    cols: int = 1
    cell_width: int = 0
    cell_height: int = 0
    margin_x: int = 0
    margin_y: int = 0
    spacing_x: int = 0
    spacing_y: int = 0

    def cell_box(self, row: int, col: int) -> tuple[int, int, int, int]:
        x = self.margin_x + col * (self.cell_width + self.spacing_x)
        y = self.margin_y + row * (self.cell_height + self.spacing_y)
        return (x, y, x + self.cell_width, y + self.cell_height)

    def fits(self, width: int, height: int) -> bool:
        if self.cell_width <= 0 or self.cell_height <= 0:
            return False
        needed_w = (
            self.margin_x * 2
            + self.cols * self.cell_width
            + max(0, self.cols - 1) * self.spacing_x
        )
        needed_h = (
            self.margin_y * 2
            + self.rows * self.cell_height
            + max(0, self.rows - 1) * self.spacing_y
        )
        return needed_w <= width and needed_h <= height

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "cell_width": self.cell_width,
            "cell_height": self.cell_height,
            "margin_x": self.margin_x,
            "margin_y": self.margin_y,
            "spacing_x": self.spacing_x,
            "spacing_y": self.spacing_y,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SheetGrid":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: int(v) for k, v in (data or {}).items() if k in known})


@dataclass
class SheetFrame:
    """Un fotograma extraido de la hoja."""

    row: int
    col: int
    image: np.ndarray
    box: tuple[int, int, int, int]
    name: str = ""

    @property
    def empty(self) -> bool:
        return not alpha_mask(self.image).any()


# ----------------------------------------------------------------------
# Deteccion automatica
# ----------------------------------------------------------------------
def detect_grid(image: np.ndarray, *, max_cells: int = 512) -> SheetGrid:
    """Detecta la rejilla por cortes vacios entre celdas.

    Se prueban divisiones uniformes (1..32) y se elige la que tiene **todas**
    las fronteras vacias y celdas mas grandes. Es el metodo que funciona con
    hojas generadas por herramientas (marco transparente entre fotogramas) y
    es conservador: ante la duda devuelve una sola celda.
    """
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("la hoja debe ser RGBA")
    h, w = image.shape[:2]
    mask = _content_mask(image)
    if not mask.any():
        return SheetGrid(1, 1, w, h)

    cols = _best_division(mask.any(axis=0), w)
    rows = _best_division(mask.any(axis=1), h)
    if cols * rows > max_cells:
        cols = max(1, min(cols, max_cells))
        rows = max(1, max_cells // cols)
    cw = max(1, w // cols)
    ch = max(1, h // rows)
    return SheetGrid(rows=rows, cols=cols, cell_width=cw, cell_height=ch)


def _best_division(profile: np.ndarray, size: int) -> int:
    best_n = 1
    best_score = 0.5
    for n in range(2, min(32, size) + 1):
        cell = size / n
        if cell < 8:
            break
        empty = 0
        total = 0
        for k in range(1, n):
            idx = int(round(k * cell))
            window = profile[max(0, idx - 1) : min(size, idx + 1)]
            total += 1
            if not window.any():
                empty += 1
        if total == 0:
            continue
        score = empty / total
        # Exigir que casi todas las fronteras esten vacias; a igualdad,
        # se prefiere la celda mas pequena (n mayor) para no fusionar sprites.
        if score >= 0.999 and score >= best_score:
            best_score = score
            best_n = n
    return best_n


def _content_mask(image: np.ndarray) -> np.ndarray:
    alpha = image[..., 3]
    if (alpha < 250).any():
        return alpha > 8
    # Sin alfa: se considera contenido todo lo distinto del fondo (esquina)
    bg = image[0, 0, :3].astype(np.int16)
    diff = np.abs(image[..., :3].astype(np.int16) - bg).sum(axis=2)
    return diff > 12


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    for i, value in enumerate(flags):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs


def _common_run(lengths: Sequence[int]) -> int:
    if not lengths:
        return 0
    counts: dict[int, int] = {}
    for value in lengths:
        if value <= 0:
            continue
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return 0
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


# ----------------------------------------------------------------------
# Extraccion
# ----------------------------------------------------------------------
def extract_frames(
    image: np.ndarray,
    grid: SheetGrid,
    *,
    keep_empty: bool = False,
    prefix: str = "frame",
) -> list[SheetFrame]:
    """Corta la hoja en fotogramas segun la rejilla."""
    h, w = image.shape[:2]
    frames: list[SheetFrame] = []
    for row in range(max(1, grid.rows)):
        for col in range(max(1, grid.cols)):
            x0, y0, x1, y1 = grid.cell_box(row, col)
            if x0 >= w or y0 >= h:
                continue
            x1, y1 = min(x1, w), min(y1, h)
            cell = crop(image, (x0, y0, x1, y1))
            frame = SheetFrame(row, col, cell, (x0, y0, x1, y1))
            frame.name = f"{prefix}_{row}_{col}"
            if frame.empty and not keep_empty:
                continue
            frames.append(frame)
    return frames


def detect_animations(grid: SheetGrid, frames: list[SheetFrame]) -> list[dict]:
    """Agrupa fotogramas por fila: cada fila no vacia es una animacion."""
    by_row: dict[int, list[SheetFrame]] = {}
    for frame in frames:
        by_row.setdefault(frame.row, []).append(frame)
    out = []
    for row in sorted(by_row):
        row_frames = sorted(by_row[row], key=lambda f: f.col)
        out.append(
            {
                "name": f"anim_{row + 1}",
                "row": row,
                "start": row_frames[0].col,
                "count": len(row_frames),
                "fps": 8,
            }
        )
    return out


# ----------------------------------------------------------------------
# Reordenar y montar
# ----------------------------------------------------------------------
def reorder(frames: list[SheetFrame], order: Iterable[int]) -> list[SheetFrame]:
    """Reordena fotogramas por indices; ignora indices fuera de rango."""
    result = []
    for index in order:
        if 0 <= index < len(frames):
            result.append(frames[index])
    return result or list(frames)


def align_frames(
    frames: list[SheetFrame], *, mode: str = "bottom", anchor: str = "center"
) -> list[np.ndarray]:
    """Alinea todos los fotogramas a un lienzo comun sin reescalar.

    ``mode``: ``bottom`` (pies al suelo), ``center`` o ``none``.
    """
    if not frames:
        return []
    width = max(f.image.shape[1] for f in frames)
    height = max(f.image.shape[0] for f in frames)
    out = []
    for frame in frames:
        canvas = new_image(width, height)
        img = frame.image
        fh, fw = img.shape[:2]
        if mode == "bottom":
            dx = (width - fw) // 2
            dy = height - fh
        elif mode == "none":
            dx = dy = 0
        else:
            dx = (width - fw) // 2
            dy = (height - fh) // 2
        canvas[dy : dy + fh, dx : dx + fw] = img
        out.append(canvas)
    return out


def trim_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    return [trim(f) for f in frames]


def build_sheet(
    frames: list[np.ndarray],
    *,
    cols: int | None = None,
    spacing: int = 0,
    margin: int = 0,
    background: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> tuple[np.ndarray, SheetGrid]:
    """Monta fotogramas en una hoja y devuelve la rejilla exacta resultante."""
    if not frames:
        return new_image(1, 1), SheetGrid(1, 1, 1, 1)
    count = len(frames)
    cols = cols or count
    cols = max(1, min(cols, count))
    rows = (count + cols - 1) // cols
    cw = max(f.shape[1] for f in frames)
    ch = max(f.shape[0] for f in frames)
    width = margin * 2 + cols * cw + (cols - 1) * spacing
    height = margin * 2 + rows * ch + (rows - 1) * spacing
    sheet = np.zeros((height, width, 4), dtype=np.uint8)
    if background[3] > 0:
        sheet[:, :] = background
    for i, frame in enumerate(frames):
        row, col = divmod(i, cols)
        x = margin + col * (cw + spacing)
        y = margin + row * (ch + spacing)
        fh, fw = frame.shape[:2]
        dx = x + (cw - fw) // 2
        dy = y + (ch - fh) // 2
        sheet[dy : dy + fh, dx : dx + fw] = frame
    grid = SheetGrid(
        rows=rows,
        cols=cols,
        cell_width=cw,
        cell_height=ch,
        margin_x=margin,
        margin_y=margin,
        spacing_x=spacing,
        spacing_y=spacing,
    )
    return sheet, grid


def parse_ranges(text: str) -> list[tuple[int, int]]:
    """Interpreta ``1-4,7,9-10`` como lista de rangos inclusivos."""
    ranges: list[tuple[int, int]] = []
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            try:
                lo, hi = int(a), int(b)
            except ValueError:
                continue
            if hi < lo:
                lo, hi = hi, lo
            ranges.append((lo, hi))
        else:
            try:
                v = int(part)
            except ValueError:
                continue
            ranges.append((v, v))
    return ranges


def slice_by_ranges(
    frames: list[SheetFrame], ranges: list[tuple[int, int]]
) -> list[SheetFrame]:
    selected: list[SheetFrame] = []
    for lo, hi in ranges:
        for index in range(max(0, lo - 1), min(len(frames), hi)):
            selected.append(frames[index])
    return selected
