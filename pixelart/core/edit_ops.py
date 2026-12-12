"""Operaciones de edicion por lotes sobre una imagen RGBA.

Se usan para aplicar las instrucciones que propone la IA sobre una seleccion.
La regla es dura: **todo cambio queda confinado al rectangulo de seleccion**.
Cada operacion se ejecuta sobre un bloque recortado y solo se pega dentro de ese
bloque; por construccion es imposible tocar un pixel de fuera.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .image import (
    alpha_mask,
    draw_line,
    draw_rect,
    flood_fill,
    hex_to_rgba,
    outline_mask,
)


def _clamp_box(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(v) for v in box)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (
        max(0, min(width, x0)),
        max(0, min(height, y0)),
        max(0, min(width, x1)),
        max(0, min(height, y1)),
    )


def _colour(
    value: Any, fallback: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    if not value:
        return fallback
    try:
        return hex_to_rgba(str(value))
    except (ValueError, TypeError):
        return fallback


def _luma(color) -> float:
    r, g, b = color[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def apply_ops(
    image: np.ndarray,
    operations: list[dict[str, Any]],
    selection: tuple[int, int, int, int],
    *,
    palette: list[tuple[int, int, int]] | None = None,
) -> int:
    """Aplica las operaciones y devuelve el numero de pixeles modificados."""
    if image.ndim != 3 or image.shape[2] != 4:
        return 0
    height, width = image.shape[:2]
    sx0, sy0, sx1, sy1 = _clamp_box(selection, width, height)
    if sx1 <= sx0 or sy1 <= sy0:
        return 0

    before = image.copy()
    fallback = (255, 255, 255, 255)

    for op in operations or []:
        if not isinstance(op, dict):
            continue
        name = str(op.get("op", "")).lower()
        if not name:
            continue

        # Rectangulo de la operacion, relativo a la seleccion.
        rx0 = sx0 + int(op.get("x0", 0) or 0)
        ry0 = sy0 + int(op.get("y0", 0) or 0)
        rx1 = sx0 + int(op.get("x1", sx1 - sx0) or (sx1 - sx0))
        ry1 = sy0 + int(op.get("y1", sy1 - sy0) or (sy1 - sy0))
        rx0, ry0, rx1, ry1 = _clamp_box(
            (
                max(sx0, min(sx1, rx0)),
                max(sy0, min(sy1, ry0)),
                max(sx0, min(sx1, rx1)),
                max(sy0, min(sy1, ry1)),
            ),
            sx1,
            sy1,
        )
        if rx1 <= rx0 or ry1 <= ry0:
            continue

        color = _colour(op.get("color"), fallback)
        second = _colour(op.get("color2"), color)
        thickness = max(1, int(op.get("thickness", 1) or 1))
        block = image[ry0:ry1, rx0:rx1].copy()
        local = (rx0 - sx0, ry0 - sy0)

        if name in ("clear", "clean"):
            block[:] = (0, 0, 0, 0)
        elif name == "fill":
            mask = alpha_mask(block)
            if mask.any():
                ys, xs = np.where(mask)
                cy = int(ys[len(ys) // 2])
                cx = int(xs[len(xs) // 2])
            else:
                cx, cy = 0, 0
            flood_fill(block, cx, cy, color)
        elif name == "outline":
            mask = alpha_mask(block)
            ring = outline_mask(mask) & ~mask
            block[ring] = np.array(color, dtype=np.uint8)
        elif name in ("draw_line", "line"):
            a = (
                int(op.get("x0", 0) or 0) - local[0],
                int(op.get("y0", 0) or 0) - local[1],
            )
            b = (
                int(op.get("x1", op.get("x0", 0)) or 0) - local[0],
                int(op.get("y1", op.get("y0", 0)) or 0) - local[1],
            )
            draw_line(block, a, b, color, brush=thickness)
        elif name in ("draw_rect", "rect"):
            a = (0, 0)
            b = (block.shape[1] - 1, block.shape[0] - 1)
            draw_rect(block, a, b, color, brush=thickness)
        elif name == "shade":
            factor = 0.78 if _luma(color) < 140 else 1.22
            mask = alpha_mask(block)
            rgb = block[..., :3].astype(np.float32) * factor
            block[..., :3] = np.where(
                mask[..., None], np.clip(rgb, 0, 255).astype(np.uint8), block[..., :3]
            )
        elif name == "dither":
            mask = alpha_mask(block)
            yy, xx = np.mgrid[0 : block.shape[0], 0 : block.shape[1]]
            pick = mask & (((xx + yy) % 2) == 0)
            block[pick] = np.array(color, dtype=np.uint8)
        elif name == "recolor":
            mask = alpha_mask(block)
            if op.get("color2"):
                match = mask & np.all(
                    block[..., :3] == np.array(second[:3], dtype=np.uint8), axis=2
                )
            else:
                match = mask
            block[match] = np.array(color, dtype=np.uint8)
        elif name == "add_pixels":
            block[block[..., 3] == 0] = np.array(color, dtype=np.uint8)

        image[ry0:ry1, rx0:rx1] = block

    if palette:
        _snap_to_palette(image, palette, (sx0, sy0, sx1, sy1))
    # Red de seguridad final: nada fuera de la seleccion puede haber cambiado.
    outside = np.ones((height, width), dtype=bool)
    outside[sy0:sy1, sx0:sx1] = False
    image[outside] = before[outside]
    return int(np.any(image != before, axis=2).sum())


def _snap_to_palette(
    image: np.ndarray, palette: list[tuple[int, int, int]], sel
) -> None:
    """Garantiza que lo editado siga perteneciendo a la paleta del proyecto."""
    sx0, sy0, sx1, sy1 = sel
    sub = image[sy0:sy1, sx0:sx1]
    mask = alpha_mask(sub)
    if not mask.any():
        return
    pal = np.array([tuple(c[:3]) for c in palette], dtype=np.int16)
    pixels = sub[mask][:, :3].astype(np.int16)
    distances = ((pixels[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
    nearest = pal[distances.argmin(axis=1)]
    sub[mask, :3] = nearest


def apply_selection_edit(
    image: np.ndarray,
    operations: list[dict[str, Any]],
    selection: tuple[int, int, int, int],
    *,
    palette: list[tuple[int, int, int]] | None = None,
) -> int:
    """Alias explicito de :func:`apply_ops`."""
    return apply_ops(image, operations, selection, palette=palette)


__all__ = ["apply_ops", "apply_selection_edit"]
