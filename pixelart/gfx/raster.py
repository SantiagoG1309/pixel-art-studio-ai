"""Rasterizador pixel-perfect: de esqueleto a pixeles.

No hay antialiasing ni interpolacion en ningun punto. Cada hueso se convierte
en una capsula afilada y se pinta con el color de su *rol*; despues se aplica
iluminacion por bordes (rim light) y contorno de 1 px, que es lo que da la
lectura de volumen en pixel art de baja resolucion.

Este modulo no decide *que* dibujar: recibe un esqueleto ya posado y una
especificacion de personaje.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..anatomy.skeleton import Segment, Skeleton
from ..core.image import (
    RGBA,
    alpha_mask,
    dither_mask,
    draw_ellipse,
    new_image,
    outline,
    outline_mask,
)
from ..core.palette import Palette

Vec = tuple[float, float]


# ----------------------------------------------------------------------
# Utilidades de color
# ----------------------------------------------------------------------
def _rgb(c) -> tuple[int, int, int]:
    return tuple(int(v) for v in c[:3])


def shade(rgb, factor: float) -> tuple[int, int, int]:
    """Aclara/oscurece en HSV conservando el matiz (shading de pixel art)."""
    r, g, b = (v / 255.0 for v in _rgb(rgb))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    v = max(0.0, min(1.0, v * factor))
    s = max(0.0, min(1.0, s * (1.0 + (1.0 - factor) * 0.25)))
    r2, g2, b2 = colorsys.hsv_to_rgb(h, s, v)
    return (int(r2 * 255 + 0.5), int(g2 * 255 + 0.5), int(b2 * 255 + 0.5))


@dataclass
class RenderOptions:
    """Ajustes visuales que afectan al pixel final."""

    pixel_height: int = 64  # altura ocupada por el personaje
    canvas: tuple[int, int] = (64, 64)
    outline: bool = True
    rim_light: bool = True
    light_dir: tuple[int, int] = (1, 1)  # desde arriba-izquierda
    dither: float = 0.0  # 0..1 cantidad de tramado en las sombras
    pattern: str = "plain"
    pattern_density: float = 0.15
    head_detail: bool = True
    perspective: str = "three_quarter"
    style: str = "pixel"
    seed: int = 0


# ----------------------------------------------------------------------
# Primitivas de dibujo
# ----------------------------------------------------------------------
def draw_tapered(
    img: np.ndarray,
    p0: Vec,
    p1: Vec,
    r0: float,
    r1: float,
    color: RGBA,
) -> np.ndarray:
    """Capsula de radio variable. Devuelve la mascara pintada."""
    h, w = img.shape[:2]
    rmax = max(r0, r1)
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    lo_x = max(0, int(math.floor(min(x0, x1) - rmax - 1)))
    hi_x = min(w, int(math.ceil(max(x0, x1) + rmax + 1)))
    lo_y = max(0, int(math.floor(min(y0, y1) - rmax - 1)))
    hi_y = min(h, int(math.ceil(max(y0, y1) + rmax + 1)))
    if lo_x >= hi_x or lo_y >= hi_y:
        return np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[lo_y:hi_y, lo_x:hi_x]
    dx, dy = x1 - x0, y1 - y0
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-9:
        t = np.zeros_like(xx, dtype=np.float64)
    else:
        t = ((xx - x0) * dx + (yy - y0) * dy) / length_sq
        t = np.clip(t, 0.0, 1.0)
    px = x0 + t * dx
    py = y0 + t * dy
    margin = 0.35  # medio pixel de tolerancia (sin AA, pero sin huecos)
    dist = np.hypot(xx - px, yy - py)
    radius = r0 + (r1 - r0) * t
    local = dist <= (radius + margin)
    mask = np.zeros((h, w), dtype=bool)
    mask[lo_y:hi_y, lo_x:hi_x] = local
    img[mask] = np.array(color, dtype=np.uint8)
    return mask


def draw_blob(
    img: np.ndarray, center: Vec, radius: float, color: RGBA, squash: float = 1.0
) -> np.ndarray:
    h, w = img.shape[:2]
    rx = max(0.5, radius)
    ry = max(0.5, radius * squash)
    cx, cy = center
    lo_x = max(0, int(math.floor(cx - rx - 1)))
    hi_x = min(w, int(math.ceil(cx + rx + 1)))
    lo_y = max(0, int(math.floor(cy - ry - 1)))
    hi_y = min(h, int(math.ceil(cy + ry + 1)))
    if lo_x >= hi_x or lo_y >= hi_y:
        return np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[lo_y:hi_y, lo_x:hi_x]
    m = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    mask = np.zeros((h, w), dtype=bool)
    mask[lo_y:hi_y, lo_x:hi_x] = m
    img[mask] = np.array(color, dtype=np.uint8)
    return mask


def draw_tri(img: np.ndarray, a: Vec, b: Vec, c: Vec, color: RGBA) -> np.ndarray:
    """Triangulo relleno por coordenadas baricentricas."""
    h, w = img.shape[:2]
    xs = [a[0], b[0], c[0]]
    ys = [a[1], b[1], c[1]]
    lo_x = max(0, int(math.floor(min(xs)) - 1))
    hi_x = min(w, int(math.ceil(max(xs)) + 1))
    lo_y = max(0, int(math.floor(min(ys)) - 1))
    hi_y = min(h, int(math.ceil(max(ys)) + 1))
    if lo_x >= hi_x or lo_y >= hi_y:
        return np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[lo_y:hi_y, lo_x:hi_x]
    x = xx.astype(np.float64)
    y = yy.astype(np.float64)

    def edge(p1, p2):
        return (x - p1[0]) * (p2[1] - p1[1]) - (y - p1[1]) * (p2[0] - p1[0])

    e0 = edge(a, b)
    e1 = edge(b, c)
    e2 = edge(c, a)
    inside = ((e0 >= -0.4) & (e1 >= -0.4) & (e2 >= -0.4)) | (
        (e0 <= 0.4) & (e1 <= 0.4) & (e2 <= 0.4)
    )
    mask = np.zeros((h, w), dtype=bool)
    mask[lo_y:hi_y, lo_x:hi_x] = inside
    img[mask] = np.array(color, dtype=np.uint8)
    return mask


# ----------------------------------------------------------------------
# Transformacion esqueleto -> pixeles
# ----------------------------------------------------------------------
@dataclass
class Transform:
    scale: float
    offset_x: float
    offset_y: float

    def __call__(self, p: Vec) -> Vec:
        return (p[0] * self.scale + self.offset_x, p[1] * self.scale + self.offset_y)

    def radius(self, r: float) -> float:
        return max(0.55, r * self.scale)


def fit_transform(
    skeleton: Skeleton,
    pose: dict[str, Segment],
    canvas: tuple[int, int],
    pixel_height: int,
    ground_px: int | None = None,
    align: str = "bottom",
) -> Transform:
    """Encaja el esqueleto posado en el lienzo respetando la altura pedida."""
    w, h = canvas
    ys: list[float] = []
    xs: list[float] = []
    for seg in pose.values():
        ys.extend((seg.head[1], seg.tail[1]))
        xs.extend((seg.head[0], seg.tail[0]))
    if not ys:
        return Transform(float(pixel_height), w / 2, h - 2)
    top, bottom = min(ys), max(ys)
    left, right = min(xs), max(xs)
    cur_h = max(1e-6, bottom - top)
    cur_w = max(1e-6, right - left)
    scale = float(pixel_height) / cur_h
    # Un cuadrupedo es mas largo que alto: nunca debe salirse del lienzo.
    scale = min(scale, (w - 2) / cur_w)
    center_x = (min(xs) + max(xs)) / 2
    offset_x = w / 2 - center_x * scale
    if ground_px is None:
        ground_px = h - 2
    if align == "bottom":
        offset_y = ground_px - bottom * scale
    else:
        offset_y = (h - pixel_height) / 2 - top * scale
    return Transform(scale, offset_x, offset_y)


def fit_transform_to_content(
    probe: Transform,
    layers: dict[str, np.ndarray],
    canvas: tuple[int, int],
    pixel_height: int,
    ground_px: int | None = None,
    margin: int = 2,
) -> Transform:
    """Calcula la transformacion final a partir de la silueta real dibujada.

    ``fit_transform`` solo conoce las articulaciones; cabezas, hocicos, colas y
    cascos ocupan pixeles fuera de esos puntos. Se dibuja primero con una
    ``probe`` reducida (sin recortes), se mide la silueta y se calcula la escala
    definitiva: altura pedida y ancho del lienzo como limite.
    """
    w, h = canvas
    mask = np.zeros((h, w), dtype=bool)
    for layer in layers.values():
        if layer is not None and layer.ndim == 3 and layer.shape[2] == 4:
            mask |= layer[..., 3] > 0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return probe
    left, right = float(xs.min()), float(xs.max() + 1)
    top, bottom = float(ys.min()), float(ys.max() + 1)
    if probe.scale <= 0:
        return probe
    content_w = max(1e-6, (right - left) / probe.scale)
    content_h = max(1e-6, (bottom - top) / probe.scale)
    usable_w = max(1.0, w - 2 * margin)
    scale = min(float(pixel_height) / content_h, usable_w / content_w)
    center_src = ((left + right) / 2 - probe.offset_x) / probe.scale
    bottom_src = (bottom - probe.offset_y) / probe.scale
    offset_x = w / 2 - center_src * scale
    ground = h - 2 if ground_px is None else ground_px
    offset_y = ground - bottom_src * scale
    return Transform(scale, offset_x, offset_y)


# ----------------------------------------------------------------------
# Iluminacion y contorno
# ----------------------------------------------------------------------
def apply_rim_light(
    img: np.ndarray,
    base_mask: np.ndarray,
    light_map: dict[tuple[int, int, int], tuple[RGBA, RGBA]],
    light_dir: tuple[int, int] = (1, 1),
    dither_amount: float = 0.0,
    seed: int = 0,
) -> None:
    """Anade borde iluminado y sombra de borde de 1 px por color base.

    ``light_map`` asocia cada color base con (color_luz, color_sombra).
    """
    if not base_mask.any() or not light_map:
        return
    lx, ly = light_dir
    mask = base_mask
    # Desplazamientos: el borde superior-izquierdo recibe luz.
    lit = mask.copy()
    lit[max(0, ly) :, max(0, lx) :] &= ~mask[
        : mask.shape[0] - max(0, ly), : mask.shape[1] - max(0, lx)
    ]
    shade_edge = mask.copy()
    shade_edge[: mask.shape[0] - max(0, ly), : mask.shape[1] - max(0, lx)] &= ~mask[
        max(0, ly) :, max(0, lx) :
    ]
    rgb = img[..., :3].astype(np.int16)
    rng = np.random.default_rng(seed)
    noise = rng.random((img.shape[0], img.shape[1]))
    for base, (light_c, dark_c) in light_map.items():
        sel = np.all(rgb == np.array(base, dtype=np.int16), axis=2) & mask
        if not sel.any():
            continue
        if dither_amount > 0:
            level = int(max(0, min(16, dither_amount * 16)))
            dm = dither_mask((img.shape[0], img.shape[1]), level)
            sel_shadow = sel & shade_edge
            img[sel_shadow] = np.array(dark_c, dtype=np.uint8)
            sel_lit = sel & lit
            img[sel_lit] = np.array(light_c, dtype=np.uint8)
            # tramado suave extra en el cuerpo
            # tramado ordenado (Bayer): bandas de sombra, nunca ruido aleatorio
            dm2 = dither_mask((img.shape[0], img.shape[1]), int(1 + dither_amount * 3))
            extra = sel & ~sel_shadow & ~sel_lit & dm2
            img[extra] = np.array(dark_c, dtype=np.uint8)
        else:
            img[sel & shade_edge] = np.array(dark_c, dtype=np.uint8)
            img[sel & lit] = np.array(light_c, dtype=np.uint8)


def clean_isolated(img: np.ndarray) -> None:
    """Elimina pixeles sueltos (ruido de rasterizado) sin tocar detalles."""
    mask = alpha_mask(img)
    count = np.zeros(mask.shape, dtype=np.uint8)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sh = np.zeros_like(mask)
        ys = slice(max(0, dy), mask.shape[0] + min(0, dy))
        xs = slice(max(0, dx), mask.shape[1] + min(0, dx))
        ys2 = slice(max(0, -dy), mask.shape[0] + min(0, -dy))
        xs2 = slice(max(0, -dx), mask.shape[1] + min(0, -dx))
        sh[ys, xs] = mask[ys2, xs2]
        count += sh
    lone = mask & (count == 0)
    img[lone] = (0, 0, 0, 0)


# ----------------------------------------------------------------------
# Rasgos del rostro
# ----------------------------------------------------------------------
EXPRESSIONS = {
    "neutral": dict(eye_open=0.75, brow=0.0, mouth=0.0, mouth_curve=0.0),
    "happy": dict(eye_open=0.35, brow=-0.15, mouth=0.45, mouth_curve=0.35),
    "angry": dict(eye_open=0.6, brow=0.35, mouth=0.25, mouth_curve=-0.35),
    "sad": dict(eye_open=0.55, brow=-0.3, mouth=0.3, mouth_curve=-0.25),
    "surprised": dict(eye_open=1.0, brow=-0.4, mouth=0.6, mouth_curve=0.0),
    "focused": dict(eye_open=0.45, brow=0.2, mouth=0.0, mouth_curve=-0.1),
    "sleepy": dict(eye_open=0.12, brow=-0.05, mouth=0.05, mouth_curve=0.0),
    "dead": dict(eye_open=0.0, brow=0.0, mouth=0.3, mouth_curve=-0.2),
}


def _put(img: np.ndarray, x: int, y: int, color: RGBA) -> None:
    """Escribe un pixel solo si esta dentro del lienzo."""
    h, w = img.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        img[y, x] = np.array(color, dtype=np.uint8)


def draw_face(
    img: np.ndarray,
    head_center: Vec,
    head_radius: float,
    palette: Palette,
    *,
    expression: str = "neutral",
    eyes: dict | None = None,
    mouth: dict | None = None,
    facing: int = 1,
    faux_3d: bool = True,
) -> None:
    """Ojos, cejas y boca dentro de la cabeza, en pixeles enteros."""
    eyes = eyes or {}
    mouth = mouth or {}
    expr = EXPRESSIONS.get(str(expression).lower(), EXPRESSIONS["neutral"])
    cx, cy = head_center
    r = max(1.6, head_radius)
    eye_color = palette.rgba("eye")
    white = palette.rgba("white")
    dark = palette.rgba("outline")
    style = str(eyes.get("style", "round")).lower()
    count = int(eyes.get("count", 2) or 2)

    eye_y = cy - r * 0.12
    span = r * 0.50
    positions: list[float] = []
    if count <= 1:
        positions = [cx + r * 0.32 * facing]
    elif count == 2:
        positions = [cx + r * 0.12 * facing, cx + r * 0.52 * facing]
    else:
        for i in range(count):
            positions.append(cx + (-0.35 + 0.7 * i / max(1, count - 1)) * r * facing)

    for ex in positions:
        ix, iy = int(round(ex)), int(round(eye_y))
        if style in ("slit", "reptile"):
            draw_blob(img, (ix, iy), max(0.9, r * 0.16), eye_color, squash=1.9)
        elif style == "glow":
            draw_blob(img, (ix, iy), max(1.1, r * 0.20), eye_color)
            _put(img, ix, iy, palette.rgba("accent"))
        elif style == "big":
            draw_blob(img, (ix, iy), max(1.2, r * 0.26), dark)
            draw_blob(img, (ix, iy - 0.2), max(0.9, r * 0.20), white)
            draw_blob(img, (ix + facing, iy), max(0.7, r * 0.13), eye_color)
        else:  # round / default
            h_open = max(0.4, r * 0.22 * expr["eye_open"] / 0.75)
            draw_blob(img, (ix, iy), max(1.0, r * 0.20), dark, squash=1.0)
            if expr["eye_open"] > 0.2:
                draw_blob(
                    img, (ix + facing * 0.15, iy - 0.15), max(0.7, r * 0.13), eye_color
                )
                if r > 5:
                    _put(img, ix, iy - 1, white)
            # parpado
            if expr["eye_open"] < 0.35:
                img[max(0, iy - 1) : iy + 1, max(0, ix - 1) : ix + 2] = np.array(
                    dark, dtype=np.uint8
                )

    # Cejas
    if expr["brow"] != 0 and r > 4:
        by = int(round(cy - r * 0.42))
        for ex in positions:
            ix = int(round(ex))
            tilt = int(round(expr["brow"] * 2))
            for k in (-1, 0, 1):
                yy = by + tilt * (k if facing > 0 else -k)
                if 0 <= ix + k < img.shape[1] and 0 <= yy < img.shape[0]:
                    img[yy, ix + k] = np.array(dark, dtype=np.uint8)

    # Nariz / hocico
    if r >= 5:
        nx = int(round(cx + r * 0.72 * facing))
        ny = int(round(cy + r * 0.08))
        if 0 <= nx < img.shape[1] and 0 <= ny < img.shape[0]:
            img[ny, nx] = np.array(palette.rgba("skin_shadow"), dtype=np.uint8)

    # Boca
    my = int(round(cy + r * 0.45))
    mstyle = str(mouth.get("style", "line")).lower()
    mx0 = int(round(cx + r * 0.30 * facing))
    width = max(2, int(round(r * 0.45)))
    if mstyle == "fangs" and r > 4:
        for k in range(width):
            _put(img, mx0 + k, my, dark)
        for k in (0, width - 1):
            _put(img, mx0 + k, my + 1, white)
    elif mstyle == "beak" and r > 3:
        draw_tri(
            img,
            (mx0 - 1, my - 1),
            (mx0 + width + 2, my),
            (mx0 - 1, my + 2),
            palette.rgba("accent"),
        )
    elif expr["mouth"] > 0.3 and r > 4:
        # boca abierta
        draw_ellipse(
            img,
            (mx0 + width / 2, my),
            (width / 2, max(0.8, expr["mouth"] * 1.6)),
            dark,
            filled=True,
        )
    elif width >= 1:
        curve = expr["mouth_curve"]
        for k in range(width):
            t = (k / max(1, width - 1)) - 0.5
            yy = my + int(round(curve * 2.0 * (t * t * 4 - 1) * 0.5))
            xx = mx0 + k
            if 0 <= xx < img.shape[1] and 0 <= yy < img.shape[0]:
                img[yy, xx] = np.array(dark, dtype=np.uint8)


def draw_ears(
    img: np.ndarray, head_center: Vec, r: float, ears: str, color, inner
) -> None:
    cx, cy = head_center
    # La IA a veces escribe "pointed"; el rasterizador usa "pointy".
    ears = {"pointed": "pointy", "triangular": "pointy", "orejas": "pointy"}.get(
        ears, ears
    )
    if ears in ("pointy", "horns", "long"):
        # Orejas grandes que sobresalen de la silueta: si nacen demasiado
        # abajo solo asoma la punta y parecen cuernos.
        # Orejas anchas con punta alta: una base estrecha parece un cuerno.
        h = r * {"long": 1.35, "horns": 0.75}.get(ears, 0.95)
        inner_c = inner if ears == "horns" else shade(color[:3], 0.72) + (255,)
        draw_tri(
            img,
            (cx - r * 0.86, cy - r * 0.42),
            (cx - r * 0.58, cy - r * 0.42 - h),
            (cx - r * 0.30, cy - r * 0.62),
            color,
        )
        draw_tri(
            img,
            (cx + r * 0.02, cy - r * 0.66),
            (cx + r * 0.30, cy - r * 0.52 - h),
            (cx + r * 0.58, cy - r * 0.44),
            color,
        )
        if ears == "horns":
            draw_tri(
                img,
                (cx + r * 0.1, cy - r * 0.75),
                (cx + r * 0.35, cy - r * 1.35),
                (cx + r * 0.45, cy - r * 0.7),
                inner,
            )
        else:
            # interior de la oreja, en el mismo tono oscurecido del pelaje
            draw_tri(
                img,
                (cx - r * 0.74, cy - r * 0.46),
                (cx - r * 0.58, cy - r * 0.46 - h * 0.58),
                (cx - r * 0.42, cy - r * 0.58),
                inner_c,
            )
            draw_tri(
                img,
                (cx + r * 0.14, cy - r * 0.62),
                (cx + r * 0.30, cy - r * 0.56 - h * 0.55),
                (cx + r * 0.46, cy - r * 0.48),
                inner_c,
            )
    elif ears == "floppy":
        draw_blob(img, (cx - r * 0.55, cy + r * 0.15), r * 0.32, color, squash=1.5)
        draw_blob(img, (cx + r * 0.5, cy + r * 0.2), r * 0.3, color, squash=1.4)
    elif ears == "round":
        draw_blob(img, (cx - r * 0.55, cy - r * 0.55), r * 0.26, color)
        draw_blob(img, (cx + r * 0.5, cy - r * 0.5), r * 0.24, color)


def draw_tail(
    img: np.ndarray, pose: dict[str, Segment], transform: Transform, color, tip_color
) -> None:
    segs = [s for n, s in pose.items() if n.startswith("tail_")]
    if not segs:
        return
    segs.sort(key=lambda s: s.name)
    for i, seg in enumerate(segs):
        t = i / max(1, len(segs) - 1)
        draw_tapered(
            img,
            transform(seg.head),
            transform(seg.tail),
            transform.radius(seg.w0 * 1.35),
            transform.radius(seg.w1 * 1.3),
            tip_color if t > 0.65 else color,
        )


def draw_wings(
    img: np.ndarray,
    pose: dict[str, Segment],
    transform: Transform,
    membrane,
    bone_color,
    back: bool = True,
) -> None:
    wings = [s for n, s in pose.items() if n.startswith("wing_")]
    if not wings:
        return
    # Alas como triangulos gruesos con nervios.
    for seg in wings:
        if (seg.depth == 0) != back:
            continue
        a = transform(seg.head)
        b = transform(seg.tail)
        # tercer punto: perpendicular para dar superficie
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length, dx / length
        spread = max(2.0, length * 0.45)
        c = ((a[0] + b[0]) / 2 + nx * spread, (a[1] + b[1]) / 2 + ny * spread)
        draw_tri(img, a, b, c, membrane)
        draw_tapered(
            img, a, b, transform.radius(seg.w0), transform.radius(seg.w1), bone_color
        )
        draw_tapered(img, a, c, 0.8, 0.6, bone_color)


def apply_pattern(
    img: np.ndarray,
    mask: np.ndarray,
    pattern: str,
    color: RGBA,
    density: float = 0.18,
    seed: int = 0,
) -> None:
    """Manchas, rayas o escamas dentro de la silueta del cuerpo."""
    if pattern in ("plain", "none", "") or not mask.any():
        return
    rng = np.random.default_rng(seed)
    h, w = mask.shape
    if pattern == "stripes":
        period = max(3, int(round(1.0 / max(0.05, density))))
        xx = np.arange(w)[None, :]
        stripe = (xx % period) < max(1, period // 3)
        img[mask & stripe] = np.array(color, dtype=np.uint8)
    elif pattern == "spots":
        probability = max(0.02, min(0.5, density))
        noise = rng.random((h, w))
        img[mask & (noise < probability)] = np.array(color, dtype=np.uint8)
    elif pattern == "tuxedo":
        # Vientre claro: fila inferior del cuerpo.
        ys, xs = np.where(mask)
        if len(ys):
            cut = np.percentile(ys, 62)
            img[mask & (np.mgrid[0:h, 0:w][0] > cut)] = np.array(color, dtype=np.uint8)
    elif pattern == "scales":
        yy, xx = np.mgrid[0:h, 0:w]
        cells = ((xx + (yy // 2) * 2) // 3 + yy // 3) % 2 == 0
        img[mask & cells] = np.array(color, dtype=np.uint8)
    elif pattern == "gradient":
        yy = np.mgrid[0:h, 0:w][0] / max(1, h)
        img[mask & (yy > 0.55)] = np.array(color, dtype=np.uint8)


def finish(
    img: np.ndarray,
    options: RenderOptions,
    outline_color: RGBA,
) -> np.ndarray:
    """Limpieza final: pixeles sueltos + contorno."""
    clean_isolated(img)
    if options.outline:
        img = outline(img, outline_color, diagonals=False)
    return img
