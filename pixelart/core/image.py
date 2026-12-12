"""Operaciones de imagen a nivel de pixel (NumPy).

Reglas del motor:

* Todas las imagenes son ``np.ndarray`` de forma ``(H, W, 4)``, ``uint8``, RGBA.
* **Nunca** se interpola al escalar: solo vecino mas cercano.
* Ningun trazo aplica antialiasing: el pixel art es nitido por definicion.

Las funciones son puras (devuelven o modifican en sitio segun se indique) y no
dependen de Qt, por lo que se pueden probar de forma aislada.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

RGBA = tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# Creacion / conversion
# ---------------------------------------------------------------------------
def new_image(w: int, h: int, color: RGBA = (0, 0, 0, 0)) -> np.ndarray:
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[:, :] = color
    return img


def empty_mask(w: int, h: int) -> np.ndarray:
    return np.zeros((h, w), dtype=bool)


def hex_to_rgba(value: str, alpha: int = 255) -> RGBA:
    v = value.strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if len(v) == 6:
        v += "%02x" % alpha
    if len(v) != 8:
        raise ValueError(f"Color invalido: {value!r}")
    return (int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), int(v[6:8], 16))


def rgba_to_hex(color: Sequence[int], with_alpha: bool = False) -> str:
    r, g, b = int(color[0]), int(color[1]), int(color[2])
    a = int(color[3]) if len(color) > 3 else 255
    if with_alpha and a != 255:
        return f"#{r:02x}{g:02x}{b:02x}{a:02x}"
    return f"#{r:02x}{g:02x}{b:02x}"


def to_pil(img: np.ndarray):
    from PIL import Image

    return Image.fromarray(img, mode="RGBA")


def from_pil(image) -> np.ndarray:
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    return np.array(image, dtype=np.uint8)


def load_png(path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return from_pil(im)


def save_png(img: np.ndarray, path) -> None:
    to_pil(img).save(str(path), format="PNG", optimize=False)


# ---------------------------------------------------------------------------
# Composicion
# ---------------------------------------------------------------------------
def alpha_over(bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Mezcla ``top`` sobre ``bottom`` (ambas RGBA uint8)."""
    if top is None:
        return bottom
    tb = top.astype(np.float32)
    bb = bottom.astype(np.float32)
    ta = tb[..., 3:4] / 255.0
    ba = bb[..., 3:4] / 255.0
    out_a = ta + ba * (1.0 - ta)
    safe = np.maximum(out_a, 1e-6)
    rgb = (tb[..., :3] * ta + bb[..., :3] * ba * (1.0 - ta)) / safe
    out = np.empty_like(bottom)
    out[..., :3] = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    out[..., 3:4] = np.clip(out_a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    # Zonas totalmente transparentes: conservar RGB 0 para no ensuciar PNG.
    out[out[..., 3] == 0] = 0
    return out


def composite(layers: Iterable[tuple[np.ndarray, float]]) -> np.ndarray:
    """Compone ``(imagen, opacidad)`` de abajo arriba."""
    layers = list(layers)
    if not layers:
        raise ValueError("Sin capas que componer")
    h, w = layers[0][0].shape[:2]
    result = np.zeros((h, w, 4), dtype=np.uint8)
    for img, opacity in layers:
        if opacity >= 0.999:
            piece = img
        else:
            piece = img.copy()
            piece[..., 3] = (
                piece[..., 3].astype(np.float32) * float(opacity) + 0.5
            ).astype(np.uint8)
        result = alpha_over(result, piece)
    return result


# ---------------------------------------------------------------------------
# Rasterizacion primitiva (sin antialiasing)
# ---------------------------------------------------------------------------
def bresenham(x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, np.ndarray]:
    """Puntos de una linea de 1 px (algoritmo de Bresenham) como arrays x/y."""
    points_x: list[int] = []
    points_y: list[int] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        points_x.append(x)
        points_y.append(y)
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return np.array(points_x), np.array(points_y)


def brush_offsets(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Desplazamientos de un pincel cuadrado de ``size`` (centrado)."""
    if size <= 1:
        return np.array([0]), np.array([0])
    lo = -(size // 2)
    hi = lo + size
    oy, ox = np.meshgrid(np.arange(lo, hi), np.arange(lo, hi), indexing="ij")
    return ox.ravel(), oy.ravel()


def _stamp(img: np.ndarray, xs, ys, color: RGBA, brush: int = 1) -> None:
    h, w = img.shape[:2]
    ox, oy = brush_offsets(brush)
    if brush <= 1:
        (*_,) = ()
        xs = np.asarray(xs)
        ys = np.asarray(ys)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        img[ys[ok], xs[ok]] = np.array(color, dtype=np.uint8)
        return
    xs = np.asarray(xs)[:, None] + ox[None, :]
    ys = np.asarray(ys)[:, None] + oy[None, :]
    xs = xs.ravel()
    ys = ys.ravel()
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    img[ys[ok], xs[ok]] = np.array(color, dtype=np.uint8)


def draw_line(
    img: np.ndarray,
    p0: Sequence[int],
    p1: Sequence[int],
    color: RGBA,
    brush: int = 1,
) -> None:
    x0, y0 = int(round(p0[0])), int(round(p0[1]))
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    xs, ys = bresenham(x0, y0, x1, y1)
    _stamp(img, xs, ys, color, brush)


def draw_rect(
    img: np.ndarray,
    p0: Sequence[int],
    p1: Sequence[int],
    color: RGBA,
    filled: bool = False,
    brush: int = 1,
) -> None:
    x0, x1 = sorted((int(p0[0]), int(p1[0])))
    y0, y1 = sorted((int(p0[1]), int(p1[1])))
    h, w = img.shape[:2]
    if filled:
        xa, xb = max(0, x0), min(w, x1 + 1)
        ya, yb = max(0, y0), min(h, y1 + 1)
        if xa < xb and ya < yb:
            img[ya:yb, xa:xb] = np.array(color, dtype=np.uint8)
        return
    draw_line(img, (x0, y0), (x1, y0), color, brush)
    draw_line(img, (x0, y1), (x1, y1), color, brush)
    draw_line(img, (x0, y0), (x0, y1), color, brush)
    draw_line(img, (x1, y0), (x1, y1), color, brush)


def draw_ellipse(
    img: np.ndarray,
    center: Sequence[float],
    radii: Sequence[float],
    color: RGBA,
    filled: bool = True,
) -> None:
    """Elipse por distancia normalizada; sin antialiasing."""
    cx, cy = float(center[0]), float(center[1])
    rx = max(float(radii[0]), 0.5)
    ry = max(float(radii[1]), 0.5)
    h, w = img.shape[:2]
    x0 = max(0, int(np.floor(cx - rx)))
    x1 = min(w - 1, int(np.ceil(cx + rx)))
    y0 = max(0, int(np.floor(cy - ry)))
    y1 = min(h - 1, int(np.ceil(cy + ry)))
    if x0 > x1 or y0 > y1:
        return
    yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    nx = (xx - cx) / rx
    ny = (yy - cy) / ry
    dist = nx * nx + ny * ny
    if filled:
        mask = dist <= 1.0
    else:
        mask = (dist <= 1.0) & (dist >= 0.55)
    img[y0 : y1 + 1, x0 : x1 + 1][mask] = np.array(color, dtype=np.uint8)


def flood_fill(
    img: np.ndarray, x: int, y: int, color: RGBA, tolerance: int = 0
) -> bool:
    """Relleno por difusion 4-conexo con tolerancia opcional."""
    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return False
    target = img[y, x].astype(np.int16)
    if np.array_equal(target, np.array(color, dtype=np.int16)) and tolerance == 0:
        return False
    flat = img.reshape(-1, 4).astype(np.int16)
    if tolerance <= 0:
        match = np.all(flat == target, axis=1)
    else:
        match = np.all(np.abs(flat - target) <= tolerance, axis=1)
    mask = match.reshape(h, w)
    if not mask[y, x]:
        return False
    # Etiquetado por propagacion iterativa con numpy (rapido en tamanos pixel art).
    region = np.zeros((h, w), dtype=bool)
    region[y, x] = True
    while True:
        grown = region.copy()
        grown[1:, :] |= region[:-1, :]
        grown[:-1, :] |= region[1:, :]
        grown[:, 1:] |= region[:, :-1]
        grown[:, :-1] |= region[:, 1:]
        grown &= mask
        if np.array_equal(grown, region):
            break
        region = grown
    img[region] = np.array(color, dtype=np.uint8)
    return True


def replace_color(
    img: np.ndarray, old: Sequence[int], new: Sequence[int], tolerance: int = 0
) -> int:
    flat = img.reshape(-1, 4).astype(np.int16)
    if tolerance <= 0:
        match = np.all(flat == np.array(old, dtype=np.int16), axis=1)
    else:
        match = np.all(
            np.abs(flat - np.array(old, dtype=np.int16)) <= tolerance, axis=1
        )
    count = int(match.sum())
    if count:
        flat[match] = np.array(new, dtype=np.int16)
    return count


# ---------------------------------------------------------------------------
# Transformaciones
# ---------------------------------------------------------------------------
def scale_nearest(img: np.ndarray, factor: int) -> np.ndarray:
    factor = max(1, int(factor))
    if factor == 1:
        return img.copy()
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)


def resize_nearest(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Redimensiona por vecino mas cercano (indexado, sin interpolacion)."""
    w, h = max(1, int(w)), max(1, int(h))
    sh, sw = img.shape[:2]
    if (sw, sh) == (w, h):
        return img.copy()
    ys = np.minimum((np.arange(h) * sh // h), sh - 1)
    xs = np.minimum((np.arange(w) * sw // w), sw - 1)
    return img[ys][:, xs]


def rotate90(img: np.ndarray, k: int = 1) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, k % 4))


def flip_h(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[:, ::-1])


def flip_v(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[::-1, :])


def crop(img: np.ndarray, box: Sequence[int]) -> np.ndarray:
    x0, y0, x1, y1 = (int(v) for v in box)
    h, w = img.shape[:2]
    x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((1, 1, 4), dtype=np.uint8)
    return np.ascontiguousarray(img[y0:y1, x0:x1])


def pad_to(
    img: np.ndarray, w: int, h: int, anchor: str = "center", fill: RGBA = (0, 0, 0, 0)
) -> np.ndarray:
    """Coloca ``img`` en un lienzo mayor sin deformarla."""
    sh, sw = img.shape[:2]
    if sh == h and sw == w:
        return img.copy()
    out = new_image(w, h, fill)
    if anchor == "topleft":
        ox, oy = 0, 0
    elif anchor == "bottom":
        ox = (w - sw) // 2
        oy = h - sh
    elif anchor == "top":
        ox = (w - sw) // 2
        oy = 0
    else:
        ox, oy = (w - sw) // 2, (h - sh) // 2
    x0, y0 = max(0, ox), max(0, oy)
    sx0, sy0 = max(0, -ox), max(0, -oy)
    cw = min(sw - sx0, w - x0)
    ch = min(sh - sy0, h - y0)
    if cw > 0 and ch > 0:
        out[y0 : y0 + ch, x0 : x0 + cw] = img[sy0 : sy0 + ch, sx0 : sx0 + cw]
    return out


def align_bottom(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Alinea al suelo centrando horizontalmente (util para sprites)."""
    return pad_to(img, w, h, anchor="bottom")


# ---------------------------------------------------------------------------
# Analisis / utilidades
# ---------------------------------------------------------------------------
def alpha_mask(img: np.ndarray, threshold: int = 0) -> np.ndarray:
    return img[..., 3] > threshold


def alpha_bbox(img: np.ndarray, threshold: int = 0) -> tuple[int, int, int, int] | None:
    mask = alpha_mask(img, threshold)
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def trim(img: np.ndarray) -> np.ndarray:
    box = alpha_bbox(img)
    return img if box is None else crop(img, box)


def outline(
    img: np.ndarray, color: RGBA, diagonals: bool = False, outside: bool = True
) -> np.ndarray:
    """Anade un contorno de 1 px alrededor de las zonas opacas."""
    mask = alpha_mask(img)
    if not mask.any():
        return img.copy()
    grown = mask.copy()
    grown[1:, :] |= mask[:-1, :]
    grown[:-1, :] |= mask[1:, :]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    if diagonals:
        grown[1:, 1:] |= mask[:-1, :-1]
        grown[1:, :-1] |= mask[:-1, 1:]
        grown[:-1, 1:] |= mask[1:, :-1]
        grown[:-1, :-1] |= mask[1:, 1:]
    ring = grown & ~mask
    out = img.copy() if outside else img.copy()
    out[ring] = np.array(color, dtype=np.uint8)
    return out


def silhouette(img: np.ndarray, color: RGBA = (0, 0, 0, 255)) -> np.ndarray:
    out = new_image(img.shape[1], img.shape[0])
    out[alpha_mask(img)] = np.array(color, dtype=np.uint8)
    return out


def unique_colors(img: np.ndarray, include_alpha: bool = True) -> list[tuple[int, ...]]:
    flat = img.reshape(-1, 4)
    if not include_alpha:
        flat = flat[flat[:, 3] > 0][:, :3]
    uniq = np.unique(flat, axis=0)
    if not include_alpha:
        return [tuple(int(c) for c in row) for row in uniq]
    return [tuple(int(c) for c in row) for row in uniq if row[3] > 0]


def isolated_pixels(img: np.ndarray) -> np.ndarray:
    """Mascara de pixeles opacos sin vecinos en 8 direcciones (ruido)."""
    mask = alpha_mask(img)
    count = np.zeros(img.shape[:2], dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(0, dy), mask.shape[0] + min(0, dy))
            xs = slice(max(0, dx), mask.shape[1] + min(0, dx))
            ys2 = slice(max(0, -dy), mask.shape[0] + min(0, -dy))
            xs2 = slice(max(0, -dx), mask.shape[1] + min(0, -dx))
            shifted[ys, xs] = mask[ys2, xs2]
            count += shifted.astype(np.uint8)
    return mask & (count == 0)


def nearest_palette_index(
    color: Sequence[int], palette: Sequence[Sequence[int]]
) -> int:
    arr = np.asarray(palette, dtype=np.int32)[:, :3]
    c = np.asarray(color[:3], dtype=np.int32)
    d = ((arr - c) ** 2).sum(axis=1)
    return int(np.argmin(d))


def quantize(img: np.ndarray, palette: Sequence[Sequence[int]]) -> np.ndarray:
    """Reduce la imagen a la paleta dada (distancia RGB, conserva alfa binaria)."""
    pal = np.asarray([list(c)[:3] for c in palette], dtype=np.int32)
    out = img.copy()
    mask = alpha_mask(img)
    rgb = img[..., :3][mask].astype(np.int32)
    if rgb.size:
        d = ((rgb[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
        idx = d.argmin(axis=1)
        out[..., :3][mask] = pal[idx].astype(np.uint8)
    return out


def shift(img: np.ndarray, dx: int, dy: int, wrap: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    out = new_image(w, h)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    if xs0 >= xs1 or ys0 >= ys1:
        return out
    out[ys0:ys1, xs0:xs1] = img[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
    if wrap:
        # Envolver los bordes (usado por tiles).
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        if sx0 < sx1 and sy0 < sy1:
            out[ys0:ys1, xs0:xs1] |= 0
            out[: sy1 - sy0, : sx1 - sx0] = img[sy0:sy1, sx0:sx1]
    return out


def paste(
    dst: np.ndarray,
    src: np.ndarray,
    x: int,
    y: int,
    mask: np.ndarray | None = None,
) -> None:
    """Pega ``src`` (con alfa) en ``dst`` en coordenadas enteras."""
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + sw), min(dh, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    piece = src[sy0:sy1, sx0:sx1]
    region = dst[y0:y1, x0:x1]
    blended = alpha_over(region, piece)
    if mask is not None:
        m = mask[sy0:sy1, sx0:sx1]
        region[m] = blended[m]
    else:
        dst[y0:y1, x0:x1] = blended


def montage(
    frames: Sequence[np.ndarray], cols: int, bg: RGBA = (32, 32, 40, 255)
) -> np.ndarray:
    """Rejilla de fotogramas (para hojas y para enviar al modelo de vision)."""
    if not frames:
        raise ValueError("Sin fotogramas")
    fh, fw = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    out = new_image(fw * cols, fh * rows, bg)
    for i, frame in enumerate(frames):
        x = (i % cols) * fw
        y = (i // cols) * fh
        paste(out, frame, x, y)
    return out


def dither_mask(shape: tuple[int, int], level: int = 0) -> np.ndarray:
    """Mascara de tramado ordenado Bayer 4x4 (niveles 0..16)."""
    bayer = np.array(
        [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.uint8
    )
    h, w = shape
    tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    return tiled < int(level)


def outline_mask(mask: np.ndarray) -> np.ndarray:
    grown = mask.copy()
    grown[1:, :] |= mask[:-1, :]
    grown[:-1, :] |= mask[1:, :]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    return grown & ~mask
