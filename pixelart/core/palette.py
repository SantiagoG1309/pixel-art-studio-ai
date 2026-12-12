"""Paletas limitadas y roles de color.

En pixel art la paleta es una decision de diseno, no un detalle: aqui cada
paleta expone *roles* (piel, sombra, tela, metal, ojo...) que el rasterizador
usa para pintar de forma coherente.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

from .image import hex_to_rgba, nearest_palette_index

RGB = tuple[int, int, int]

# Paletas conocidas (valores exactos de sus creadores).
BUILTIN_PALETTES: dict[str, list[str]] = {
    "PICO-8": [
        "#000000",
        "#1d2b53",
        "#7e2553",
        "#008751",
        "#ab5236",
        "#5f574f",
        "#c2c3c7",
        "#fff1e8",
        "#ff004d",
        "#ffa300",
        "#ffec27",
        "#00e436",
        "#29adff",
        "#83769c",
        "#ff77a8",
        "#ffccaa",
    ],
    "Sweetie 16": [
        "#1a1c2c",
        "#5d275d",
        "#b13e53",
        "#ef7d57",
        "#ffcd75",
        "#a7f070",
        "#38b764",
        "#257179",
        "#29366f",
        "#3b5dc9",
        "#41a6f6",
        "#73eff7",
        "#f4f4f4",
        "#94b0c2",
        "#566c86",
        "#333c57",
    ],
    "Game Boy": ["#0f380f", "#306230", "#8bac0f", "#9bbc0f"],
    "1-bit": ["#000000", "#ffffff"],
    "Grayscale 8": [
        "#000000",
        "#242424",
        "#484848",
        "#6d6d6d",
        "#929292",
        "#b6b6b6",
        "#dbdbdb",
        "#ffffff",
    ],
}

# Roles estandar que el generador espera encontrar.
ROLES = [
    "outline",
    "skin_base",
    "skin_shadow",
    "skin_light",
    "body_base",
    "body_shadow",
    "body_light",
    "cloth_base",
    "cloth_shadow",
    "metal",
    "eye",
    "accent",
    "white",
    "black",
]


@dataclass
class Palette:
    name: str
    colors: list[RGB]
    roles: dict[str, RGB] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.colors = [tuple(int(c) for c in c[:3]) for c in self.colors]
        for role, rgb in list(self.roles.items()):
            self.roles[role] = tuple(int(c) for c in rgb[:3])
        self._ensure_roles()

    def _ensure_roles(self) -> None:
        """Completa huecos con colores presentes en la paleta (nunca inventa)."""
        if not self.colors:
            self.colors = [(0, 0, 0), (255, 255, 255)]
        ordered = sorted(self.colors, key=lambda c: sum(c))
        defaults = {
            "outline": ordered[0],
            "black": ordered[0],
            "white": ordered[-1],
            "skin_base": self.colors[len(self.colors) // 2],
            "skin_shadow": ordered[max(0, len(ordered) // 3)],
            "skin_light": ordered[min(len(ordered) - 1, 2 * len(ordered) // 3)],
            "body_base": self.colors[len(self.colors) // 3],
            "body_shadow": ordered[len(ordered) // 4],
            "body_light": ordered[min(len(ordered) - 1, 3 * len(ordered) // 4)],
            "cloth_base": self.colors[-1],
            "cloth_shadow": ordered[len(ordered) // 3],
            "metal": ordered[min(len(ordered) - 1, 2 * len(ordered) // 3)],
            "eye": ordered[0],
            "accent": self.colors[1] if len(self.colors) > 1 else ordered[-1],
        }
        for role, rgb in defaults.items():
            self.roles.setdefault(role, rgb)

    # ------------------------------------------------------------------
    def color(self, role: str) -> tuple[int, int, int]:
        return self.roles.get(role, self.colors[0])

    def rgba(self, role: str, alpha: int = 255) -> tuple[int, int, int, int]:
        r, g, b = self.color(role)
        return (r, g, b, alpha)

    def to_hex_list(self) -> list[str]:
        return ["#%02x%02x%02x" % c for c in self.colors]

    def nearest(self, rgb) -> tuple[int, int, int]:
        return self.colors[nearest_palette_index(rgb, self.colors)]

    def as_array(self) -> np.ndarray:
        return np.array(self.colors, dtype=np.uint8)

    def with_roles(self, **roles) -> "Palette":
        p = Palette(self.name, list(self.colors), dict(self.roles))
        p.roles.update({k: tuple(v[:3]) for k, v in roles.items()})
        # Mantener coherencia: los roles nuevos entran en la paleta.
        for rgb in roles.values():
            rgb = tuple(int(c) for c in rgb[:3])
            if rgb not in p.colors:
                p.colors.append(rgb)
        return p

    @classmethod
    def from_name(cls, name: str) -> "Palette":
        hexes = BUILTIN_PALETTES.get(name, BUILTIN_PALETTES["Sweetie 16"])
        return cls(name, [hex_to_rgba(h)[:3] for h in hexes])

    @classmethod
    def from_dict(cls, data: dict) -> "Palette":
        """Reconstruye una paleta desde el registro guardado en la base de datos."""
        colors = [_to_rgb(c) for c in (data.get("colors") or []) if c]
        roles = {
            str(role): _to_rgb(rgb)
            for role, rgb in (data.get("roles") or {}).items()
            if rgb
        }
        return cls(str(data.get("name") or "Paleta"), colors, roles)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "colors": self.to_hex_list(),
            "roles": {role: "#%02x%02x%02x" % rgb for role, rgb in self.roles.items()},
        }


# ----------------------------------------------------------------------
# Generacion de paletas (personaje -> paleta coherente de pocos colores)
# ----------------------------------------------------------------------
def _hsv_to_rgb(h: float, s: float, v: float) -> RGB:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
    return (int(r * 255), int(g * 255), int(b * 255))


def _shift(rgb: RGB, dv: float, ds: float = 0.0, dh: float = 0.0) -> RGB:
    h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)
    return _hsv_to_rgb(h + dh, s + ds, v + dv)


def make_character_palette(
    hull_hue: float,
    *,
    base_palette: str | None = None,
    cloth_hue: float | None = None,
    metal_tone: bool = False,
    max_colors: int = 14,
) -> Palette:
    """Construye una paleta de personaje limitada y armonica.

    Si se indica ``base_palette`` se respeta esa familia de color y solo se
    eligen los tonos disponibles mas cercanos (paleta realmente limitada).
    """
    skin_tones = [
        _hsv_to_rgb(0.07, 0.35, 0.96),
        _hsv_to_rgb(0.06, 0.30, 0.84),
    ]
    fur_dark = _hsv_to_rgb(hull_hue, 0.55, 0.35)
    fur_mid = _hsv_to_rgb(hull_hue, 0.50, 0.55)
    fur_light = _hsv_to_rgb(hull_hue + 0.02, 0.30, 0.75)
    cloth_h = cloth_hue if cloth_hue is not None else (hull_hue + 0.45) % 1.0
    cloth_mid = _hsv_to_rgb(cloth_h, 0.55, 0.65)
    cloth_dark = _hsv_to_rgb(cloth_h, 0.60, 0.38)
    accent = _hsv_to_rgb((cloth_h + 0.5) % 1.0, 0.70, 0.90)
    outline_c = _hsv_to_rgb(hull_hue, 0.45, 0.13)
    metal = (176, 186, 198) if metal_tone else _hsv_to_rgb(0.58, 0.10, 0.72)

    colors: list[RGB] = [
        outline_c,
        fur_dark,
        fur_mid,
        fur_light,
        skin_tones[0],
        skin_tones[1],
        cloth_mid,
        cloth_dark,
        accent,
        metal,
        (235, 235, 235),
        (24, 24, 28),
    ]
    if base_palette and base_palette in BUILTIN_PALETTES:
        family = Palette.from_name(base_palette)
        colors = [family.nearest(c) for c in colors]
        colors = list(dict.fromkeys(colors))
    else:
        colors = list(dict.fromkeys(colors))[:max_colors]

    pal = Palette("auto", colors)
    pal.roles.update(
        {
            "outline": outline_c if not base_palette else pal.nearest(outline_c),
            "body_shadow": pal.nearest(fur_dark),
            "body_base": pal.nearest(fur_mid),
            "body_light": pal.nearest(fur_light),
            "skin_shadow": pal.nearest(skin_tones[1]),
            "skin_base": pal.nearest(skin_tones[0]),
            "skin_light": pal.nearest(_shift(skin_tones[0], 0.04)),
            "cloth_base": pal.nearest(cloth_mid),
            "cloth_shadow": pal.nearest(cloth_dark),
            "accent": pal.nearest(accent),
            "metal": pal.nearest(metal),
            "white": pal.nearest((240, 240, 240)),
            "black": pal.nearest((18, 18, 20)),
            "eye": pal.nearest((26, 22, 30)),
        }
    )
    pal.colors = list(dict.fromkeys(pal.colors + list(pal.roles.values())))
    return pal


def palette_names() -> list[str]:
    return list(BUILTIN_PALETTES.keys())


def _to_rgb(value) -> RGB:
    """Acepta ``#rrggbb``, ``rgb(..)`` o una tupla de 3/4 componentes."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("#"):
            text = text[1:]
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) >= 6:
            try:
                return (
                    int(text[0:2], 16),
                    int(text[2:4], 16),
                    int(text[4:6], 16),
                )
            except ValueError:
                return (0, 0, 0)
        return (0, 0, 0)
    values = [int(v) for v in list(value)[:3]]
    while len(values) < 3:
        values.append(0)
    return (values[0], values[1], values[2])
