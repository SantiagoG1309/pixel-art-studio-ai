"""Genera el icono de la aplicacion con el propio motor de sprites.

Uso:
    .venv\\Scripts\\python.exe tools\\make_icon.py

Escribe ``assets/icon.png`` (256 px) y ``assets/icon.ico`` con varios tamanos
para el acceso directo de Windows.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from pixelart.core.image import to_pil  # noqa: E402
from pixelart.gfx.character import CharacterSpec, build_character  # noqa: E402


def render_icon(size: int = 32) -> Image.Image:
    spec = CharacterSpec(
        species_id="human",
        body_type="chibi",
        resolution=48,
        height_px=44,
        clothing="tunic",
        seed=7,
    )
    document, _renderer = build_character(spec)
    image = document.composite()

    # Recortar al contenido y centrar en un lienzo cuadrado.
    alpha = image[:, :, 3]
    ys, xs = alpha.nonzero()
    if len(xs):
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        image = image[y0:y1, x0:x1]
    height, width = image.shape[:2]
    side = max(width, height) + 4
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sprite = to_pil(image)
    canvas.alpha_composite(sprite, ((side - width) // 2, (side - height) // 2))
    return canvas.resize((size, size), Image.Resampling.NEAREST)


def main() -> None:
    assets = ROOT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    big = render_icon(256)
    big.save(assets / "icon.png")
    big.save(
        assets / "icon.ico",
        format="ICO",
        sizes=[
            (16, 16),
            (24, 24),
            (32, 32),
            (48, 48),
            (64, 64),
            (128, 128),
            (256, 256),
        ],
    )
    print(f"iconos escritos en {assets}")


if __name__ == "__main__":
    main()
