"""Script de desarrollo: renderiza muestras de especies a PNG para revisarlas.

Uso:
    .venv\\Scripts\\python.exe tools\\render_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pixelart.anatomy import species as species_lib
from pixelart.core.config import app_data_dir
from pixelart.core.image import montage, save_png, scale_nearest
from pixelart.core.palette import Palette
from pixelart.gfx.character import CharacterSpec, build_character
from pixelart.core.document import PixelDocument


def render_one(species_id: str, **kwargs) -> tuple[object, object]:
    spec = CharacterSpec(
        species_id=species_id,
        resolution=int(kwargs.pop("resolution", 64)),
        height_px=int(kwargs.pop("height_px", 56)),
        seed=kwargs.pop("seed", 3),
        **kwargs,
    )
    doc, renderer = build_character(spec)
    return doc, renderer


def main() -> None:
    out = app_data_dir() / "samples"
    out.mkdir(parents=True, exist_ok=True)
    ids = [
        "human",
        "dog",
        "cat",
        "wolf",
        "fox",
        "bear",
        "rodent",
        "ungulate",
        "primate",
        "marine_mammal",
    ]
    ids += ["bird_ground", "bird_flying", "bird_raptor", "bird_runner"]
    ids += ["lizard", "snake", "turtle", "crocodile"]
    ids += ["frog", "toad", "salamander"]
    ids += ["spider", "beetle", "ant", "butterfly", "crustacean"]
    ids += ["dragon", "goblin", "demon", "monster", "hybrid"]

    frames = []
    for sid in ids:
        try:
            doc, _ = render_one(sid)
            frames.append(doc.composite())
        except Exception as exc:  # noqa: BLE001
            print(f"FALLO {sid}: {exc}")
            import traceback

            traceback.print_exc()
            frames.append(PixelDocument(64, 64).composite())

    sheet = montage(frames, cols=8)
    save_png(scale_nearest(sheet, 3), out / "species_sheet.png")
    print("ok:", out / "species_sheet.png")

    # Variaciones de humano
    variants = [
        CharacterSpec(
            species_id="human", body_type="balanced", clothing="tunic", seed=1
        ),
        CharacterSpec(
            species_id="human", body_type="chibi", clothing="armor", helmet=True, seed=2
        ),
        CharacterSpec(
            species_id="human",
            body_type="heroic",
            clothing="leather",
            cape=True,
            seed=3,
        ),
        CharacterSpec(species_id="human", body_type="slender", clothing="robe", seed=4),
        CharacterSpec(
            species_id="goblin", body_type="chibi", clothing="tribal", seed=5
        ),
        CharacterSpec(species_id="demon", body_type="bulky", clothing="none", seed=6),
        CharacterSpec(species_id="dog", body_type="bulky"),
        CharacterSpec(species_id="dragon", body_type="heroic"),
    ]
    imgs = [build_character(s)[0].composite() for s in variants]
    save_png(scale_nearest(montage(imgs, cols=4), 4), out / "variants.png")
    print("ok:", out / "variants.png")


if __name__ == "__main__":
    main()
