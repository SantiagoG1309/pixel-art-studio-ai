"""Muestras de animacion para revisar el motor."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pixelart.anim.generator import generate_animation
from pixelart.anim.plans import build_plan
from pixelart.core.config import app_data_dir
from pixelart.core.image import montage, save_png, scale_nearest
from pixelart.gfx.character import CharacterSpec


def main() -> None:
    out = app_data_dir() / "samples"
    out.mkdir(parents=True, exist_ok=True)
    combos = [
        ("human", "walk"),
        ("human", "run"),
        ("human", "jump"),
        ("human", "attack"),
        ("dog", "walk"),
        ("spider", "walk"),
        ("snake", "walk"),
        ("dragon", "fly"),
    ]
    rows = []
    for sid, action in combos:
        spec = CharacterSpec(species_id=sid, resolution=64, height_px=56, seed=5)
        plan = build_plan(action=action, species_id=sid, frame_count=6)
        anim = generate_animation(spec, plan)
        rows.append(montage(anim.frames(), cols=6))
        print(sid, action, "frames", len(anim), "plan ok")
    sheet = montage(rows, cols=1)
    save_png(scale_nearest(sheet, 2), out / "anim_samples.png")
    print("ok:", out / "anim_samples.png")


if __name__ == "__main__":
    main()
