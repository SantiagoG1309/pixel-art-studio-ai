"""Constructor de personajes: de especificacion a sprite editable.

Flujo real (sin simulacion):

    CharacterSpec -> esqueleto -> pose -> rasterizado -> capas -> PixelDocument

La IA solo aporta la *especificacion* (JSON). Todo pixel lo produce este
modulo con NumPy, por lo que el resultado es deterministico, reproducible
(``seed``) y editable capa por capa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np

from ..anatomy import species as species_lib
from ..anatomy.skeleton import Segment, Skeleton, build_skeleton
from ..core.document import Layer, PixelDocument
from ..core.image import RGBA, alpha_mask, draw_ellipse, new_image, outline_mask
from ..core.palette import Palette, make_character_palette
from .raster import (
    RenderOptions,
    Transform,
    apply_pattern,
    apply_rim_light,
    draw_blob,
    draw_ears,
    draw_face,
    draw_tapered,
    draw_tail,
    draw_tri,
    draw_wings,
    finish,
    fit_transform,
    fit_transform_to_content,
    shade,
)

SKIN_SPECIES = {"human", "primate", "goblin", "demon"}

# Accesorios que el rasterizador sabe dibujar. El resto se informa como no
# disponible en vez de fingir que se ha dibujado.
SUPPORTED_ACCESSORIES = {
    "sword",
    "espada",
    "dagger",
    "daga",
    "staff",
    "baston",
    "wand",
    "varita",
    "shield",
    "escudo",
    "hat",
    "sombrero",
    "hood",
    "capucha",
    "backpack",
    "mochila",
    "lantern",
    "linterna",
    "lamp",
    "lampara",
    "farol",
    "wings",
    "alas",
}

BODY_TYPES = {
    "balanced": dict(head=1.0, legs=1.0, torso=1.0, width=1.0, muscle=0.0),
    "chibi": dict(head=1.38, legs=0.80, torso=0.95, width=1.12, muscle=-0.1),
    "heroic": dict(head=0.95, legs=1.08, torso=1.05, width=1.15, muscle=0.25),
    "slender": dict(head=0.94, legs=1.10, torso=0.92, width=0.84, muscle=-0.2),
    "bulky": dict(head=1.0, legs=0.98, torso=1.1, width=1.32, muscle=0.5),
    "child": dict(head=1.45, legs=0.72, torso=0.9, width=0.95, muscle=-0.2),
}

STYLES = ("pixel", "clean", "chunky", "minimal", "detailed")
PERSPECTIVES = ("side", "three_quarter", "front")


# ----------------------------------------------------------------------
# Especificacion
# ----------------------------------------------------------------------
@dataclass
class CharacterSpec:
    species_id: str = "human"
    body_type: str = "balanced"
    style: str = "pixel"
    perspective: str = "three_quarter"
    expression: str = "neutral"
    description: str = ""
    palette_name: str = "auto"
    hue: float = 0.08
    # Proporciones relativas
    prop_head: float = 1.0
    prop_torso: float = 1.0
    prop_legs: float = 1.0
    prop_arms: float = 1.0
    prop_build: float = 1.0
    muscle: float = 0.5
    # Cabeza
    head_shape: str = "round"
    head_size: float = 1.0
    ears: str = "none"
    snout: str = "none"
    horns: str = "none"
    # Ojos / boca
    eye_count: int = 2
    eye_style: str = "round"
    eye_color: str = ""
    mouth_style: str = "line"
    # Pelaje / escamas
    fur: bool = False
    fur_pattern: str = "plain"
    scales: bool = False
    scale_pattern: str = "plain"
    # Ropa y accesorios
    clothing: str = "none"
    clothing_colors: str = ""
    helmet: bool = False
    cape: bool = False
    accessories: list[str] = field(default_factory=list)
    # Rasgos originales declarados por el usuario (no los inventa la IA)
    traits: list[str] = field(default_factory=list)
    # Extremidades
    legs: int = 2
    arms: int = 2
    wings: int = 0
    tail: int = 0
    # Salida
    height_px: int = 48
    resolution: int = 64
    seed: int = 0

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterSpec":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})

    def ficha(self) -> str:
        """Ficha tecnica legible del personaje."""
        profile = species_lib.get(self.species_id)
        limbs = f"{self.legs} piernas / {self.arms} brazos"
        if self.wings:
            limbs += f" / {self.wings} alas"
        if self.tail:
            limbs += f" / cola de {self.tail} segmentos"
        extras = []
        if self.fur:
            extras.append(f"pelaje {self.fur_pattern}")
        if self.scales:
            extras.append(f"escamas {self.scale_pattern}")
        if self.clothing != "none":
            extras.append(f"vestimenta {self.clothing}")
        if self.helmet:
            extras.append("casco")
        if self.cape:
            extras.append("capa")
        if self.accessories:
            extras.append("accesorios: " + ", ".join(self.accessories))
        if self.traits:
            extras.append("rasgos: " + "; ".join(self.traits))
        return (
            f"Especie: {profile.name} ({profile.family})\n"
            f"Arquetipo: {profile.archetype} · locomocion: {', '.join(profile.locomotion)}\n"
            f"Cuerpo: {self.body_type} · estilo: {self.style} · vista: {self.perspective}\n"
            f"Proporciones: cabeza x{self.prop_head:.2f}, tronco x{self.prop_torso:.2f}, "
            f"piernas x{self.prop_legs:.2f}, brazos x{self.prop_arms:.2f}, "
            f"complexion x{self.prop_build:.2f}\n"
            f"Extremidades: {limbs}\n"
            f"Cabeza: {self.head_shape} x{self.head_size:.2f}, orejas {self.ears}, "
            f"hocico {self.snout}, cuernos {self.horns}\n"
            f"Rostro: expresion {self.expression}, {self.eye_count} ojos {self.eye_style}, "
            f"boca {self.mouth_style}\n"
            f"Detalles: {'; '.join(extras) if extras else 'ninguno'}\n"
            f"Salida: {self.resolution}x{self.resolution} px, altura {self.height_px} px, "
            f"semilla {self.seed}\n"
            f"Apoyos: {profile.supports} · zancada base x{profile.stride:.2f}"
        )


# ----------------------------------------------------------------------
# Renderizador reutilizable (personaje + animacion)
# ----------------------------------------------------------------------
class CharacterRenderer:
    """Prepara paleta y esqueleto una vez y dibuja poses bajo demanda."""

    def __init__(self, spec: CharacterSpec) -> None:
        # Copia defensiva: el renderizador nunca muta la especificacion del
        # usuario, de modo que regenerar el mismo personaje da el mismo sprite.
        self.spec = CharacterSpec.from_dict(spec.to_dict())
        bt = BODY_TYPES.get(self.spec.body_type, BODY_TYPES["balanced"])
        self.spec.muscle = max(0.0, min(1.0, self.spec.muscle + bt["muscle"]))
        self.profile = species_lib.get(self.spec.species_id)
        self.palette = self._make_palette()
        self.skeleton = self._make_skeleton()
        self.skin = self.spec.species_id in SKIN_SPECIES
        self.facing = 1

    # ------------------------------------------------------------------
    def _make_palette(self) -> Palette:
        spec = self.spec
        named = spec.palette_name if spec.palette_name not in ("", "auto") else None
        pal = make_character_palette(
            spec.hue,
            base_palette=named,
            metal_tone=spec.clothing in ("armor", "knight") or spec.helmet,
        )
        palette = Palette("auto", pal.colors, pal.roles)
        if spec.eye_color:
            try:
                from ..core.image import hex_to_rgba

                eye = hex_to_rgba(spec.eye_color)[:3]
                palette.roles["eye"] = tuple(eye)
                if tuple(eye) not in palette.colors:
                    palette.colors.append(tuple(eye))
            except ValueError:
                pass
        return palette

    def _make_skeleton(self) -> Skeleton:
        spec = self.spec
        sk = build_skeleton(
            self.profile,
            leg_pairs=max(0, spec.legs // 2) if spec.legs else 0,
            arm_pairs=max(0, spec.arms // 2) if spec.arms else 0,
            wings=spec.wings,
            tail_segments=spec.tail,
            build=spec.prop_build,
            normalize=True,
        )
        self._apply_body_type(sk)
        self._apply_proportions(sk)
        return sk

    def _apply_body_type(self, sk: Skeleton) -> None:
        bt = BODY_TYPES.get(self.spec.body_type, BODY_TYPES["balanced"])
        for name, bone in sk.bones.items():
            role = bone.role
            if role == "head":
                bone.length *= bt["head"] * self.spec.prop_head
                bone.width *= bt["head"] * self.spec.head_size
            elif role in ("thigh", "shin", "foot", "paw", "hoof", "leg"):
                bone.length *= bt["legs"] * self.spec.prop_legs
            elif role in ("torso", "chest", "abdomen"):
                bone.length *= bt["torso"] * self.spec.prop_torso
                bone.width *= bt["width"]
            elif role in ("upper_arm", "forearm", "hand"):
                bone.length *= self.spec.prop_arms
                bone.width *= bt["width"]
            if role in ("thigh", "shin", "upper_arm", "forearm", "torso", "neck"):
                bone.width *= 1.0 + self.spec.muscle * 0.28
        sk.normalize()

    def _apply_proportions(self, sk: Skeleton) -> None:
        # Ajuste fino: la posicion de la cadera depende de la longitud de pierna.
        for bone in sk.bones.values():
            if bone.role in ("thigh", "shin", "foot") and self.spec.prop_legs != 1.0:
                bone.length *= 1.0 + (self.spec.prop_legs - 1.0) * 0.15
        sk.normalize()

    # ------------------------------------------------------------------
    def rest_angles(self) -> dict[str, float]:
        return self.skeleton.rest_angles()

    def base_transform(
        self,
        canvas: tuple[int, int] | None = None,
        pixel_height: int | None = None,
        ground: int | None = None,
    ) -> Transform:
        """Transformacion fija de la animacion (misma escala y mismo suelo)."""
        size = canvas or (self.spec.resolution, self.spec.resolution)
        pxh = pixel_height or min(self.spec.height_px, size[1] - 3)
        skeleton = self.skeleton
        pose = skeleton.solve()
        probe = fit_transform(skeleton, pose, size, max(4, int(pxh * 0.6)), ground)
        layers = self.render(transform=probe)
        # Las animaciones mueven brazos, patas y cola mas alla del reposo: se
        # reserva margen lateral y vertical para que ningun fotograma toque los
        # bordes (y la deteccion de rejilla encuentre separaciones vacias).
        margin = max(2, int(round(min(size) * 0.06)))
        ground_px = (size[1] - 3) if ground is None else ground
        return fit_transform_to_content(
            probe, layers, size, max(4, int(pxh * 0.96)), ground_px, margin=margin
        )

    def render(
        self,
        angles: dict[str, float] | None = None,
        *,
        root_offset: tuple[float, float] = (0.0, 0.0),
        canvas: tuple[int, int] | None = None,
        ground: int | None = None,
        pixel_height: int | None = None,
        squash: float = 0.0,
        transform: Transform | None = None,
    ) -> dict[str, np.ndarray]:
        """Dibuja una pose y devuelve las capas por separado.

        Sin ``transform`` se calcula uno que encaje la silueta completa; con
        ``transform`` se reutiliza tal cual (animaciones: misma escala y suelo
        para todos los fotogramas).
        """
        spec = self.spec
        size = canvas or (spec.resolution, spec.resolution)
        angles = dict(self.rest_angles()) if angles is None else angles
        skeleton = self.skeleton
        root = (
            skeleton.root[0] + root_offset[0],
            skeleton.root[1] + root_offset[1],
        )
        pose = skeleton.solve(angles, root=root)
        pxh = pixel_height or min(spec.height_px, size[1] - 3)
        if transform is None:
            probe = fit_transform(skeleton, pose, size, max(4, int(pxh * 0.6)), ground)
            layers = self._draw_pose(angles, pose, size, probe, pxh, squash)
            ground_px = (size[1] - 3) if ground is None else ground
            tf = fit_transform_to_content(probe, layers, size, pxh, ground_px)
            if tf != probe:
                layers = self._draw_pose(angles, pose, size, tf, pxh, squash)
            return layers
        return self._draw_pose(angles, pose, size, transform, pxh, squash)

    def _draw_pose(
        self,
        angles: dict[str, float],
        pose: dict[str, Segment],
        size: tuple[int, int],
        tf: Transform,
        pxh: int,
        squash: float = 0.0,
    ) -> dict[str, np.ndarray]:
        spec = self.spec
        pal = self.palette
        outline_c = pal.rgba("outline")
        w, h = size

        body = new_image(w, h)
        cloth = new_image(w, h)
        detail = new_image(w, h)
        acc = new_image(w, h)

        body_mask = np.zeros((h, w), dtype=bool)
        cloth_mask = np.zeros((h, w), dtype=bool)
        detail_mask = np.zeros((h, w), dtype=bool)
        acc_mask = np.zeros((h, w), dtype=bool)

        fur_c = pal.rgba("body_base")
        fur_s = pal.rgba("body_shadow")
        fur_l = pal.rgba("body_light")
        skin_c = pal.rgba("skin_base")
        skin_s = pal.rgba("skin_shadow")

        # --- Alas y cola detras -------------------------------------
        draw_wings(
            body, pose, tf, pal.rgba("body_shadow"), pal.rgba("outline"), back=True
        )
        body_mask |= np.all(body[..., 3:] > 0, axis=2)
        draw_tail(body, pose, tf, fur_c, fur_l)
        body_mask |= np.all(body[..., 3:] > 0, axis=2)

        # --- Tronco: pelvis + pecho + union --------------------------
        torso_mask = np.zeros((h, w), dtype=bool)
        torso_segs = [
            s
            for n, s in pose.items()
            if s.role in ("torso", "abdomen") and _side_of(n) != "R"
        ]
        torso_color = self._segment_color(torso_segs[0]) if torso_segs else skin_c
        for seg in sorted(torso_segs, key=lambda s: s.depth):
            a, b = tf(seg.head), tf(seg.tail)
            base_r = tf.radius(seg.w0)
            vertical = abs(math.sin(math.radians(seg.angle))) > 0.6
            hip_r = base_r * (0.95 if vertical else 1.0)
            shoulder_r = base_r * (1.14 if vertical else 0.92)
            color = pal.rgba("skin_base") if self.skin else pal.rgba("body_base")
            draw_tapered(body, a, b, hip_r, shoulder_r, color)
            torso_mask |= draw_blob(body, a, hip_r * 0.98, color)
            torso_mask |= draw_blob(
                body, b, shoulder_r * 0.94, color, squash=0.82 if vertical else 1.0
            )
            torso_mask |= draw_tapered(body, a, b, hip_r, shoulder_r, color)

        # --- Extremidades lejanas (detras, sin contorno propio) ------
        far = sorted(
            (s for n, s in pose.items() if _side_of(n) == "R"),
            key=lambda s: s.depth,
        )
        for seg in far:
            if seg.role in ("wing", "tail", "fin"):
                continue
            color = self._segment_color(seg, far_side=True)
            draw_tapered(
                body,
                tf(seg.head),
                tf(seg.tail),
                tf.radius(seg.w0 * 0.62),
                tf.radius(seg.w1 * 0.62),
                color,
            )

        # --- Extremidades cercanas, con contorno de 1 px -------------
        chains: dict[str, list[Segment]] = {}
        for name, seg in pose.items():
            if _side_of(name) == "R":
                continue
            if seg.role in (
                "torso",
                "abdomen",
                "head",
                "neck",
                "wing",
                "tail",
                "antenna",
            ):
                continue
            chains.setdefault(_limb_group(name), []).append(seg)
        ring_w = 1.0 if min(w, h) >= 32 else 0.6
        for key, segs in chains.items():
            chain_mask = np.zeros((h, w), dtype=bool)
            for seg in sorted(segs, key=lambda s: (s.depth, s.role)):
                p0, p1 = tf(seg.head), tf(seg.tail)
                r0, r1 = tf.radius(seg.w0), tf.radius(seg.w1)
                color = self._segment_color(seg)
                # contorno debajo: separa el miembro del tronco y del fondo
                draw_tapered(body, p0, p1, r0 + ring_w, r1 + ring_w, outline_c)
                chain_mask |= draw_tapered(body, p0, p1, r0, r1, color)
            body[outline_mask(chain_mask) & ~chain_mask] = np.array(
                outline_c, dtype=np.uint8
            )

        # Cuello
        for name, seg in pose.items():
            if seg.role == "neck":
                draw_tapered(
                    body,
                    tf(seg.head),
                    tf(seg.tail),
                    tf.radius(seg.w0 * 1.05),
                    tf.radius(seg.w1 * 0.95),
                    skin_c if self.skin else fur_c,
                )

        body_mask = alpha_mask(body)
        pre_head_mask = body_mask.copy()

        # --- Cabeza ------------------------------------------------
        head = pose.get("head")
        head_center_px = (w * 0.5, h * 0.3)
        head_r_px = max(2.5, pxh * 0.10)
        if head is not None:
            mx, my = tf(
                ((head.head[0] + head.tail[0]) / 2, (head.head[1] + head.tail[1]) / 2)
            )
            head_r_px = max(
                2.6,
                (head.length * tf.scale) * 0.96 * (1.0 + (spec.head_size - 1.0) * 0.25),
            )
            head_r_px = min(head_r_px, min(w, h) * 0.26)
            # En bipedos la cabeza se apoya encima del cuello, no dentro.
            upright = abs(math.sin(math.radians(head.angle))) > 0.5
            cy_shift = -head_r_px * 0.22 if upright else 0.0
            cx, cy = round(mx), round(my + cy_shift)
            head_center_px = (cx, cy)
            squash = {
                "round": 0.94,
                "oval": 1.10,
                "long": 1.24,
                "square": 0.88,
                "wide": 0.80,
            }.get(spec.head_shape, 0.94)
            head_c = skin_c if self.skin else fur_c
            if spec.head_shape == "square":
                draw_blob(body, (cx, cy), head_r_px * 0.98, head_c, squash=0.9)
            else:
                draw_blob(body, (cx, cy), head_r_px, head_c, squash=squash)
                draw_blob(
                    body,
                    (cx, cy + head_r_px * 0.30),
                    head_r_px * 0.86,
                    head_c,
                    squash=squash * 1.05,
                )
            # hocico: sale de la cara en vez de quedar enterrado en la cabeza
            if spec.snout not in ("none", "") or self.profile.snout > 0.03:
                long_snout = spec.snout == "long" or self.profile.snout > 0.09
                reach = 1.18 if long_snout else 0.98
                drop = 0.34 if long_snout else 0.26
                base = (cx + head_r_px * 0.42, cy + head_r_px * 0.14)
                tip = (cx + head_r_px * reach, cy + head_r_px * drop)
                draw_tapered(
                    body,
                    base,
                    tip,
                    head_r_px * 0.44,
                    head_r_px * 0.22,
                    head_c,
                )
                draw_blob(
                    body,
                    tip,
                    max(1.1, head_r_px * 0.15),
                    pal.rgba("outline"),
                )
            draw_ears(
                body,
                (cx, cy),
                head_r_px,
                spec.ears or self.profile.ears,
                fur_c,
                pal.rgba("accent"),
            )
            head_added = alpha_mask(body) & ~pre_head_mask
            ring = outline_mask(head_added) & pre_head_mask
            body[ring] = np.array(outline_c, dtype=np.uint8)

        body_mask = alpha_mask(body)

        # --- Patron de pelaje / escamas ------------------------------
        if spec.fur and spec.fur_pattern not in ("plain", "none"):
            apply_pattern(
                body,
                body_mask,
                spec.fur_pattern,
                pal.rgba("body_shadow"),
                density=0.16,
                seed=spec.seed,
            )
        if spec.scales or (self.profile.family == "reptile" and not spec.fur):
            pattern = (
                "scales"
                if spec.scale_pattern in ("plain", "none", "")
                else spec.scale_pattern
            )
            apply_pattern(
                body,
                body_mask,
                pattern,
                shade(fur_s[:3], 0.9) + (255,),
                density=0.2,
                seed=spec.seed + 7,
            )

        # --- Iluminacion ---------------------------------------------
        used = np.unique(body[body_mask][:, :3], axis=0) if body_mask.any() else []
        shade_map = {}
        for c in used:
            rgb = (int(c[0]), int(c[1]), int(c[2]))
            if rgb == outline_c[:3]:
                continue
            shade_map[rgb] = (shade(rgb, 1.22) + (255,), shade(rgb, 0.74) + (255,))
        apply_rim_light(
            body,
            body_mask,
            shade_map,
            light_dir=(1, 1),
            dither_amount=0.0,
            seed=spec.seed,
        )

        # --- Ropa ----------------------------------------------------
        if spec.clothing not in ("none", "") or spec.cape or spec.helmet:
            self._draw_clothing(cloth, pose, tf, pal, head_center_px, head_r_px)
            cloth_mask = alpha_mask(cloth)

        # --- Rostro y detalles ---------------------------------------
        eye_count = (
            spec.eye_count
            if spec.perspective == "front"
            else max(1, min(spec.eye_count, 1 if spec.perspective != "front" else 2))
        )
        eyes = {"count": eye_count, "style": spec.eye_style}
        mouth = {"style": spec.mouth_style}
        draw_face(
            detail,
            head_center_px,
            head_r_px,
            pal,
            expression=spec.expression,
            eyes=eyes,
            mouth=mouth,
            facing=self.facing,
        )
        # marcas faciales (escamas ya aplicadas en cuerpo)
        detail_mask = alpha_mask(detail)

        # --- Accesorios ----------------------------------------------
        if spec.accessories:
            self._draw_accessories(acc, pose, tf, pal, head_center_px, head_r_px)
            acc_mask = alpha_mask(acc)

        # --- Composicion y contorno ----------------------------------
        union = (
            alpha_mask(body) | alpha_mask(cloth) | alpha_mask(detail) | alpha_mask(acc)
        )
        contour = np.zeros((h, w, 4), dtype=np.uint8)
        ring = outline_mask(union)
        contour[ring] = np.array(outline_c, dtype=np.uint8)

        # Contorno interno (linea de separacion con el fondo ya resuelta)
        if spec.style in ("chunky", "detailed"):
            body = finish(body, RenderOptions(outline=False), outline_c)
        finish(body, RenderOptions(outline=False), outline_c)

        return {
            "contorno": contour,
            "cuerpo": body,
            "ropa": cloth,
            "detalles": detail,
            "accesorios": acc,
        }

    # ------------------------------------------------------------------
    def _segment_color(self, seg: Segment, far_side: bool = False) -> RGBA:
        pal = self.palette
        role = seg.role
        if role in ("torso", "abdomen"):
            rgb = pal.color("skin_base") if self.skin else pal.color("body_base")
        elif role in ("head", "neck"):
            rgb = pal.color("skin_base") if self.skin else pal.color("body_base")
        elif role in ("upper_arm", "forearm", "hand"):
            rgb = pal.color("skin_base") if self.skin else pal.color("body_base")
        elif role in ("thigh", "shin", "foot"):
            rgb = pal.color("skin_base") if self.skin else pal.color("body_base")
        elif role in ("paw", "hoof"):
            rgb = pal.color("body_shadow")
        elif role == "tail":
            rgb = pal.color("body_base")
        elif role == "wing":
            rgb = pal.color("body_shadow")
        elif role in ("fin", "fluke"):
            rgb = pal.color("body_shadow")
        elif role == "antenna":
            rgb = pal.color("body_shadow")
        else:
            rgb = pal.color("body_base")
        if far_side:
            rgb = shade(rgb, 0.80)
        elif role in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot"):
            rgb = shade(rgb, 1.10)
        elif role == "head":
            rgb = shade(rgb, 1.04)
        if seg.depth == 0 and role not in ("paw", "hoof"):
            rgb = shade(rgb, 0.88)
        return (*rgb, 255)

    # ------------------------------------------------------------------
    def _draw_clothing(
        self,
        img: np.ndarray,
        pose: dict[str, Segment],
        tf: Transform,
        pal: Palette,
        head_center: tuple[int, int],
        head_r: float,
    ) -> None:
        spec = self.spec
        cloth_c = pal.rgba("cloth_base")
        cloth_s = pal.rgba("cloth_shadow")
        metal = pal.rgba("metal")
        accent = pal.rgba("accent")
        torso = pose.get("spine")
        if torso is None:
            return
        a = tf(torso.head)
        b = tf(torso.tail)
        wdt = tf.radius(torso.w0) * 1.25

        if spec.cape:
            # Capa corta: cuelga de los hombros por detras y llega a la cadera.
            body_len = abs(a[1] - b[1])
            draw_tri(
                img,
                (a[0] - wdt * 0.85, a[1] + body_len * 0.04),
                (b[0] - wdt * 1.45, b[1] + body_len * 0.38),
                (b[0] - wdt * 0.55, b[1] + body_len * 0.22),
                cloth_c,
            )
            draw_tri(
                img,
                (a[0] - wdt * 0.85, a[1] + body_len * 0.12),
                (b[0] - wdt * 1.45, b[1] + body_len * 0.38),
                (b[0] - wdt * 1.05, b[1] + body_len * 0.34),
                cloth_s,
            )
            # cierre de la capa en el hombro
            draw_blob(
                img,
                (a[0] - wdt * 0.10, a[1] + body_len * 0.06),
                max(1.5, wdt * 0.14),
                accent,
                squash=0.8,
            )

        ctype = spec.clothing
        if ctype in ("tunic", "robe", "uniform", "tribal", "dress"):
            # Torso cubierto de hombros a cadera, con falda corta y cinturon.
            draw_tapered(img, a, b, wdt * 0.92, wdt * 0.86, cloth_c)
            skirt = wdt * (0.45 if ctype in ("tunic", "uniform", "tribal") else 0.9)
            draw_tapered(
                img,
                (b[0], b[1] - wdt * 0.25),
                (b[0], b[1] + skirt),
                wdt * 0.86,
                wdt * 0.94,
                cloth_c,
            )
            draw_tapered(
                img,
                (b[0] - wdt * 0.92, b[1]),
                (b[0] + wdt * 0.92, b[1]),
                1.4,
                1.4,
                accent if ctype != "uniform" else cloth_s,
            )
        elif ctype in ("armor", "knight"):
            # Peto metalico hasta la cadera con hombreras y cinturon.
            draw_tapered(img, a, b, wdt * 0.98, wdt * 0.9, metal)
            body_len = abs(a[1] - b[1])
            draw_tapered(
                img,
                (a[0], a[1] + body_len * 0.18),
                (a[0], b[1] - body_len * 0.12),
                wdt * 0.64,
                wdt * 0.56,
                shade(metal[:3], 1.16) + (255,),
            )
            for side in (-1, 1):
                draw_blob(
                    img,
                    (a[0] + side * wdt * 0.92, a[1] + max(1, wdt * 0.1)),
                    tf.radius(torso.w0) * 0.46,
                    shade(metal[:3], 1.1) + (255,),
                    squash=0.8,
                )
            draw_tapered(
                img,
                (b[0] - wdt * 0.96, b[1]),
                (b[0] + wdt * 0.96, b[1]),
                1.5,
                1.5,
                cloth_s,
            )
        elif ctype in ("leather", "hunter", "rogue"):
            # Chaleco de cuero tenido: peto oscuro, vivo claro y cinturon.
            body_len = abs(a[1] - b[1])
            draw_tapered(
                img,
                (a[0], a[1] + body_len * 0.12),
                (b[0], b[1] + body_len * 0.01),
                wdt * 0.99,
                wdt * 0.89,
                pal.rgba("outline"),
            )
            hide = shade(cloth_s[:3], 0.68) + (255,)
            hide_light = shade(cloth_s[:3], 0.92) + (255,)
            draw_tapered(
                img,
                (a[0], a[1] + body_len * 0.15),
                (b[0], b[1] - body_len * 0.02),
                wdt * 0.92,
                wdt * 0.82,
                hide,
            )
            draw_tapered(
                img,
                (a[0] + wdt * 0.36, a[1] + body_len * 0.20),
                (b[0] + wdt * 0.30, b[1] - body_len * 0.06),
                max(0.9, wdt * 0.10),
                max(0.9, wdt * 0.08),
                hide_light,
            )
            draw_tapered(
                img,
                (b[0] - wdt * 0.9, b[1]),
                (b[0] + wdt * 0.9, b[1]),
                1.3,
                1.3,
                accent,
            )
        elif ctype in ("pants", "pantalones"):
            for name, seg in pose.items():
                if seg.role in ("thigh", "shin") and _side_of(name) != "R":
                    draw_tapered(
                        img,
                        tf(seg.head),
                        tf(seg.tail),
                        tf.radius(seg.w0 * 0.62),
                        tf.radius(seg.w1 * 0.62),
                        cloth_c,
                    )
        elif ctype not in ("none", ""):
            draw_tapered(img, a, b, wdt * 1.05, wdt, cloth_c)

        # Casco solo si se pidio: no se inventa equipo.
        if spec.helmet:
            hx, hy = head_center
            r = head_r
            draw_blob(img, (hx, hy - r * 0.35), r * 1.08, metal, squash=0.95)
            # visor
            draw_tapered(
                img,
                (hx - r * 0.9, hy + r * 0.05),
                (hx + r * 0.95, hy + r * 0.02),
                max(1.0, r * 0.18),
                max(1.0, r * 0.18),
                pal.rgba("outline"),
            )

    # ------------------------------------------------------------------
    def _draw_accessories(
        self,
        img: np.ndarray,
        pose: dict[str, Segment],
        tf: Transform,
        pal: Palette,
        head_center: tuple[int, int],
        head_r: float,
    ) -> None:
        metal = pal.rgba("metal")
        wood = shade(pal.color("body_shadow"), 0.9) + (255,)
        accent = pal.rgba("accent")
        for item in self.spec.accessories:
            key = item.lower().strip()
            hand = next(
                (s for n, s in pose.items() if s.role == "hand" and _side_of(n) != "R"),
                None,
            )
            anchor = (
                tf(hand.tail)
                if hand
                else (head_center[0] + head_r, head_center[1] + head_r * 2)
            )
            if key in ("sword", "espada", "dagger", "daga"):
                blade_len = max(4.0, tf.scale * 0.16)
                draw_tapered(
                    img, anchor, (anchor[0], anchor[1] - blade_len), 1.0, 0.6, metal
                )
                draw_tapered(
                    img,
                    (anchor[0] - 2, anchor[1] + 1),
                    (anchor[0] + 2, anchor[1] + 1),
                    0.8,
                    0.8,
                    accent,
                )
            elif key in ("staff", "baston", "wand", "varita"):
                staff_len = max(6.0, tf.scale * 0.42)
                draw_tapered(
                    img,
                    (anchor[0], anchor[1] + staff_len * 0.3),
                    (anchor[0], anchor[1] - staff_len),
                    0.9,
                    0.9,
                    wood,
                )
                draw_blob(img, (anchor[0], anchor[1] - staff_len), 1.6, accent)
            elif key in ("shield", "escudo"):
                sx, sy = anchor[0] - 2, anchor[1] - 1
                draw_blob(img, (sx, sy), max(2.0, tf.scale * 0.05), metal, squash=1.2)
                draw_blob(img, (sx, sy), max(1.0, tf.scale * 0.025), accent, squash=1.2)
            elif key in ("hat", "sombrero", "hood", "capucha"):
                hx, hy = head_center
                draw_blob(
                    img, (hx, hy - head_r * 0.7), head_r * 1.05, accent, squash=0.5
                )
                draw_tapered(
                    img,
                    (hx - head_r, hy - head_r * 0.55),
                    (hx + head_r, hy - head_r * 0.55),
                    1.0,
                    1.0,
                    accent,
                )
            elif key in ("backpack", "mochila"):
                draw_blob(
                    img,
                    (head_center[0] - head_r * 1.2, head_center[1] + head_r * 1.8),
                    head_r * 0.7,
                    wood,
                )
            elif key in ("lantern", "linterna", "lamp", "lampara", "farol"):
                # Farol de mano: marco metalico, cristal encendido y asa.
                lx, ly = anchor
                half = max(3.0, tf.scale * 0.055)
                top = ly - half * 0.9
                bottom = ly + half * 0.9
                glass = (255, 219, 122, 255)
                draw_tapered(
                    img, (lx, top), (lx, bottom), half * 0.52, half * 0.52, glass
                )
                for side in (-1, 1):
                    draw_tapered(
                        img,
                        (lx + side * half * 0.62, top),
                        (lx + side * half * 0.62, bottom),
                        0.7,
                        0.7,
                        metal,
                    )
                    draw_tapered(
                        img,
                        (lx + side * half * 0.45, top - half * 0.5),
                        (lx + side * half * 0.45, top),
                        0.6,
                        0.6,
                        metal,
                    )
                draw_tapered(
                    img,
                    (lx - half * 0.85, top),
                    (lx + half * 0.85, top),
                    1.0,
                    1.0,
                    metal,
                )
                draw_tapered(
                    img,
                    (lx - half * 0.85, bottom),
                    (lx + half * 0.85, bottom),
                    1.0,
                    1.0,
                    metal,
                )
                draw_tapered(
                    img,
                    (lx - half * 0.45, top - half * 0.5),
                    (lx + half * 0.45, top - half * 0.5),
                    0.7,
                    0.7,
                    metal,
                )
            elif key in ("wings", "alas"):
                draw_tri(
                    img,
                    (head_center[0] - 2, head_center[1] + head_r),
                    (head_center[0] - head_r * 2.5, head_center[1] + head_r * 2.5),
                    (head_center[0] - 1, head_center[1] + head_r * 3),
                    shade(pal.color("body_shadow"), 1.15) + (255,),
                )

    # ------------------------------------------------------------------
    def build_document(self) -> PixelDocument:
        """Sprite completo como documento con capas independientes."""
        layers = self.render()
        doc = PixelDocument(
            self.spec.resolution,
            self.spec.resolution,
            name=self.spec.description[:40] or self.profile.name,
            palette=self.palette,
        )
        doc.layers = []
        for key, title in (
            ("contorno", "contorno"),
            ("cuerpo", "cuerpo"),
            ("ropa", "ropa"),
            ("detalles", "detalles"),
            ("accesorios", "accesorios"),
        ):
            pixels = layers[key]
            if not alpha_mask(pixels).any() and key != "cuerpo":
                continue
            doc.layers.append(Layer(title, pixels))
        if not doc.layers:
            doc.add_layer("capa 1")
        doc.active = len(doc.layers) - 1
        doc.metadata = {
            "character": self.spec.to_dict(),
            "skeleton": self.skeleton.to_dict(),
            "species": self.profile.id,
            "ficha": self.spec.ficha(),
        }
        return doc


def _limb_group(name: str) -> str:
    """Agrupa huesos en cadenas: leg_L_0, arm_R_1, wing_L..."""
    side = _side_of(name)
    tail = name.rsplit("_", 1)[-1]
    index = tail if tail.isdigit() else ""
    if name.startswith(("thigh", "shin", "foot", "paw", "hoof", "leg")):
        return f"leg_{side}_{index}"
    if name.startswith(("upper_arm", "forearm", "hand")):
        return f"arm_{side}_{index}"
    return f"part_{name}"


def _side_of(name: str) -> str:
    if "_R_" in name or name.endswith("_R"):
        return "R"
    if "_L_" in name or name.endswith("_L"):
        return "L"
    return "N"


# ----------------------------------------------------------------------
# API principal
# ----------------------------------------------------------------------
def build_character(spec: CharacterSpec) -> tuple[PixelDocument, CharacterRenderer]:
    """Genera el sprite completo (documento + renderizador reutilizable)."""
    renderer = CharacterRenderer(spec)
    doc = renderer.build_document()
    return doc, renderer


def spec_from_ai(data: dict, *, defaults: dict | None = None) -> CharacterSpec:
    """Convierte la especificacion normalizada de la IA en ``CharacterSpec``."""
    d = dict(defaults or {})
    d.update(data)
    species_id = str(d.get("species_id", "human"))
    # Si la IA no detalla las extremidades, se heredan del perfil anatomico:
    # un ave no debe recibir dos brazos humanos por defecto.
    profile = species_lib.get(species_id)
    limbs = d.get("limbs") or {}
    spec = CharacterSpec(
        species_id=species_id,
        body_type=str(d.get("body_type", "balanced")),
        style=str(d.get("style", "pixel")),
        perspective=str(d.get("perspective", "three_quarter")),
        expression=str(d.get("expression", "neutral")),
        description=str(d.get("description", "")),
        palette_name=str(d.get("palette_name", "auto")),
        hue=float(d.get("hue", 0.08)),
        prop_head=float(d.get("proportions", {}).get("head", 1.0)),
        prop_torso=float(d.get("proportions", {}).get("torso", 1.0)),
        prop_legs=float(d.get("proportions", {}).get("legs", 1.0)),
        prop_arms=float(d.get("proportions", {}).get("arms", 1.0)),
        prop_build=float(d.get("proportions", {}).get("build", 1.0)),
        muscle=float(d.get("proportions", {}).get("muscle", 0.5)),
        head_shape=str(d.get("head", {}).get("shape", "round")),
        head_size=float(d.get("head", {}).get("size", 1.0)),
        ears=str(d.get("head", {}).get("ears", "none")),
        snout=str(d.get("head", {}).get("snout", "none")),
        horns=str(d.get("head", {}).get("horns", "none")),
        eye_count=int(d.get("eyes", {}).get("count", 2)),
        eye_style=str(d.get("eyes", {}).get("style", "round")),
        eye_color=str(d.get("eyes", {}).get("color", "")),
        mouth_style=str(d.get("mouth", {}).get("style", "line")),
        fur=bool(d.get("fur", {}).get("enabled", False)),
        fur_pattern=str(d.get("fur", {}).get("pattern", "plain")),
        scales=bool(d.get("scales", {}).get("enabled", False)),
        scale_pattern=str(d.get("scales", {}).get("pattern", "plain")),
        clothing=str(d.get("clothing", {}).get("type", "none")),
        clothing_colors=str(d.get("clothing", {}).get("colors", "")),
        helmet=bool(d.get("clothing", {}).get("helmet", False)),
        cape=bool(d.get("clothing", {}).get("cape", False)),
        accessories=[str(a) for a in (d.get("accessories") or [])][:6],
        traits=[str(t) for t in (d.get("traits") or [])][:12],
        legs=int(limbs.get("legs", profile.leg_pairs * 2)),
        arms=int(limbs.get("arms", profile.arm_pairs * 2)),
        wings=int(limbs.get("wings", profile.wings)),
        tail=int(limbs.get("tail", profile.tail_segments)),
        height_px=int(d.get("height_px", 48)),
        resolution=int(d.get("resolution", 64)),
        seed=int(d.get("seed", 0)),
    )
    # Orejas y hocico son anatomia de la especie: si la ficha no los detalla,
    # se heredan del perfil en vez de dejar un animal sin orejas ni morro.
    if spec.ears in ("none", "") and profile.ears not in ("none", ""):
        spec.ears = profile.ears
    if spec.snout in ("none", "") and profile.snout > 0.03:
        spec.snout = "short" if profile.snout < 0.09 else "long"
    return spec
