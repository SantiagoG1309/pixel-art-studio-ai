"""Generacion de animaciones a partir de un esqueleto real.

Cada fotograma es una **pose real** del esqueleto (angulos absolutos + offset
de raiz) rasterizada por el mismo motor que el personaje estatico. No hay
interpolacion de imagenes: se redibuja, asi que no aparecen artefactos y cada
fotograma se puede editar por separado.

Las poses se calculan con reglas biomecanicas segun el arquetipo (bipedo,
cuadrupedo, serpentiforme, artropodo, acuatico), de modo que un insecto no se
anima como un humano.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..anatomy.skeleton import Skeleton, _wrap
from ..core.document import Layer, PixelDocument
from ..core.image import composite, new_image
from ..gfx.character import CharacterRenderer, CharacterSpec
from .plans import AnimationPlan, build_plan

Pose = dict[str, Any]


@dataclass
class Animation:
    """Animacion generada: plan + poses + capas por fotograma."""

    plan: AnimationPlan
    width: int
    height: int
    poses: list[dict[str, Any]] = field(default_factory=list)
    layers: list[list[Layer]] = field(default_factory=list)
    palette: Any = None
    skeleton: Skeleton | None = None
    renderer: CharacterRenderer | None = None
    _cache: list[np.ndarray] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.layers)

    @property
    def fps(self) -> int:
        return self.plan.fps

    def frame(self, index: int) -> np.ndarray:
        if 0 <= index < len(self._cache):
            return self._cache[index]
        img = composite([(layer.pixels, layer.opacity) for layer in self.layers[index]])
        while len(self._cache) < index:
            self._cache.append(img)
        self._cache.append(img)
        return img

    def frames(self) -> list[np.ndarray]:
        return [self.frame(i) for i in range(len(self.layers))]

    def documents(self) -> list[PixelDocument]:
        docs = []
        for i, layers in enumerate(self.layers):
            doc = PixelDocument(
                self.width,
                self.height,
                name=f"{self.plan.action} {i + 1}",
                palette=self.palette,
            )
            doc.layers = [layer.clone() for layer in layers]
            doc.active = len(doc.layers) - 1
            doc.metadata = {
                "animation": self.plan.to_dict(),
                "frame": i,
                "angles": self.poses[i].get("angles", {})
                if i < len(self.poses)
                else {},
            }
            docs.append(doc)
        return docs

    def sprite_sheet(self, cols: int | None = None) -> np.ndarray:
        from ..core.image import montage

        return montage(self.frames(), cols=cols or len(self.layers), bg=(0, 0, 0, 0))

    def to_meta(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "frames": len(self.layers),
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "loop": self.plan.loop,
        }


# ----------------------------------------------------------------------
# Utilidades de pose
# ----------------------------------------------------------------------
def _angles_of(sk: Skeleton) -> dict[str, float]:
    return {n: b.rest_angle for n, b in sk.bones.items()}


def _names(sk: Skeleton, *prefixes: str) -> list[str]:
    return [n for n in sk.bones if n.startswith(prefixes)]


def _apply(angles: dict[str, float], names: list[str], delta: float) -> None:
    for name in names:
        if name in angles:
            angles[name] = angles[name] + delta


def _set(angles: dict[str, float], name: str, value: float) -> None:
    if name in angles:
        angles[name] = value


def _add(angles: dict[str, float], name: str, delta: float) -> None:
    if name in angles:
        angles[name] += delta


def _rotate_all(angles: dict[str, float], delta: float) -> dict[str, float]:
    return {n: a + delta for n, a in angles.items()}


def _pose(
    angles: dict[str, float],
    root: tuple[float, float] = (0.0, 0.0),
    squash: float = 0.0,
) -> Pose:
    return {"angles": angles, "root": root, "squash": squash}


def _legs(sk: Skeleton, side: str) -> dict[str, str]:
    """Devuelve los nombres de la cadena de una pierna (por rol)."""
    out = {}
    for name in sk.bones:
        if f"_{side}" not in name:
            continue
        role = sk.bones[name].role
        if role in ("thigh", "shin", "foot", "paw", "hoof", "leg"):
            out.setdefault(role, name)
    return out


def _arms(sk: Skeleton, side: str) -> dict[str, str]:
    out = {}
    for name in sk.bones:
        if f"_{side}" not in name:
            continue
        role = sk.bones[name].role
        if role in ("upper_arm", "forearm", "hand"):
            out.setdefault(role, name)
    return out


def _angle(sk: Skeleton, name: str) -> float:
    bone = sk.bones.get(name)
    return bone.rest_angle if bone else 0.0


# ----------------------------------------------------------------------
# Poses por arquetipo
# ----------------------------------------------------------------------
def _biped_locomotion(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    stride = float(sk.meta.get("stride", 1.0) or 1.0)
    run = plan.action == "run"
    A = (34 if run else 24) * amp * max(0.6, min(1.6, stride))
    bob = (0.012 if run else 0.007) * amp
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        for side, sign in (("L", 1.0), ("R", -1.0)):
            s = math.sin(ph + (0 if sign > 0 else math.pi))
            thigh = 90 + A * s
            shin = (
                thigh
                + 14
                + 34 * max(0.0, math.sin(ph + (0 if sign > 0 else math.pi) + 1.15))
            )
            foot = 6 + 18 * max(0.0, -s)
            legs = _legs(sk, side)
            if "thigh" in legs:
                _set(angles, legs["thigh"], thigh)
                _set(angles, legs["shin"], shin)
                _set(
                    angles,
                    legs.get("foot") or legs.get("paw") or legs.get("hoof", ""),
                    foot,
                )
            arms = _arms(sk, side)
            swing = -22 * amp * s
            if run:
                swing *= 1.5
            if "upper_arm" in arms:
                _set(angles, arms["upper_arm"], 96 + swing)
                _set(angles, arms["forearm"], 96 + swing - (48 if run else 32))
        _add(
            angles, "spine", (3 if run else 1.6) * math.sin(ph * 2) - (7 if run else 0)
        )
        _add(angles, "neck", -2 * math.sin(ph * 2))
        _add(angles, "head", 2.5 * math.sin(ph * 2 + 0.4))
        for name in _names(sk, "tail_"):
            _add(angles, name, 5 * math.sin(ph - 0.6))
        root = (0.0, -abs(bob * math.sin(2 * ph)))
        out.append(_pose(angles, root))
    return out


def _quadruped_locomotion(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    run = plan.action == "run"
    A = (28 if run else 19) * amp
    bob = (0.010 if run else 0.006) * amp
    # Trote: diagonales opuestas. Par 0 = trasero, par 1 = delantero.
    phases = {
        ("L", "0"): 0.0,
        ("R", "1"): 0.0,
        ("R", "0"): math.pi,
        ("L", "1"): math.pi,
    }
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        for (side, idx), off in phases.items():
            s = math.sin(ph + off)
            legs = _legs_of(sk, side, idx)
            if not legs:
                continue
            base = legs.get("thigh") or legs.get("upper_arm")
            if base:
                _set(angles, base, _angle(sk, base) + A * s)
            shin = legs.get("shin") or legs.get("forearm")
            if shin:
                _set(
                    angles,
                    shin,
                    _angle(sk, shin) + 12 + 20 * max(0.0, math.sin(ph + off + 1.1)),
                )
            tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
            if tip:
                _set(angles, tip, _angle(sk, tip) + 10 * max(0.0, -s))
        _add(angles, "spine", 2.2 * math.sin(ph * 2) - (5 if run else 0))
        _add(angles, "neck", 3 * math.sin(ph * 2 + 0.6))
        _add(angles, "head", -2 * math.sin(ph * 2 + 0.6))
        for name in _names(sk, "tail_"):
            _add(angles, name, 7 * math.sin(ph - 0.5))
        out.append(_pose(angles, (0.0, -abs(bob * math.sin(2 * ph)))))
    return out


def _legs_of(sk: Skeleton, side: str, index: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in sk.bones:
        if f"_{side}_{index}" not in name:
            continue
        role = sk.bones[name].role
        if role in (
            "thigh",
            "shin",
            "foot",
            "paw",
            "hoof",
            "leg",
            "upper_arm",
            "forearm",
        ):
            out.setdefault(role, name)
    return out


def _serpent_locomotion(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    chain = _names(sk, "body_")
    chain.sort(key=lambda s: int(s.split("_")[1]))
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        for k, name in enumerate(chain):
            _add(angles, name, 13 * amp * math.sin(ph - k * 0.62))
        _add(angles, "neck", -6 * math.sin(ph - 0.4))
        _add(angles, "head", 4 * math.sin(ph - 0.2))
        out.append(_pose(angles, (0.008 * math.sin(ph), 0.0)))
    return out


def _insect_locomotion(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        for pair in range(6):
            for side in ("L", "R"):
                legs = _legs_of(sk, side, str(pair))
                base = legs.get("thigh") or legs.get("leg")
                if not base:
                    continue
                # Marcha en tripode: pares alternos desfasados.
                off = 0.0 if (pair + (0 if side == "L" else 1)) % 2 == 0 else math.pi
                s = math.sin(ph + off)
                _set(angles, base, _angle(sk, base) + 16 * amp * s)
                shin = legs.get("shin")
                if shin:
                    _set(
                        angles,
                        shin,
                        _angle(sk, shin) + 12 * max(0.0, math.sin(ph + off + 1.0)),
                    )
                foot = legs.get("foot")
                if foot:
                    _set(angles, foot, _angle(sk, foot) + 10 * max(0.0, -s))
        _add(angles, "thorax", 1.5 * math.sin(ph * 2))
        for name in _names(sk, "antenna_"):
            _add(angles, name, 6 * math.sin(ph * 2 + 0.7))
        out.append(
            _pose(angles, (0.004 * math.sin(ph), -0.004 * abs(math.sin(ph * 2))))
        )
    return out


def _aquatic_locomotion(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    chain = _names(sk, "tail_")
    chain.sort(key=lambda s: int(s.split("_")[1]))
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        _add(angles, "spine", 5 * math.sin(ph))
        for k, name in enumerate(chain):
            _add(angles, name, 15 * amp * math.sin(ph - k * 0.55))
        for side, sign in (("L", 1), ("R", -1)):
            name = f"fin_{side}"
            _add(angles, name, 12 * sign * math.sin(ph + 0.8))
        _add(angles, "fluke", 14 * math.sin(ph - 1.4))
        _add(angles, "neck", -4 * math.sin(ph))
        out.append(_pose(angles, (0.01 * math.sin(ph), 0.006 * math.cos(ph))))
    return out


def _fly_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    up_wings = _names(sk, "wing_")
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        flap = 38 * amp * math.sin(ph)
        for name in up_wings:
            side = 1 if "_L" in name else -1
            _add(angles, name, side * flap)
        _add(angles, "spine", 2 * math.sin(ph + 1.2))
        # piernas recogidas
        for side in ("L", "R"):
            legs = _legs(sk, side)
            if "thigh" in legs:
                _set(angles, legs["thigh"], 78 + 8 * math.sin(ph))
                if "shin" in legs:
                    _set(angles, legs["shin"], 118)
                tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
                if tip:
                    _set(angles, tip, 28)
        root = (0.0, -0.02 * amp - 0.008 * math.sin(ph))
        out.append(_pose(angles, root))
    return out


def _jump_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    """Crouch -> impulso -> vuelo -> caida -> aterrizaje (poses clave)."""
    amp = plan.amplitude

    def crouch(amount: float, arm: float) -> Pose:
        angles = _angles_of(sk)
        for side in ("L", "R"):
            legs = _legs(sk, side)
            if "thigh" in legs:
                _set(angles, legs["thigh"], 90 - 6 * amount)
                _set(angles, legs["shin"], 90 + 78 * amount)
                tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
                if tip:
                    _set(angles, tip, 10 + 22 * amount)
            arms = _arms(sk, side)
            if "upper_arm" in arms:
                _set(angles, arms["upper_arm"], 96 + arm)
                _set(angles, arms["forearm"], 70 + arm * 0.6)
        _add(angles, "spine", 8 * amount)
        return _pose(angles, (0.0, 0.028 * amount * amp))

    keys: list[Pose] = []
    keys.append(crouch(0.15, 6))  # 0 preparacion
    keys.append(crouch(1.0, 34))  # 1 anticipacion
    ext = _angles_of(sk)
    for side in ("L", "R"):
        legs = _legs(sk, side)
        if "thigh" in legs:
            _set(ext, legs["thigh"], 88)
            _set(ext, legs["shin"], 92)
            tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
            if tip:
                _set(ext, tip, 24)
        arms = _arms(sk, side)
        if "upper_arm" in arms:
            _set(ext, arms["upper_arm"], 42)
            _set(ext, arms["forearm"], 20)
    _add(ext, "spine", -6)
    keys.append(_pose(ext, (0.0, -0.02 * amp)))  # 2 impulso
    air = _angles_of(sk)
    for side in ("L", "R"):
        legs = _legs(sk, side)
        if "thigh" in legs:
            _set(air, legs["thigh"], 80)
            _set(air, legs["shin"], 126)
            tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
            if tip:
                _set(air, tip, 30)
        arms = _arms(sk, side)
        if "upper_arm" in arms:
            _set(air, arms["upper_arm"], 64)
            _set(air, arms["forearm"], 34)
    _add(air, "spine", 4)
    keys.append(_pose(air, (0.0, -0.15 * amp)))  # 3 apice
    drop = _angles_of(sk)
    for side in ("L", "R"):
        legs = _legs(sk, side)
        if "thigh" in legs:
            _set(drop, legs["thigh"], 96)
            _set(drop, legs["shin"], 100)
            tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
            if tip:
                _set(drop, tip, 14)
        arms = _arms(sk, side)
        if "upper_arm" in arms:
            _set(drop, arms["upper_arm"], 120)
            _set(drop, arms["forearm"], 92)
    keys.append(_pose(drop, (0.0, -0.07 * amp)))  # 4 caida
    keys.append(crouch(0.85, -10))  # 5 aterrizaje
    return _resample(keys, plan.frame_count)


def _attack_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    amp = plan.amplitude

    def build(upper: float, forearm: float, lean: float, root_x: float) -> Pose:
        angles = _angles_of(sk)
        arms = _arms(sk, "L")
        if "upper_arm" in arms:
            _set(angles, arms["upper_arm"], upper)
            _set(angles, arms["forearm"], forearm)
        other = _arms(sk, "R")
        if "upper_arm" in other:
            _set(angles, other["upper_arm"], 80)
            _set(angles, other["forearm"], 52)
        _add(angles, "spine", lean)
        _add(angles, "neck", lean * 0.4)
        legs = _legs(sk, "L")
        if "thigh" in legs:
            _set(angles, legs["thigh"], 84)
            _set(angles, legs["shin"], 96)
            tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
            if tip:
                _set(angles, tip, 6)
        return _pose(angles, (root_x * amp, 0.0))

    keys = [
        build(96, 70, 0, 0.0),
        build(150, 130, -6, -0.006),  # anticipacion (brazo atras)
        build(60, 30, 10, 0.012),  # golpe
        build(28, 8, 14, 0.020),  # extension
        build(78, 52, 6, 0.008),  # recuperacion
        build(96, 70, 0, 0.0),
    ]
    return _resample(keys, plan.frame_count)


def _hurt_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    amp = plan.amplitude

    def build(rot: float, root_x: float, arms_up: float) -> Pose:
        angles = _rotate_all(_angles_of(sk), rot)
        for side in ("L", "R"):
            arms = _arms(sk, side)
            if "upper_arm" in arms:
                _set(angles, arms["upper_arm"], 96 - arms_up)
                _set(angles, arms["forearm"], 64 - arms_up * 0.5)
        return _pose(angles, (root_x * amp, 0.0))

    keys = [
        build(0, 0.0, 0),
        build(-10, -0.020, 26),
        build(-4, -0.008, 12),
        build(0, 0.0, 0),
        build(0, 0.0, 0),
        build(0, 0.0, 0),
    ]
    return _resample(keys, plan.frame_count)


def _death_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    amp = plan.amplitude

    def build(rot: float, drop: float, bend: float) -> Pose:
        angles = _rotate_all(_angles_of(sk), rot)
        for side in ("L", "R"):
            legs = _legs(sk, side)
            if "thigh" in legs:
                _set(angles, legs["thigh"], 90 + bend * 0.4)
                _set(angles, legs["shin"], 90 + bend)
            arms = _arms(sk, side)
            if "upper_arm" in arms:
                _set(angles, arms["upper_arm"], 100 + bend * 0.5)
        return _pose(angles, (0.0, drop * amp))

    keys = [
        build(0, 0.0, 0),
        build(-6, 0.02, 40),
        build(-24, 0.09, 80),
        build(-52, 0.20, 100),
        build(-78, 0.32, 104),
        build(-88, 0.38, 100),
    ]
    return _resample(keys, plan.frame_count)


def _idle_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    amp = plan.amplitude
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        _add(angles, "spine", 1.8 * math.sin(ph) * amp)
        _add(angles, "neck", -1.2 * math.sin(ph + 0.3))
        _add(angles, "head", 1.8 * math.sin(ph + 0.6))
        for side in ("L", "R"):
            arms = _arms(sk, side)
            if "upper_arm" in arms:
                _add(angles, arms["upper_arm"], 2.5 * math.sin(ph + 0.9) * amp)
                _add(angles, arms["forearm"], 2 * math.sin(ph + 0.4))
            legs = _legs(sk, side)
            if "shin" in legs:
                _add(angles, legs["shin"], 0.8 * math.sin(ph))
        for name in _names(sk, "tail_"):
            _add(angles, name, 3.5 * math.sin(ph - 0.5))
        out.append(_pose(angles, (0.0, 0.002 * amp * math.sin(ph))))
    return out


def _fall_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    n = plan.frame_count
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        for side in ("L", "R"):
            legs = _legs(sk, side)
            if "thigh" in legs:
                _set(angles, legs["thigh"], 100 + 8 * math.sin(ph))
                _set(angles, legs["shin"], 118)
                tip = legs.get("foot") or legs.get("paw") or legs.get("hoof")
                if tip:
                    _set(angles, tip, 24)
            arms = _arms(sk, side)
            if "upper_arm" in arms:
                _set(angles, arms["upper_arm"], 36 + 6 * math.sin(ph))
                _set(angles, arms["forearm"], 12)
        _add(angles, "spine", 3 * math.sin(ph))
        out.append(_pose(angles, (0.0, -0.01)))
    return out


def _custom_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    """Movimiento generico basado en amplitud (el usuario lo retoca a mano)."""
    n = plan.frame_count
    amp = plan.amplitude
    out: list[Pose] = []
    for i in range(n):
        ph = 2 * math.pi * i / n
        angles = _angles_of(sk)
        _add(angles, "spine", 6 * amp * math.sin(ph))
        _add(angles, "neck", -3 * amp * math.sin(ph))
        for side in ("L", "R"):
            arms = _arms(sk, side)
            if "upper_arm" in arms:
                sign = 1 if side == "L" else -1
                _add(
                    angles,
                    arms["upper_arm"],
                    12 * amp * math.sin(ph + (0 if sign > 0 else math.pi)),
                )
            legs = _legs(sk, side)
            if "shin" in legs:
                _add(angles, legs["shin"], 8 * amp * max(0.0, math.sin(ph)))
        out.append(_pose(angles, (0.0, -0.008 * abs(math.sin(ph)) * amp)))
    return out


def _resample(keys: list[Pose], count: int) -> list[Pose]:
    """Remuestrea poses clave a ``count`` fotogramas (interpolacion angular)."""
    if count <= 0:
        return []
    if len(keys) == count:
        return keys
    if len(keys) == 1:
        return [keys[0] for _ in range(count)]
    out: list[Pose] = []
    for i in range(count):
        t = i / (count - 1) * (len(keys) - 1)
        i0 = int(math.floor(t))
        i1 = min(len(keys) - 1, i0 + 1)
        f = t - i0
        a, b = keys[i0], keys[i1]
        angles: dict[str, float] = {}
        for name in set(a["angles"]) | set(b["angles"]):
            va = a["angles"].get(name, b["angles"].get(name, 0.0))
            vb = b["angles"].get(name, a["angles"].get(name, 0.0))
            angles[name] = va + _wrap(vb - va) * f
        root = (
            a["root"][0] + (b["root"][0] - a["root"][0]) * f,
            a["root"][1] + (b["root"][1] - a["root"][1]) * f,
        )
        out.append(_pose(angles, root, a.get("squash", 0.0)))
    return out


DISPATCH: dict[str, Callable[[AnimationPlan, Skeleton], list[Pose]]] = {
    "walk": _biped_locomotion,
    "run": _biped_locomotion,
    "idle": _idle_poses,
    "jump": _jump_poses,
    "fall": _fall_poses,
    "attack": _attack_poses,
    "hurt": _hurt_poses,
    "death": _death_poses,
    "fly": _fly_poses,
    "swim": _aquatic_locomotion,
    "custom": _custom_poses,
}


def build_poses(plan: AnimationPlan, sk: Skeleton) -> list[Pose]:
    """Elige la estrategia segun accion + arquetipo de la especie."""
    archetype = str(sk.meta.get("archetype", "biped"))
    action = plan.action

    if action == "fly":
        if any(n.startswith("wing_") for n in sk.bones):
            return _fly_poses(plan, sk)
        action = "run" if archetype in ("biped", "quadruped") else "custom"

    if action == "swim":
        if archetype == "aquatic":
            return _aquatic_locomotion(plan, sk)
        if archetype == "serpent":
            return _serpent_locomotion(plan, sk)
        return (
            _biped_locomotion(plan, sk)
            if archetype in ("biped", "avian")
            else _quadruped_locomotion(plan, sk)
        )

    if action in ("walk", "run"):
        if archetype == "quadruped":
            return _quadruped_locomotion(plan, sk)
        if archetype == "serpent":
            return _serpent_locomotion(plan, sk)
        if archetype == "insectoid":
            return _insect_locomotion(plan, sk)
        if archetype == "aquatic":
            return _aquatic_locomotion(plan, sk)
        return _biped_locomotion(plan, sk)

    handler = DISPATCH.get(action, _custom_poses)
    return handler(plan, sk)


# ----------------------------------------------------------------------
# Generacion completa
# ----------------------------------------------------------------------
def generate_animation(
    spec: CharacterSpec,
    plan: AnimationPlan | dict[str, Any] | None = None,
    *,
    renderer: CharacterRenderer | None = None,
    canvas: tuple[int, int] | None = None,
    pixel_height: int | None = None,
    ground: int | None = None,
) -> Animation:
    """Genera la animacion completa (poses + capas + documento por fotograma)."""
    if isinstance(plan, dict):
        plan = AnimationPlan.from_dict(plan)
    if plan is None:
        plan = build_plan(action="idle", species_id=spec.species_id)
    renderer = renderer or CharacterRenderer(spec)
    sk = renderer.skeleton
    sk.meta.setdefault("stride", renderer.profile.stride)

    size = canvas or (spec.resolution, spec.resolution)
    poses = build_poses(plan, sk)
    plan.frame_count = len(poses)

    tf = renderer.base_transform(size, pixel_height, ground)
    layers_per_frame: list[list[Layer]] = []
    order = (
        ("contorno", "contorno"),
        ("cuerpo", "cuerpo"),
        ("ropa", "ropa"),
        ("detalles", "detalles"),
        ("accesorios", "accesorios"),
    )
    for pose in poses:
        layers = renderer.render(
            pose["angles"],
            root_offset=pose.get("root", (0.0, 0.0)),
            canvas=size,
            pixel_height=pixel_height,
            transform=tf,
        )
        frame_layers: list[Layer] = []
        for key, title in order:
            pixels = layers[key]
            if key != "cuerpo" and not np.any(pixels[..., 3]):
                continue
            frame_layers.append(Layer(title, pixels))
        if not frame_layers:
            frame_layers.append(Layer("frame", new_image(*size)))
        layers_per_frame.append(frame_layers)

    anim = Animation(
        plan=plan,
        width=size[0],
        height=size[1],
        poses=poses,
        layers=layers_per_frame,
        palette=renderer.palette,
        skeleton=sk,
        renderer=renderer,
    )
    anim._cache = [anim.frame(i) for i in range(len(anim.layers))]
    return anim


def keyframes_custom(
    spec: CharacterSpec,
    keys: list[dict[str, Any]],
    *,
    frame_count: int = 6,
    fps: int = 10,
    loop: bool = True,
    name: str = "custom",
) -> Animation:
    """Animacion a partir de poses clave dadas por el usuario (editor)."""
    plan = build_plan(
        action="custom",
        species_id=spec.species_id,
        frame_count=frame_count,
        fps=fps,
        loop=loop,
        custom_notes=name,
    )
    renderer = CharacterRenderer(spec)
    tf = renderer.base_transform()
    normalized: list[Pose] = []
    for entry in keys:
        angles = _angles_of(renderer.skeleton)
        angles.update({k: float(v) for k, v in (entry.get("angles") or {}).items()})
        normalized.append(_pose(angles, tuple(entry.get("root", (0.0, 0.0)))))
    poses = _resample(normalized, frame_count)
    layers_per_frame: list[list[Layer]] = []
    for pose in poses:
        rendered = renderer.render(
            pose["angles"], root_offset=pose["root"], transform=tf
        )
        layers_per_frame.append(
            [
                Layer(title, rendered[key])
                for key, title in (
                    ("contorno", "contorno"),
                    ("cuerpo", "cuerpo"),
                    ("ropa", "ropa"),
                    ("detalles", "detalles"),
                    ("accesorios", "accesorios"),
                )
                if key == "cuerpo" or np.any(rendered[key][..., 3])
            ]
        )
    anim = Animation(
        plan=plan,
        width=spec.resolution,
        height=spec.resolution,
        poses=poses,
        layers=layers_per_frame,
        palette=renderer.palette,
        skeleton=renderer.skeleton,
        renderer=renderer,
    )
    anim._cache = [anim.frame(i) for i in range(len(anim.layers))]
    return anim
