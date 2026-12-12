"""Esqueletos 2D, cinematica directa e IK de dos huesos.

Convenciones
------------
* Espacio unitario: x crece a la derecha, y hacia abajo (0 = arriba).
* Todos los personajes miran a la derecha (+x).
* Un angulo de 0 grados apunta a +x; 90 grados apunta hacia abajo.
* Cada hueso declara si se ancla a la *cabeza* o a la *cola* de su padre
  (``attach``). Esto es lo que permite que las patas cuelguen de la cadera
  y los brazos de los hombros sin trucos de offsets.
* ``width`` es un **radio** en el extremo proximal; ``taper`` da el radio
  distal. El rasterizador dibuja capsulas con ese radio en pixeles.

El esqueleto es la referencia anatomica: el rasterizador lo usa para dibujar
volumenes, y el validador para comprobar apoyos y centro de gravedad. Nunca se
deforma una imagen: se redibuja desde el esqueleto.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

Vec = tuple[float, float]


@dataclass
class Bone:
    name: str
    parent: str | None
    length: float
    rest_angle: float  # grados, absoluto en reposo
    width: float  # radio proximal en unidades
    role: str = "body"
    depth: int = 1  # 0 = detras, 1 = cuerpo, 2 = delante
    taper: float = 0.72
    visible: bool = True
    offset: Vec = (0.0, 0.0)  # desplazamiento respecto al punto de anclaje
    attach: str = "tail"  # "tail" | "head"

    def clone(self, **kw) -> "Bone":
        return replace(self, **kw)


@dataclass
class Segment:
    """Hueso ya resuelto a coordenadas."""

    name: str
    head: Vec
    tail: Vec
    w0: float
    w1: float
    role: str
    depth: int
    angle: float
    length: float

    @property
    def mid(self) -> Vec:
        return ((self.head[0] + self.tail[0]) / 2, (self.head[1] + self.tail[1]) / 2)


# Limites articulares por rol (grados relativos al padre).
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "thigh": (-70, 70),
    "shin": (-12, 130),
    "foot": (-45, 60),
    "paw": (-45, 60),
    "hoof": (-40, 55),
    "upper_arm": (-110, 110),
    "forearm": (-150, 25),
    "hand": (-40, 40),
    "neck": (-60, 60),
    "head": (-50, 50),
    "tail": (-70, 70),
    "wing": (-80, 80),
    "abdomen": (-35, 35),
    "antenna": (-60, 60),
    "leg": (-80, 80),
}


class Skeleton:
    """Jerarquia de huesos resoluble a posiciones 2D."""

    def __init__(self, name: str = "skeleton", root: Vec = (0.5, 0.5)) -> None:
        self.name = name
        self.root = root
        self.bones: dict[str, Bone] = {}
        self.meta: dict[str, object] = {}

    # ------------------------------------------------------------------
    def add(
        self,
        name: str,
        parent: str | None,
        length: float,
        angle: float,
        width: float,
        *,
        role: str = "body",
        depth: int = 1,
        taper: float = 0.72,
        offset: Vec = (0.0, 0.0),
        attach: str = "tail",
        visible: bool = True,
    ) -> Bone:
        bone = Bone(
            name,
            parent,
            length,
            angle,
            width,
            role,
            depth,
            taper,
            visible,
            offset,
            attach,
        )
        self.bones[name] = bone
        return bone

    def angle_of(self, name: str) -> float:
        return self.bones[name].rest_angle

    # ------------------------------------------------------------------
    def solve(
        self,
        angles: dict[str, float] | None = None,
        *,
        root: Vec | None = None,
        scale: float = 1.0,
    ) -> dict[str, Segment]:
        """Resuelve el esqueleto con angulos absolutos (grados)."""
        angles = angles or {}
        rx, ry = root if root is not None else self.root
        out: dict[str, Segment] = {}
        for name, bone in self.bones.items():
            parent = out.get(bone.parent) if bone.parent else None
            if parent is not None:
                anchor = parent.tail if bone.attach == "tail" else parent.head
                hx = anchor[0] + bone.offset[0]
                hy = anchor[1] + bone.offset[1]
            else:
                hx = rx + bone.offset[0]
                hy = ry + bone.offset[1]
            angle = angles.get(name, bone.rest_angle)
            rad = math.radians(angle)
            length = bone.length * scale
            tx = hx + math.cos(rad) * length
            ty = hy + math.sin(rad) * length
            out[name] = Segment(
                name,
                (hx, hy),
                (tx, ty),
                bone.width * scale,
                bone.width * scale * bone.taper,
                bone.role,
                bone.depth,
                angle,
                length,
            )
        return out

    def rest_angles(self) -> dict[str, float]:
        return {n: b.rest_angle for n, b in self.bones.items()}

    def names(self) -> list[str]:
        return list(self.bones)

    def by_role(self, *roles: str) -> list[str]:
        return [n for n, b in self.bones.items() if b.role in roles]

    def children(self, name: str) -> list[str]:
        return [n for n, b in self.bones.items() if b.parent == name]

    def subtree(self, name: str) -> list[str]:
        out = [name]
        for child in self.children(name):
            out.extend(self.subtree(child))
        return out

    # ------------------------------------------------------------------
    def rest_bounds(self) -> tuple[float, float, float, float]:
        pose = self.solve()
        xs: list[float] = []
        ys: list[float] = []
        for seg in pose.values():
            xs.extend((seg.head[0], seg.tail[0]))
            ys.extend((seg.head[1], seg.tail[1]))
        if not xs:
            return (0.0, 0.0, 1.0, 1.0)
        return min(xs), min(ys), max(xs), max(ys)

    def normalize(
        self,
        target_height: float = 0.94,
        target_width: float = 0.94,
        top: float = 0.03,
    ) -> "Skeleton":
        """Escala y traslada el esqueleto para encajar en el lienzo unitario.

        Se ajusta a **ambos** ejes: una serpiente es muy ancha y baja, y no debe
        salirse del lienzo solo por medir su altura.
        """
        x0, y0, x1, y1 = self.rest_bounds()
        height = max(y1 - y0, 1e-6)
        width = max(x1 - x0, 1e-6)
        scale = min(target_height / height, target_width / width)
        cx = (x0 + x1) / 2
        for bone in self.bones.values():
            bone.length *= scale
            bone.width *= scale
            bone.offset = (bone.offset[0] * scale, bone.offset[1] * scale)
        self.root = (
            0.5 + (self.root[0] - cx) * scale,
            top + (self.root[1] - y0) * scale,
        )
        return self

    def copy(self) -> "Skeleton":
        sk = Skeleton(self.name, self.root)
        sk.bones = {n: b.clone() for n, b in self.bones.items()}
        sk.meta = dict(self.meta)
        return sk

    # ------------------------------------------------------------------
    def support_names(self) -> list[str]:
        return [
            n
            for n, b in self.bones.items()
            if b.role in ("foot", "paw", "hoof", "leg_tip", "fluke", "fin")
        ]

    def support_points(self, pose: dict[str, Segment]) -> list[Vec]:
        pts = []
        for name in self.support_names():
            seg = pose.get(name)
            if seg is not None:
                pts.append(seg.tail)
        return pts

    def center_of_mass(
        self, pose: dict[str, Segment], weights: dict[str, float] | None = None
    ) -> Vec:
        default = {
            "torso": 3.0,
            "chest": 2.0,
            "abdomen": 2.0,
            "head": 1.4,
            "neck": 0.4,
            "thigh": 1.0,
            "shin": 0.6,
            "foot": 0.2,
            "paw": 0.2,
            "hoof": 0.25,
            "upper_arm": 0.7,
            "forearm": 0.45,
            "hand": 0.15,
            "tail": 0.35,
            "wing": 0.5,
            "leg": 0.7,
            "fin": 0.3,
            "antenna": 0.05,
        }
        weights = weights or default
        sx = sy = sw = 0.0
        for seg in pose.values():
            w = weights.get(seg.role, 0.3)
            mx, my = seg.mid
            sx += mx * w
            sy += my * w
            sw += w
        if sw <= 0:
            return (0.5, 0.5)
        return (sx / sw, sy / sw)

    def joint_violations(
        self, angles: dict[str, float], tolerance: float = 12.0
    ) -> list[str]:
        issues: list[str] = []
        for name, bone in self.bones.items():
            limits = JOINT_LIMITS.get(bone.role)
            if limits is None:
                continue
            parent = self.bones.get(bone.parent) if bone.parent else None
            parent_now = angles.get(
                bone.parent, parent.rest_angle if parent is not None else 0.0
            )
            parent_rest = parent.rest_angle if parent is not None else 0.0
            rel_now = _wrap(angles.get(name, bone.rest_angle) - parent_now)
            rel_rest = _wrap(bone.rest_angle - parent_rest)
            deviation = _wrap(rel_now - rel_rest)
            lo, hi = limits
            if deviation < lo - tolerance or deviation > hi + tolerance:
                issues.append(
                    f"articulacion '{name}' se desvia {deviation:.0f} grados "
                    f"del reposo (limite {lo}..{hi})"
                )
        return issues

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "root": list(self.root),
            "bones": [
                {
                    "name": b.name,
                    "parent": b.parent,
                    "length": round(b.length, 5),
                    "rest_angle": round(b.rest_angle, 3),
                    "width": round(b.width, 5),
                    "role": b.role,
                    "depth": b.depth,
                    "taper": round(b.taper, 3),
                    "offset": [round(v, 5) for v in b.offset],
                    "attach": b.attach,
                }
                for b in self.bones.values()
            ],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Skeleton":
        sk = cls(data.get("name", "skeleton"), tuple(data.get("root", (0.5, 0.5))))
        for entry in data.get("bones", []):
            sk.add(
                entry["name"],
                entry.get("parent"),
                float(entry["length"]),
                float(entry["rest_angle"]),
                float(entry["width"]),
                role=entry.get("role", "body"),
                depth=int(entry.get("depth", 1)),
                taper=float(entry.get("taper", 0.72)),
                offset=tuple(entry.get("offset", (0.0, 0.0))),
                attach=entry.get("attach", "tail"),
            )
        sk.meta = dict(data.get("meta", {}))
        return sk


def _wrap(angle: float) -> float:
    while angle > 180:
        angle -= 360
    while angle < -180:
        angle += 360
    return angle


# ----------------------------------------------------------------------
# Construccion por arquetipo
# ----------------------------------------------------------------------
def build_skeleton(
    species,
    *,
    leg_pairs: int | None = None,
    arm_pairs: int | None = None,
    wings: int | None = None,
    tail_segments: int | None = None,
    build: float = 1.0,
    normalize: bool = True,
) -> Skeleton:
    """Construye el esqueleto coherente con el arquetipo de la especie."""
    from .species import SpeciesProfile, get as get_species

    profile = species if isinstance(species, SpeciesProfile) else get_species(species)
    legs = profile.leg_pairs if leg_pairs is None else max(0, leg_pairs)
    arms = profile.arm_pairs if arm_pairs is None else max(0, arm_pairs)
    wing_count = profile.wings if wings is None else max(0, wings)
    tail_seg = profile.tail_segments if tail_segments is None else max(0, tail_segments)

    arch = profile.archetype
    if arch == "quadruped":
        sk = _build_quadruped(profile, legs, tail_seg, build)
    elif arch == "avian":
        sk = _build_avian(profile, wing_count, tail_seg, build)
    elif arch == "serpent":
        sk = _build_serpent(profile, build)
    elif arch == "insectoid":
        sk = _build_insectoid(profile, legs, wing_count, build)
    elif arch == "aquatic":
        sk = _build_aquatic(profile, tail_seg, build)
    elif arch == "hybrid":
        sk = _build_hybrid(profile, legs, arms, wing_count, tail_seg, build)
    elif arch == "custom":
        sk = _build_custom(profile, legs, arms, wing_count, tail_seg, build)
    else:
        sk = _build_biped(profile, arms, wing_count, tail_seg, build)

    sk.meta.update(
        {
            "species": profile.id,
            "archetype": profile.archetype,
            "supports": profile.supports,
            "locomotion": list(profile.locomotion),
        }
    )
    if normalize:
        sk.normalize()
    return sk


# -- bipedos -------------------------------------------------------------
def _build_biped(p, arms: int, wings: int, tail_seg: int, build: float) -> Skeleton:
    hip_y = 1.0 - p.leg
    sk = Skeleton(p.id, (0.5, hip_y))
    w = p.torso_w * build * 0.50
    sk.add("spine", None, p.torso, -90 + p.lean, w, role="torso", depth=1, taper=0.88)
    sk.add(
        "neck",
        "spine",
        p.neck + p.head * 0.12,
        -90,
        w * 0.40,
        role="neck",
        depth=1,
        taper=0.9,
    )
    sk.add(
        "head", "neck", p.head * 0.9, -90, w * 0.72, role="head", depth=1, taper=0.95
    )

    leg = p.leg
    thigh, shin, foot = leg * 0.50, leg * 0.36, leg * 0.14
    for side, dx, depth in (("L", 0.058, 2), ("R", -0.062, 0)):
        sk.add(
            f"thigh_{side}",
            "spine",
            thigh,
            90,
            w * 0.34,
            role="thigh",
            depth=depth,
            taper=0.8,
            offset=(dx, 0.0),
            attach="head",
        )
        sk.add(
            f"shin_{side}",
            f"thigh_{side}",
            shin,
            90,
            w * 0.28,
            role="shin",
            depth=depth,
            taper=0.78,
        )
        sk.add(
            f"foot_{side}",
            f"shin_{side}",
            foot,
            0,
            w * 0.30,
            role="foot",
            depth=depth,
            taper=0.9,
        )
    for i in range(max(0, arms)):
        for side, sx, depth in (
            ("L", 0.132 + i * 0.012, 2),
            ("R", -0.136 - i * 0.012, 0),
        ):
            upper, fore, hand = p.arm * 0.52, p.arm * 0.36, p.arm * 0.12
            sk.add(
                f"upper_arm_{side}_{i}",
                "spine",
                upper,
                96,
                w * 0.26,
                role="upper_arm",
                depth=depth,
                taper=0.85,
                offset=(sx, 0.0),
            )
            sk.add(
                f"forearm_{side}_{i}",
                f"upper_arm_{side}_{i}",
                fore,
                92,
                w * 0.22,
                role="forearm",
                depth=depth,
                taper=0.85,
            )
            sk.add(
                f"hand_{side}_{i}",
                f"forearm_{side}_{i}",
                hand,
                92,
                w * 0.26,
                role="hand",
                depth=depth,
                taper=0.95,
            )
    if tail_seg:
        parent = "spine"
        length = p.tail_len / max(1, tail_seg)
        for i in range(tail_seg):
            name = f"tail_{i}"
            sk.add(
                name,
                parent,
                length,
                108 + i * 5,
                w * 0.22 * (1 - 0.1 * i),
                role="tail",
                depth=0,
                taper=0.9,
                attach="head" if i == 0 else "tail",
            )
            parent = name
    if wings:
        for k in range(max(1, wings)):
            for side, depth, base in (("L", 0, 238), ("R", 2, 122)):
                sk.add(
                    f"wing_{side}_{k}",
                    "spine",
                    0.22,
                    base,
                    w * 0.40,
                    role="wing",
                    depth=depth,
                    taper=0.35,
                    offset=(0.0, 0.0),
                )
    return sk


# -- cuadrupedos ---------------------------------------------------------
def _build_quadruped(p, leg_pairs: int, tail_seg: int, build: float) -> Skeleton:
    body_y = 0.56
    torso_len = p.torso * 1.15
    sk = Skeleton(p.id, (0.5 - torso_len / 2, body_y))
    w = p.torso_w * build * 0.50
    sk.add("spine", None, torso_len, -4, w, role="torso", depth=1, taper=0.95)
    sk.add(
        "neck", "spine", p.neck * 1.6, -46, w * 0.55, role="neck", depth=1, taper=0.8
    )
    sk.add("head", "neck", p.head * 0.9, -14, w * 0.75, role="head", depth=1, taper=0.9)

    drop = 1.0 - body_y
    pairs = max(1, leg_pairs)
    leg_total = min(drop * 0.92, p.leg * 1.6)
    upper, lower, tip = leg_total * 0.46, leg_total * 0.36, leg_total * 0.18
    for pi in range(pairs):
        frac = pi / max(1, pairs - 1) if pairs > 1 else 0.0
        rear = frac < 0.5
        ox = torso_len * frac if pairs > 2 else 0.0
        attach = "head" if rear else "tail"
        for side, dx, depth in (("L", 0.020, 2), ("R", -0.026, 0)):
            base = 90
            sk.add(
                f"thigh_{side}_{pi}",
                "spine",
                upper,
                base,
                w * 0.34,
                role="thigh" if rear else "upper_arm",
                depth=depth,
                taper=0.8,
                offset=(ox + dx, 0.0),
                attach=attach,
            )
            sk.add(
                f"shin_{side}_{pi}",
                f"thigh_{side}_{pi}",
                lower,
                base - (10 if p.digitigrade else 0),
                w * 0.38,
                role="shin" if rear else "forearm",
                depth=depth,
                taper=0.8,
            )
            sk.add(
                f"foot_{side}_{pi}",
                f"shin_{side}_{pi}",
                tip,
                0 if not p.hooves else 16,
                w * 0.30,
                role="hoof" if p.hooves else "paw",
                depth=depth,
                taper=0.9,
            )
    if tail_seg:
        parent = "spine"
        length = max(0.02, p.tail_len / max(1, tail_seg))
        for i in range(tail_seg):
            name = f"tail_{i}"
            sk.add(
                name,
                parent,
                length,
                172 + i * 6,
                w * 0.30 * (1 - 0.09 * i),
                role="tail",
                depth=0,
                taper=0.88,
                attach="head" if i == 0 else "tail",
            )
            parent = name
    return sk


# -- aves ---------------------------------------------------------------
def _build_avian(p, wings: int, tail_seg: int, build: float) -> Skeleton:
    sk = _build_biped(p, 0, 0, 0, build)
    w = p.torso_w * build * 0.50
    for k in range(max(1, wings if wings else 1)):
        for side, depth, base in (("L", 0, 232), ("R", 2, 128)):
            sk.add(
                f"wing_{side}_upper",
                "spine",
                p.arm * 0.9,
                base,
                w * 0.36,
                role="wing",
                depth=depth,
                taper=0.55,
            )
            sk.add(
                f"wing_{side}_fore",
                f"wing_{side}_upper",
                p.arm * 0.75,
                base + 10,
                w * 0.24,
                role="wing",
                depth=depth,
                taper=0.35,
            )
    if p.tail_len:
        sk.add(
            "tail",
            "spine",
            p.tail_len,
            166,
            w * 0.30,
            role="tail",
            depth=0,
            taper=0.5,
            attach="head",
        )
    return sk


# -- serpientes ---------------------------------------------------------
def _build_serpent(p, build: float) -> Skeleton:
    segments = 12
    length = 0.84 / segments
    w = p.torso_w * build * 0.50
    sk = Skeleton(p.id, (0.08, 0.66))
    parent = None
    for i in range(segments):
        name = "body_0" if i == 0 else f"body_{i}"
        sk.add(
            name,
            parent,
            length,
            0,
            w * (0.8 if i else 0.9),
            role="torso" if i < segments - 2 else "tail",
            depth=1,
            taper=0.98,
        )
        parent = name
    sk.add("neck", "body_10", 0.05, -40, w * 0.6, role="neck", depth=1, taper=0.9)
    sk.add("head", "neck", p.head, 0, w * 0.75, role="head", depth=1, taper=0.9)
    return sk


# -- artropodos ---------------------------------------------------------
def _build_insectoid(p, leg_pairs: int, wings: int, build: float) -> Skeleton:
    pairs = max(3, leg_pairs)
    w = p.torso_w * build * 0.50
    sk = Skeleton(p.id, (0.34, 0.58))
    thorax = p.torso * 0.55
    abdomen = p.torso * 0.45
    sk.add("thorax", None, thorax, -2, w, role="torso", depth=1, taper=0.95)
    sk.add(
        "abdomen",
        "thorax",
        abdomen,
        8,
        w * 1.0,
        role="abdomen",
        depth=0,
        taper=0.55,
        attach="head",
    )
    sk.add(
        "neck", "thorax", p.neck + 0.03, -6, w * 0.6, role="neck", depth=1, taper=0.9
    )
    sk.add("head", "neck", p.head, -4, w * 0.8, role="head", depth=1, taper=0.9)

    leg_len = max(0.2, p.leg)
    for pi in range(pairs):
        frac = pi / max(1, pairs - 1)
        ox = thorax * frac
        spread = -40 + 80 * frac
        for side, dx, depth in (("L", 0.01, 2), ("R", -0.012, 0)):
            sk.add(
                f"thigh_{side}_{pi}",
                "thorax",
                leg_len * 0.55,
                90 + spread,
                w * 0.20,
                role="leg",
                depth=depth,
                taper=0.8,
                offset=(ox + dx, 0.0),
                attach="head",
            )
            sk.add(
                f"shin_{side}_{pi}",
                f"thigh_{side}_{pi}",
                leg_len * 0.45,
                90 + spread * 0.35,
                w * 0.15,
                role="shin",
                depth=depth,
                taper=0.7,
            )
            sk.add(
                f"foot_{side}_{pi}",
                f"shin_{side}_{pi}",
                leg_len * 0.18,
                90,
                w * 0.12,
                role="foot",
                depth=depth,
                taper=0.8,
            )
    if p.arm_pairs:
        for i in range(p.arm_pairs):
            for side, depth in (("L", 2), ("R", 0)):
                sk.add(
                    f"upper_arm_{side}_{i}",
                    "thorax",
                    p.arm * 0.6,
                    -25,
                    w * 0.35,
                    role="upper_arm",
                    depth=depth,
                    taper=0.7,
                    offset=(thorax * 0.9, 0.0),
                )
                sk.add(
                    f"forearm_{side}_{i}",
                    f"upper_arm_{side}_{i}",
                    p.arm * 0.5,
                    -55,
                    w * 0.28,
                    role="forearm",
                    depth=depth,
                    taper=0.6,
                )
    if wings:
        for k in range(max(1, wings)):
            for side, depth, base in (("L", 0, 225), ("R", 2, 135)):
                sk.add(
                    f"wing_{side}_{k}",
                    "thorax",
                    0.30,
                    base + k * 6,
                    w * 0.45,
                    role="wing",
                    depth=depth,
                    taper=0.22,
                    offset=(thorax * 0.35, 0.0),
                )
    for side in ("L", "R"):
        sk.add(
            f"antenna_{side}",
            "head",
            0.13,
            -35 if side == "L" else -75,
            w * 0.10,
            role="antenna",
            depth=2,
            taper=0.4,
        )
    return sk


# -- acuaticos ----------------------------------------------------------
def _build_aquatic(p, tail_seg: int, build: float) -> Skeleton:
    w = p.torso_w * build * 0.50
    sk = Skeleton(p.id, (0.18, 0.5))
    sk.add("spine", None, p.torso * 1.1, -3, w, role="torso", depth=1, taper=0.95)
    sk.add(
        "neck", "spine", p.neck + 0.04, -4, w * 0.7, role="neck", depth=1, taper=0.85
    )
    sk.add("head", "neck", p.head, -2, w * 0.8, role="head", depth=1, taper=0.9)
    for side, depth in (("L", 2), ("R", 0)):
        sk.add(
            f"fin_{side}",
            "spine",
            p.arm * 1.6,
            64,
            w * 0.42,
            role="fin",
            depth=depth,
            taper=0.35,
            offset=(0.02, 0.01),
        )
    parent = "spine"
    segs = max(2, tail_seg or 4)
    length = max(0.03, p.tail_len / segs)
    for i in range(segs):
        name = f"tail_{i}"
        sk.add(
            name,
            parent,
            length,
            4 + i * 3,
            w * 0.5 * (1 - 0.12 * i),
            role="tail",
            depth=0,
            taper=0.85,
            attach="head" if i == 0 else "tail",
        )
        parent = name
    sk.add("fluke", parent, 0.10, 55, w * 0.3, role="fin", depth=0, taper=0.3)
    return sk


# -- hibridos -----------------------------------------------------------
def _build_hybrid(
    p, legs: int, arms: int, wings: int, tail_seg: int, build: float
) -> Skeleton:
    if p.id in {"dragon", "monster"} or legs >= 2:
        sk = _build_quadruped(p, max(2, legs), 0, build)
    else:
        sk = _build_biped(p, max(1, arms), 0, 0, build)
    w = p.torso_w * build * 0.50
    if tail_seg:
        parent = "spine"
        length = max(0.025, p.tail_len / max(1, tail_seg))
        for i in range(tail_seg):
            name = f"tail_{i}"
            sk.add(
                name,
                parent,
                length,
                170 + i * 5,
                w * 0.32 * (1 - 0.08 * i),
                role="tail",
                depth=0,
                taper=0.9,
                attach="head" if i == 0 else "tail",
            )
            parent = name
    if wings:
        for k in range(max(1, wings)):
            for side, depth, base in (("L", 0, 236), ("R", 2, 124)):
                sk.add(
                    f"wing_{side}_upper_{k}",
                    "spine",
                    0.26,
                    base,
                    w * 0.40,
                    role="wing",
                    depth=depth,
                    taper=0.5,
                )
                sk.add(
                    f"wing_{side}_fore_{k}",
                    f"wing_{side}_upper_{k}",
                    0.20,
                    base + 6,
                    w * 0.26,
                    role="wing",
                    depth=depth,
                    taper=0.25,
                )
    if p.id == "monster" and arms:
        for i in range(max(1, arms)):
            for side, depth in (("L", 2), ("R", 0)):
                sk.add(
                    f"upper_arm_{side}_{i}",
                    "neck",
                    p.arm * 0.5,
                    85,
                    w * 0.45,
                    role="upper_arm",
                    depth=depth,
                    taper=0.8,
                )
                sk.add(
                    f"forearm_{side}_{i}",
                    f"upper_arm_{side}_{i}",
                    p.arm * 0.45,
                    88,
                    w * 0.36,
                    role="forearm",
                    depth=depth,
                    taper=0.8,
                )
    return sk


def _build_custom(
    p, legs: int, arms: int, wings: int, tail_seg: int, build: float
) -> Skeleton:
    return _build_biped(p, max(1, arms), wings, tail_seg, build)


# ----------------------------------------------------------------------
# IK
# ----------------------------------------------------------------------
def solve_two_bone(
    origin: Vec,
    target: Vec,
    l1: float,
    l2: float,
    bend: int = 1,
) -> tuple[float, float] | None:
    """IK analitica de 2 huesos; devuelve angulos absolutos en grados."""
    dx = target[0] - origin[0]
    dy = target[1] - origin[1]
    dist = math.hypot(dx, dy)
    dist = max(1e-6, min(dist, l1 + l2 - 1e-4))
    cos_a = (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)
    cos_a = max(-1.0, min(1.0, cos_a))
    base = math.atan2(dy, dx)
    a1 = base + bend * math.acos(cos_a)
    knee = (origin[0] + math.cos(a1) * l1, origin[1] + math.sin(a1) * l1)
    a2 = math.atan2(target[1] - knee[1], target[0] - knee[0])
    return math.degrees(a1), math.degrees(a2)


def foot_lock_angles(
    skeleton: Skeleton,
    side: str,
    index: int,
    root: Vec,
    target: Vec,
    bend: int = 1,
) -> dict[str, float]:
    """Angulos de muslo/pantorrilla para fijar el pie en ``target``."""
    thigh = skeleton.bones.get(f"thigh_{side}_{index}")
    shin = skeleton.bones.get(f"shin_{side}_{index}")
    if thigh is None or shin is None:
        return {}
    origin = (root[0] + thigh.offset[0], root[1] + thigh.offset[1])
    result = solve_two_bone(origin, target, thigh.length, shin.length, bend)
    if result is None:
        return {}
    a1, a2 = result
    return {f"thigh_{side}_{index}": a1, f"shin_{side}_{index}": a2}


def limb_chain_tip(skeleton: Skeleton, pose: dict[str, Segment], last: str) -> Vec:
    seg = pose.get(last)
    return seg.tail if seg else (0.5, 0.5)


def interpolate_angles(
    a: dict[str, float], b: dict[str, float], t: float
) -> dict[str, float]:
    t = max(0.0, min(1.0, t))
    out: dict[str, float] = {}
    for name in set(a) | set(b):
        va = a.get(name, b.get(name, 0.0))
        vb = b.get(name, a.get(name, 0.0))
        diff = _wrap(vb - va)
        out[name] = va + diff * t
    return out
