"""Validacion anatomica basada en el esqueleto, no en la imagen.

El validador trabaja sobre la *pose resuelta* (segmentos con coordenadas), que
es informacion geometrica real. Comprueba:

* proporciones entre segmentos y respecto a la especie de referencia,
* numero y simetria de los apoyos,
* centro de gravedad dentro del poligono de apoyo,
* limites articulares,
* coherencia de orientacion (todos los personajes miran a +x),
* elementos imprescindibles (cabeza, tronco) y ausencia de miembros absurdos.

Cada hallazgo es objetivo y explicable; nunca se inventa un defecto.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from . import species as species_lib
from .skeleton import JOINT_LIMITS, Segment, Skeleton, _wrap

SEVERITY_ORDER = {"alta": 0, "media": 1, "baja": 2}


@dataclass
class Issue:
    """Un problema concreto, con severidad y pista de correccion."""

    code: str
    message: str
    severity: str = "media"  # alta | media | baja
    bones: tuple[str, ...] = ()
    hint: str = ""

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "bones": list(self.bones),
            "hint": self.hint,
        }


@dataclass
class AnatomyReport:
    ok: bool
    score: int
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)
    supports: list[tuple[float, float]] = field(default_factory=list)
    center: tuple[float, float] = (0.5, 0.5)

    # ------------------------------------------------------------------
    def add(
        self,
        code: str,
        message: str,
        *,
        severity: str = "media",
        bones: Iterable[str] = (),
        hint: str = "",
    ) -> None:
        self.issues.append(Issue(code, message, severity, tuple(bones), hint))

    @property
    def blocking(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "alta"]

    def sorted_issues(self) -> list[Issue]:
        return sorted(
            self.issues, key=lambda i: (SEVERITY_ORDER.get(i.severity, 3), i.code)
        )

    def summary(self, limit: int = 6) -> str:
        if not self.issues:
            return "sin problemas anatomicos objetivos"
        lines = [f"[{i.severity}] {i.message}" for i in self.sorted_issues()[:limit]]
        if len(self.issues) > limit:
            lines.append(f"... y {len(self.issues) - limit} mas")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "score": self.score,
            "issues": [i.as_dict() for i in self.sorted_issues()],
            "stats": {k: round(v, 4) for k, v in self.stats.items()},
            "supports": [[round(x, 4), round(y, 4)] for x, y in self.supports],
            "center": [round(self.center[0], 4), round(self.center[1], 4)],
        }


# ----------------------------------------------------------------------
def _point_in_polygon(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    """Ray casting clasico; poly puede tener 1 o 2 puntos (se degrada)."""
    if len(poly) == 0:
        return False
    if len(poly) == 1:
        return abs(px - poly[0][0]) < 1e-6 and abs(py - poly[0][1]) < 1e-6
    if len(poly) == 2:
        (x0, y0), (x1, y1) = poly
        # Distancia al segmento de apoyo (tolerancia de 1 px en espacio unitario).
        dx, dy = x1 - x0, y1 - y0
        norm = dx * dx + dy * dy
        if norm <= 1e-12:
            return abs(px - x0) < 0.02 and abs(py - y0) < 0.02
        t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / norm))
        cx, cy = x0 + t * dx, y0 + t * dy
        return (px - cx) ** 2 + (py - cy) ** 2 < 0.0004
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > py) != (yj > py):
            x_int = (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
            if px < x_int:
                inside = not inside
        j = i
    return inside


def _support_polygon(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Envolvente convexa (monotone chain) para el poligono de apoyo."""
    pts = sorted(set((round(x, 5), round(y, 5)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _segment_ratio_ok(value: float, reference: float, tolerance: float) -> bool:
    if reference <= 0:
        return True
    return abs(value / reference - 1.0) <= tolerance


def _chain_length(sk: Skeleton, names: list[str]) -> float:
    return sum(sk.bones[n].length for n in names if n in sk.bones)


def _last_in_chain(sk: Skeleton, first: str) -> str:
    current = first
    while True:
        kids = sk.children(current)
        if not kids:
            return current
        current = kids[0]


# ----------------------------------------------------------------------
def validate_pose(
    skeleton: Skeleton,
    angles: dict[str, float] | None = None,
    *,
    root: tuple[float, float] | None = None,
    strictness: str = "normal",
) -> AnatomyReport:
    """Comprueba una pose concreta del esqueleto."""
    pose = skeleton.solve(angles or {}, root=root)
    return validate_segments(pose, skeleton, strictness=strictness)


def validate_segments(
    pose: dict[str, Segment],
    skeleton: Skeleton | None = None,
    *,
    strictness: str = "normal",
) -> AnatomyReport:
    """Valida segmentos ya resueltos (lo que realmente se va a dibujar)."""
    report = AnatomyReport(ok=True, score=100)
    tol = {"lax": 0.45, "normal": 0.28, "strict": 0.16}.get(strictness, 0.28)

    if not pose:
        report.add(
            "pose_vacia",
            "la pose no contiene ningun segmento",
            severity="alta",
            hint="revisa el esqueleto antes de renderizar",
        )
        report.ok = False
        report.score = 0
        return report

    roles: dict[str, list[str]] = {}
    for name, seg in pose.items():
        roles.setdefault(seg.role, []).append(name)

    # --- Elementos imprescindibles ------------------------------------
    if not roles.get("head"):
        report.add(
            "sin_cabeza",
            "no hay cabeza en el esqueleto",
            severity="alta",
            hint="añade un hueso con rol 'head'",
        )
    if not (roles.get("torso") or roles.get("abdomen")):
        report.add(
            "sin_tronco",
            "no hay tronco ni abdomen",
            severity="alta",
            hint="añade un hueso con rol 'torso'",
        )

    # --- Orientacion ---------------------------------------------------
    heading = 0.0
    for name in roles.get("head", []):
        seg = pose[name]
        heading = seg.tail[0] - seg.head[0]
    if heading < -0.01 and roles.get("foot"):
        report.add(
            "mira_a_izquierda",
            "la cabeza apunta a -x; la convencion es mirar a la derecha",
            severity="baja",
            bones=tuple(roles.get("head", [])),
            hint="voltea el sprite o corrige el angulo del cuello",
        )

    # --- Apoyos --------------------------------------------------------
    support_names = [
        n
        for n, s in pose.items()
        if s.role in ("foot", "paw", "hoof", "leg_tip", "fin", "fluke")
    ]
    supports = [pose[n].tail for n in support_names]
    report.supports = supports
    center = skeleton.center_of_mass(pose) if skeleton else _center(pose)
    report.center = center

    if skeleton is not None:
        expected = int(skeleton.meta.get("supports", 0) or 0)
        if expected and len(supports) != expected:
            report.add(
                "apoyos_distintos",
                f"la especie declara {expected} apoyos y el esqueleto tiene "
                f"{len(supports)}",
                severity="media",
                bones=tuple(support_names),
                hint="ajusta leg_pairs al arquetipo de la especie",
            )

        ground_names = [n for n in support_names if pose[n].tail[1] >= 0.0]
        if ground_names and skeleton.meta.get("locomotion"):
            lowest = max(pose[n].tail[1] for n in ground_names)
            floating = [n for n in ground_names if lowest - pose[n].tail[1] > 0.16]
            if floating and len(floating) < len(ground_names):
                report.add(
                    "apoyo_desigual",
                    "un apoyo queda mas de 0.16 de altura por encima del mas bajo: "
                    + ", ".join(floating),
                    severity="baja",
                    bones=tuple(floating),
                    hint="iguala la altura de los pies o inclina el suelo de la pose",
                )

    if supports:
        xs = [p[0] for p in supports]
        if len(supports) >= 2:
            lo, hi = min(xs), max(xs)
            inside = (lo - 0.06) <= center[0] <= (hi + 0.06)
        else:
            inside = abs(center[0] - xs[0]) < 0.14
        if not inside:
            dx = center[0] - sum(xs) / len(xs)
            severity = "alta" if abs(dx) > 0.30 else "media"
            report.add(
                "fuera_de_apoyo",
                "el centro de gravedad queda fuera del poligono de apoyo "
                f"({dx:+.2f} en x)",
                severity=severity,
                bones=tuple(support_names),
                hint="desplaza la cadera o adelanta un pie",
            )
    report.stats["apoyos"] = float(len(supports))
    report.stats["centro_x"] = center[0]
    report.stats["centro_y"] = center[1]

    # --- Proporciones ---------------------------------------------------
    if skeleton is not None:
        profile = species_lib.get(str(skeleton.meta.get("species", "human")))
        if "head" in roles and "torso" in roles:
            head_len = sum(pose[n].length for n in roles["head"])
            torso_len = sum(pose[n].length for n in roles["torso"])
            if torso_len > 1e-6:
                ratio = head_len / torso_len
                ref = profile.head / max(1e-6, profile.torso)
                if not _segment_ratio_ok(ratio, ref, tol * 1.8):
                    report.add(
                        "proporcion_cabeza_tronco",
                        f"cabeza/tronco = {ratio:.2f}, referencia {profile.name} "
                        f"{ref:.2f}",
                        severity="media",
                        bones=tuple(roles["head"] + roles["torso"]),
                        hint="ajusta prop_head o prop_torso",
                    )
                report.stats["cabeza_tronco"] = ratio

        thigh = roles.get("thigh", [])
        shin = roles.get("shin", [])
        if thigh and shin:
            upper = sum(pose[n].length for n in thigh) / len(thigh)
            lower = sum(pose[n].length for n in shin) / len(shin)
            if upper > 1e-6:
                ratio = lower / upper
                # En cuadrupedos la pantorrilla suele ser algo mas corta.
                lo, hi = (
                    (0.55, 1.05) if profile.archetype != "quadruped" else (0.45, 0.95)
                )
                if not (lo <= ratio <= hi * (1 + tol)):
                    report.add(
                        "proporcion_pierna",
                        f"pantorrilla/muslo = {ratio:.2f} fuera del rango {lo:.2f}-{hi:.2f}",
                        severity="baja",
                        bones=tuple(thigh + shin),
                        hint="reparte la longitud de la pata entre muslo y pantorrilla",
                    )
                report.stats["pantorrilla_muslo"] = ratio

        arms = roles.get("upper_arm", []) + roles.get("forearm", [])
        if arms and "torso" in roles:
            arm_len = _chain_length(skeleton, arms)
            torso_len = sum(pose[n].length for n in roles["torso"])
            if torso_len > 1e-6:
                ratio = arm_len / torso_len
                if not _segment_ratio_ok(
                    ratio, (profile.arm * 1.4) / max(1e-6, profile.torso), tol * 2
                ):
                    report.add(
                        "proporcion_brazo",
                        f"brazo/tronco = {ratio:.2f}, valor atipico para "
                        f"{profile.name}",
                        severity="baja",
                        bones=tuple(arms),
                        hint="revisa prop_arms",
                    )
                report.stats["brazo_tronco"] = ratio

    # --- Simetria de pares ---------------------------------------------
    def _pair(prefix: str) -> None:
        left = [n for n in pose if n.startswith(prefix) and "_L" in n]
        right = [n for n in pose if n.startswith(prefix) and "_R" in n]
        if len(left) != len(right):
            report.add(
                "miembros_asimetricos",
                f"{prefix}: {len(left)} a la izquierda y {len(right)} a la derecha",
                severity="media",
                bones=tuple(left + right),
                hint="crea los huesos por pares L/R",
            )

    for prefix in ("thigh", "shin", "foot", "upper_arm", "forearm", "hand"):
        if any(n.startswith(prefix) for n in pose):
            _pair(prefix)

    # --- Limites articulares -------------------------------------------
    if skeleton is not None:
        active = {n: seg.angle for n, seg in pose.items() if n in skeleton.bones}
        violations = skeleton.joint_violations(active, tolerance=14.0)
        for text in violations:
            report.add(
                "articulacion",
                text,
                severity="baja",
                hint="reduce la amplitud del gesto",
            )

    # --- Solapamientos absurdos ----------------------------------------
    if "head" in roles and "torso" in roles:
        head = pose[roles["head"][0]]
        torso = pose[roles["torso"][0]]
        if head.tail[1] > torso.tail[1]:
            report.add(
                "cabeza_bajo_cadera",
                "la cabeza queda por debajo de la cadera",
                severity="alta",
                bones=(head.name, torso.name),
                hint="revisa la jerarquia: la cabeza cuelga del cuello",
            )

    # --- Puntuacion -----------------------------------------------------
    penalty = {"alta": 26, "media": 11, "baja": 4}
    score = 100 - sum(penalty.get(i.severity, 6) for i in report.issues)
    report.score = max(0, min(100, score))
    report.ok = not report.blocking
    return report


def _center(pose: dict[str, Segment]) -> tuple[float, float]:
    xs = [s.mid[0] for s in pose.values()]
    ys = [s.mid[1] for s in pose.values()]
    if not xs:
        return (0.5, 0.5)
    return (sum(xs) / len(xs), sum(ys) / len(ys))


# ----------------------------------------------------------------------
def validate_animation(
    skeleton: Skeleton,
    frames: list[dict[str, float]],
    *,
    strictness: str = "normal",
) -> tuple[AnatomyReport, list[AnatomyReport]]:
    """Valida una animacion completa: agregado + informe por fotograma."""
    per_frame: list[AnatomyReport] = []
    for angles in frames:
        per_frame.append(validate_pose(skeleton, angles, strictness=strictness))
    merged = AnatomyReport(ok=all(r.ok for r in per_frame), score=0)
    seen: set[str] = set()
    for report in per_frame:
        for issue in report.issues:
            key = f"{issue.code}|{issue.message}"
            if key in seen:
                continue
            seen.add(key)
            merged.issues.append(issue)
    merged.stats["fotogramas"] = float(len(frames))
    merged.score = (
        int(sum(r.score for r in per_frame) / len(per_frame)) if per_frame else 100
    )
    return merged, per_frame


def joint_limit_report(skeleton: Skeleton) -> dict[str, tuple[float, float]]:
    """Limites articulares efectivos por hueso (para la UI)."""
    out: dict[str, tuple[float, float]] = {}
    for name, bone in skeleton.bones.items():
        limits = JOINT_LIMITS.get(bone.role)
        if limits:
            out[name] = limits
    return out


def _wrap_angle(a: float) -> float:
    return _wrap(a)
