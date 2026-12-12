"""Planificacion de animaciones en 10 puntos.

Antes de dibujar un solo pixel se decide *que* va a pasar. El plan se puede
pedir a la IA (JSON validado) o generar localmente con reglas basadas en la
especie; el formato es el mismo, de modo que el generador no distingue el
origen. Los 10 puntos son los que exige la metodologia:

1. accion  2. especie  3. estructura corporal  4. movimiento principal
5. contactos  6. anticipacion  7. desarrollo  8. recuperacion
9. fotogramas  10. FPS
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

from ..anatomy import species as species_lib

ACTIONS = (
    "idle",
    "walk",
    "run",
    "jump",
    "fall",
    "attack",
    "hurt",
    "death",
    "fly",
    "swim",
    "custom",
)

# Fotogramas y FPS por defecto segun accion (valores de produccion, no adornos).
DEFAULTS: dict[str, dict[str, Any]] = {
    "idle": dict(frames=4, fps=6, loop=True, motion="respiracion y balanceo suave"),
    "walk": dict(frames=6, fps=10, loop=True, motion="zancada alterna con doble apoyo"),
    "run": dict(frames=6, fps=14, loop=True, motion="zancada amplia con fase aerea"),
    "jump": dict(
        frames=6, fps=12, loop=False, motion="crouch, impulso, vuelo, caida, aterrizaje"
    ),
    "fall": dict(frames=4, fps=10, loop=True, motion="caida con piernas recogidas"),
    "attack": dict(
        frames=6, fps=14, loop=False, motion="anticipacion, golpe, recuperacion"
    ),
    "hurt": dict(frames=3, fps=12, loop=False, motion="retroceso y retorno"),
    "death": dict(
        frames=6, fps=10, loop=False, motion="colapso progresivo hasta el suelo"
    ),
    "fly": dict(frames=4, fps=12, loop=True, motion="aleteo simetrico"),
    "swim": dict(frames=6, fps=8, loop=True, motion="ondulacion del cuerpo"),
    "custom": dict(frames=4, fps=8, loop=True, motion="movimiento generico"),
}


@dataclass
class AnimationPlan:
    """Los 10 puntos del plan + metadatos de generacion."""

    action: str = "idle"
    species_id: str = "human"
    body_structure: str = ""
    main_motion: str = ""
    contacts: list[str] = field(default_factory=list)
    anticipation: str = ""
    development: str = ""
    recovery: str = ""
    frame_count: int = 4
    fps: int = 8
    loop: bool = True
    notes: str = ""
    # Parametros tecnicos que el generador usa (no se muestran como puntos)
    amplitude: float = 1.0
    root_motion: bool = True
    custom_notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnimationPlan":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})

    def points(self) -> list[tuple[str, str]]:
        return plan_points(self)


def plan_points(plan: AnimationPlan) -> list[tuple[str, str]]:
    """Los 10 puntos en orden, listos para mostrar en la UI."""
    profile = species_lib.get(plan.species_id)
    return [
        ("1. Accion", plan.action),
        ("2. Especie", f"{profile.name} ({profile.family})"),
        ("3. Estructura", plan.body_structure or "-"),
        ("4. Movimiento", plan.main_motion or "-"),
        ("5. Contactos", "; ".join(plan.contacts) or "-"),
        ("6. Anticipacion", plan.anticipation or "-"),
        ("7. Desarrollo", plan.development or "-"),
        ("8. Recuperacion", plan.recovery or "-"),
        ("9. Fotogramas", str(plan.frame_count)),
        ("10. FPS", str(plan.fps)),
    ]


# ----------------------------------------------------------------------
# Generacion local del plan (sin IA)
# ----------------------------------------------------------------------
def _supports_text(profile) -> str:
    if profile.supports == 0:
        return "sin apoyos (cuerpo suspendido)"
    return f"{profile.supports} apoyos alternos"


def _contacts_for(action: str, profile) -> list[str]:
    if action in ("fly", "swim"):
        return ["sin contacto con el suelo"]
    if action == "jump":
        return [
            "doble apoyo en el impulso",
            "vuelo sin apoyo",
            "doble apoyo al aterrizar",
        ]
    if action in ("walk", "run"):
        if profile.archetype in ("quadruped",):
            return ["diagonal delantera", "diagonal trasera", "doble apoyo"]
        if profile.archetype == "insectoid":
            return ["trípode A", "trípode B"]
        if profile.archetype == "serpent":
            return ["contacto continuo por ondulacion"]
        return ["talon de apoyo", "paso", "despegue"]
    if action == "death":
        return ["apoyos progresivos hasta el suelo"]
    return ["apoyo estable"]


def build_plan(
    *,
    action: str = "idle",
    species_id: str = "human",
    frame_count: int | None = None,
    fps: int | None = None,
    loop: bool | None = None,
    custom_notes: str = "",
    amplitude: float = 1.0,
) -> AnimationPlan:
    """Plan coherente con la especie, generado localmente."""
    action = action if action in ACTIONS else "custom"
    profile = species_lib.get(species_id)
    base = DEFAULTS[action]
    frames = int(frame_count or base["frames"])
    frames = max(2, min(24, frames))
    rate = int(fps or base["fps"])
    rate = max(1, min(60, rate))

    if action == "walk":
        motion = f"{base['motion']}; zancada x{profile.stride:.2f}"
    elif action == "run":
        motion = f"{base['motion']}; zancada x{profile.stride * 1.35:.2f}"
    else:
        motion = str(base["motion"])

    if action == "custom" and custom_notes:
        motion = custom_notes

    structure = (
        f"tronco {'flexible' if profile.spine_flex > 0.45 else 'estable'}, "
        f"locomocion {profile.locomotion[0] if profile.locomotion else 'walk'}, "
        f"apoyos {_supports_text(profile)}"
    )
    if profile.wings:
        structure += f", {profile.wings} alas"
    if profile.tail_segments:
        structure += f", cola de {profile.tail_segments} segmentos"

    anticipation = {
        "jump": "flexion de rodillas y bajada del centro de gravedad",
        "attack": "retroceso del brazo y giro de hombros",
        "run": "inclinacion del tronco hacia delante",
        "death": "perdida de tension en las piernas",
        "idle": "respiracion previa (subida de hombros)",
    }.get(action, "pequeno gesto contrario al movimiento")

    development = {
        "jump": "extension completa y vuelo con piernas recogidas",
        "attack": "barrido rapido del brazo con el peso adelantado",
        "run": "impulso alterno con fase aerea",
        "death": "caida controlada con impacto final",
        "walk": "desplazamiento del peso de un apoyo al otro",
        "fly": "aleteo simetrico con el cuerpo suspendido",
        "swim": "ondulacion continua de la columna",
    }.get(action, "movimiento continuo y legible")

    recovery = {
        "jump": "absorcion del impacto con flexion corta",
        "attack": "el brazo vuelve al reposo",
        "death": "el cuerpo queda inmóvil en el suelo",
        "run": "vuelta al ciclo sin salto visual",
    }.get(action, "vuelta suave a la pose de reposo")

    plan = AnimationPlan(
        action=action,
        species_id=profile.id,
        body_structure=structure,
        main_motion=motion,
        contacts=_contacts_for(action, profile),
        anticipation=anticipation,
        development=development,
        recovery=recovery,
        frame_count=frames,
        fps=rate,
        loop=bool(base["loop"] if loop is None else loop),
        notes=custom_notes if action == "custom" else "",
        amplitude=float(max(0.25, min(2.5, amplitude))),
        custom_notes=custom_notes,
    )
    return plan


def merge_ai_plan(ai: dict[str, Any], fallback: AnimationPlan) -> AnimationPlan:
    """Fusiona el plan de la IA con el local (la IA manda, el local rellena)."""
    plan = AnimationPlan.from_dict({**fallback.to_dict(), **(ai or {})})
    plan.action = plan.action if plan.action in ACTIONS else fallback.action
    plan.frame_count = max(2, min(24, int(plan.frame_count)))
    plan.fps = max(1, min(60, int(plan.fps)))
    return plan


def plan_report(plan: AnimationPlan) -> str:
    """Texto legible de la planificacion (para panel lateral e historial)."""
    lines = [f"PLAN · {plan.action} · {plan.species_id}"]
    lines.extend(f"  {name}: {value}" for name, value in plan.points())
    if plan.notes:
        lines.append(f"  notas: {plan.notes}")
    return "\n".join(lines)
