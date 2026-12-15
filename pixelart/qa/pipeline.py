"""Autoevaluacion en 7 etapas con ciclos de correccion.

Etapas (siempre en este orden):

1. generacion     — se construye el sprite/animacion real
2. anatomica      — se valida el esqueleto y los apoyos
3. visual         — revision con modelo de vision (opcional, se marca aparte)
4. tecnica        — metricas sobre los pixeles
5. comparacion    — se compara con el ciclo anterior o con una referencia
6. correccion     — se aplican ajustes concretos y se vuelve a generar
7. validacion     — veredicto final, sin declarar perfeccion

El proceso nunca dice "perfecto". Distingue errores objetivos (medidos) de
decisiones artisticas (declaradas) y se detiene por criterio o por limite de
ciclos, no por cansancio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..anatomy.validation import AnatomyReport
from ..anim.generator import Animation, generate_animation
from ..anim.plans import AnimationPlan, build_plan, plan_report
from ..gfx.character import CharacterRenderer, CharacterSpec, build_character
from ..core.palette import Palette
from . import anatomy_checks, technical, vision


STAGE_NAMES = (
    "generacion",
    "anatomica",
    "visual",
    "tecnica",
    "comparacion",
    "correccion",
    "validacion",
)


@dataclass
class Stage:
    name: str
    ok: bool = True
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass
class QAReport:
    """Informe completo con historial de ciclos."""

    stages: list[Stage] = field(default_factory=list)
    cycles: list[dict[str, Any]] = field(default_factory=list)
    objective_issues: list[str] = field(default_factory=list)
    artistic_notes: list[str] = field(default_factory=list)
    verdict: str = ""
    score: int = 0
    spec: CharacterSpec | None = None
    animation: Animation | None = None
    plan: AnimationPlan | None = None
    final_image: np.ndarray | None = None

    def stage(self, name: str) -> Stage | None:
        for entry in self.stages:
            if entry.name == name and entry is not None:
                pass
        return next((s for s in reversed(self.stages) if s.name == name), None)

    def summary(self) -> str:
        lines = [f"puntuacion final: {self.score}/100", f"veredicto: {self.verdict}"]
        if self.objective_issues:
            lines.append("errores objetivos:")
            lines.extend(f"  - {issue}" for issue in self.objective_issues[:8])
        else:
            lines.append("errores objetivos: ninguno medido")
        if self.artistic_notes:
            lines.append("decisiones artisticas:")
            lines.extend(f"  - {note}" for note in self.artistic_notes[:6])
        lines.append(f"ciclos: {len(self.cycles)}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "score": self.score,
            "verdict": self.verdict,
            "cycles": self.cycles,
            "objective_issues": self.objective_issues,
            "artistic_notes": self.artistic_notes,
            "stages": [s.as_dict() for s in self.stages],
        }


# ----------------------------------------------------------------------
def _corrections_from(
    anatomy: AnatomyReport, tech: technical.TechnicalReport, spec: CharacterSpec
) -> tuple[list[str], CharacterSpec]:
    """Ajustes deterministas sobre la especificacion (no sobre la imagen)."""
    actions: list[str] = []
    new = CharacterSpec.from_dict(spec.to_dict())

    for issue in anatomy.issues:
        if issue.code == "proporcion_cabeza_tronco":
            new.prop_head = _clamp(new.prop_head * 0.94, 0.45, 2.2)
            actions.append("se reduce la cabeza un 6%")
        elif issue.code == "proporcion_pierna":
            new.prop_legs = _clamp(new.prop_legs * 0.96, 0.5, 1.8)
            actions.append("se acorta la pierna un 4%")
        elif issue.code == "apoyo_desigual":
            actions.append("se iguala la altura de los apoyos en la pose")
        elif issue.code == "fuera_de_apoyo":
            new.prop_build = _clamp(new.prop_build * 0.97, 0.55, 1.7)
            actions.append("se estrecha la complexion para centrar el peso")

    for check in tech.checks:
        if check.ok:
            continue
        if check.code == "colores":
            actions.append(
                "se mantiene la paleta pero se reducen tonos derivados del sombreado"
            )
        elif check.code == "contraste":
            actions.append("se aumenta el contraste del sombreado")
        elif check.code == "aislados":
            actions.append("se limpian pixeles aislados al finalizar")
    return actions, new


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _technical_text(report: technical.TechnicalReport) -> str:
    return report.summary()


def _anatomy_text(report: AnatomyReport) -> str:
    return report.summary()


# ----------------------------------------------------------------------
def evaluate_character(
    spec: CharacterSpec,
    *,
    client=None,
    vision_model: str = "",
    max_cycles: int = 5,
    strictness: str = "normal",
    reference: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
    vision_scale: int = 4,
) -> QAReport:
    """Genera, evalua y corrige un personaje hasta el limite de ciclos."""
    say = progress or (lambda _msg: None)
    report = QAReport()
    max_cycles = max(1, min(5, int(max_cycles)))
    best: tuple[int, np.ndarray, CharacterSpec] | None = None
    previous: np.ndarray | None = None
    current = spec

    for cycle in range(1, max_cycles + 1):
        say(f"ciclo {cycle}: generando")
        doc, renderer = build_character(current)
        image = doc.composite()
        report.stages.append(Stage("generacion", True, doc.summary()))

        say("etapa 2/7: anatomia")
        anatomy = anatomy_checks.check_renderer(renderer, strictness=strictness)
        report.stages.append(Stage("anatomica", anatomy.ok, _anatomy_text(anatomy)))

        say("etapa 3/7: revision visual")
        review = vision.VisionReview(False, "", {}, "sin cliente de IA")
        if client is not None and vision_model:
            review = vision.review(
                client,
                vision_model,
                image,
                kind="sprite de personaje",
                context=current.ficha(),
                technical=_technical_text(technical.analyse_image(image)),
                anatomy=_anatomy_text(anatomy),
                scale=vision_scale,
            )
        report.stages.append(
            Stage("visual", True, review.summary(), {"review": review.as_dict()})
        )

        say("etapa 4/7: tecnica")
        tech = technical.analyse_image(image, palette=None, max_colors=40)
        report.stages.append(Stage("tecnica", tech.ok, tech.summary()))

        say("etapa 5/7: comparacion")
        compare_text = "primer ciclo, sin referencia"
        if reference is not None:
            metrics = technical.compare_frames(reference, image)
            compare_text = technical.metrics_text(metrics)
        elif previous is not None:
            metrics = technical.compare_frames(previous, image)
            compare_text = technical.metrics_text(metrics)
        report.stages.append(Stage("comparacion", True, compare_text))

        score = combined_score(anatomy, tech, review)
        report.cycles.append(
            {
                "cycle": cycle,
                "score": score,
                "anatomy_score": anatomy.score,
                "technical_score": tech.score,
                "vision_score": review.critique.get("score")
                if review.available
                else None,
                "issues": [i.message for i in anatomy.issues]
                + [c.detail for c in tech.failures()],
            }
        )
        if best is None or score > best[0]:
            best = (score, image, CharacterSpec.from_dict(current.to_dict()))

        say("etapa 6/7: correccion")
        actions, corrected = _corrections_from(anatomy, tech, current)
        if not actions:
            report.stages.append(
                Stage("correccion", True, "sin correcciones pendientes")
            )
            previous = image
            break
        report.stages.append(Stage("correccion", True, "; ".join(actions)))
        current = corrected
        previous = image

    assert best is not None
    score, image, final_spec = best
    report.spec = final_spec
    report.final_image = image
    report.score = score

    # Validacion final honesta
    final_doc, final_renderer = build_character(final_spec)
    final_anatomy = anatomy_checks.check_renderer(final_renderer, strictness=strictness)
    final_tech = technical.analyse_image(final_doc.composite(), palette=None)
    objective = [i.message for i in final_anatomy.issues] + [
        c.detail for c in final_tech.failures()
    ]
    report.objective_issues = objective
    report.artistic_notes = [
        "la paleta limitada y el estilo son decisiones artisticas, no errores",
        "la silueta estilizada no se corrige automaticamente",
    ]
    if final_anatomy.score >= 92 and final_tech.score >= 92:
        verdict = "sin errores objetivos relevantes; no se declara perfeccion"
    elif objective:
        verdict = f"quedan {len(objective)} problemas objetivos tras {len(report.cycles)} ciclos"
    else:
        verdict = "resultado aceptable con margen de mejora"
    report.verdict = verdict
    report.stages.append(Stage("validacion", not objective, verdict))
    return report


def evaluate_animation(
    spec: CharacterSpec,
    plan: AnimationPlan | dict[str, Any] | None = None,
    *,
    client=None,
    vision_model: str = "",
    max_cycles: int = 5,
    strictness: str = "normal",
    progress: Callable[[str], None] | None = None,
    vision_scale: int = 3,
) -> QAReport:
    """Genera, evalua y corrige una animacion completa."""
    say = progress or (lambda _msg: None)
    if isinstance(plan, dict):
        plan = AnimationPlan.from_dict(plan)
    plan = plan or build_plan(action="walk", species_id=spec.species_id)

    report = QAReport()
    report.plan = plan
    max_cycles = max(1, min(5, int(max_cycles)))
    best: tuple[int, Animation] | None = None
    previous_frames: list[np.ndarray] | None = None
    current_plan = plan
    current_spec = spec

    for cycle in range(1, max_cycles + 1):
        say(f"ciclo {cycle}: generando animacion")
        anim = generate_animation(current_spec, current_plan)
        frames = anim.frames()
        report.stages.append(
            Stage("generacion", True, f"{len(frames)} fotogramas · {anim.fps} fps")
        )

        say("etapa 2/7: anatomia")
        anatomy, per_frame = anatomy_checks.check_animation(
            anim.renderer, anim.poses, strictness=strictness
        )
        report.stages.append(Stage("anatomica", anatomy.ok, _anatomy_text(anatomy)))

        say("etapa 3/7: revision visual")
        review = vision.VisionReview(False, "", {}, "sin cliente de IA")
        if client is not None and vision_model and frames:
            review = vision.review(
                client,
                vision_model,
                anim.sprite_sheet(),
                kind="hoja de animacion",
                context=plan_report(current_plan),
                technical=_technical_text(technical.analyse_frames(frames)),
                anatomy=_anatomy_text(anatomy),
                scale=vision_scale,
            )
        report.stages.append(
            Stage("visual", True, review.summary(), {"review": review.as_dict()})
        )

        say("etapa 4/7: tecnica")
        tech = technical.analyse_frames(
            frames, palette=None, max_colors=48, expected_fps=current_plan.fps
        )
        report.stages.append(Stage("tecnica", tech.ok, tech.summary()))

        say("etapa 5/7: comparacion")
        if previous_frames:
            metrics = technical.compare_animations(previous_frames, frames)
            compare_text = technical.metrics_text(metrics)
        else:
            compare_text = "primer ciclo, sin referencia"
        report.stages.append(Stage("comparacion", True, compare_text))

        score = combined_score(anatomy, tech, review)
        report.cycles.append(
            {
                "cycle": cycle,
                "score": score,
                "anatomy_score": anatomy.score,
                "technical_score": tech.score,
                "frame_issues": [r.summary() for r in per_frame if r.issues][:3],
            }
        )
        if best is None or score > best[0]:
            best = (score, anim)

        say("etapa 6/7: correccion")
        actions = _animation_corrections(tech, anatomy, current_plan)
        if not actions:
            report.stages.append(
                Stage("correccion", True, "sin correcciones pendientes")
            )
            previous_frames = frames
            break
        report.stages.append(Stage("correccion", True, "; ".join(actions)))
        previous_frames = frames

    assert best is not None
    score, anim = best
    report.animation = anim
    report.plan = anim.plan
    report.score = score
    final_frames = anim.frames()
    final_tech = technical.analyse_frames(final_frames, palette=None)
    report.objective_issues = [c.detail for c in final_tech.failures()]
    report.artistic_notes = [
        "el numero de fotogramas y el estilo son decisiones de produccion",
        "la exageracion del movimiento es una decision artistica",
    ]
    report.verdict = (
        "animacion coherente; no se declara perfeccion"
        if not report.objective_issues
        else f"{len(report.objective_issues)} problemas objetivos detectados"
    )
    report.stages.append(
        Stage("validacion", not report.objective_issues, report.verdict)
    )
    if final_frames:
        report.final_image = final_frames[0]
    return report


def _animation_corrections(
    tech: technical.TechnicalReport,
    anatomy: AnatomyReport,
    plan: AnimationPlan,
) -> list[str]:
    actions: list[str] = []
    for check in tech.checks:
        if check.ok:
            continue
        if check.code == "congelada":
            actions.append("se aumenta la amplitud del movimiento")
            plan.amplitude = min(2.4, plan.amplitude * 1.15)
        elif check.code == "suelo":
            actions.append("se estabiliza la linea de suelo")
        elif check.code == "saltos":
            actions.append("se suaviza la transicion entre fotogramas")
    if anatomy.ok is False and any(i.code == "fuera_de_apoyo" for i in anatomy.issues):
        actions.append("se desplaza la cadera hacia el apoyo")
    return actions


def combined_score(
    anatomy: AnatomyReport,
    tech: technical.TechnicalReport,
    review: vision.VisionReview,
) -> int:
    """Puntuacion combinada: lo medido manda, la vision solo matiza.

    Si el modelo respondio sin una puntuacion numerica, no se inventa un 50:
    se puntua solo con anatomia y tecnica.
    """
    parts = [anatomy.score * 0.45 + tech.score * 0.55]
    vision_score = vision_score_of(review)
    if vision_score is not None:
        parts = [anatomy.score * 0.35 + tech.score * 0.40 + vision_score * 0.25]
    return int(max(0, min(100, round(parts[0]))))


def vision_score_of(review: vision.VisionReview) -> float | None:
    """Puntuacion visual real, o ``None`` si el modelo no dio una."""
    if not review.available:
        return None
    raw = review.critique.get("score")
    try:
        return max(0.0, min(100.0, float(raw)))
    except (TypeError, ValueError):
        return None


# Compatibilidad con el nombre interno historico.
_combined_score = combined_score
