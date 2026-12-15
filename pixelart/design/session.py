"""Flujo de diseno: entender un prompt, preguntar y autocorregir el sprite.

El proceso es real y observable. Cada etapa produce un dato comprobable:

1. ``entender``     el modelo de texto extrae el encargo y las dudas reales.
2. ``aclarar``      la app pregunta al usuario solo lo imprescindible.
3. ``especificar``  el modelo convierte el encargo en una ficha tecnica.
4. ``dibujar``      el motor propio rasteriza los pixeles (la IA no dibuja).
5. ``mirar``        el modelo de vision revisa la imagen renderizada.
6. ``corregir``     se miden errores, se corrigen y se vuelve a dibujar.
7. ``entregar``     se elige la mejor ronda medida, sin declarar perfeccion.

Nada se simula: si falta un modelo, una medicion o una respuesta, se dice.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

import numpy as np

from ..ai import prompts
from ..ai.models import ModelManager
from ..ai.ollama import OllamaClient, OllamaError
from ..ai.schemas import (
    extract_json,
    validate_character_spec,
    validate_design_brief,
)
from ..anatomy import species as species_lib
from ..core.config import Settings
from ..gfx.character import (
    BODY_TYPES,
    PERSPECTIVES,
    STYLES,
    SUPPORTED_ACCESSORIES,
    CharacterSpec,
    build_character,
    spec_from_ai,
)
from ..qa import anatomy_checks, technical, vision
from ..qa.pipeline import combined_score, vision_score_of

MAX_ROUNDS = 3
DEFAULT_ROUNDS = 2
VISION_TARGET = 80
DEFAULT_RESOLUTION = 96
DEFAULT_HEIGHT = 88

STANCES = {"biped", "quadruped", "serpentine", "flying", "aquatic", "custom"}
_ARCHETYPE_STANCE = {
    "biped": "biped",
    "quadruped": "quadruped",
    "avian": "flying",
    "insectoid": "quadruped",
    "aquatic": "aquatic",
    "serpent": "serpentine",
    "hybrid": "biped",
    "custom": "custom",
}


class DesignCancelled(RuntimeError):
    """El usuario detuvo el flujo antes de terminar."""


# ----------------------------------------------------------------------
# Normalizacion (la IA propone, el codigo limita)
# ----------------------------------------------------------------------
def normalize_brief(brief: dict[str, Any]) -> dict[str, Any]:
    """Ajusta el analisis a valores que el motor sabe dibujar."""
    out = dict(brief)
    profile = species_lib.get(out.get("species_id"))
    out["species_id"] = profile.id
    if out.get("body_type") not in BODY_TYPES:
        out["body_type"] = "balanced"
    if out.get("style") not in STYLES:
        out["style"] = "pixel"
    if out.get("perspective") not in PERSPECTIVES:
        out["perspective"] = "three_quarter"
    if out.get("stance") not in STANCES:
        out["stance"] = _ARCHETYPE_STANCE.get(profile.archetype, "custom")
    return out


def normalize_spec(spec: CharacterSpec) -> CharacterSpec:
    """Deja la ficha dentro de los rangos reales del renderizador."""
    spec.species_id = species_lib.get(spec.species_id).id
    if spec.body_type not in BODY_TYPES:
        spec.body_type = "balanced"
    if spec.style not in STYLES:
        spec.style = "pixel"
    if spec.perspective not in PERSPECTIVES:
        spec.perspective = "three_quarter"
    spec.resolution = max(32, min(128, int(spec.resolution or DEFAULT_RESOLUTION)))
    spec.height_px = max(
        16, min(max(16, spec.resolution - 4), int(spec.height_px or DEFAULT_HEIGHT))
    )
    # La IA a veces repite la capa o el casco como accesorio; se convierten en
    # su campo real para no listarlos como objetos que el motor no dibuja.
    kept: list[str] = []
    for item in spec.accessories:
        key = str(item).strip().lower().replace(" ", "_")
        if key in ("capa", "cape", "cloak", "short_cape", "capa_corta", "capa_short"):
            spec.cape = True
            continue
        if key in ("casco", "helmet", "yelmo"):
            spec.helmet = True
            continue
        kept.append(str(item))
    spec.accessories = kept[:6]
    if spec.species_id == "anthro":
        # Un animal erguido se lee mejor con cabeza algo mayor y torso mas
        # estrecho; solo se ajusta cuando la IA no pidio otra cosa.
        if abs(spec.prop_head - 1.0) <= 0.06:
            spec.prop_head = 1.12
        if abs(spec.prop_build - 1.0) <= 0.06:
            spec.prop_build = 0.86
    return spec


def _designer_spec(spec: CharacterSpec) -> CharacterSpec:
    """Fija el lienzo del Disenador y normaliza la ficha.

    La IA suele devolver 64x64 aunque el prompt diga otra cosa; el Disenador
    entrega siempre 96x96 con 88 px de alto para que el sprite se lea.
    """
    spec.resolution = DEFAULT_RESOLUTION
    spec.height_px = DEFAULT_HEIGHT
    return normalize_spec(spec)


def _species_hue(
    spec: CharacterSpec, animal: species_lib.SpeciesProfile | None = None
) -> CharacterSpec:
    """Usa el tono de la especie cuando la IA no eligio color.

    0.0 y 0.08 son los valores de ejemplo del esquema; si la IA los copia, se
    interpretan como "sin color pedido" y manda el perfil de la especie.
    """
    if not (abs(spec.hue) < 0.005 or abs(spec.hue - 0.08) < 0.005):
        return spec
    profile = animal or species_lib.get(spec.species_id)
    if profile.hue > 0.0:
        spec.hue = profile.hue
    return spec


def _biped_variant(
    spec: CharacterSpec, animal: species_lib.SpeciesProfile | None = None
) -> CharacterSpec:
    """Dibuja como antropomorfo un animal que debe ir de pie.

    Un "caballero zorro" no es un zorro a cuatro patas: conserva orejas,
    hocico, pelaje y cola, pero se sostiene sobre dos piernas. El motor tiene
    una especie ``anthro`` para ese caso, asi que se cambia la base y se
    copian los rasgos reales del animal.
    """
    animal = animal or species_lib.get(spec.species_id)
    out = CharacterSpec.from_dict(spec.to_dict())
    out.species_id = "anthro"
    out.legs = 2
    out.arms = 2
    # hue 0.0 es el valor de ejemplo del esquema: si la IA lo copia, se
    # interpreta como "sin color pedido" y manda el tono del animal.
    if abs(spec.hue) < 0.005 or abs(spec.hue - CharacterSpec().hue) < 0.005:
        out.hue = animal.hue
    if animal.family == "mammal":
        out.fur = True
    if animal.ears not in ("none", ""):
        out.ears = animal.ears
    if out.snout == "none" and animal.snout > 0:
        out.snout = "short" if animal.snout < 0.08 else "long"
    if not out.tail and animal.tail_segments:
        out.tail = min(3, animal.tail_segments)
    note = f"postura bipeda conservando rasgos de {animal.name.lower()}"
    out.description = f"{out.description} · {note}" if out.description else note
    return out


def nested_spec(spec: CharacterSpec) -> dict[str, Any]:
    """Ficha en el esquema anidado que entiende la IA."""
    return {
        "species_id": spec.species_id,
        "body_type": spec.body_type,
        "style": spec.style,
        "perspective": spec.perspective,
        "expression": spec.expression,
        "description": spec.description,
        "palette_name": spec.palette_name,
        "hue": spec.hue,
        "proportions": {
            "head": spec.prop_head,
            "torso": spec.prop_torso,
            "legs": spec.prop_legs,
            "arms": spec.prop_arms,
            "build": spec.prop_build,
            "muscle": spec.muscle,
        },
        "head": {
            "shape": spec.head_shape,
            "size": spec.head_size,
            "ears": spec.ears,
            "snout": spec.snout,
            "horns": spec.horns,
        },
        "eyes": {
            "count": spec.eye_count,
            "style": spec.eye_style,
            "color": spec.eye_color,
        },
        "mouth": {"style": spec.mouth_style},
        "fur": {
            "enabled": spec.fur,
            "pattern": spec.fur_pattern,
            "length": "short",
        },
        "scales": {"enabled": spec.scales, "pattern": spec.scale_pattern},
        "clothing": {
            "type": spec.clothing,
            "colors": spec.clothing_colors,
            "cape": spec.cape,
            "helmet": spec.helmet,
        },
        "accessories": list(spec.accessories),
        "traits": list(spec.traits),
        "limbs": {
            "legs": spec.legs,
            "arms": spec.arms,
            "wings": spec.wings,
            "tail": spec.tail,
        },
        "height_px": spec.height_px,
        "resolution": spec.resolution,
        "seed": spec.seed,
    }


def _merge_nested(incoming: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Rellena huecos de una ficha corregida con la ronda anterior."""
    out = dict(incoming) if isinstance(incoming, dict) else {}
    for key in (
        "proportions",
        "head",
        "eyes",
        "mouth",
        "fur",
        "scales",
        "clothing",
        "limbs",
    ):
        current = base.get(key) or {}
        value = out.get(key)
        if not isinstance(value, dict):
            out[key] = dict(current)
            continue
        merged = dict(current)
        merged.update({k: v for k, v in value.items() if v not in (None, "", [])})
        out[key] = merged
    for key in (
        "species_id",
        "body_type",
        "style",
        "perspective",
        "expression",
        "description",
        "palette_name",
        "hue",
        "accessories",
        "traits",
        "height_px",
        "resolution",
        "seed",
    ):
        if key not in out or out[key] in (None, "", []):
            out[key] = base.get(key)
    return out


def _flat_defaults(spec: CharacterSpec) -> dict[str, Any]:
    return {
        "species_id": spec.species_id,
        "body_type": spec.body_type,
        "style": spec.style,
        "perspective": spec.perspective,
        "resolution": spec.resolution,
        "height_px": spec.height_px,
        "seed": spec.seed,
    }


# ----------------------------------------------------------------------
# Ejecutor
# ----------------------------------------------------------------------
class DesignRunner:
    """Ejecuta el flujo completo sin tocar Qt."""

    def __init__(
        self,
        client: OllamaClient,
        models: ModelManager,
        settings: Settings,
        *,
        emit: Callable[[dict[str, Any]], None],
        progress: Callable[[str], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        self.client = client
        self.models = models
        self.settings = settings
        self.emit = emit
        self.progress = progress
        self.cancel = cancel

    # -- utilidades ----------------------------------------------------
    def _say(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)

    def _check(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise DesignCancelled("diseno detenido por el usuario")

    def _main_model(self) -> str:
        """Modelo de texto disponible; si no hay, explica el motivo real."""
        name = self.models.pick_main()
        if name:
            return name
        try:
            status = self.models.status()
        except Exception as exc:  # noqa: BLE001 - se informa en la UI
            raise OllamaError(f"no se pudo consultar Ollama: {exc}") from exc
        if not status.online:
            raise OllamaError(
                "Ollama no esta disponible: "
                + (status.message or "sin conexion con el servidor local")
            )
        raise OllamaError("no hay ningun modelo de texto instalado")

    def _event(
        self,
        kind: str,
        *,
        title: str,
        detail: str = "",
        percent: int | None = None,
        image: np.ndarray | None = None,
        round_no: int | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"kind": kind, "title": title, "detail": detail}
        if percent is not None:
            payload["percent"] = max(0, min(100, int(percent)))
        if image is not None:
            payload["image"] = image
        if round_no is not None:
            payload["round"] = int(round_no)
        if data:
            payload["data"] = data
        self.emit(payload)

    def _chat_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.25,
        num_predict: int = 1200,
        model: str | None = None,
        think: bool | None = False,
    ) -> dict[str, Any]:
        name = model or self._main_model()
        if not name:
            raise OllamaError("no hay ningun modelo de texto instalado")
        last_error: Exception | None = None
        for attempt in range(2):
            self._check()
            suffix = " (reintento)" if attempt else ""
            self._say(f"consultando {name}{suffix}")
            try:
                text = self.client.chat_text(
                    name,
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    json_format=True,
                    temperature=temperature + attempt * 0.1,
                    timeout=900,
                    num_predict=num_predict,
                    think=think,
                )
            except OllamaError as exc:
                # Un fallo de conexion no es un JSON invalido: se informa tal cual
                # y se reintenta una vez por si el servidor estaba ocupado.
                last_error = exc
                continue
            data = extract_json(text)
            if data is not None:
                return data
            last_error = ValueError("respuesta sin JSON valido")
        if isinstance(last_error, OllamaError):
            raise OllamaError(f"la IA no respondio: {last_error}") from last_error
        raise OllamaError(f"la IA no devolvio JSON valido: {last_error}")

    # -- fase 1: entender ----------------------------------------------
    def analyse(self, request: str) -> dict[str, Any]:
        """Extrae el encargo real y las dudas que merecen preguntarse."""
        self._check()
        text = (request or "").strip()
        if not text:
            raise ValueError("el encargo esta vacio")
        model = self._main_model()
        self._event(
            "phase",
            title="Entender el encargo",
            detail=f"{model} lee el prompt y separa lo que esta claro de lo que falta.",
            percent=4,
        )
        self.models.prepare(model)
        raw = self._chat_json(
            system=prompts.design_brief_system_prompt(),
            user=prompts.design_brief_user_prompt(
                text,
                resolution=DEFAULT_RESOLUTION,
                height_px=DEFAULT_HEIGHT,
            ),
            temperature=0.15,
            num_predict=900,
        )
        brief = normalize_brief(validate_design_brief(raw))
        brief["model"] = model
        must = brief.get("must_have") or []
        avoid = brief.get("avoid") or []
        lines = [brief.get("summary") or text[:200]]
        if brief.get("species_reason"):
            lines.append(f"especie {brief['species_id']}: {brief['species_reason']}")
        if must:
            lines.append("obligatorio: " + "; ".join(must[:6]))
        if avoid:
            lines.append("evitar: " + "; ".join(avoid[:6]))
        if brief.get("notes"):
            lines.append(f"supuestos: {brief['notes']}")
        self._event(
            "log",
            title="Lo que entendi",
            detail="\n".join(lines),
            percent=11,
            data={"brief": brief},
        )
        questions = brief.get("questions") or []
        if questions:
            self._event(
                "log",
                title=f"{len(questions)} decision{'es' if len(questions) > 1 else ''} por aclarar",
                detail="Prefiero preguntar antes de dibujar algo que no pediste.",
                percent=13,
            )
        else:
            self._event(
                "log",
                title="Sin dudas bloqueantes",
                detail="El encargo es suficientemente concreto; sigo sin preguntar.",
                percent=13,
            )
        return brief

    # -- fases 2-7: especificar, dibujar, mirar, corregir --------------
    def design(
        self,
        request: str,
        brief: dict[str, Any],
        answers: dict[str, str],
        *,
        rounds: int | None = None,
        use_vision: bool | None = None,
    ) -> dict[str, Any]:
        started = time.time()
        rounds = max(1, min(MAX_ROUNDS, int(rounds or DEFAULT_ROUNDS)))
        model = self._main_model()
        self.models.prepare(model)

        vision_model = ""
        if use_vision is None:
            use_vision = bool(self.settings.vision_enabled)
        if use_vision and self.models.vision_ok():
            vision_model = self.models.pick_vision()
        if use_vision and not vision_model:
            self._event(
                "vision",
                title="Sin modelo de vision",
                detail="No hay un modelo con vision instalado: solo podre medir pixeles y anatomia.",
                percent=16,
            )

        self._event(
            "phase",
            title="Escribir la ficha tecnica",
            detail=f"{model} traduce el encargo a valores que el motor puede dibujar.",
            percent=18,
        )
        base = {
            "species_id": brief.get("species_id") or "human",
            "body_type": brief.get("body_type") or "balanced",
            "style": brief.get("style") or "pixel",
            "perspective": brief.get("perspective") or "three_quarter",
            "resolution": DEFAULT_RESOLUTION,
            "height_px": DEFAULT_HEIGHT,
            "seed": 0,
        }
        raw = self._chat_json(
            system=prompts.character_system_prompt(),
            user=prompts.design_spec_user_prompt(
                request,
                brief=brief,
                answers=answers,
                resolution=DEFAULT_RESOLUTION,
                height_px=DEFAULT_HEIGHT,
            ),
            temperature=0.3,
            num_predict=1600,
        )
        spec_dict, warnings = validate_character_spec(raw, base)
        spec = _designer_spec(spec_from_ai(spec_dict, defaults=base))
        requested = species_lib.get(str(brief.get("species_id") or "human"))
        stance = brief.get("stance") or _ARCHETYPE_STANCE.get(
            requested.archetype, "custom"
        )
        needs_biped = (
            stance == "biped"
            and requested.family != "fantasy"
            and requested.archetype != "biped"
        )
        if needs_biped and spec.species_id != requested.id:
            spec.species_id = requested.id
            spec = normalize_spec(spec)
        if needs_biped:
            spec = normalize_spec(_biped_variant(spec, requested))
            self._event(
                "log",
                title="Postura bipeda aplicada",
                detail=(
                    f"El encargo pide que {requested.name.lower()} este de pie: se "
                    f"dibuja como antropomorfo y conserva orejas, hocico, pelaje y cola."
                ),
                percent=26,
                data={"requested_species": requested.id},
            )
        else:
            spec = _species_hue(spec)
        self._event(
            "log",
            title="Ficha propuesta",
            detail=_describe(spec),
            percent=28,
            data={"spec": spec.to_dict(), "warnings": warnings},
        )

        current = spec
        iterations: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        stop_reason = f"limite de {rounds} ronda{'s' if rounds > 1 else ''}"
        review = vision.VisionReview(False, "", {}, "sin revision visual")

        for round_no in range(1, rounds + 1):
            self._check()
            base_pct = 30 + int((round_no - 1) * 58 / rounds)
            self._event(
                "phase",
                title=f"Ronda {round_no} de {rounds} · dibujar",
                detail="El motor rasteriza la ficha por capas; la IA no toca los pixeles.",
                percent=base_pct,
            )
            doc, renderer = build_character(current)
            image = doc.composite()
            anatomy = anatomy_checks.check_renderer(
                renderer, strictness=self.settings.anatomy_strictness
            )
            tech = technical.analyse_image(image, palette=None, max_colors=40)
            self._event(
                "preview",
                title=f"Iteracion {round_no}",
                detail=f"anatomia {anatomy.score}/100 · tecnica {tech.score}/100",
                percent=base_pct + 2,
                image=image,
                round_no=round_no,
                data={"spec": current.to_dict()},
            )
            self._event(
                "measure",
                title=f"Medido en la ronda {round_no}",
                detail=_measure_text(anatomy, tech),
                percent=base_pct + 4,
                data={
                    "anatomy": anatomy.as_dict(),
                    "technical": tech.as_dict(),
                },
            )

            review = vision.VisionReview(False, "", {}, "vision desactivada")
            if vision_model:
                self._check()
                self._event(
                    "phase",
                    title=f"Ronda {round_no} · mirarse",
                    detail=f"{vision_model} observa el sprite ya renderizado.",
                    percent=base_pct + 6,
                )
                review = vision.review(
                    self.client,
                    vision_model,
                    image,
                    kind="sprite de personaje",
                    context=_vision_context(request, brief, current),
                    technical=tech.summary(),
                    anatomy=anatomy.summary(),
                    scale=4,
                )
                self._event(
                    "vision",
                    title=f"Revision visual de la ronda {round_no}",
                    detail=_vision_text(review),
                    percent=base_pct + 9,
                    data=review.as_dict(),
                )
            else:
                self._event(
                    "vision",
                    title="Sin revision visual",
                    detail="Solo se usan las medidas objetivas de anatomia y pixeles.",
                    percent=base_pct + 9,
                )

            score = combined_score(anatomy, tech, review)
            points = vision_score_of(review)
            vision_score = None if points is None else int(round(points))
            issues = _objective_issues(anatomy, tech)
            record = {
                "round": round_no,
                "score": score,
                "anatomy_score": anatomy.score,
                "technical_score": tech.score,
                "vision_score": vision_score,
                "issues": issues,
                "spec": current.to_dict(),
            }
            iterations.append(record)
            better = best is None
            if best is not None:
                if vision_score is not None and best["vision_score"] is None:
                    # Una ronda evaluada por vision completa a una que se quedo
                    # sin esa medida; no se comparan puntuaciones de distinta base.
                    better = True
                elif (vision_score is None) == (best["vision_score"] is None):
                    better = score > best["score"]
            if better:
                best = {
                    "score": score,
                    "anatomy_score": anatomy.score,
                    "technical_score": tech.score,
                    "spec": CharacterSpec.from_dict(current.to_dict()),
                    "image": image,
                    "round": round_no,
                    "issues": issues,
                    "vision_score": vision_score,
                }

            # Si se pidio vision, una ronda sin puntuacion visual no cumple el
            # criterio: solo se puede afirmar lo que se midio.
            criteria_ok = not issues and (
                (vision_score is not None and vision_score >= VISION_TARGET)
                if vision_model
                else True
            )
            if criteria_ok:
                stop_reason = "sin errores objetivos pendientes"
                if vision_score is not None:
                    stop_reason += f" y revision visual {vision_score}/100"
                self._event(
                    "log",
                    title="Criterio alcanzado",
                    detail=stop_reason
                    + ". No se declara perfeccion: es el mejor resultado medido.",
                    percent=base_pct + 12,
                )
                break
            if round_no >= rounds:
                break

            self._check()
            self._event(
                "phase",
                title=f"Ronda {round_no} · corregir",
                detail="La IA propone ajustes sobre la ficha; el motor vuelve a dibujar.",
                percent=base_pct + 11,
            )
            findings = _findings_text(anatomy, tech, review)
            self._event(
                "correction",
                title=f"Problemas a corregir tras la ronda {round_no}",
                detail=findings,
                percent=base_pct + 12,
            )
            scores_text = (
                f"anatomia {anatomy.score}/100 · tecnica {tech.score}/100 · "
                + (
                    f"vision {vision_score}/100"
                    if vision_score is not None
                    else "sin vision"
                )
            )
            try:
                rev_raw = self._chat_json(
                    system=prompts.BASE_RULES,
                    user=prompts.design_revision_user_prompt(
                        request=request,
                        brief=brief,
                        answers=answers,
                        spec_json=json.dumps(
                            nested_spec(current), ensure_ascii=False, indent=2
                        ),
                        findings=findings,
                        scores=scores_text,
                    ),
                    temperature=0.2,
                    num_predict=1600,
                )
            except OllamaError as exc:
                stop_reason = f"la correccion no pudo completarse: {exc}"
                self._event(
                    "error",
                    title="Correccion interrumpida",
                    detail=stop_reason,
                    percent=base_pct + 14,
                )
                break
            rev_raw = _merge_nested(rev_raw, nested_spec(current))
            rev_raw["species_id"] = current.species_id
            rev_dict, rev_warnings = validate_character_spec(
                rev_raw, nested_spec(current)
            )
            revised = _designer_spec(
                spec_from_ai(rev_dict, defaults=_flat_defaults(current))
            )
            if stance == "biped" and revised.species_id == "anthro":
                revised.legs = 2
                revised.arms = 2
                if requested.ears not in ("none", ""):
                    revised.ears = requested.ears
                revised = _species_hue(revised, requested)
            else:
                revised = _species_hue(revised)
            if revised.to_dict() == current.to_dict():
                stop_reason = "la IA no propuso cambios distintos"
                self._event(
                    "log",
                    title="Sin cambios aplicables",
                    detail="La correccion devolvio la misma ficha; se entrega lo medido.",
                    percent=base_pct + 14,
                )
                break
            self._event(
                "log",
                title=f"Ajustes aplicados para la ronda {round_no + 1}",
                detail=_diff_text(current, revised),
                percent=base_pct + 14,
                data={"spec": revised.to_dict(), "warnings": rev_warnings},
            )
            current = revised

        assert best is not None
        elapsed = time.time() - started
        report = _report(best, iterations, stop_reason, vision_model)
        self._event(
            "final",
            title="Entregable final",
            detail=(
                f"Puntuacion {best['score']}/100 · {report['verdict']}\n"
                f"Rondas: {len(iterations)} · {elapsed:.0f}s · "
                + (f"vision {vision_model}" if vision_model else "sin vision")
            ),
            percent=100,
            image=best["image"],
            round_no=best["round"],
            data={"report": report, "spec": best["spec"].to_dict()},
        )
        return {
            "request": request,
            "brief": brief,
            "answers": dict(answers),
            "spec": best["spec"].to_dict(),
            "final_image": best["image"],
            "report": report,
            "iterations": iterations,
            "model": model,
            "vision_model": vision_model,
            "seconds": round(elapsed, 1),
            "stop_reason": stop_reason,
            "best_round": best["round"],
        }


# ----------------------------------------------------------------------
# Textos reales para el panel de proceso
# ----------------------------------------------------------------------
def _describe(spec: CharacterSpec) -> str:
    profile = species_lib.get(spec.species_id)
    parts = [
        profile.name,
        spec.body_type,
        spec.style,
        spec.perspective,
        f"{spec.resolution}x{spec.resolution}",
        f"altura {spec.height_px}px",
    ]
    extras = []
    if spec.clothing and spec.clothing != "none":
        extras.append(f"ropa {spec.clothing}")
    if spec.helmet:
        extras.append("casco")
    if spec.cape:
        extras.append("capa")
    if spec.accessories:
        extras.append("accesorios: " + ", ".join(spec.accessories))
    if spec.traits:
        extras.append("rasgos: " + "; ".join(spec.traits))
    lines = [" · ".join(parts)]
    if spec.description:
        lines.append(spec.description)
    if extras:
        lines.append(" · ".join(extras))
    return "\n".join(lines)


def _measure_text(anatomy, tech) -> str:
    lines = [f"Anatomia: {anatomy.score}/100"]
    if anatomy.issues:
        lines.extend(f"- {issue.message}" for issue in anatomy.sorted_issues()[:5])
    else:
        lines.append("- sin problemas anatomicos objetivos")
    lines.append(f"Tecnica: {tech.score}/100")
    failures = tech.failures()
    if failures:
        lines.extend(f"- {c.label}: {c.detail}" for c in failures[:5])
    else:
        lines.append("- sin problemas tecnicos medidos")
    return "\n".join(lines)


def _vision_text(review) -> str:
    if not review.available:
        return f"Sin revision visual: {review.error or 'no disponible'}"
    critique = review.critique
    lines = [
        f"Puntuacion visual: {critique.get('score', '?')}/100 · "
        f"{critique.get('verdict') or 'sin veredicto'}"
    ]
    for label, key in (
        ("Anatomia", "anatomical_issues"),
        ("Lectura", "visual_issues"),
        ("Pixel", "technical_issues"),
        ("Correcciones", "corrections"),
    ):
        items = critique.get(key) or []
        if items:
            lines.append(f"{label}: " + "; ".join(items[:4]))
    artistic = critique.get("artistic_decisions") or []
    if artistic:
        lines.append("Decisiones artisticas: " + "; ".join(artistic[:3]))
    return "\n".join(lines)


def _objective_issues(anatomy, tech) -> list[str]:
    issues = [f"anatomia: {issue.message}" for issue in anatomy.sorted_issues()]
    issues += [f"tecnica: {check.label}: {check.detail}" for check in tech.failures()]
    return issues


def _findings_text(anatomy, tech, review) -> str:
    lines: list[str] = []
    for issue in anatomy.sorted_issues()[:6]:
        lines.append(f"[{issue.severity}] anatomia: {issue.message}")
    for check in tech.failures()[:6]:
        lines.append(f"[{check.severity}] tecnica: {check.label}: {check.detail}")
    if review.available:
        for key, label in (
            ("anatomical_issues", "vision/anatomia"),
            ("visual_issues", "vision/lectura"),
            ("technical_issues", "vision/pixel"),
            ("corrections", "vision/correccion"),
        ):
            for item in (review.critique.get(key) or [])[:4]:
                lines.append(f"{label}: {item}")
    return "\n".join(lines) or "sin problemas medidos"


def _vision_context(request: str, brief: dict[str, Any], spec: CharacterSpec) -> str:
    must = brief.get("must_have") or []
    lines = [f"Encargo: {request}", f"Resumen: {brief.get('summary', '')}"]
    if must:
        lines.append("Obligatorio: " + "; ".join(must[:5]))
    if spec.description:
        lines.append(f"Ficha: {spec.description}")
    lines.append(
        f"Especie {species_lib.get(spec.species_id).name} · "
        f"{spec.body_type} · {spec.perspective}"
    )
    return "\n".join(lines)


_DIFF_LABELS = {
    "species_id": "especie",
    "body_type": "complexion",
    "style": "estilo",
    "perspective": "vista",
    "expression": "expresion",
    "prop_head": "cabeza",
    "prop_torso": "tronco",
    "prop_legs": "piernas",
    "prop_arms": "brazos",
    "prop_build": "complexion fisica",
    "muscle": "musculo",
    "head_shape": "forma de cabeza",
    "head_size": "tamano de cabeza",
    "ears": "orejas",
    "snout": "hocico",
    "horns": "cuernos",
    "eye_count": "numero de ojos",
    "eye_style": "estilo de ojos",
    "mouth_style": "boca",
    "fur": "pelaje",
    "fur_pattern": "patron de pelaje",
    "scales": "escamas",
    "scale_pattern": "patron de escamas",
    "clothing": "ropa",
    "helmet": "casco",
    "cape": "capa",
    "accessories": "accesorios",
    "legs": "piernas",
    "arms": "brazos",
    "wings": "alas",
    "tail": "cola",
    "height_px": "altura",
    "resolution": "lienzo",
    "hue": "tono",
    "seed": "semilla",
}


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) or "ninguno"
    if isinstance(value, bool):
        return "si" if value else "no"
    return str(value)


def _diff_text(before: CharacterSpec, after: CharacterSpec) -> str:
    old = before.to_dict()
    new = after.to_dict()
    lines = []
    for key, label in _DIFF_LABELS.items():
        if key not in old or key not in new:
            continue
        if old[key] == new[key]:
            continue
        lines.append(f"{label}: {_format_value(old[key])} -> {_format_value(new[key])}")
    return "\n".join(lines) or "sin cambios visibles en la ficha"


def _report(
    best: dict[str, Any],
    iterations: list[dict[str, Any]],
    stop_reason: str,
    vision_model: str,
) -> dict[str, Any]:
    issues = list(best["issues"])
    if issues:
        verdict = (
            f"quedan {len(issues)} problemas objetivos medidos; "
            f"se entrega la mejor ronda ({best['score']}/100)"
        )
    elif best["vision_score"] is not None and best["vision_score"] < VISION_TARGET:
        verdict = (
            f"sin errores objetivos; la revision visual dio "
            f"{best['vision_score']}/100, con margen de mejora"
        )
    else:
        verdict = "sin errores objetivos medidos; no se declara perfeccion"
    cycles = [
        {
            "cycle": item["round"],
            "score": item["score"],
            "anatomy_score": item["anatomy_score"],
            "technical_score": item["technical_score"],
            "vision_score": item["vision_score"],
            "issues": item["issues"],
        }
        for item in iterations
    ]
    unsupported = sorted(
        {
            str(item)
            for item in best["spec"].accessories
            if str(item).lower().strip() not in SUPPORTED_ACCESSORIES
        }
    )
    stages = [
        {
            "name": "generacion",
            "ok": True,
            "detail": f"{len(iterations)} ronda(s) dibujadas por el motor",
        },
        {
            "name": "anatomica",
            "ok": not any(issue.startswith("anatomia") for issue in issues),
            "detail": f"mejor anatomia {best['anatomy_score']}/100",
        },
        {
            "name": "visual",
            "ok": bool(vision_model),
            "detail": (
                f"revisado con {vision_model}"
                if vision_model
                else "sin modelo de vision"
            ),
        },
        {
            "name": "tecnica",
            "ok": not any(issue.startswith("tecnica") for issue in issues),
            "detail": f"mejor tecnica {best['technical_score']}/100 · "
            f"combinada {best['score']}/100",
        },
        {
            "name": "comparacion",
            "ok": True,
            "detail": "puntuaciones por ronda: "
            + ", ".join(f"{item['round']}->{item['score']}" for item in iterations),
        },
        {"name": "correccion", "ok": True, "detail": stop_reason},
        {"name": "validacion", "ok": not issues, "detail": verdict},
    ]
    return {
        "score": best["score"],
        "verdict": verdict,
        "cycles": cycles,
        "objective_issues": issues,
        "artistic_notes": [
            "el estilo y la paleta son decisiones artisticas, no errores",
            "la revision visual es una opinion del modelo, no una medida",
        ],
        "stages": stages,
        "best_round": best["round"],
        "stop_reason": stop_reason,
        "unsupported_accessories": unsupported,
    }


__all__ = [
    "DesignCancelled",
    "DesignRunner",
    "nested_spec",
    "normalize_brief",
    "normalize_spec",
]
