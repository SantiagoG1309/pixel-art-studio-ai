"""Parseo y validacion de las respuestas estructuradas de la IA.

Los modelos pequenos fallan: devuelven JSON con comas colgando, texto
alrededor o tipos incorrectos. Este modulo convierte cualquier respuesta en
un diccionario seguro, con valores por defecto explicitos. **Nunca** se
inventan resultados: si un campo falta, se marca como ausente.
"""

from __future__ import annotations

import json
import re
from typing import Any

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def extract_json(text: str) -> dict[str, Any] | None:
    """Extrae el primer objeto JSON valido de una respuesta de modelo."""
    if not text:
        return None
    text = text.strip()
    candidates: list[str] = []
    m = _JSON_BLOCK.search(text)
    if m:
        candidates.append(m.group(1))
    candidates.append(text)
    # Recorte por llaves equilibradas (ignora llaves dentro de cadenas).
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : i + 1])
                    break
    for candidate in candidates:
        for attempt in (candidate, _repair(candidate)):
            try:
                data = json.loads(attempt)
                if isinstance(data, dict):
                    return data
                if isinstance(data, list) and data and isinstance(data[0], dict):
                    return {"items": data}
            except json.JSONDecodeError:
                continue
    return None


def _repair(text: str) -> str:
    """Arreglos conservadores de JSON malformado por modelos pequenos."""
    fixed = text
    fixed = fixed.replace("\u201c", '"').replace("\u201d", '"')
    fixed = fixed.replace("\u2018", "'").replace("\u2019", "'")
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)  # comas colgantes
    fixed = re.sub(r"//.*?$", "", fixed, flags=re.M)  # comentarios
    fixed = re.sub(r"(?<![\"\\d])\bNaN\b", "null", fixed)
    return fixed


# ----------------------------------------------------------------------
# Coercion tipada
# ----------------------------------------------------------------------
def as_int(
    value: Any, default: int, lo: int | None = None, hi: int | None = None
) -> int:
    try:
        if isinstance(value, bool):
            raise TypeError
        out = int(float(value))
    except (TypeError, ValueError):
        out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def as_float(
    value: Any, default: float, lo: float | None = None, hi: float | None = None
) -> float:
    try:
        out = float(value)
        if out != out:  # NaN
            raise ValueError
    except (TypeError, ValueError):
        out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def as_str(value: Any, default: str = "", max_len: int = 400) -> str:
    if value is None:
        return default
    out = str(value).strip()
    return out[:max_len] if out else default


def as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "si", "sí", "yes", "y"}
    return default


def as_str_list(value: Any, limit: int = 40, max_len: int = 240) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = [p.strip(" -•\t") for p in re.split(r"[\n;]+", value)]
        return [p[:max_len] for p in parts if p][:limit]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, dict):
                item = (
                    item.get("text")
                    or item.get("description")
                    or item.get("name")
                    or ""
                )
            s = as_str(item, "", max_len)
            if s:
                out.append(s)
        return out[:limit]
    return []


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


# ----------------------------------------------------------------------
# Esquemas de dominio
# ----------------------------------------------------------------------
def validate_design_brief(data: dict[str, Any]) -> dict[str, Any]:
    """Normaliza el analisis de un encargo y sus preguntas de aclaracion.

    Solo se aceptan preguntas con dos o mas opciones concretas: una pregunta
    sin opciones no ayuda al usuario y se descarta.
    """
    questions: list[dict[str, Any]] = []
    raw = data.get("questions") or data.get("preguntas") or []
    if isinstance(raw, dict):
        raw = [raw]
    if isinstance(raw, list):
        for index, item in enumerate(raw):
            if len(questions) >= 3:
                break
            if not isinstance(item, dict):
                continue
            question = as_str(item.get("question") or item.get("text"), "", 240)
            if not question:
                continue
            options = as_str_list(
                item.get("options") or item.get("opciones"), limit=4, max_len=120
            )
            if len(options) < 2:
                continue
            questions.append(
                {
                    "id": as_str(item.get("id"), f"q{index + 1}", 24),
                    "question": question,
                    "why": as_str(item.get("why") or item.get("reason"), "", 240),
                    "options": options,
                    "allow_custom": as_bool(item.get("allow_custom"), True),
                }
            )
    return {
        "summary": as_str(data.get("summary") or data.get("resumen"), "", 400),
        "species_id": as_str(data.get("species_id"), "human", 64).lower(),
        "species_reason": as_str(
            data.get("species_reason") or data.get("reason"), "", 300
        ),
        "role": as_str(data.get("role") or data.get("funcion"), "", 120),
        "mood": as_str(data.get("mood") or data.get("tono"), "", 120),
        "must_have": as_str_list(
            data.get("must_have") or data.get("required"), limit=10, max_len=160
        ),
        "avoid": as_str_list(
            data.get("avoid") or data.get("evitar"), limit=10, max_len=160
        ),
        "body_type": as_str(data.get("body_type"), "balanced", 32).lower(),
        "style": as_str(data.get("style"), "pixel", 32).lower(),
        "perspective": as_str(data.get("perspective"), "three_quarter", 32).lower(),
        "expression": as_str(data.get("expression"), "neutral", 32).lower(),
        "palette_hint": as_str(
            data.get("palette_hint") or data.get("palette"), "", 200
        ),
        "stance": as_str(data.get("stance"), "", 24).lower(),
        "confidence": as_float(data.get("confidence"), 0.6, 0.0, 1.0),
        "questions": questions,
        "notes": as_str(data.get("notes"), "", 600),
    }


def validate_character_spec(
    data: dict[str, Any], base: dict[str, Any] | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Normaliza la especificacion de personaje devuelta por el modelo.

    ``base`` contiene los valores del formulario del usuario: tienen prioridad
    cuando el modelo no aporta nada (la IA nunca sobrescribe sin motivo).
    """
    warnings: list[str] = []
    base = base or {}
    out: dict[str, Any] = {}

    def pick(key: str, default: Any) -> Any:
        if key in data and data[key] not in (None, "", []):
            return data[key]
        if key in base and base[key] not in (None, "", []):
            warnings.append(f"campo '{key}' tomado del formulario")
            return base[key]
        warnings.append(
            f"campo '{key}' ausente en la respuesta; usando valor por defecto"
        )
        return default

    out["species_id"] = as_str(pick("species_id", "human"), "human", 64).lower()
    out["body_type"] = as_str(pick("body_type", "balanced"), "balanced", 32).lower()
    out["style"] = as_str(pick("style", "pixel"), "pixel", 32).lower()
    out["perspective"] = as_str(
        pick("perspective", "three_quarter"), "three_quarter", 32
    ).lower()
    out["expression"] = as_str(pick("expression", "neutral"), "neutral", 32).lower()
    out["description"] = as_str(pick("description", ""), "", 900)
    out["palette_name"] = as_str(pick("palette_name", "auto"), "auto", 40)

    proportions = as_dict(pick("proportions", {}))
    out["proportions"] = {
        "head": as_float(proportions.get("head"), 0.55, 0.35, 2.4),
        "torso": as_float(proportions.get("torso"), 1.0, 0.5, 1.8),
        "legs": as_float(proportions.get("legs"), 1.0, 0.4, 1.9),
        "arms": as_float(proportions.get("arms"), 1.0, 0.4, 1.9),
        "build": as_float(proportions.get("build"), 1.0, 0.55, 1.7),
        "muscle": as_float(proportions.get("muscle"), 0.5, 0.0, 1.0),
    }

    head = as_dict(pick("head", {}))
    out["head"] = {
        "shape": as_str(head.get("shape"), "round", 24),
        "ears": as_str(head.get("ears"), "none", 24),
        "snout": as_str(head.get("snout"), "none", 24),
        "horns": as_str(head.get("horns"), "none", 24),
        "size": as_float(head.get("size"), 1.0, 0.5, 2.2),
    }

    eyes = as_dict(pick("eyes", {}))
    out["eyes"] = {
        "count": as_int(eyes.get("count"), 2, 1, 8),
        "style": as_str(eyes.get("style"), "round", 24),
        "color": as_str(eyes.get("color"), "", 24),
    }

    mouth = as_dict(pick("mouth", {}))
    out["mouth"] = {"style": as_str(mouth.get("style"), "line", 24)}

    fur = as_dict(pick("fur", {}))
    out["fur"] = {
        "enabled": as_bool(fur.get("enabled"), False),
        "pattern": as_str(fur.get("pattern"), "plain", 24),
        "length": as_str(fur.get("length"), "short", 24),
    }

    scales = as_dict(pick("scales", {}))
    out["scales"] = {
        "enabled": as_bool(scales.get("enabled"), False),
        "pattern": as_str(scales.get("pattern"), "plain", 24),
    }

    clothing = as_dict(pick("clothing", {}))
    out["clothing"] = {
        "type": as_str(clothing.get("type"), "none", 32),
        "colors": as_str(clothing.get("colors"), "", 40),
        "cape": as_bool(clothing.get("cape"), False),
        "helmet": as_bool(clothing.get("helmet"), False),
    }

    out["accessories"] = as_str_list(pick("accessories", []), limit=6, max_len=40)
    out["limbs"] = {
        "legs": as_int(as_dict(pick("limbs", {})).get("legs"), 2, 0, 8),
        "arms": as_int(as_dict(pick("limbs", {})).get("arms"), 2, 0, 8),
        "wings": as_int(as_dict(pick("limbs", {})).get("wings"), 0, 0, 4),
        "tail": as_int(as_dict(pick("limbs", {})).get("tail"), 0, 0, 3),
    }
    out["height_px"] = as_int(pick("height_px", 48), 48, 12, 192)
    out["resolution"] = as_int(pick("resolution", 64), 64, 16, 256)
    out["seed"] = as_int(pick("seed", 0), 0, 0, 2**31 - 1)
    out["hue"] = as_float(pick("hue", 0.08), 0.08, 0.0, 1.0)
    conf = as_float(data.get("confidence"), 0.6, 0.0, 1.0)
    out["confidence"] = conf
    out["ai_notes"] = as_str(data.get("notes"), "", 600)
    return out, warnings


def validate_animation_plan(
    data: dict[str, Any], defaults: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    out: dict[str, Any] = {}
    out["action"] = as_str(
        data.get("action"), defaults.get("action", "custom"), 40
    ).lower()
    out["species_id"] = as_str(
        data.get("species_id"), defaults.get("species_id", "human"), 64
    ).lower()
    out["body_structure"] = as_str(
        data.get("body_structure"), defaults.get("body_structure", ""), 400
    )
    out["main_motion"] = as_str(
        data.get("main_motion"), defaults.get("main_motion", ""), 400
    )
    out["contacts"] = as_str_list(
        data.get("contacts") or data.get("contact_poses"), 12, 160
    )
    out["anticipation"] = as_str(
        data.get("anticipation"), defaults.get("anticipation", ""), 300
    )
    out["development"] = as_str(
        data.get("development"), defaults.get("development", ""), 300
    )
    out["recovery"] = as_str(data.get("recovery"), defaults.get("recovery", ""), 300)
    out["frame_count"] = as_int(
        data.get("frame_count"), defaults.get("frame_count", 6), 2, 24
    )
    out["fps"] = as_int(data.get("fps"), defaults.get("fps", 8), 1, 60)
    out["loop"] = as_bool(data.get("loop"), defaults.get("loop", True))
    out["notes"] = as_str(data.get("notes"), "", 600)
    keys = [
        k
        for k in ("contacts", "main_motion", "anticipation", "development", "recovery")
    ]
    missing = [k for k in keys if not out.get(k)]
    if missing:
        warnings.append("plan incompleto, campos vacios: " + ", ".join(missing))
    return out, warnings


def validate_critique(data: dict[str, Any]) -> dict[str, Any]:
    out = {
        "score": as_int(data.get("score") or data.get("overall_score"), 50, 0, 100),
        "verdict": as_str(data.get("verdict"), "", 300),
        "anatomical_issues": as_str_list(data.get("anatomical_issues"), 16),
        "visual_issues": as_str_list(data.get("visual_issues"), 16),
        "technical_issues": as_str_list(data.get("technical_issues"), 16),
        "artistic_decisions": as_str_list(data.get("artistic_decisions"), 16),
        "corrections": as_str_list(
            data.get("corrections") or data.get("recommended_corrections"), 16
        ),
        "frame_notes": as_str_list(data.get("frame_notes"), 32),
        "confidence": as_float(data.get("confidence"), 0.5, 0.0, 1.0),
    }
    return out


def validate_sheet_analysis(data: dict[str, Any]) -> dict[str, Any]:
    anims = []
    raw = data.get("animations")
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            anims.append(
                {
                    "name": as_str(entry.get("name"), "anim", 40),
                    "row": as_int(entry.get("row"), 0, 0, 64),
                    "start": as_int(
                        entry.get("start")
                        if "start" in entry
                        else entry.get("start_frame"),
                        0,
                        0,
                        512,
                    ),
                    "count": as_int(
                        entry.get("count") or entry.get("frames"), 1, 1, 256
                    ),
                    "fps": as_int(entry.get("fps"), 8, 1, 60),
                }
            )
    grid = as_dict(data.get("grid"))
    return {
        "rows": as_int(grid.get("rows") or data.get("rows"), 1, 1, 128),
        "cols": as_int(grid.get("cols") or data.get("cols"), 1, 1, 128),
        "cell_width": as_int(
            grid.get("cell_width") or data.get("cell_width"), 0, 0, 4096
        ),
        "cell_height": as_int(
            grid.get("cell_height") or data.get("cell_height"), 0, 0, 4096
        ),
        "margin_x": as_int(grid.get("margin_x") or data.get("margin_x"), 0, 0, 512),
        "margin_y": as_int(grid.get("margin_y") or data.get("margin_y"), 0, 0, 512),
        "spacing_x": as_int(grid.get("spacing_x") or data.get("spacing_x"), 0, 0, 512),
        "spacing_y": as_int(grid.get("spacing_y") or data.get("spacing_y"), 0, 0, 512),
        "animations": anims,
        "notes": as_str(data.get("notes"), "", 600),
    }


def validate_comparison(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary": as_str(data.get("summary"), "", 600),
        "differences": as_str_list(data.get("differences"), 24),
        "proportion_notes": as_str_list(data.get("proportion_notes"), 16),
        "palette_notes": as_str_list(data.get("palette_notes"), 16),
        "recommendations": as_str_list(data.get("recommendations"), 24),
        "scores": {
            "anatomy": as_int(as_dict(data.get("scores")).get("anatomy"), 50, 0, 100),
            "consistency": as_int(
                as_dict(data.get("scores")).get("consistency"), 50, 0, 100
            ),
            "readability": as_int(
                as_dict(data.get("scores")).get("readability"), 50, 0, 100
            ),
        },
    }


def validate_selection_edit(data: dict[str, Any]) -> dict[str, Any]:
    """Instrucciones de edicion sobre una region seleccionada."""
    ops = []
    raw = data.get("operations")
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            op = as_str(entry.get("op"), "", 24).lower()
            if op not in {
                "recolor",
                "draw_line",
                "draw_rect",
                "fill",
                "shade",
                "outline",
                "clear",
                "dither",
                "add_pixels",
            }:
                continue
            ops.append(
                {
                    "op": op,
                    "color": as_str(entry.get("color"), "", 20),
                    "color2": as_str(entry.get("color2"), "", 20),
                    "x0": as_int(entry.get("x0"), 0, 0, 4096),
                    "y0": as_int(entry.get("y0"), 0, 0, 4096),
                    "x1": as_int(entry.get("x1"), 0, 0, 4096),
                    "y1": as_int(entry.get("y1"), 0, 0, 4096),
                    "thickness": as_int(entry.get("thickness"), 1, 1, 32),
                    "target": as_str(entry.get("target"), "", 24).lower(),
                    "alpha": as_int(entry.get("alpha"), 255, 0, 255),
                }
            )
    elif isinstance(data.get("operations"), str):
        # Algunos modelos devuelven una lista en texto.
        try:
            parsed = json.loads(data["operations"])
            if isinstance(parsed, list):
                return validate_selection_edit({"operations": parsed})
        except (json.JSONDecodeError, TypeError):
            pass
    return {
        "operations": ops,
        "explanation": as_str(data.get("explanation"), "", 400),
    }
