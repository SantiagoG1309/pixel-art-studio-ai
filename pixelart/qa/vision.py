"""Revision visual con el modelo de vision (opcional).

La IA **opina**; no mide. Por eso su informe se etiqueta como tal y nunca
sustituye a las metricas objetivas. Si no hay modelo de vision, o falla, se
devuelve un informe vacio con el motivo, sin inventar contenido.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from ..ai.ollama import OllamaClient, OllamaError
from ..ai.schemas import validate_critique


@dataclass
class VisionReview:
    available: bool = False
    model: str = ""
    critique: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def summary(self) -> str:
        if not self.available:
            return f"sin revision visual ({self.error or 'desactivada'})"
        issues = self.critique.get("anatomical_issues", []) + self.critique.get(
            "visual_issues", []
        )
        head = f"{self.model} · puntuacion {self.critique.get('score', '?')}"
        if not issues:
            return head + " · sin objeciones"
        return head + " · " + "; ".join(issues[:4])

    def as_dict(self) -> dict:
        return {
            "available": self.available,
            "model": self.model,
            "critique": self.critique,
            "error": self.error,
        }


def encode_image(image: np.ndarray, scale: int = 4) -> str:
    """PNG en base64, ampliado con vecino mas cercano para que el modelo vea."""
    if scale > 1:
        image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
    buf = io.BytesIO()
    Image.fromarray(image, "RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def review(
    client: OllamaClient,
    model: str,
    image: np.ndarray,
    *,
    kind: str = "sprite",
    context: str = "",
    technical: str = "",
    anatomy: str = "",
    scale: int = 4,
    timeout: int = 240,
) -> VisionReview:
    """Pide una critica al modelo de vision con la imagen adjunta."""
    if not model:
        return VisionReview(False, "", {}, "no hay modelo de vision seleccionado")
    from ..ai import prompts

    try:
        text = client.chat_text(
            model,
            [
                {"role": "system", "content": prompts.BASE_RULES},
                {
                    "role": "user",
                    "content": prompts.critique_prompt(
                        kind=kind,
                        context=context or "pixel art de un personaje",
                        technical=technical,
                        anatomy=anatomy,
                    ),
                },
            ],
            json_format=True,
            images=[encode_image(image, scale)],
            timeout=timeout,
            num_predict=900,
            temperature=0.25,
        )
    except OllamaError as exc:
        return VisionReview(False, model, {}, f"error de conexion: {exc}")
    except Exception as exc:  # noqa: BLE001
        return VisionReview(False, model, {}, f"error inesperado: {exc}")

    from ..ai.schemas import extract_json

    data = extract_json(text)
    if data is None:
        return VisionReview(False, model, {}, "el modelo no devolvio JSON valido")
    return VisionReview(True, model, validate_critique(data))
