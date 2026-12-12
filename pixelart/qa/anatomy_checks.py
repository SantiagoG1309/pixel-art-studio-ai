"""Puente entre el validador anatomico y la generacion de personajes."""

from __future__ import annotations

from ..anatomy.validation import (
    AnatomyReport,
    Issue,
    validate_animation,
    validate_pose,
    validate_segments,
)
from ..gfx.character import CharacterRenderer, CharacterSpec


def check_spec(spec: CharacterSpec, *, strictness: str = "normal") -> AnatomyReport:
    """Valida la pose de reposo de un personaje especificado."""
    renderer = CharacterRenderer(spec)
    return validate_pose(renderer.skeleton, strictness=strictness)


def check_renderer(
    renderer: CharacterRenderer, *, strictness: str = "normal"
) -> AnatomyReport:
    return validate_pose(renderer.skeleton, strictness=strictness)


def check_animation(
    renderer: CharacterRenderer,
    poses: list[dict],
    *,
    strictness: str = "normal",
) -> tuple[AnatomyReport, list[AnatomyReport]]:
    """Valida todas las poses de una animacion generada."""
    angles = [pose.get("angles", {}) for pose in poses]
    return validate_animation(renderer.skeleton, angles, strictness=strictness)


__all__ = [
    "AnatomyReport",
    "Issue",
    "check_spec",
    "check_renderer",
    "check_animation",
    "validate_pose",
    "validate_segments",
]
