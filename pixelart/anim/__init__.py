"""Animacion: planes, poses procedurales y generacion de fotogramas."""

from .plans import ACTIONS, AnimationPlan, build_plan, plan_points
from .generator import Animation, generate_animation, keyframes_custom

__all__ = [
    "ACTIONS",
    "AnimationPlan",
    "build_plan",
    "plan_points",
    "Animation",
    "generate_animation",
    "keyframes_custom",
]
