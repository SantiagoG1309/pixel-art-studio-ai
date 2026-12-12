"""Control de calidad: mediciones objetivas, anatomia y revision visual."""

from .pipeline import QAReport, Stage, evaluate_animation, evaluate_character
from .technical import (
    Check,
    TechnicalReport,
    analyse_frames,
    analyse_image,
    compare_animations,
    compare_frames,
)

__all__ = [
    "QAReport",
    "Stage",
    "evaluate_character",
    "evaluate_animation",
    "Check",
    "TechnicalReport",
    "analyse_image",
    "analyse_frames",
    "compare_frames",
    "compare_animations",
]
