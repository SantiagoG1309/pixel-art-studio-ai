"""Exportadores para motores de juego.

Regla comun: **nunca se reescala ni se reencoda** la imagen del usuario. Se
escribe el PNG original, una hoja de sprites con la rejilla exacta y un archivo
de metadatos que el motor entiende.
"""

from .generic import ExportResult, export_manifest, export_sprites
from .godot import export_godot
from .gamemaker import export_gamemaker
from .unity import export_unity

__all__ = [
    "ExportResult",
    "export_sprites",
    "export_manifest",
    "export_unity",
    "export_godot",
    "export_gamemaker",
]
