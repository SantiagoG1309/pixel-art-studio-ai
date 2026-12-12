"""Pixel Art Studio AI.

Estudio local de diseño de Pixel Art asistido por IA (Ollama) para
Windows, sin GPU dedicada.

El paquete esta dividido en capas independientes de la interfaz:

    core/     tipos de datos, imagen, paletas, documentos, undo
    ai/       cliente de Ollama, gestor de modelos, prompts, esquemas, cola
    anatomy/  biblioteca de especies, esqueletos, cinematica, validacion
    gfx/      rasterizador pixel-perfect, constructor de personajes
    anim/     planificacion y generacion de animaciones
    qa/       control de calidad de 7 etapas
    export/   exportadores Unity / Godot / GameMaker / generico
    db/       persistencia SQLite (proyectos, versiones, animaciones)
    ui/       interfaz PySide6

Solo `ui` importa PySide6. Todo lo demas es testeable sin Qt.
"""

from ._version import __version__, APP_NAME

__all__ = ["__version__", "APP_NAME"]
