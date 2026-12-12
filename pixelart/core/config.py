"""Configuracion de la aplicacion y rutas de datos.

Todo lo que se escribe en disco (proyectos, ajustes, cache) pasa por aqui,
para que la app sea portable y facil de respaldar.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field, fields
from pathlib import Path
from typing import Any

from .._version import APP_SLUG

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"


def app_data_dir() -> Path:
    """Directorio de datos del usuario (%APPDATA%/PixelArtStudioAI)."""
    base = os.environ.get("APPDATA") or os.environ.get("XDG_DATA_HOME")
    if base:
        root = Path(base) / "PixelArtStudioAI"
    else:
        root = Path.home() / ".pixel_art_studio_ai"
    root.mkdir(parents=True, exist_ok=True)
    return root


def projects_dir() -> Path:
    p = app_data_dir() / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    p = app_data_dir() / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def exports_dir() -> Path:
    p = Path.home() / "Documents" / "PixelArtStudioAI" / "exports"
    p.mkdir(parents=True, exist_ok=True)
    return p


CONFIG_PATH = app_data_dir() / "settings.json"


@dataclass
class Settings:
    """Ajustes persistentes de la aplicacion."""

    ollama_host: str = DEFAULT_OLLAMA_HOST
    main_model: str = ""
    vision_model: str = ""
    # Ejecucion secuencial: nunca dos modelos cargados si la RAM es justa.
    sequential_models: bool = True
    request_timeout: int = 240
    max_correction_cycles: int = 5
    autosave_seconds: int = 90
    default_game_resolution: int = 0  # 0 = sin restriccion
    pixels_per_unit: int = 16
    default_fps: int = 10
    sprite_target_height: int = 64
    theme: str = "dark"
    show_grid: bool = True
    grid_color: str = "#3a3f4b"
    last_project_id: str = ""
    last_page: str = "home"
    keep_versions: int = 25
    vision_enabled: bool = True
    anatomy_strictness: str = "normal"  # lax | normal | strict
    recent_projects: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or CONFIG_PATH
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in raw.items() if k in known}
        s = cls()
        for k, v in data.items():
            # Tipado defensivo: el JSON puede venir de otra version.
            current = getattr(s, k)
            try:
                if isinstance(current, bool):
                    setattr(s, k, bool(v))
                elif isinstance(current, int) and not isinstance(v, bool):
                    setattr(s, k, int(v))
                elif isinstance(current, list):
                    setattr(s, k, list(v))
                else:
                    setattr(s, k, v)
            except (TypeError, ValueError):
                continue
        return s

    def save(self, path: Path | None = None) -> None:
        path = path or CONFIG_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(path)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_singleton: Settings | None = None


def settings() -> Settings:
    """Instancia global de ajustes (cargada una vez)."""
    global _singleton
    if _singleton is None:
        _singleton = Settings.load()
    return _singleton


def save_settings(s: Settings | None = None) -> None:
    (s or settings()).save()
