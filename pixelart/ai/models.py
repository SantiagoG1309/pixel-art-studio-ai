"""Gestor de modelos: deteccion, capacidades, seleccion y RAM.

Objetivo en hardware CPU-only con 16 GB de RAM:

* Un unico modelo grande cargado a la vez (``sequential_models``).
* Elegir modelos pequenos por defecto.
* Conocer de antemano si el modelo de vision admite imagenes.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .ollama import ModelInfo, OllamaClient, OllamaError

# Orden de preferencia para el modelo de razonamiento (CPU / 16 GB).
MAIN_PREFERENCE = [
    "qwen3:4b",
    "qwen3:1.7b",
    "qwen3:8b",
    "qwen2.5:3b",
    "llama3.2:3b",
    "gemma3:4b",
    "phi4-mini:3.8b",
    "mistral:7b",
]

# Orden de preferencia para vision (calidad/RAM en CPU).
VISION_PREFERENCE = [
    "qwen2.5vl:3b",
    "qwen3-vl:2b",
    "granite3.2-vision:2b",
    "moondream:latest",
    "moondream",
    "llava:7b",
    "minicpm-v:8b",
]


@dataclass
class ManagerStatus:
    online: bool
    version: str = ""
    message: str = ""
    main_model: str = ""
    vision_model: str = ""
    vision_supported: bool = False
    installed: list[str] = field(default_factory=list)
    loaded: list[dict[str, Any]] = field(default_factory=list)
    memory_mb: float = 0.0
    ram_total_mb: float = 0.0


class ModelManager:
    """Estado de Ollama y reglas de seleccion de modelos."""

    def __init__(self, client: OllamaClient, settings=None) -> None:
        self.client = client
        self.settings = settings
        self._models: list[ModelInfo] = []
        self._enriched: dict[str, float] = {}
        self._cache: dict[str, ModelInfo] = {}
        self._lock = threading.RLock()
        self._last_refresh = 0.0

    # ------------------------------------------------------------------
    @staticmethod
    def _apply_cache(target: ModelInfo, source: ModelInfo) -> bool:
        """Reaplica a ``target`` los datos de ``/api/show`` ya consultados."""
        if not source.capabilities and not source.families:
            return False
        target.capabilities = list(source.capabilities)
        target.families = list(source.families)
        target.family = source.family or target.family
        target.parameter_size = source.parameter_size or target.parameter_size
        target.quantization = source.quantization or target.quantization
        target.context_length = max(target.context_length, source.context_length)
        if source.details:
            target.details = dict(source.details)
        return True

    def refresh(self, force: bool = False) -> list[ModelInfo]:
        with self._lock:
            if not force and (time.time() - self._last_refresh) < 5 and self._models:
                return self._models
            models = self.client.list_models()
            now = time.time()
            for model in models:
                cached = self._cache.get(model.name)
                stamp = self._enriched.get(model.name, 0.0)
                if cached and (now - stamp) <= 600:
                    # Un listado nuevo trae capacidades vacias: se recuperan
                    # del ultimo /api/show para no degradar el modelo de vision.
                    if self._apply_cache(model, cached):
                        continue
                try:
                    self.client.enrich(model)
                except OllamaError:
                    continue
                if model.capabilities or model.families:
                    self._enriched[model.name] = now
                    self._cache[model.name] = model
            self._models = models
            self._last_refresh = now
            return models

    def models(self) -> list[ModelInfo]:
        try:
            return self.refresh()
        except OllamaError:
            return self._models

    def find(self, name: str) -> ModelInfo | None:
        if not name:
            return None
        for model in self.models():
            if model.name == name:
                return model
        return None

    # ------------------------------------------------------------------
    def pick_main(self) -> str:
        models = self.models()
        names = {m.name: m for m in models}
        configured = getattr(self.settings, "main_model", "") if self.settings else ""
        if configured and configured in names:
            return configured
        for candidate in MAIN_PREFERENCE:
            if candidate in names:
                return candidate
        # Cualquier modelo sin vision, preferiblemente pequeno.
        text_models = [m for m in models if not m.supports_vision]
        if text_models:
            return sorted(text_models, key=lambda m: m.size)[0].name
        return models[0].name if models else ""

    def pick_vision(self) -> str:
        models = self.models()
        names = {m.name: m for m in models}
        configured = getattr(self.settings, "vision_model", "") if self.settings else ""
        if configured and configured in names and names[configured].supports_vision:
            return configured
        for candidate in VISION_PREFERENCE:
            if candidate in names and names[candidate].supports_vision:
                return candidate
        for model in models:
            if model.supports_vision:
                return model.name
        return ""

    def ensure_selection(self) -> tuple[str, str]:
        """Persiste en ajustes los modelos elegidos (si hay ajustes)."""
        main = self.pick_main()
        vision = self.pick_vision()
        if self.settings is not None:
            if (
                not self.settings.main_model
                or self.find(self.settings.main_model) is None
            ):
                self.settings.main_model = main
            if (
                not self.settings.vision_model
                or self.find(self.settings.vision_model) is None
            ):
                self.settings.vision_model = vision
        return main, vision

    def vision_ok(self, model_name: str | None = None) -> bool:
        name = model_name or self.pick_vision()
        info = self.find(name)
        return bool(info and info.supports_vision)

    # ------------------------------------------------------------------
    def status(self) -> ManagerStatus:
        from ..core.config import Settings

        ram_total = _total_ram_mb()
        try:
            version = self.client.version()
        except OllamaError as exc:
            return ManagerStatus(
                online=False,
                message=str(exc),
                ram_total_mb=ram_total,
            )
        try:
            models = self.refresh(force=True)
        except OllamaError as exc:
            return ManagerStatus(
                online=False, version=version, message=str(exc), ram_total_mb=ram_total
            )
        try:
            loaded = self.client.running()
        except OllamaError:
            loaded = []
        memory_mb = sum(float(m.get("size", 0)) / (1024**2) for m in loaded)
        main, vision = self.ensure_selection()
        return ManagerStatus(
            online=True,
            version=version,
            message=f"{len(models)} modelos instalados",
            main_model=main,
            vision_model=vision,
            vision_supported=self.vision_ok(vision),
            installed=[m.name for m in models],
            loaded=loaded,
            memory_mb=memory_mb,
            ram_total_mb=ram_total,
        )

    # ------------------------------------------------------------------
    def prepare(self, model: str) -> list[str]:
        """Libera otros modelos si la ejecucion es secuencial."""
        sequential = (
            getattr(self.settings, "sequential_models", True) if self.settings else True
        )
        if not sequential:
            return []
        return self.client.unload_all(keep=model)

    def free_memory(self) -> list[str]:
        return self.client.unload_all(keep=None)


def _total_ram_mb() -> float:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys / (1024**2)
    except Exception:  # pragma: no cover - plataformas no Windows
        pass
    return 0.0


def available_ram_mb() -> float:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullAvailPhys / (1024**2)
    except Exception:  # pragma: no cover
        pass
    return 0.0
