"""Estado compartido de la aplicacion.

Un unico objeto guarda la biblioteca, los ajustes, el cliente de Ollama, la cola
de tareas y el personaje/animacion activos. Las paginas se suscriben a sus
senales; nunca hablan entre ellas directamente.
"""

from __future__ import annotations

import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal

from ..ai.models import ManagerStatus, ModelManager
from ..ai.ollama import OllamaClient, OllamaError
from ..ai.tasks import TaskQueue, make_character_task
from ..anim.generator import Animation, generate_animation
from ..anim.plans import AnimationPlan, build_plan
from ..core.config import (
    Settings,
    exports_dir,
    projects_dir,
    save_settings,
    settings as load_settings,
)
from ..core.document import PixelDocument
from ..core.palette import Palette
from ..core.spritesheet import SheetGrid
from ..db import Library
from ..gfx.character import (
    CharacterRenderer,
    CharacterSpec,
    build_character,
    spec_from_ai,
)


@dataclass
class CharacterState:
    name: str = "Sin nombre"
    character_id: str | None = None
    spec: CharacterSpec = field(default_factory=CharacterSpec)
    document: PixelDocument | None = None
    renderer: CharacterRenderer | None = None
    source: str = "manual"  # manual | ia | importado


class AppState(QObject):
    """Nucleo compartido de la interfaz."""

    character_changed = Signal()
    animation_changed = Signal()
    sheet_changed = Signal()
    project_changed = Signal()
    models_changed = Signal()
    tasks_changed = Signal()
    task_progress = Signal(str)
    task_finished = Signal(str, object)
    task_failed = Signal(str, str)
    status_message = Signal(str)
    toast = Signal(str)
    busy_changed = Signal(bool)
    cancel_requested = Signal()
    evaluation_ready = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.settings: Settings = load_settings()
        self.library = Library()
        self.client = OllamaClient(
            host=self.settings.ollama_host, timeout=self.settings.request_timeout
        )
        self.models = ModelManager(self.client, self.settings)
        self.tasks = TaskQueue(self.client, self.models)

        self.status: ManagerStatus = ManagerStatus(
            online=False, message="sin comprobar"
        )
        self.character = CharacterState()
        self.animation: Animation | None = None
        self.animation_name: str = ""
        self.animation_documents: list[PixelDocument] = []
        self.animation_plan: AnimationPlan | None = None
        self.animation_id: str | None = None
        self.sheet_image = None
        self.sheet_grid = SheetGrid()
        self.sheet_frames: list = []
        self.sheet_name: str = ""
        self.last_evaluation: dict[str, Any] | None = None
        self.history: list[str] = []

        self.tasks.on_change = self._on_tasks_change
        self.tasks.on_idle = lambda: self.busy_changed.emit(False)
        self.tasks.start()

        self._models_busy = threading.Lock()
        self._refresh_models_async()
        self._autosave = QTimer(self)
        self._autosave.setInterval(max(20, self.settings.autosave_seconds) * 1000)
        self._autosave.timeout.connect(self.autosave)
        self._autosave.start()

        if self.settings.last_project_id:
            self.library.open_project(self.settings.last_project_id)
        self.library.ensure_project()

    # ------------------------------------------------------------------
    # Estado del sistema
    # ------------------------------------------------------------------
    def refresh_models(self, *, blocking: bool = False) -> ManagerStatus:
        try:
            self.status = self.models.status()
        except OllamaError as exc:
            self.status = ManagerStatus(online=False, message=str(exc))
        except Exception as exc:  # noqa: BLE001
            self.status = ManagerStatus(online=False, message=f"error: {exc}")
        self.models_changed.emit()
        return self.status

    def _refresh_models_async(self) -> None:
        def work() -> None:
            status = self.refresh_models(blocking=True)
            # La senal se emite desde el hilo principal mediante QTimer.
            QTimer.singleShot(0, self.models_changed.emit)

        if not self._models_busy.acquire(blocking=False):
            return

        def runner() -> None:
            try:
                work()
            finally:
                self._models_busy.release()

        threading.Thread(target=runner, name="ollama-status", daemon=True).start()

    @property
    def main_model(self) -> str:
        return self.status.main_model or self.settings.main_model

    @property
    def vision_model(self) -> str:
        return self.status.vision_model or self.settings.vision_model

    def ollama_online(self) -> bool:
        return bool(self.status.online)

    # ------------------------------------------------------------------
    # Proyecto
    # ------------------------------------------------------------------
    def ensure_project(self) -> str:
        pid = self.library.ensure_project()
        self.settings.last_project_id = pid
        return pid

    def project_name(self) -> str:
        project = self.library.project()
        return str(project.get("name", "Sin proyecto")) if project else "Sin proyecto"

    def new_project(self, name: str, kind: str = "character") -> str:
        pid = self.library.new_project(name, kind=kind)
        self.settings.last_project_id = pid
        save_settings(self.settings)
        self.project_changed.emit()
        return pid

    def open_project(self, project_id: str) -> bool:
        if not self.library.open_project(project_id):
            return False
        self.settings.last_project_id = project_id
        save_settings(self.settings)
        self.project_changed.emit()
        return True

    def delete_project(self, project_id: str) -> None:
        self.library.delete_project(project_id)
        if self.settings.last_project_id == project_id:
            self.settings.last_project_id = ""
        self.project_changed.emit()

    # ------------------------------------------------------------------
    # Personaje
    # ------------------------------------------------------------------
    def new_character(
        self, spec: CharacterSpec | None = None, *, name: str = "Sin nombre"
    ) -> None:
        spec = spec or CharacterSpec(species_id="human")
        doc, renderer = build_character(spec)
        self.character = CharacterState(
            name=name,
            spec=renderer.spec,
            document=doc,
            renderer=renderer,
            source="manual",
        )
        self.character_changed.emit()

    def render_character(
        self, spec: CharacterSpec | None = None, *, keep_name: bool = True
    ) -> None:
        spec = spec or self.character.spec
        doc, renderer = build_character(spec)
        name = self.character.name if keep_name else "Sin nombre"
        self.character = CharacterState(
            name=name,
            character_id=self.character.character_id,
            spec=renderer.spec,
            document=doc,
            renderer=renderer,
            source=self.character.source,
        )
        self.character_changed.emit()

    def set_document(self, document: PixelDocument) -> None:
        self.character.document = document
        self.character_changed.emit()

    def character_image(self):
        doc = self.character.document
        return doc.composite() if doc is not None else None

    def ficha(self) -> str:
        return self.character.spec.ficha()

    def save_character(self, *, note: str = "") -> str | None:
        doc = self.character.document
        if doc is None:
            return None
        cid = self.library.save_character(
            self.character.name,
            self.character.spec,
            doc,
            character_id=self.character.character_id,
            note=note,
            keep_versions=self.settings.keep_versions,
        )
        self.character.character_id = cid
        self.toast.emit(f"personaje guardado · {self.character.name}")
        return cid

    def autosave(self) -> None:
        if self.character.document is None:
            return
        if not self.character.character_id:
            return
        try:
            self.save_character(note="autoguardado")
        except Exception as exc:  # noqa: BLE001
            self.status_message.emit(f"autoguardado fallido: {exc}")

    def open_character(self, character_id: str) -> bool:
        entry = self.library.load_character(character_id)
        if entry is None:
            return False
        renderer = CharacterRenderer(entry.spec)
        self.character = CharacterState(
            name=entry.name,
            character_id=entry.id,
            spec=entry.spec,
            document=entry.document,
            renderer=renderer,
            source="manual",
        )
        self.character_changed.emit()
        return True

    # ------------------------------------------------------------------
    # IA
    # ------------------------------------------------------------------
    def generate_character_with_ai(
        self,
        description: str,
        *,
        species_id: str,
        body_type: str,
        style: str,
        perspective: str,
        resolution: int,
        height_px: int,
        seed: int,
        on_done: Callable[[dict], None] | None = None,
    ) -> bool:
        if not self.ollama_online():
            self.task_failed.emit("disenador", "Ollama no esta disponible")
            return False
        if self.tasks.busy():
            self.toast.emit("hay una tarea de IA en curso; espera a que termine")
            return False
        task = make_character_task(
            description,
            species_id=species_id,
            body_type=body_type,
            style=style,
            perspective=perspective,
            resolution=resolution,
            height_px=height_px,
            seed=seed,
        )

        def done(result: dict[str, Any]) -> None:
            try:
                spec = spec_from_ai(
                    result,
                    defaults={
                        "species_id": species_id,
                        "body_type": body_type,
                        "style": style,
                        "perspective": perspective,
                        "resolution": resolution,
                        "height_px": height_px,
                        "seed": seed,
                    },
                )
                doc, renderer = build_character(spec)
                self.character = CharacterState(
                    name=self.character.name,
                    character_id=self.character.character_id,
                    spec=renderer.spec,
                    document=doc,
                    renderer=renderer,
                    source="ia",
                )
                self.character_changed.emit()
                warnings = result.get("warnings") or []
                text = "personaje generado con IA"
                if warnings:
                    text += f" · {len(warnings)} avisos"
                self.toast.emit(text)
                if on_done is not None:
                    on_done(result)
            except Exception as exc:  # noqa: BLE001
                self.task_failed.emit("disenador", str(exc))

        self.tasks.submit(
            "generar personaje con IA",
            task,
            on_done=done,
            on_error=lambda exc: self.task_failed.emit("disenador", str(exc)),
            on_progress=self.task_progress.emit,
        )
        self.busy_changed.emit(True)
        return True

    # ------------------------------------------------------------------
    # Animacion
    # ------------------------------------------------------------------
    def plan_animation(
        self,
        *,
        action: str,
        frame_count: int,
        fps: int,
        loop: bool = True,
        extra: str = "",
    ) -> AnimationPlan:
        spec = self.character.spec
        return build_plan(
            action=action,
            species_id=spec.species_id,
            frame_count=frame_count,
            fps=fps,
            loop=loop,
            custom_notes=extra,
        )

    def generate_animation(
        self, plan: AnimationPlan, *, name: str | None = None
    ) -> Animation:
        animation = generate_animation(self.character.spec, plan)
        self.animation = animation
        self.animation_name = name or plan.action
        self.animation_changed.emit()
        return animation

    def open_animation_row(self, row: dict[str, Any]) -> None:
        """Carga una animacion ya guardada (documentos + plan) para editarla."""
        docs: list[PixelDocument] = list(row.get("documents") or [])
        plan: AnimationPlan | None = row.get("plan_obj")
        self.animation_plan = plan
        self.animation_id = str(row.get("id", "")) or None
        self.animation_name = str(row.get("name", "animacion"))
        if docs:
            width, height = docs[0].width, docs[0].height
            animation = Animation(
                plan=plan
                or build_plan(
                    action="custom", species_id=self.character.spec.species_id
                ),
                width=width,
                height=height,
                poses=[],
                layers=[[layer.clone() for layer in doc.layers] for doc in docs],
                palette=docs[0].palette,
            )
            animation._cache = [
                animation.frame(i) for i in range(len(animation.layers))
            ]
            self.animation = animation
        else:
            self.animation = None
        self.animation_documents = docs
        self.animation_changed.emit()

    def save_animation(self) -> str | None:
        if self.animation is None:
            return None
        aid = self.library.save_animation(
            self.animation_name or "animacion",
            self.animation,
            character_id=self.character.character_id,
            animation_id=getattr(self, "animation_id", None),
        )
        self.animation_id = aid
        self.toast.emit("animacion guardada")
        return aid

    # ------------------------------------------------------------------
    # Hoja de sprites
    # ------------------------------------------------------------------
    def set_sheet(
        self,
        image,
        grid: SheetGrid,
        frames: list,
        *,
        name: str = "hoja",
    ) -> None:
        self.sheet_image = image
        self.sheet_grid = grid
        self.sheet_frames = list(frames)
        self.sheet_name = name
        self.sheet_changed.emit()

    def save_sheet(self) -> str | None:
        if self.sheet_image is None:
            return None
        sid = self.library.save_sheet(
            self.sheet_name or "hoja",
            self.sheet_image,
            self.sheet_grid,
            self.sheet_frames,
        )
        self.toast.emit("hoja guardada")
        return sid

    # ------------------------------------------------------------------
    # Tareas
    # ------------------------------------------------------------------
    def submit(
        self,
        name: str,
        fn,
        *,
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> int:
        if not self.ollama_online():
            self.task_failed.emit(name, "Ollama no esta disponible")
            return 0

        def done(result: Any) -> None:
            self.task_finished.emit(name, result)
            if on_done is not None:
                on_done(result)

        def failed(exc: BaseException) -> None:
            self.task_failed.emit(name, str(exc))
            if on_error is not None:
                on_error(exc)

        task_id = self.tasks.submit(
            name,
            fn,
            on_done=done,
            on_error=failed,
            on_progress=self.task_progress.emit,
        )
        self.busy_changed.emit(True)
        return task_id

    def _on_tasks_change(self) -> None:
        QTimer.singleShot(0, self.tasks_changed.emit)

    def busy(self) -> bool:
        return self.tasks.busy()

    # ------------------------------------------------------------------
    # Exportacion
    # ------------------------------------------------------------------
    def exports_path(self) -> Path:
        return exports_dir()

    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        self.settings.main_model = self.main_model
        self.settings.vision_model = self.vision_model
        self.settings.last_project_id = self.library.project_id or ""
        try:
            save_settings(self.settings)
        except OSError:
            pass
        self.tasks.stop()
        try:
            self.library.close()
        except Exception:  # noqa: BLE001
            pass


def species_choices() -> list[tuple[str, str]]:
    """(id, etiqueta) de todas las especies disponibles."""
    from ..anatomy.species import all_species

    return [(s.id, s.name) for s in all_species()]


__all__ = ["AppState", "CharacterState", "species_choices", "projects_dir"]
