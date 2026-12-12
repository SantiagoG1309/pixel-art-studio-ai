"""Cola secuencial de tareas de IA.

Un solo hilo trabajador ejecuta las tareas en orden: en un equipo sin GPU no
tiene sentido lanzar dos inferencias a la vez (se pelean por la RAM y la CPU).
La UI nunca se bloquea: encola y recibe eventos por callbacks.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from . import prompts
from .models import ModelManager
from .ollama import OllamaClient, OllamaError
from .schemas import (
    extract_json,
    validate_animation_plan,
    validate_character_spec,
    validate_comparison,
    validate_critique,
    validate_selection_edit,
    validate_sheet_analysis,
)


# ----------------------------------------------------------------------
# Cola de tareas
# ----------------------------------------------------------------------
@dataclass
class Task:
    name: str
    fn: Callable[["TaskContext"], Any]
    on_done: Callable[[Any], None] | None = None
    on_error: Callable[[BaseException], None] | None = None
    on_progress: Callable[[str], None] | None = None
    id: int = 0
    started: float = 0.0
    cancelled: bool = False


@dataclass
class TaskContext:
    """Lo que una tarea puede usar sin tocar la UI."""

    task: Task
    client: OllamaClient
    models: ModelManager
    data: dict[str, Any] = field(default_factory=dict)

    def progress(self, message: str) -> None:
        if self.task.on_progress is not None:
            self.task.on_progress(message)

    def check_cancel(self) -> None:
        if self.task.cancelled:
            raise TaskCancelled("tarea cancelada por el usuario")


class TaskCancelled(RuntimeError):
    pass


class TaskQueue:
    """Cola FIFO con un unico hilo de ejecucion."""

    def __init__(self, client: OllamaClient, models: ModelManager) -> None:
        self.client = client
        self.models = models
        self._queue: "queue.Queue[Task | None]" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._counter = 0
        self._current: Task | None = None
        self.history: list[dict[str, Any]] = []
        self.on_idle: Callable[[], None] | None = None
        self.on_change: Callable[[], None] | None = None

    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name="pixelart-ai", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        for entry in self.pending():
            if entry is not None:
                entry.cancelled = True
        self._queue.put(None)

    def submit(
        self,
        name: str,
        fn: Callable[[TaskContext], Any],
        *,
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> int:
        self.start()
        with self._lock:
            self._counter += 1
            task = Task(name, fn, on_done, on_error, on_progress, self._counter)
        self._queue.put(task)
        self._emit_change()
        return task.id

    def pending(self) -> list[Task]:
        return list(self._queue.queue)  # type: ignore[arg-type]

    def cancel_all(self) -> None:
        for task in self.pending():
            task.cancelled = True
        if self._current is not None:
            self._current.cancelled = True
        self._emit_change()

    def busy(self) -> bool:
        return self._current is not None

    def current_name(self) -> str:
        return self._current.name if self._current else ""

    def wait_idle(self, timeout: float = 600.0) -> None:
        deadline = time.time() + timeout
        while self.busy() and time.time() < deadline:
            time.sleep(0.05)

    # ------------------------------------------------------------------
    def _emit_change(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:  # noqa: BLE001 - la UI no debe romper la cola
                traceback.print_exc()

    def _run(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                break
            if task.cancelled:
                self._queue.task_done()
                continue
            self._current = task
            task.started = time.time()
            self._emit_change()
            ctx = TaskContext(task, self.client, self.models)
            try:
                result = task.fn(ctx)
            except TaskCancelled:
                self._record(task, "cancelada", time.time() - task.started)
            except BaseException as exc:  # noqa: BLE001
                self._record(task, f"error: {exc}", time.time() - task.started)
                if task.on_error is not None:
                    try:
                        task.on_error(exc)
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
            else:
                self._record(task, "ok", time.time() - task.started)
                if task.on_done is not None:
                    try:
                        task.on_done(result)
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
            finally:
                self._current = None
                self._queue.task_done()
                self._emit_change()
                if self._queue.empty() and self.on_idle is not None:
                    try:
                        self.on_idle()
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()

    def _record(self, task: Task, status: str, elapsed: float) -> None:
        self.history.append(
            {
                "id": task.id,
                "name": task.name,
                "status": status,
                "seconds": round(elapsed, 2),
            }
        )
        del self.history[:-80]


# ----------------------------------------------------------------------
# Operaciones de alto nivel (todas devuelven datos validados)
# ----------------------------------------------------------------------
def _chat_json(
    ctx: TaskContext,
    *,
    system: str,
    user: str,
    model: str | None = None,
    images: list[str] | None = None,
    temperature: float = 0.35,
) -> dict[str, Any]:
    """Llama al modelo y devuelve JSON; reintenta una vez si viene roto."""
    name = model or ctx.models.pick_main()
    if not name:
        raise OllamaError("no hay ningun modelo de texto instalado")
    ctx.progress(f"consultando {name}")
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            text = ctx.client.chat_text(
                name,
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                json_format=True,
                temperature=temperature + attempt * 0.15,
                images=images,
                timeout=None,
            )
            data = extract_json(text)
            if data is not None:
                return data
            last_error = ValueError("respuesta sin JSON valido")
        except OllamaError as exc:
            last_error = exc
            break
        ctx.check_cancel()
    raise OllamaError(f"la IA no devolvio JSON valido: {last_error}")


def make_character_task(
    description: str,
    *,
    species_id: str = "human",
    body_type: str = "balanced",
    style: str = "pixel",
    perspective: str = "three_quarter",
    resolution: int = 64,
    height_px: int = 48,
    seed: int = 0,
    defaults: dict[str, Any] | None = None,
) -> Callable[[TaskContext], dict[str, Any]]:
    """Devuelve la funcion que produce una especificacion validada."""

    def run(ctx: TaskContext) -> dict[str, Any]:
        ctx.models.prepare(ctx.models.pick_main())
        raw = _chat_json(
            ctx,
            system=prompts.character_system_prompt(),
            user=prompts.character_user_prompt(
                description,
                species_id=species_id,
                body_type=body_type,
                style=style,
                perspective=perspective,
                resolution=resolution,
                height_px=height_px,
                seed=seed,
            ),
        )
        ctx.progress("validando especificacion")
        spec, warnings = validate_character_spec(
            raw,
            {
                "species_id": species_id,
                "body_type": body_type,
                "style": style,
                "perspective": perspective,
                "resolution": resolution,
                "height_px": height_px,
                "seed": seed,
                **(defaults or {}),
            },
        )
        spec["warnings"] = warnings
        spec["raw"] = raw
        return spec

    return run


def make_animation_plan_task(
    *,
    action: str,
    species_id: str,
    frame_count: int = 6,
    fps: int = 8,
    loop: bool = True,
    character_summary: str = "",
    extra: str = "",
) -> Callable[[TaskContext], dict[str, Any]]:
    def run(ctx: TaskContext) -> dict[str, Any]:
        raw = _chat_json(
            ctx,
            system=prompts.animation_system_prompt(),
            user=prompts.animation_plan_prompt(
                action=action,
                species_id=species_id,
                frame_count=frame_count,
                fps=fps,
                loop=loop,
                character_summary=character_summary,
                extra=extra,
            ),
        )
        plan, warnings = validate_animation_plan(
            raw,
            {
                "action": action,
                "species_id": species_id,
                "frame_count": frame_count,
                "fps": fps,
                "loop": loop,
            },
        )
        plan["warnings"] = warnings
        plan["raw"] = raw
        return plan

    return run


def make_critique_task(
    *,
    kind: str,
    context: str,
    technical: str,
    anatomy: str,
    image_b64: str | None = None,
) -> Callable[[TaskContext], dict[str, Any]]:
    def run(ctx: TaskContext) -> dict[str, Any]:
        model = None
        images = None
        if image_b64 and ctx.models.vision_ok():
            model = ctx.models.pick_vision()
            images = [image_b64]
            ctx.progress(f"analizando imagen con {model}")
        raw = _chat_json(
            ctx,
            system=prompts.BASE_RULES,
            user=prompts.critique_prompt(
                kind=kind, context=context, technical=technical, anatomy=anatomy
            ),
            model=model,
            images=images,
        )
        return validate_critique(raw)

    return run


def make_sheet_analysis_task(
    image_b64: str, dimensions: str
) -> Callable[[TaskContext], dict[str, Any]]:
    def run(ctx: TaskContext) -> dict[str, Any]:
        model = ctx.models.pick_vision() if ctx.models.vision_ok() else None
        raw = _chat_json(
            ctx,
            system=prompts.BASE_RULES,
            user=prompts.sheet_analysis_prompt(dimensions),
            model=model,
            images=[image_b64] if model else None,
        )
        return validate_sheet_analysis(raw)

    return run


def make_comparison_task(
    *, left: str, right: str, metrics: str
) -> Callable[[TaskContext], dict[str, Any]]:
    def run(ctx: TaskContext) -> dict[str, Any]:
        raw = _chat_json(
            ctx,
            system=prompts.BASE_RULES,
            user=prompts.comparison_prompt(left=left, right=right, metrics=metrics),
        )
        return validate_comparison(raw)

    return run


def make_selection_edit_task(
    *,
    selection_box: tuple[int, int, int, int],
    palette: str,
    request: str,
) -> Callable[[TaskContext], dict[str, Any]]:
    def run(ctx: TaskContext) -> dict[str, Any]:
        raw = _chat_json(
            ctx,
            system=prompts.BASE_RULES,
            user=prompts.selection_edit_prompt(
                selection_box=selection_box, palette=palette, request=request
            ),
        )
        return validate_selection_edit(raw)

    return run
