"""Ejecucion de trabajo pesado fuera del hilo de la interfaz.

Qt obliga a no bloquear el hilo principal: generar un sprite, evaluar 5 ciclos o
analizar una hoja puede tardar segundos. ``Worker`` envuelve una funcion y
devuelve el resultado por senal.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal


class Worker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, fn: Callable[[Callable[[str], None]], Any]) -> None:
        super().__init__()
        self._fn = fn
        self._thread: threading.Thread | None = None

    def start(self) -> "Worker":
        self._thread = threading.Thread(
            target=self._run, name="pixelart-worker", daemon=True
        )
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            result = self._fn(self.progress.emit)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(str(exc))
            return
        self.finished.emit(result)


def run_async(
    parent: QObject,
    fn: Callable[[Callable[[str], None]], Any],
    *,
    on_done: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> Worker:
    worker = Worker(fn)
    # El padre mantiene viva la referencia mientras corre el hilo.
    worker.setParent(parent)
    if on_done is not None:
        worker.finished.connect(on_done)
    if on_error is not None:
        worker.failed.connect(on_error)
    if on_progress is not None:
        worker.progress.connect(on_progress)
    worker.finished.connect(worker.deleteLater)
    worker.failed.connect(worker.deleteLater)
    return worker.start()


__all__ = ["Worker", "run_async"]
