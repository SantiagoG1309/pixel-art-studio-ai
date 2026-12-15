"""Panel lateral de asistencia: estado de Ollama, modelos, RAM y tareas.

No es decorativo: muestra datos reales del `ModelManager` y de la cola, y
permite cancelar la tarea en curso o refrescar el estado del servidor.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from ..state import AppState
from .common import badge, button, faint, h3, muted, separator


class AssistPanel(QFrame):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.setObjectName("Panel")
        self.state = state
        self.setFixedWidth(280)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(10)

        title = QHBoxLayout()
        title.addWidget(h3("Asistencia IA"))
        title.addStretch(1)
        self.dot = QLabel("●")
        self.dot.setStyleSheet("color: #ff6b81; font-size: 15px;")
        title.addWidget(self.dot)
        layout.addLayout(title)

        self.connection = muted("comprobando Ollama...")
        layout.addWidget(self.connection)

        layout.addWidget(separator())

        self.main_model_label = _kv("Modelo principal")
        self.vision_model_label = _kv("Modelo de vision")
        layout.addWidget(self.main_model_label)
        layout.addWidget(self.vision_model_label)

        layout.addWidget(faint("RAM del servidor"))
        self.ram = QProgressBar()
        self.ram.setRange(0, 100)
        self.ram.setValue(0)
        self.ram.setTextVisible(False)
        self.ram.setFixedHeight(6)
        layout.addWidget(self.ram)
        self.ram_text = faint("—")
        layout.addWidget(self.ram_text)

        layout.addWidget(separator())

        self.task_name = badge("inactivo")
        layout.addWidget(self.task_name)
        self.task_progress = QProgressBar()
        self.task_progress.setRange(0, 0)
        self.task_progress.setVisible(False)
        self.task_progress.setFixedHeight(6)
        layout.addWidget(self.task_progress)
        self.task_detail = faint("sin tareas en cola")
        layout.addWidget(self.task_detail)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.refresh_btn = button(
            "Refrescar", kind="Ghost", on_click=self.state.refresh_models
        )
        self.cancel_btn = button("Cancelar", kind="Ghost", on_click=self._cancel)
        self.cancel_btn.setEnabled(False)
        row.addWidget(self.refresh_btn)
        row.addWidget(self.cancel_btn)
        layout.addLayout(row)

        layout.addWidget(separator())
        layout.addWidget(faint("Evaluacion"))

        self.eval_score = QLabel("—")
        self.eval_score.setObjectName("H2")
        layout.addWidget(self.eval_score)
        self.eval_verdict = muted("sin evaluacion todavia")
        layout.addWidget(self.eval_verdict)

        self.issues = QListWidget()
        self.issues.setMaximumHeight(120)
        self.issues.setFrameShape(QFrame.NoFrame)
        layout.addWidget(self.issues)

        layout.addWidget(faint("Historial de tareas"))
        self.history = QListWidget()
        self.history.setFrameShape(QFrame.NoFrame)
        layout.addWidget(self.history, 1)

        state.models_changed.connect(self.refresh)
        state.tasks_changed.connect(self.refresh_tasks)
        state.task_progress.connect(self.on_progress)
        state.task_finished.connect(lambda *_: self.refresh_tasks())
        state.task_failed.connect(lambda *_: self.refresh_tasks())
        state.busy_changed.connect(self.on_busy)
        state.evaluation_ready.connect(self.show_evaluation)
        self.refresh()
        self.refresh_tasks()

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        status = self.state.status
        online = bool(status.online)
        self.dot.setStyleSheet(
            f"color: {'#3ddc97' if online else '#ff6b81'}; font-size: 15px;"
        )
        if online:
            self.connection.setText(
                f"Ollama {status.version or ''} · conectado".strip()
                if status.version
                else "Ollama conectado"
            )
        else:
            self.connection.setText(
                f"Ollama no disponible · {status.message or 'sin conexion'}"
            )
        self.main_model_label.setText(
            _kv_text("Modelo principal", self.state.main_model or "sin asignar")
        )
        vision = self.state.vision_model
        self.vision_model_label.setText(
            _kv_text(
                "Modelo de vision",
                (vision + ("" if status.vision_supported else " (sin vision)"))
                if vision
                else "sin asignar",
            )
        )
        if status.ram_total_mb > 0:
            used = min(100, int(status.memory_mb / status.ram_total_mb * 100))
            self.ram.setValue(used)
            self.ram_text.setText(
                f"{status.memory_mb / 1024:.1f} GB cargados de "
                f"{status.ram_total_mb / 1024:.0f} GB"
            )
        else:
            self.ram.setValue(0)
            self.ram_text.setText("sin datos de memoria")

    def refresh_tasks(self) -> None:
        queue = self.state.tasks
        busy = queue.busy()
        name = queue.current_name()
        pending = len(queue.pending())
        if busy:
            self.task_name.setText(f"en curso · {name}")
            self.task_detail.setText(
                f"{pending} en cola" if pending else "ejecutando en segundo plano"
            )
        elif pending:
            self.task_name.setText(f"{pending} en cola")
            self.task_detail.setText("esperando turno")
        else:
            self.task_name.setText("inactivo")
            self.task_detail.setText("sin tareas en cola")
        self.task_progress.setVisible(busy)
        self.cancel_btn.setEnabled(busy or pending > 0)

        self.history.clear()
        for entry in reversed(queue.history[-14:]):
            icon = {"ok": "✓", "error": "✕", "cancel": "•"}.get(entry["status"], "•")
            item = QListWidgetItem(f"{icon} {entry['name']} · {entry['seconds']}s")
            item.setToolTip(entry["status"])
            self.history.addItem(item)

    def on_progress(self, message: str) -> None:
        self.task_detail.setText(message)

    def on_busy(self, busy: bool) -> None:
        self.task_progress.setVisible(busy)
        self.refresh_tasks()

    def _cancel(self) -> None:
        self.state.tasks.cancel_all()
        self.state.cancel_requested.emit()
        self.refresh_tasks()

    def show_evaluation(self, report: dict) -> None:
        score = report.get("score", 0)
        self.eval_score.setText(f"{score}/100")
        self.eval_verdict.setText(str(report.get("verdict", "")))
        self.issues.clear()
        for issue in (report.get("objective_issues") or [])[:10]:
            self.issues.addItem(QListWidgetItem(f"• {issue}"))
        if not report.get("objective_issues"):
            self.issues.addItem(QListWidgetItem("sin errores objetivos medidos"))


def _kv(label: str) -> QLabel:
    lab = faint(label)
    lab.setText(_kv_text(label, "—"))
    lab.setWordWrap(True)
    return lab


def _kv_text(label: str, value: str) -> str:
    return f"{label}: {value}"


__all__ = ["AssistPanel"]
