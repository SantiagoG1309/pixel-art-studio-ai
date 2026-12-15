"""Disenador: un cuadro de prompt, preguntas reales y proceso visible.

La pagina no dibuja nada por su cuenta: pide el trabajo al ``DesignRunner``
(hilo aparte), muestra cada evento tal y como llega y aplica al estado el
resultado medido. No hay resultados simulados: si un modelo falta o una
consulta falla, se ve el motivo en el panel de proceso.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...anatomy.species import get as get_species
from ...core.image import save_png
from ...design.session import DesignCancelled, DesignRunner
from ...gfx.character import CharacterSpec
from .. import theme
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    badge,
    button,
    card,
    faint,
    h3,
    icon_from_rgba,
    muted,
    separator,
)
from ..widgets.pixel_view import PixelCanvas

KIND_GLYPH = {
    "phase": "▶",
    "log": "·",
    "measure": "◆",
    "vision": "◉",
    "correction": "✎",
    "preview": "▣",
    "final": "★",
    "error": "!",
}


class _DesignJob(QObject):
    """Senales del trabajo en segundo plano (se entregan en el hilo de UI)."""

    event = Signal(object)
    done = Signal(object)
    failed = Signal(str)


class DesignerPage(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._running = False
        self._waiting = False
        self._cancel: threading.Event | None = None
        self._job: _DesignJob | None = None
        self._thread: threading.Thread | None = None
        self._brief: dict[str, Any] | None = None
        self._request = ""
        self._answers: dict[str, str] = {}
        self._questions: list[dict[str, Any]] = []
        self._qindex = 0
        self._q_group: QButtonGroup | None = None
        self._iterations: list[dict[str, Any]] = []
        self._thumb_group: QButtonGroup | None = None
        self._thumb_buttons: list[QToolButton] = []
        self._feed_rows: list[QWidget] = []
        self._last_report: dict[str, Any] | None = None
        self._vertical = False
        self._build()

        self.state.character_changed.connect(self.on_character_changed)
        self.state.busy_changed.connect(self.on_busy)
        self.state.models_changed.connect(self._update_models)
        self.state.cancel_requested.connect(self.stop)
        if self.state.character.document is None:
            self.state.new_character(CharacterSpec(), name="Nuevo personaje")
        else:
            self.on_character_changed()
        self._update_models()

    # ------------------------------------------------------------------
    # Construccion
    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 12)
        outer.setSpacing(10)

        header = PageHeader(
            "Disenador",
            "Escribe la idea. La app analiza el encargo, pregunta lo que falte, "
            "dibuja, se mira y corrige hasta entregar el mejor resultado medido.",
        )
        self.save_btn = button("Guardar", kind="Ghost", on_click=self.save)
        self.export_btn = button("PNG", kind="Ghost", on_click=self.export_png)
        header.add_action(self.save_btn)
        header.add_action(self.export_btn)
        outer.addWidget(header)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self._build_left())
        self.splitter.addWidget(self._build_right())
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setSizes([520, 620])
        outer.addWidget(self.splitter, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.status = faint("listo")
        footer.addWidget(self.status, 1)
        self.activity = faint("")
        footer.addWidget(self.activity)
        outer.addLayout(footer)

        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        shortcut.activated.connect(self.start)

    def _build_left(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(300)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(10)

        # -- encargo ---------------------------------------------------
        encargo, enc_l = card(padding=14, spacing=10)
        enc_l.addWidget(h3("Encargo"))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText(
            "Ej.: lobo guardian de un bosque helado, armadura ligera y mirada "
            "tranquila; debe leerse bien en 64x64"
        )
        self.prompt.setMinimumHeight(110)
        self.prompt.setMaximumHeight(180)
        enc_l.addWidget(self.prompt)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Nombre del personaje (opcional)")
        enc_l.addWidget(self.name_edit)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.design_btn = button("Disenar", kind="Primary", on_click=self.start)
        self.stop_btn = button("Detener", kind="Ghost", on_click=self.stop)
        self.stop_btn.setEnabled(False)
        self.reset_btn = button("Nueva idea", kind="Ghost", on_click=self.reset)
        actions.addWidget(self.design_btn)
        actions.addWidget(self.stop_btn)
        actions.addWidget(self.reset_btn)
        actions.addStretch(1)
        enc_l.addLayout(actions)

        self.models_hint = faint("")
        enc_l.addWidget(self.models_hint)
        enc_l.addWidget(
            faint(
                "Ctrl+Enter para empezar. Si el encargo es ambiguo te preguntare "
                "antes de dibujar."
            )
        )
        layout.addWidget(encargo)

        # -- preguntas -------------------------------------------------
        self.questions_card, q_l = card(padding=14, spacing=8)
        q_l.addWidget(h3("Necesito una decision"))
        self.q_counter = faint("")
        q_l.addWidget(self.q_counter)
        self.q_text = QLabel("")
        self.q_text.setObjectName("H3")
        self.q_text.setWordWrap(True)
        q_l.addWidget(self.q_text)
        self.q_why = faint("")
        q_l.addWidget(self.q_why)
        self.q_options = QWidget()
        self.q_options_layout = QVBoxLayout(self.q_options)
        self.q_options_layout.setContentsMargins(0, 0, 0, 0)
        self.q_options_layout.setSpacing(2)
        q_l.addWidget(self.q_options)
        self.q_free = QLineEdit()
        self.q_free.setPlaceholderText(
            "O escribe tu propia respuesta (tiene prioridad)"
        )
        q_l.addWidget(self.q_free)
        self.q_answer_btn = button("Responder", kind="Primary", on_click=self._answer)
        q_l.addWidget(self.q_answer_btn)
        self.questions_card.setVisible(False)
        layout.addWidget(self.questions_card)

        # -- proceso ---------------------------------------------------
        self.process_card, p_l = card(padding=14, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Proceso real"))
        top.addStretch(1)
        self.percent_label = faint("0%")
        top.addWidget(self.percent_label)
        p_l.addLayout(top)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        p_l.addWidget(self.progress)
        self.phase = muted("en espera")
        p_l.addWidget(self.phase)

        self.feed_scroll = QScrollArea()
        self.feed_scroll.setWidgetResizable(True)
        self.feed_scroll.setFrameShape(QFrame.NoFrame)
        self.feed_scroll.setMinimumHeight(220)
        feed = QWidget()
        self.feed_layout = QVBoxLayout(feed)
        self.feed_layout.setContentsMargins(0, 2, 6, 2)
        self.feed_layout.setSpacing(8)
        self.feed_layout.setAlignment(Qt.AlignTop)
        self.feed_scroll.setWidget(feed)
        p_l.addWidget(self.feed_scroll, 1)
        self.process_card.setVisible(False)
        layout.addWidget(self.process_card, 1)
        layout.addStretch(1)

        scroll.setWidget(body)
        return scroll

    def _build_right(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Resultado"))
        self.source_badge = badge("manual")
        self.species_badge = badge("")
        top.addWidget(self.source_badge)
        top.addWidget(self.species_badge)
        top.addStretch(1)
        top.addWidget(
            button("−", kind="Ghost", on_click=lambda: self.canvas.zoom_out())
        )
        top.addWidget(
            button("Ajustar", kind="Ghost", on_click=lambda: self.canvas.fit())
        )
        top.addWidget(button("+", kind="Ghost", on_click=lambda: self.canvas.zoom_in()))
        layout.addLayout(top)

        self.canvas = PixelCanvas(zoom=8, interactive=False)
        self.canvas.setMinimumSize(240, 260)
        layout.addWidget(self.canvas, 3)

        self.canvas_info = faint("")
        layout.addWidget(self.canvas_info)

        self.thumb_scroll = QScrollArea()
        self.thumb_scroll.setWidgetResizable(True)
        self.thumb_scroll.setFrameShape(QFrame.NoFrame)
        self.thumb_scroll.setFixedHeight(96)
        self.thumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        holder = QWidget()
        self.thumb_layout = QHBoxLayout(holder)
        self.thumb_layout.setContentsMargins(0, 0, 0, 0)
        self.thumb_layout.setSpacing(6)
        self.thumb_layout.addStretch(1)
        self.thumb_scroll.setWidget(holder)
        layout.addWidget(self.thumb_scroll)
        self.iteration_label = faint("las iteraciones apareceran aqui")
        layout.addWidget(self.iteration_label)

        layout.addWidget(separator())
        self.tabs = QTabWidget()
        self.ficha = QPlainTextEdit()
        self.ficha.setReadOnly(True)
        self.ficha.setObjectName("Mono")
        self.ficha.setMinimumHeight(150)
        self.tabs.addTab(self.ficha, "Ficha tecnica")

        eval_tab = QWidget()
        eval_l = QVBoxLayout(eval_tab)
        eval_l.setContentsMargins(8, 8, 8, 8)
        eval_l.setSpacing(6)
        self.qa_score = QLabel("sin evaluacion")
        self.qa_score.setObjectName("H2")
        eval_l.addWidget(self.qa_score)
        self.qa_text = QPlainTextEdit()
        self.qa_text.setReadOnly(True)
        self.qa_text.setObjectName("Mono")
        eval_l.addWidget(self.qa_text, 1)
        self.tabs.addTab(eval_tab, "Evaluacion")
        layout.addWidget(self.tabs, 2)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(frame)
        return scroll

    # ------------------------------------------------------------------
    # Responsividad
    # ------------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        vertical = self.width() < 820
        if vertical == self._vertical:
            return
        self._vertical = vertical
        self.splitter.setOrientation(Qt.Vertical if vertical else Qt.Horizontal)
        self.splitter.setSizes([420, 560] if vertical else [520, 620])

    # ------------------------------------------------------------------
    # Flujo
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._running or self._waiting:
            return
        request = self.prompt.toPlainText().strip()
        if not request:
            self._set_status("escribe una idea para empezar")
            self.prompt.setFocus()
            return
        if self.state.tasks.busy():
            self._set_status("la cola de IA esta ocupada; espera a que termine")
            return
        self._request = request
        self._brief = None
        self._answers = {}
        self._questions = []
        self._qindex = 0
        self._iterations.clear()
        self._clear_thumbs()
        self._clear_feed()
        self.questions_card.setVisible(False)
        self.process_card.setVisible(True)
        self.progress.setValue(0)
        self.percent_label.setText("0%")
        self.phase.setText("leyendo el encargo")
        self.qa_score.setText("sin evaluacion")
        self.qa_text.clear()
        self._set_running(True)
        self._append_event(
            {
                "kind": "phase",
                "title": "Encargo recibido",
                "detail": request,
            }
        )
        self._launch(lambda runner: runner.analyse(request), self._on_brief)

    def _on_brief(self, brief: dict[str, Any]) -> None:
        self._brief = brief
        questions = brief.get("questions") or []
        if questions:
            self._questions = list(questions)
            self._qindex = 0
            self._answers = {}
            self._waiting = True
            self._set_running(False)
            self._render_question()
            self.phase.setText("esperando tu respuesta")
            self._set_status(f"tengo {len(questions)} pregunta(s) antes de dibujar")
        else:
            self._start_design()

    def _start_design(self) -> None:
        if self._brief is None:
            return
        self._waiting = False
        self.questions_card.setVisible(False)
        self.phase.setText("preparando el diseno")
        self._set_running(True)
        brief = self._brief
        answers = dict(self._answers)
        self._launch(
            lambda runner: runner.design(self._request, brief, answers),
            self._on_design_done,
        )

    def _on_design_done(self, result: dict[str, Any]) -> None:
        self._set_running(False)
        report = result.get("report") or {}
        self._last_report = report
        spec = CharacterSpec.from_dict(result.get("spec") or {})
        name = self.name_edit.text().strip() or self._name_from(result)
        self.state.character.name = name
        self.state.character.source = "ia"
        self.state.render_character(spec)
        self.name_edit.setText(name)
        image = result.get("final_image")
        if image is not None:
            self.canvas.set_image(image)
            self.canvas.fit()
            height, width = image.shape[:2]
            self.canvas_info.setText(f"{width}x{height} px · zoom {self.canvas.zoom}x")
        self._select_final_thumb()
        self.qa_score.setText(
            f"{report.get('score', 0)}/100 · {report.get('verdict', '')}"
        )
        self.qa_text.setPlainText(_report_text(report))
        self.progress.setValue(100)
        self.percent_label.setText("100%")
        self.phase.setText("entregado")
        self._set_status(
            f"listo · {report.get('score', 0)}/100 · "
            f"{len(result.get('iterations') or [])} ronda(s) · "
            f"{result.get('seconds', 0)}s"
        )
        self.state.last_evaluation = report
        self.state.evaluation_ready.emit(report)
        try:
            self.state.library.save_evaluation("character", report)
        except Exception:  # noqa: BLE001 - no ocultar, pero no romper la UI
            traceback.print_exc()
        self.state.toast.emit(f"diseno listo · {name}")

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self._waiting = False
        cancelled = "cancelado" in message.lower() or "detenid" in message.lower()
        self.phase.setText("detenido" if cancelled else "error")
        self._append_event(
            {
                "kind": "error",
                "title": "Detenido" if cancelled else "No se pudo completar",
                "detail": message,
            }
        )
        self._set_status("diseno detenido" if cancelled else f"error: {message[:160]}")

    def stop(self) -> None:
        if not self._running or self._cancel is None:
            return
        self._cancel.set()
        self.stop_btn.setEnabled(False)
        self._set_status("se detendra al terminar la consulta actual al modelo")

    def reset(self) -> None:
        if self._running:
            return
        self._waiting = False
        self._questions = []
        self._answers = {}
        self._brief = None
        self.prompt.clear()
        self.name_edit.clear()
        self.q_free.clear()
        self.questions_card.setVisible(False)
        self.process_card.setVisible(False)
        self.progress.setValue(0)
        self.percent_label.setText("0%")
        self.phase.setText("en espera")
        self._clear_feed()
        self._clear_thumbs()
        self._iterations.clear()
        self.iteration_label.setText("las iteraciones apareceran aqui")
        self.design_btn.setEnabled(not self.state.tasks.busy())
        self._set_status("listo")

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.design_btn.setEnabled(not running and not self._waiting)
        self.stop_btn.setEnabled(running)
        self.prompt.setEnabled(not running)
        self.name_edit.setEnabled(not running)
        self.reset_btn.setEnabled(not running)
        self.state.busy_changed.emit(running)

    def on_busy(self, busy: bool) -> None:
        if self._running or self._waiting:
            return
        self.design_btn.setEnabled(not busy)
        self.activity.setText("otra tarea de IA en curso" if busy else "")

    # ------------------------------------------------------------------
    # Preguntas
    # ------------------------------------------------------------------
    def _render_question(self) -> None:
        if not self._questions:
            return
        question = self._questions[self._qindex]
        total = len(self._questions)
        self.q_counter.setText(
            f"Pregunta {self._qindex + 1} de {total} · el modelo la marco como decisiva"
        )
        self.q_text.setText(question.get("question", ""))
        why = question.get("why") or ""
        self.q_why.setText(f"Por que importa: {why}" if why else "")
        while self.q_options_layout.count():
            item = self.q_options_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if self._q_group is not None:
            for old in list(self._q_group.buttons()):
                self._q_group.removeButton(old)
        self._q_group = QButtonGroup(self)
        self._q_group.setExclusive(True)
        for option in question.get("options") or []:
            radio = QRadioButton(str(option))
            self._q_group.addButton(radio)
            self.q_options_layout.addWidget(radio)
        ai_radio = QRadioButton("Decide la IA con criterio propio")
        self._q_group.addButton(ai_radio)
        self.q_options_layout.addWidget(ai_radio)
        ai_radio.setChecked(True)
        self.q_free.clear()
        self.questions_card.setVisible(True)

    def _answer(self) -> None:
        if not self._questions or self._qindex >= len(self._questions):
            return
        question = self._questions[self._qindex]
        text = self.q_free.text().strip()
        checked = self._q_group.checkedButton() if self._q_group is not None else None
        answer = text or (checked.text() if checked is not None else "")
        if not answer:
            answer = "Decide la IA con criterio propio"
        self._answers[str(question.get("question", ""))] = answer
        self._append_event(
            {
                "kind": "log",
                "title": "Decision del usuario",
                "detail": f"{question.get('question', '')}\n-> {answer}",
            }
        )
        self._qindex += 1
        if self._qindex >= len(self._questions):
            self.questions_card.setVisible(False)
            self._start_design()
        else:
            self._render_question()

    # ------------------------------------------------------------------
    # Ejecucion en segundo plano
    # ------------------------------------------------------------------
    def _launch(
        self,
        work: Callable[[DesignRunner], Any],
        on_result: Callable[[Any], None],
    ) -> None:
        job = _DesignJob(self)
        cancel = threading.Event()
        runner = DesignRunner(
            self.state.client,
            self.state.models,
            self.state.settings,
            emit=job.event.emit,
            progress=self.state.task_progress.emit,
            cancel=cancel,
        )

        def run() -> None:
            try:
                result = work(runner)
            except DesignCancelled as exc:
                job.failed.emit(f"cancelado: {exc}")
            except Exception as exc:  # noqa: BLE001 - se informa en la UI
                traceback.print_exc()
                job.failed.emit(str(exc))
            else:
                job.done.emit(result)

        self._job = job
        self._cancel = cancel
        job.event.connect(self._on_event)
        job.done.connect(on_result)
        job.failed.connect(self._on_failed)
        job.done.connect(job.deleteLater)
        job.failed.connect(job.deleteLater)
        self._thread = threading.Thread(target=run, name="pixelart-design", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    # Eventos del proceso
    # ------------------------------------------------------------------
    def _on_event(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict):
            return
        kind = str(event.get("kind", "log"))
        percent = event.get("percent")
        if isinstance(percent, (int, float)):
            value = int(percent)
            self.progress.setValue(value)
            self.percent_label.setText(f"{value}%")
        title = str(event.get("title", ""))
        if kind == "phase" and title:
            self.phase.setText(title)
        if kind in ("preview", "final"):
            self._add_thumbnail(event)
            image = event.get("image")
            if image is not None:
                self.canvas.set_image(image)
                self.canvas.fit()
                height, width = image.shape[:2]
                self.canvas_info.setText(
                    f"{width}x{height} px · zoom {self.canvas.zoom}x · {title}"
                )
        data = event.get("data") or {}
        if kind == "preview" and isinstance(data.get("spec"), dict):
            try:
                self.ficha.setPlainText(CharacterSpec.from_dict(data["spec"]).ficha())
            except Exception:  # noqa: BLE001 - la ficha es informativa
                pass
        self._append_event(event)
        if title:
            self._set_status(title)

    def _append_event(self, event: dict[str, Any]) -> None:
        kind = str(event.get("kind", "log"))
        title = str(event.get("title", ""))
        detail = str(event.get("detail", ""))
        if not title and not detail:
            return
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(8)
        glyph = QLabel(KIND_GLYPH.get(kind, "·"))
        glyph.setStyleSheet(
            f"color: {_kind_color(kind)}; font-size: 12px; font-weight: 700;"
        )
        glyph.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        glyph.setFixedWidth(14)
        line.addWidget(glyph)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        if title:
            head = QLabel(title)
            head.setObjectName("H3")
            head.setWordWrap(True)
            head.setTextInteractionFlags(Qt.TextSelectableByMouse)
            column.addWidget(head)
        if detail:
            body = QLabel(detail)
            body.setObjectName("Muted")
            body.setWordWrap(True)
            body.setTextInteractionFlags(Qt.TextSelectableByMouse)
            column.addWidget(body)
        line.addLayout(column, 1)
        self.feed_layout.addWidget(row)
        self._feed_rows.append(row)
        while len(self._feed_rows) > 80:
            old = self._feed_rows.pop(0)
            old.setParent(None)
            old.deleteLater()
        QTimer.singleShot(0, self._scroll_feed)

    def _scroll_feed(self) -> None:
        bar = self.feed_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _clear_feed(self) -> None:
        for row in self._feed_rows:
            row.setParent(None)
            row.deleteLater()
        self._feed_rows.clear()

    # ------------------------------------------------------------------
    # Miniaturas de cada iteracion
    # ------------------------------------------------------------------
    def _add_thumbnail(self, event: dict[str, Any]) -> None:
        image = event.get("image")
        if image is None:
            return
        is_final = event.get("kind") == "final"
        round_no = event.get("round")
        caption = (
            "Final" if is_final else f"Ronda {round_no or len(self._iterations) + 1}"
        )
        record = {
            "image": image,
            "title": caption,
            "is_final": is_final,
            "detail": str(event.get("detail", "")),
        }
        self._iterations.append(record)
        index = len(self._iterations) - 1

        thumb = QToolButton()
        thumb.setCheckable(True)
        thumb.setAutoRaise(True)
        thumb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        thumb.setIconSize(QSize(54, 54))
        thumb.setIcon(icon_from_rgba(image, 54))
        thumb.setText(caption)
        thumb.setToolTip(record["detail"] or caption)
        thumb.clicked.connect(lambda _checked=False, i=index: self._show_iteration(i))
        if self._thumb_group is None:
            self._thumb_group = QButtonGroup(self)
            self._thumb_group.setExclusive(True)
        self._thumb_group.addButton(thumb, index)
        self.thumb_layout.insertWidget(self.thumb_layout.count() - 1, thumb)
        self._thumb_buttons.append(thumb)
        if is_final:
            thumb.setChecked(True)
        self.iteration_label.setText(
            f"{len(self._iterations)} imagen(es) del proceso · "
            "pulsa una miniatura para inspeccionarla"
        )

    def _show_iteration(self, index: int) -> None:
        if not (0 <= index < len(self._iterations)):
            return
        image = self._iterations[index]["image"]
        self.canvas.set_image(image)
        height, width = image.shape[:2]
        self.canvas_info.setText(
            f"{width}x{height} px · zoom {self.canvas.zoom}x · "
            f"{self._iterations[index]['title']}"
        )

    def _select_final_thumb(self) -> None:
        finals = [
            i for i, record in enumerate(self._iterations) if record.get("is_final")
        ]
        target = finals[-1] if finals else (len(self._iterations) - 1)
        if 0 <= target < len(self._thumb_buttons):
            self._thumb_buttons[target].setChecked(True)

    def _clear_thumbs(self) -> None:
        for thumb in self._thumb_buttons:
            thumb.setParent(None)
            thumb.deleteLater()
        self._thumb_buttons.clear()
        if self._thumb_group is not None:
            for button in list(self._thumb_group.buttons()):
                self._thumb_group.removeButton(button)
            self._thumb_group = None

    # ------------------------------------------------------------------
    # Estado del personaje
    # ------------------------------------------------------------------
    def on_character_changed(self) -> None:
        image = self.state.character_image()
        if image is not None:
            self.canvas.set_image(image)
            height, width = image.shape[:2]
            self.canvas_info.setText(f"{width}x{height} px · zoom {self.canvas.zoom}x")
            if self.canvas.zoom <= 1:
                self.canvas.fit()
        self.ficha.setPlainText(self.state.character.spec.ficha())
        self.source_badge.setText(self.state.character.source)
        profile = get_species(self.state.character.spec.species_id)
        self.species_badge.setText(profile.name)

    def _update_models(self) -> None:
        status = self.state.status
        if not status.online:
            self.models_hint.setText(
                "Ollama no disponible · "
                + (status.message or "sin conexion con el servidor local")
            )
            return
        text = f"Ollama conectado · texto {self.state.main_model or 'sin modelo'}"
        vision = self.state.vision_model
        if vision and status.vision_supported:
            text += f" · vision {vision}"
        else:
            text += " · sin modelo de vision"
        self.models_hint.setText(text)

    # ------------------------------------------------------------------
    # Acciones del resultado
    # ------------------------------------------------------------------
    def save(self) -> None:
        if self.state.character.document is None:
            return
        self.state.character.name = (
            self.name_edit.text().strip() or self.state.character.name
        )
        cid = self.state.save_character(note="guardado desde el disenador")
        if cid:
            self._set_status(f"guardado con id {cid}")

    def export_png(self) -> None:
        image = self.state.character_image()
        if image is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar PNG",
            f"{self.state.character.name}.png",
            "PNG (*.png)",
        )
        if not path:
            return
        save_png(image, path)
        self._set_status(f"exportado: {path}")

    def _set_status(self, text: str) -> None:
        self.status.setText(text)

    def _name_from(self, result: dict[str, Any]) -> str:
        summary = str((result.get("brief") or {}).get("summary") or "").strip()
        if not summary:
            summary = self._request
        name = summary.split("\n")[0].strip(" .;,")
        if len(name) > 48:
            name = name[:45].rstrip(" ,.;") + "..."
        return (name[:1].upper() + name[1:]) if name else "Personaje"


def _kind_color(kind: str) -> str:
    return {
        "phase": theme.COLORS["info"],
        "measure": theme.COLORS["text_dim"],
        "vision": theme.COLORS["info"],
        "correction": theme.COLORS["warn"],
        "preview": theme.COLORS["accent_hi"],
        "final": theme.COLORS["ok"],
        "error": theme.COLORS["error"],
    }.get(kind, theme.COLORS["text_faint"])


def _report_text(report: dict[str, Any]) -> str:
    lines = [
        f"puntuacion: {report.get('score', 0)}/100",
        f"veredicto: {report.get('verdict', '')}",
        "",
        "rondas:",
    ]
    best_round = report.get("best_round")
    cycles = report.get("cycles") or []
    for cycle in cycles:
        vision = cycle.get("vision_score")
        tag = ""
        if len(cycles) > 1 and cycle.get("cycle") == best_round:
            tag = " · entregada"
        lines.append(
            f"- ronda {cycle.get('cycle')}: {cycle.get('score')}/100 · "
            f"anatomia {cycle.get('anatomy_score')} · "
            f"tecnica {cycle.get('technical_score')} · "
            f"vision {vision if vision is not None else 'sin vision'}{tag}"
        )
    issues = report.get("objective_issues") or []
    lines.append("")
    if issues:
        lines.append("errores objetivos medidos:")
        lines.extend(f"  - {issue}" for issue in issues[:12])
    else:
        lines.append("errores objetivos: ninguno medido")
    notes = report.get("artistic_notes") or []
    if notes:
        lines.append("")
        lines.append("decisiones artisticas:")
        lines.extend(f"  - {note}" for note in notes[:6])
    unsupported = report.get("unsupported_accessories") or []
    if unsupported:
        lines.append("")
        lines.append("accesorios pedidos que el motor aun no dibuja:")
        lines.extend(f"  - {item}" for item in unsupported)
    stop = report.get("stop_reason")
    if stop:
        lines.append("")
        lines.append(f"criterio de parada: {stop}")
    return "\n".join(lines)


__all__ = ["DesignerPage"]
