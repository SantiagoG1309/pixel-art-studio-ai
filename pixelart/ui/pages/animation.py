"""Estudio de animaciones: plan de 10 puntos, generacion y edicion por fotograma."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...ai.tasks import make_animation_plan_task
from ...anim.plans import (
    ACTIONS,
    AnimationPlan,
    build_plan,
    merge_ai_plan,
    plan_points,
    plan_report,
)
from ...core.document import PixelDocument
from ...core.image import composite
from ...qa import analyse_frames, evaluate_animation
from ...core.image import save_png
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    badge,
    button,
    card,
    faint,
    field,
    h3,
    mono,
    muted,
    separator,
    pixmap_from_rgba,
)
from ..widgets.pixel_view import AnimationPlayer, PixelCanvas
from ..workers import run_async


class AnimationPage(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._frame_doc: PixelDocument | None = None
        self._frame_index = -1
        self._brush = (255, 255, 255, 255)
        self._tool = "pencil"
        self._drawing = False
        self._build()
        state.character_changed.connect(self.on_character_changed)
        state.animation_changed.connect(self.on_animation_changed)
        state.busy_changed.connect(lambda busy: self.ai_btn.setEnabled(not busy))
        self.on_character_changed()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 14)
        outer.setSpacing(12)

        header = PageHeader(
            "Estudio de animaciones",
            "Planifica los 10 puntos antes de dibujar, genera la animacion con el "
            "esqueleto del personaje y corrige cualquier fotograma a mano.",
        )
        self.plan_btn = button(
            "Replanificar", kind="Ghost", on_click=self.build_local_plan
        )
        self.ai_btn = button("IA planifica", on_click=self.plan_with_ai)
        self.gen_btn = button(
            "Generar animacion", kind="Primary", on_click=self.generate
        )
        self.save_btn = button("Guardar", kind="Ghost", on_click=self.save)
        self.export_btn = button(
            "Exportar hoja", kind="Ghost", on_click=self.export_sheet
        )
        for btn in (
            self.plan_btn,
            self.ai_btn,
            self.gen_btn,
            self.save_btn,
            self.export_btn,
        ):
            header.add_action(btn)
        outer.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_plan())
        splitter.addWidget(self._build_viewer())
        splitter.addWidget(self._build_frame_editor())
        splitter.setSizes([330, 480, 340])
        outer.addWidget(splitter, 1)

        self.status = faint("elige una accion y genera el plan")
        outer.addWidget(self.status)

    def _build_plan(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        layout.addWidget(h3("Plan de animacion"))
        layout.addWidget(
            faint("Los 10 puntos se calculan antes de dibujar y se pueden editar.")
        )

        row = QHBoxLayout()
        self.action = QComboBox()
        for action in ACTIONS:
            self.action.addItem(action, action)
        self.action.setCurrentIndex(1)
        self.action.currentIndexChanged.connect(self.build_local_plan)
        row.addWidget(field("Accion", self.action), 2)
        self.frame_count = QSpinBox()
        self.frame_count.setRange(2, 24)
        self.frame_count.setValue(6)
        row.addWidget(field("Fotogramas", self.frame_count), 1)
        layout.addLayout(row)

        row2 = QHBoxLayout()
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(10)
        row2.addWidget(field("FPS", self.fps), 1)
        self.loop = QCheckBox("bucle")
        self.loop.setChecked(True)
        row2.addWidget(self.loop)
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.3, 2.5)
        self.amplitude.setSingleStep(0.1)
        self.amplitude.setValue(1.0)
        row2.addWidget(field("Amplitud", self.amplitude), 1)
        layout.addLayout(row2)

        self.custom_notes = QLineEdit()
        self.custom_notes.setPlaceholderText("notas para la accion personalizada")
        layout.addWidget(field("Notas / accion libre", self.custom_notes))

        layout.addWidget(separator())
        layout.addWidget(faint("Puntos del plan"))
        self.points = QListWidget()
        self.points.setFrameShape(QFrame.NoFrame)
        self.points.setMaximumHeight(240)
        layout.addWidget(self.points)

        self.plan_notes = QPlainTextEdit()
        self.plan_notes.setReadOnly(True)
        self.plan_notes.setMaximumHeight(110)
        self.plan_notes.setObjectName("Mono")
        layout.addWidget(self.plan_notes)
        layout.addStretch(1)
        return frame

    def _build_viewer(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Reproduccion"))
        top.addStretch(1)
        self.frame_label = badge("0/0")
        top.addWidget(self.frame_label)
        layout.addLayout(top)

        self.player = AnimationPlayer(zoom=6)
        self.player.canvas.setMinimumSize(320, 320)
        layout.addWidget(self.player, 1)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.play_btn = button("Reproducir", on_click=self.toggle_play)
        controls.addWidget(self.play_btn)
        controls.addWidget(button("◀", kind="Ghost", on_click=lambda: self.step(-1)))
        controls.addWidget(button("▶", kind="Ghost", on_click=lambda: self.step(1)))
        self.loop_check = QCheckBox("bucle")
        self.loop_check.setChecked(True)
        self.loop_check.toggled.connect(self._sync_player)
        controls.addWidget(self.loop_check)
        controls.addStretch(1)
        self.view_fps = QSpinBox()
        self.view_fps.setRange(1, 60)
        self.view_fps.setValue(10)
        self.view_fps.valueChanged.connect(self._sync_player)
        controls.addWidget(faint("fps"))
        controls.addWidget(self.view_fps)
        layout.addLayout(controls)

        layout.addWidget(separator())
        layout.addWidget(faint("Fotogramas"))
        self.timeline = QListWidget()
        self.timeline.setViewMode(QListWidget.IconMode)
        self.timeline.setIconSize(QSize(56, 56))
        self.timeline.setResizeMode(QListWidget.Adjust)
        self.timeline.setMovement(QListWidget.Static)
        self.timeline.setSpacing(4)
        self.timeline.setMaximumHeight(110)
        self.timeline.currentRowChanged.connect(self.select_frame)
        layout.addWidget(self.timeline)

        self.qa_label = mono("")
        layout.addWidget(self.qa_label)
        return frame

    def _build_frame_editor(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        layout.addWidget(h3("Editar fotograma"))
        layout.addWidget(
            faint("Pincel, borrador, relleno y cuentagotas sobre el fotograma elegido.")
        )

        tools = QHBoxLayout()
        tools.setSpacing(4)
        from ..widgets.common import ToolButton

        self.tool_buttons = {}
        for key, label in (
            ("pencil", "Lapiz"),
            ("eraser", "Borrar"),
            ("fill", "Relleno"),
            ("picker", "Cuenta"),
        ):
            btn = ToolButton(label)
            btn.setCheckable(True)
            btn.setChecked(key == "pencil")
            btn.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            tools.addWidget(btn)
            self.tool_buttons[key] = btn
        tools.addStretch(1)
        layout.addLayout(tools)

        self.canvas = PixelCanvas(zoom=6)
        self.canvas.setMinimumSize(240, 260)
        self.canvas.pixel_pressed.connect(self._paint_press)
        self.canvas.pixel_moved.connect(self._paint_move)
        self.canvas.pixel_released.connect(self._paint_release)
        layout.addWidget(self.canvas, 1)

        layout.addWidget(faint("Paleta"))
        self.palette_list = QListWidget()
        self.palette_list.setViewMode(QListWidget.IconMode)
        self.palette_list.setIconSize(QSize(20, 20))
        self.palette_list.setMaximumHeight(74)
        self.palette_list.currentRowChanged.connect(self._pick_color)
        layout.addWidget(self.palette_list)

        row = QHBoxLayout()
        row.addWidget(
            button("Aplicar al fotograma", kind="Primary", on_click=self.apply_frame)
        )
        row.addWidget(button("Deshacer", kind="Ghost", on_click=self.undo_frame))
        layout.addLayout(row)
        return frame

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------
    def on_character_changed(self) -> None:
        self.build_local_plan()

    def build_local_plan(self, *_) -> None:
        action = str(self.action.currentData() or "idle")
        plan = build_plan(
            action=action,
            species_id=self.state.character.spec.species_id,
            frame_count=int(self.frame_count.value()),
            fps=int(self.fps.value()),
            loop=self.loop.isChecked(),
            custom_notes=self.custom_notes.text(),
            amplitude=float(self.amplitude.value()),
        )
        self._show_plan(plan)

    def _show_plan(self, plan: AnimationPlan) -> None:
        self.plan = plan
        self.frame_count.setValue(plan.frame_count)
        self.fps.setValue(plan.fps)
        self.loop.setChecked(plan.loop)
        self.amplitude.setValue(plan.amplitude)
        self.points.clear()
        for label, value in plan_points(plan):
            item = QListWidgetItem(f"{label}: {value}")
            item.setToolTip(value)
            self.points.addItem(item)
        self.plan_notes.setPlainText(plan_report(plan))
        self.status.setText(
            f"plan listo · {plan.action} · {plan.frame_count} fotogramas a {plan.fps} fps"
        )

    def plan_with_ai(self) -> None:
        action = str(self.action.currentData() or "idle")
        fallback = build_plan(
            action=action,
            species_id=self.state.character.spec.species_id,
            frame_count=int(self.frame_count.value()),
            fps=int(self.fps.value()),
            loop=self.loop.isChecked(),
        )
        task = make_animation_plan_task(
            action=action,
            species_id=self.state.character.spec.species_id,
            frame_count=int(self.frame_count.value()),
            fps=int(self.fps.value()),
            loop=self.loop.isChecked(),
            character_summary=self.state.character.spec.ficha(),
            extra=self.custom_notes.text(),
        )

        def done(raw: dict) -> None:
            plan = merge_ai_plan(raw, fallback)
            self._show_plan(plan)
            self.status.setText("plan enriquecido por la IA y validado localmente")

        self.state.submit(
            "plan de animacion",
            task,
            on_done=done,
            on_error=lambda exc: self.status.setText(f"la IA fallo: {exc}"),
        )
        self.status.setText("consultando al modelo de texto...")

    # ------------------------------------------------------------------
    # Generacion
    # ------------------------------------------------------------------
    def generate(self) -> None:
        if self.state.character.document is None:
            self.state.new_character()
        plan = build_plan(
            action=str(self.action.currentData() or "idle"),
            species_id=self.state.character.spec.species_id,
            frame_count=int(self.frame_count.value()),
            fps=int(self.fps.value()),
            loop=self.loop.isChecked(),
            custom_notes=self.custom_notes.text(),
            amplitude=float(self.amplitude.value()),
        )
        self._show_plan(plan)
        try:
            animation = self.state.generate_animation(plan, name=plan.action)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"no se pudo generar: {exc}")
            return
        self.status.setText(f"animacion generada · {len(animation)} fotogramas")
        self._evaluate(animation)

    def _evaluate(self, animation) -> None:
        try:
            frames = animation.frames()
            report = analyse_frames(frames, expected_fps=animation.fps)
            self.qa_label.setText(
                f"QA tecnica {report.score}/100 · {report.summary(3)}"
            )
        except Exception as exc:  # noqa: BLE001
            self.qa_label.setText(f"sin QA: {exc}")

    def on_animation_changed(self) -> None:
        animation = self.state.animation
        if animation is None:
            self.player.set_frames([])
            self.timeline.clear()
            return
        frames = animation.frames()
        self.player.set_frames(frames)
        self.view_fps.setValue(animation.fps)
        self.player.set_fps(animation.fps)
        self.loop_check.setChecked(animation.plan.loop)
        self.player.loop = animation.plan.loop
        self.timeline.clear()
        for i, image in enumerate(frames):
            item = QListWidgetItem(QIcon(pixmap_from_rgba(image)), f"{i + 1}")
            self.timeline.addItem(item)
        self.frame_label.setText(f"0/{len(frames)}")
        self._load_palette(animation)
        if frames:
            self.timeline.setCurrentRow(0)

    def _load_palette(self, animation) -> None:
        self.palette_list.clear()
        palette = animation.palette
        colors = palette.colors if palette is not None else [(255, 255, 255)]
        for color in colors:
            from PySide6.QtGui import QPixmap, QColor
            from PySide6.QtGui import QImage, QPainter

            img = QImage(16, 16, QImage.Format_RGB32)
            img.fill(QColor(*color[:3]))
            self.palette_list.addItem(
                QListWidgetItem(QIcon(QPixmap.fromImage(img)), "")
            )
        if colors:
            self._brush = (*colors[0][:3], 255)
            self.palette_list.setCurrentRow(0)

    # ------------------------------------------------------------------
    # Reproduccion
    # ------------------------------------------------------------------
    def toggle_play(self) -> None:
        self.player.toggle()
        self.play_btn.setText("Pausar" if self.player.playing else "Reproducir")

    def step(self, delta: int) -> None:
        self.player.pause()
        self.play_btn.setText("Reproducir")
        self.player.step(delta)
        self.timeline.setCurrentRow(self.player._index)

    def _sync_player(self, *_) -> None:
        self.player.loop = self.loop_check.isChecked()
        self.player.set_fps(self.view_fps.value())

    # ------------------------------------------------------------------
    # Edicion de fotograma
    # ------------------------------------------------------------------
    def select_frame(self, index: int) -> None:
        animation = self.state.animation
        if animation is None or index < 0:
            return
        docs = animation.documents()
        if index >= len(docs):
            return
        self._frame_index = index
        self._frame_doc = docs[index]
        self.canvas.set_image(self._frame_doc.composite())
        self.canvas.fit()
        self.player.goto(index)
        self.frame_label.setText(f"{index + 1}/{len(docs)}")

    def set_tool(self, key: str) -> None:
        self._tool = key
        for name, btn in self.tool_buttons.items():
            btn.setChecked(name == key)

    def _pick_color(self, row: int) -> None:
        animation = self.state.animation
        if animation is None or animation.palette is None or row < 0:
            return
        colors = animation.palette.colors
        if 0 <= row < len(colors):
            self._brush = (*colors[row][:3], 255)

    def _paint_press(self, x: int, y: int, button: int) -> None:
        if button != Qt.LeftButton.value or self._frame_doc is None:
            return
        if self._tool == "picker":
            image = self._frame_doc.composite()
            h, w = image.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                px = image[y, x]
                if px[3] > 0:
                    self._brush = (int(px[0]), int(px[1]), int(px[2]), 255)
            return
        self._frame_doc.begin_edit("pintar fotograma")
        self._drawing = True
        self._paint_at(x, y)

    def _paint_move(self, x: int, y: int, buttons: int) -> None:
        if self._drawing:
            self._paint_at(x, y)

    def _paint_release(self, x: int, y: int, button: int) -> None:
        if self._drawing and self._frame_doc is not None:
            self._frame_doc.commit_edit()
            self._drawing = False
            self.canvas.set_image(self._frame_doc.composite())

    def _paint_at(self, x: int, y: int) -> None:
        doc = self._frame_doc
        if doc is None:
            return
        layer = doc.layer
        image = layer.pixels
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        if layer.locked:
            return
        if self._tool == "fill":
            from ...core.image import flood_fill

            flood_fill(image, x, y, self._brush)
        elif self._tool == "eraser":
            image[y, x] = (0, 0, 0, 0)
        else:
            from ...core.image import _stamp

            _stamp(image, [x], [y], self._brush, brush=1)
        self.canvas.set_image(doc.composite())

    def undo_frame(self) -> None:
        if self._frame_doc is None:
            return
        self._frame_doc.undo_step()
        self.canvas.set_image(self._frame_doc.composite())

    def apply_frame(self) -> None:
        animation = self.state.animation
        if animation is None or self._frame_doc is None or self._frame_index < 0:
            return
        if self._frame_index >= len(animation.layers):
            return
        animation.layers[self._frame_index] = [
            layer.clone() for layer in self._frame_doc.layers
        ]
        animation._cache.clear()
        self.on_animation_changed()
        self.timeline.setCurrentRow(self._frame_index)
        self.status.setText(f"fotograma {self._frame_index + 1} actualizado")

    # ------------------------------------------------------------------
    def save(self) -> None:
        aid = self.state.save_animation()
        if aid:
            self.status.setText(f"animacion guardada ({aid})")

    def export_sheet(self) -> None:
        animation = self.state.animation
        if animation is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar hoja de sprites",
            f"{self.state.animation_name or 'animacion'}.png",
            "PNG (*.png)",
        )
        if not path:
            return
        save_png(animation.sprite_sheet(), path)
        self.status.setText(f"hoja exportada: {path}")
