"""Comparador de animaciones: siluetas, proporciones, paleta y reproduccion."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...ai.tasks import make_comparison_task
from ...core.image import alpha_mask, load_png, new_image
from ...core.spritesheet import detect_grid, extract_frames
from ...qa.technical import compare_animations, compare_frames, metrics_text
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    badge,
    button,
    card,
    faint,
    h3,
    mono,
    pixmap_from_rgba,
    separator,
)
from ..widgets.pixel_view import AnimationPlayer, PixelCanvas


class ComparatorPage(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.frames_a: list[np.ndarray] = []
        self.frames_b: list[np.ndarray] = []
        self._index = 0
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._tick)
        state.animation_changed.connect(self.load_current_animation)
        state.busy_changed.connect(lambda busy: self.ai_btn.setEnabled(not busy))

    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 14)
        outer.setSpacing(12)

        header = PageHeader(
            "Comparador de animaciones",
            "Dos animaciones lado a lado, superposicion y metricas objetivas. "
            "La IA explica las diferencias; los numeros los mide el programa.",
        )
        header.add_action(
            button("Cargar A", kind="Ghost", on_click=lambda: self.load_file("a"))
        )
        header.add_action(
            button("Cargar B", kind="Ghost", on_click=lambda: self.load_file("b"))
        )
        header.add_action(
            button(
                "Animacion actual", kind="Ghost", on_click=self.load_current_animation
            )
        )
        header.add_action(button("Analizar con IA", on_click=self.analyse))
        outer.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_slot("a"))
        splitter.addWidget(self._build_slot("b"))
        splitter.addWidget(self._build_report())
        splitter.setSizes([360, 360, 400])
        outer.addWidget(splitter, 1)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.play_btn = button("Reproducir ambas", on_click=self.toggle_play)
        controls.addWidget(self.play_btn)
        controls.addWidget(button("◀", kind="Ghost", on_click=lambda: self.step(-1)))
        controls.addWidget(button("▶", kind="Ghost", on_click=lambda: self.step(1)))
        self.sync_box = QCheckBox("sincronizar fotogramas")
        self.sync_box.setChecked(True)
        controls.addWidget(self.sync_box)
        controls.addStretch(1)
        self.fps = QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(8)
        self.fps.valueChanged.connect(self.apply_fps)
        controls.addWidget(faint("fps"))
        controls.addWidget(self.fps)
        outer.addLayout(controls)

        self.status = faint("carga una animacion en cada lado")
        outer.addWidget(self.status)

    def _build_slot(self, side: str) -> QWidget:
        frame, layout = card(padding=12, spacing=6)
        top = QHBoxLayout()
        title = badge("A" if side == "a" else "B")
        top.addWidget(title)
        self_side = faint("")
        top.addWidget(self_side)
        top.addStretch(1)
        top.addWidget(
            button("Archivo", kind="Ghost", on_click=lambda: self.load_file(side))
        )
        top.addWidget(
            button("Actual", kind="Ghost", on_click=lambda: self._load_current(side))
        )
        layout.addLayout(top)

        player = AnimationPlayer(zoom=4)
        player.canvas.setMinimumSize(280, 280)
        layout.addWidget(player, 1)

        info = mono("sin animacion")
        layout.addWidget(info)

        frames = QListWidget()
        frames.setViewMode(QListWidget.IconMode)
        frames.setIconSize(QSize(34, 34))
        frames.setSpacing(2)
        frames.setMaximumHeight(80)
        layout.addWidget(frames)

        if side == "a":
            self.player_a, self.info_a, self.list_a = player, info, frames
        else:
            self.player_b, self.info_b, self.list_b = player, info, frames
        return frame

    def _build_report(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        layout.addWidget(h3("Superposicion y metricas"))

        self.overlay_mode = QComboBox()
        self.overlay_mode.addItem("superposicion 50%", "blend")
        self.overlay_mode.addItem("siluetas A/B", "silhouette")
        self.overlay_mode.addItem("diferencia", "diff")
        self.overlay_mode.currentIndexChanged.connect(self.refresh_overlay)
        layout.addWidget(self.overlay_mode)

        self.overlay = PixelCanvas(zoom=3, interactive=False)
        self.overlay.setMinimumSize(260, 200)
        layout.addWidget(self.overlay, 1)

        layout.addWidget(separator())
        self.metrics = QPlainTextEdit()
        self.metrics.setReadOnly(True)
        self.metrics.setObjectName("Mono")
        self.metrics.setMaximumHeight(140)
        layout.addWidget(self.metrics)

        self.ai_btn = button("Explicar diferencias con IA", on_click=self.analyse)
        layout.addWidget(self.ai_btn)
        self.explanation = QPlainTextEdit()
        self.explanation.setReadOnly(True)
        self.explanation.setMaximumHeight(170)
        layout.addWidget(self.explanation)
        return frame

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------
    def load_current_animation(self, *_) -> None:
        self._load_current("a")

    def _load_current(self, side: str) -> None:
        animation = self.state.animation
        if animation is None:
            self.status.setText("no hay animacion generada")
            return
        frames = animation.frames()
        self._set_frames(side, frames, animation.plan.action)
        self.fps.setValue(animation.fps)

    def load_file(self, side: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, f"Cargar animacion {side.upper()}", "", "Imagenes (*.png *.bmp *.gif)"
        )
        if not path:
            return
        try:
            image = load_png(path)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"no se pudo abrir: {exc}")
            return
        h, w = image.shape[:2]
        if w >= 2 * h or h >= 2 * w:
            grid = detect_grid(image)
            frames = [f.image for f in extract_frames(image, grid)]
        else:
            frames = [image]
        name = path.rsplit("\\", 1)[-1]
        self._set_frames(side, frames, name)
        self.status.setText(f"{len(frames)} fotogramas cargados en {side.upper()}")

    def _set_frames(self, side: str, frames: list[np.ndarray], name: str) -> None:
        if side == "a":
            self.frames_a = frames
            self.player_a.set_frames(frames)
            self.info_a.setText(f"{name} · {len(frames)} fotogramas")
            _fill_icons(self.list_a, frames)
        else:
            self.frames_b = frames
            self.player_b.set_frames(frames)
            self.info_b.setText(f"{name} · {len(frames)} fotogramas")
            _fill_icons(self.list_b, frames)
        self.update_metrics()
        self.refresh_overlay()

    # ------------------------------------------------------------------
    # Reproduccion
    # ------------------------------------------------------------------
    def toggle_play(self) -> None:
        if not self.frames_a and not self.frames_b:
            return
        playing = self._timer.isActive()
        if playing:
            self._timer.stop()
            self.play_btn.setText("Reproducir ambas")
        else:
            self._timer.start(max(20, int(1000 / max(1, self.fps.value()))))
            self.play_btn.setText("Pausar")

    def step(self, delta: int) -> None:
        self._timer.stop()
        self.play_btn.setText("Reproducir ambas")
        count = max(len(self.frames_a), len(self.frames_b))
        if count == 0:
            return
        self._index = (self._index + delta) % count
        self._show(self._index)

    def _tick(self) -> None:
        count = max(len(self.frames_a), len(self.frames_b))
        if count == 0:
            return
        self._index = (self._index + 1) % count
        self._show(self._index)

    def _show(self, index: int) -> None:
        if self.frames_a:
            self.player_a.goto(index % len(self.frames_a))
            self.list_a.setCurrentRow(index % len(self.frames_a))
        if self.frames_b:
            self.player_b.goto(index % len(self.frames_b))
            self.list_b.setCurrentRow(index % len(self.frames_b))
        self.refresh_overlay()

    def apply_fps(self, value: int) -> None:
        if self._timer.isActive():
            self._timer.start(max(20, int(1000 / max(1, value))))

    # ------------------------------------------------------------------
    # Superposicion
    # ------------------------------------------------------------------
    def _frame_pair(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        a = self.frames_a[self._index % len(self.frames_a)] if self.frames_a else None
        b = self.frames_b[self._index % len(self.frames_b)] if self.frames_b else None
        if a is None and b is None:
            return None, None
        if a is None:
            a = new_image(b.shape[1], b.shape[0])
        if b is None:
            b = new_image(a.shape[1], a.shape[0])
        if a.shape != b.shape:
            h = min(a.shape[0], b.shape[0])
            w = min(a.shape[1], b.shape[1])
            a, b = a[:h, :w], b[:h, :w]
        return a, b

    def refresh_overlay(self, *_) -> None:
        a, b = self._frame_pair()
        if a is None:
            self.overlay.set_image(None)
            return
        mode = self.overlay_mode.currentData()
        mask_a = alpha_mask(a)
        mask_b = alpha_mask(b)
        if mode == "silhouette":
            h, w = a.shape[:2]
            out = new_image(w, h, (18, 20, 27, 255))
            both = mask_a & mask_b
            only_a = mask_a & ~mask_b
            only_b = mask_b & ~mask_a
            out[both] = (150, 155, 170, 255)
            out[only_a] = (255, 107, 129, 255)
            out[only_b] = (87, 200, 255, 255)
        elif mode == "diff":
            diff = np.any(a != b, axis=2)
            out = new_image(a.shape[1], a.shape[0], (18, 20, 27, 255))
            out[diff & (mask_a | mask_b)] = (255, 200, 97, 255)
        else:
            out = a.astype(np.float32) * 0.5 + b.astype(np.float32) * 0.5
            out = np.clip(out, 0, 255).astype(np.uint8)
        self.overlay.set_image(out)

    # ------------------------------------------------------------------
    # Metricas e IA
    # ------------------------------------------------------------------
    def update_metrics(self) -> None:
        if not self.frames_a or not self.frames_b:
            self.metrics.setPlainText("se necesitan dos animaciones")
            return
        metrics = compare_animations(self.frames_a, self.frames_b)
        first = compare_frames(self.frames_a[0], self.frames_b[0])
        lines = [metrics_text(metrics), "", "primer fotograma:"]
        lines.append(metrics_text(first))
        self.metrics.setPlainText("\n".join(lines))

    def analyse(self) -> None:
        if not self.frames_a or not self.frames_b:
            self.status.setText("carga dos animaciones primero")
            return
        metrics = compare_animations(self.frames_a, self.frames_b)
        task = make_comparison_task(
            left=f"A: {len(self.frames_a)} fotogramas",
            right=f"B: {len(self.frames_b)} fotogramas",
            metrics=metrics_text(metrics),
        )

        def done(result: dict) -> None:
            lines = []
            if result.get("summary"):
                lines.append(str(result["summary"]))
            for key, label in (
                ("differences", "diferencias"),
                ("corrections", "correcciones"),
                ("recommendations", "recomendaciones"),
            ):
                values = result.get(key) or []
                if values:
                    lines.append("")
                    lines.append(f"{label}:")
                    lines.extend(f"  - {value}" for value in values)
            self.explanation.setPlainText("\n".join(lines) or "sin respuesta util")
            self.status.setText("comparacion explicada por la IA")

        self.state.submit(
            "comparacion",
            task,
            on_done=done,
            on_error=lambda exc: self.status.setText(f"la IA fallo: {exc}"),
        )
        self.status.setText("consultando al modelo de texto...")


def _fill_icons(widget: QListWidget, frames: list[np.ndarray]) -> None:
    widget.clear()
    for i, frame in enumerate(frames):
        widget.addItem(QListWidgetItem(QIcon(pixmap_from_rgba(frame)), str(i + 1)))
