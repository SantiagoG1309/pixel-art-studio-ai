"""Lienzo de pixeles interactivo: zoom, rejilla, seleccion y eventos.

El widget no sabe dibujar herramientas: solo traduce la posicion del raton a
coordenadas de pixel y avisa. Quien lo usa (el editor) aplica la herramienta
sobre el documento. Asi la vista se puede reutilizar en previsualizaciones.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from .. import theme
from ...core.image import new_image, alpha_over


class PixelCanvas(QWidget):
    """Vista ampliable de una imagen RGBA con rejilla opcional."""

    pixel_pressed = Signal(int, int, int)
    pixel_moved = Signal(int, int, int)
    pixel_released = Signal(int, int, int)
    pixel_hovered = Signal(int, int)
    zoom_changed = Signal(int)

    def __init__(self, *, zoom: int = 8, interactive: bool = True) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(160, 160)
        self._zoom = max(1, int(zoom))
        self._offset = QPoint(0, 0)
        self._image: np.ndarray | None = None
        self._overlay: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._overlay_pix: QPixmap | None = None
        self._version = 0
        self._cache_key = None
        self.show_grid = True
        self.grid_alpha = 60
        self.checker = True
        self.interactive = interactive
        self.selection: QRect | None = None
        self.margin = 12
        self._panning = False
        self._pan_start = QPoint()
        self._pan_offset = QPoint()
        self._space = False
        self.canvas_color = theme.color("canvas_bg")
        self._build_checker()

    # ------------------------------------------------------------------
    # Datos
    # ------------------------------------------------------------------
    def set_image(self, image: np.ndarray | None, *, key=None) -> None:
        if key is not None and key == self._cache_key and image is self._image:
            return
        self._image = image
        self._cache_key = key if key is not None else id(image)
        self._pixmap = None
        self.update()

    @property
    def image(self) -> np.ndarray | None:
        return self._image

    def set_overlay(self, overlay: np.ndarray | None) -> None:
        self._overlay = overlay
        self._overlay_pix = None
        self.update()

    def image_size(self) -> tuple[int, int]:
        if self._image is None:
            return (0, 0)
        return (self._image.shape[1], self._image.shape[0])

    # ------------------------------------------------------------------
    # Zoom / encuadre
    # ------------------------------------------------------------------
    @property
    def zoom(self) -> int:
        return self._zoom

    def set_zoom(self, zoom: int, *, anchor: QPoint | None = None) -> None:
        zoom = max(1, min(48, int(zoom)))
        if zoom == self._zoom:
            return
        anchor = anchor or QRect(0, 0, self.width(), self.height()).center()
        before = self.to_image(anchor)
        self._zoom = zoom
        after = self.to_image_origin()
        # Mantener el pixel bajo el cursor.
        if before is not None and after is not None:
            target_x = anchor.x() - before[0] * zoom
            target_y = anchor.y() - before[1] * zoom
            self._offset = QPoint(int(target_x), int(target_y))
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom + (1 if self._zoom < 4 else 2))

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom - (1 if self._zoom <= 4 else 2))

    def reset_view(self) -> None:
        self._offset = QPoint(0, 0)
        self.fit()

    def fit(self) -> None:
        w, h = self.image_size()
        if w <= 0 or h <= 0:
            return
        avail_w = max(1, self.width() - self.margin * 2)
        avail_h = max(1, self.height() - self.margin * 2)
        zoom = max(1, min(avail_w // w, avail_h // h))
        self._zoom = min(48, max(1, int(zoom)))
        self._center()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _center(self) -> None:
        w, h = self.image_size()
        self._offset = QPoint(
            (self.width() - w * self._zoom) // 2,
            (self.height() - h * self._zoom) // 2,
        )

    def to_image_origin(self) -> tuple[int, int] | None:
        if self._image is None:
            return None
        return (0, 0)

    def to_image(self, pos: QPoint) -> tuple[int, int] | None:
        if self._image is None:
            return None
        h, w = self._image.shape[:2]
        x = (pos.x() - self._offset.x()) // self._zoom
        y = (pos.y() - self._offset.y()) // self._zoom
        return (int(x), int(y))

    def in_bounds(self, x: int, y: int) -> bool:
        w, h = self.image_size()
        return 0 <= x < w and 0 <= y < h

    # ------------------------------------------------------------------
    # Pintado
    # ------------------------------------------------------------------
    def _build_checker(self) -> None:
        img = QImage(16, 16, QImage.Format_RGB32)
        p = QPainter(img)
        p.fillRect(0, 0, 16, 16, theme.color("checker_a"))
        p.fillRect(0, 0, 8, 8, theme.color("checker_b"))
        p.fillRect(8, 8, 8, 8, theme.color("checker_b"))
        p.end()
        self._checker = QPixmap.fromImage(img)

    def _ensure_pixmap(self) -> None:
        if self._pixmap is not None or self._image is None:
            return
        arr = np.ascontiguousarray(self._image)
        h, w = arr.shape[:2]
        qimg = QImage(arr.tobytes(), w, h, w * 4, QImage.Format_RGBA8888)
        self._pixmap = QPixmap.fromImage(qimg.copy())

    def _ensure_overlay(self) -> None:
        if self._overlay_pix is not None or self._overlay is None:
            return
        arr = np.ascontiguousarray(self._overlay)
        h, w = arr.shape[:2]
        qimg = QImage(arr.tobytes(), w, h, w * 4, QImage.Format_RGBA8888)
        self._overlay_pix = QPixmap.fromImage(qimg.copy())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.fillRect(self.rect(), self.canvas_color)

        if self._image is None:
            painter.setPen(theme.color("text_faint"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Sin imagen")
            return

        self._ensure_pixmap()
        self._ensure_overlay()
        w, h = self.image_size()
        target = QRect(
            self._offset.x(), self._offset.y(), w * self._zoom, h * self._zoom
        )

        if self.checker:
            painter.fillRect(target, self._checker)

        if self._pixmap is not None:
            painter.drawPixmap(target, self._pixmap)

        if self._overlay_pix is not None:
            painter.drawPixmap(target, self._overlay_pix)

        if self.show_grid and self._zoom >= 6:
            pen = QPen(QColor(theme.COLORS["grid"]))
            pen.setWidth(1)
            pen.setCosmetic(True)
            col = QColor(theme.COLORS["grid"])
            col.setAlpha(self.grid_alpha)
            pen.setColor(col)
            painter.setPen(pen)
            x0, y0 = target.left(), target.top()
            for i in range(1, w):
                x = x0 + i * self._zoom
                painter.drawLine(x, y0, x, y0 + h * self._zoom)
            for j in range(1, h):
                y = y0 + j * self._zoom
                painter.drawLine(x0, y, x0 + w * self._zoom, y)

        # Borde del lienzo
        painter.setPen(QPen(theme.color("border_hi"), 1))
        painter.drawRect(target.adjusted(-1, -1, 0, 0))

        if self.selection is not None:
            sel = QRect(
                self._offset.x() + self.selection.x() * self._zoom,
                self._offset.y() + self.selection.y() * self._zoom,
                self.selection.width() * self._zoom,
                self.selection.height() * self._zoom,
            )
            pen = QPen(theme.color("accent"), 1, Qt.DashLine)
            pen.setDashPattern([4, 4])
            painter.setPen(pen)
            painter.setBrush(QColor(124, 92, 255, 28))
            painter.drawRect(sel)

    # ------------------------------------------------------------------
    # Eventos
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if not self.interactive:
            return
        pos = event.position().toPoint()
        if event.button() == Qt.MiddleButton or (
            self._space and event.button() == Qt.LeftButton
        ):
            self._panning = True
            self._pan_start = pos
            self._pan_offset = QPoint(self._offset)
            self.setCursor(Qt.ClosedHandCursor)
            return
        coords = self.to_image(pos)
        if coords is None:
            return
        x, y = coords
        if not self.in_bounds(x, y) and event.button() == Qt.LeftButton:
            return
        self.pixel_pressed.emit(x, y, int(event.button().value))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        if self._panning:
            delta = pos - self._pan_start
            self._offset = self._pan_offset + delta
            self.update()
            return
        coords = self.to_image(pos)
        if coords is None:
            return
        x, y = coords
        self.pixel_hovered.emit(x, y)
        if self.in_bounds(x, y):
            self.pixel_moved.emit(x, y, int(event.buttons().value))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CrossCursor)
            return
        coords = self.to_image(event.position().toPoint())
        if coords is None:
            return
        self.pixel_released.emit(coords[0], coords[1], int(event.button().value))

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.ShiftModifier:
            self._offset = QPoint(
                self._offset.x() + (24 if delta > 0 else -24), self._offset.y()
            )
            self.update()
            return
        anchor = event.position().toPoint()
        step = 1 if self._zoom < 4 else max(1, self._zoom // 4)
        self.set_zoom(self._zoom + (step if delta > 0 else -step), anchor=anchor)
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space:
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space:
            self._space = False
            self.setCursor(Qt.CrossCursor)
        super().keyReleaseEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._image is not None and self._offset == QPoint(0, 0):
            self.fit()


class AnimationPlayer(QWidget):
    """Reproductor simple de una lista de fotogramas con zoom y bucle."""

    frame_changed = Signal(int)

    def __init__(self, *, zoom: int = 4) -> None:
        super().__init__()
        self.canvas = PixelCanvas(zoom=zoom, interactive=False)
        from PySide6.QtWidgets import QVBoxLayout
        from PySide6.QtCore import QTimer

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self._frames: list[np.ndarray] = []
        self._index = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.fps = 8
        self.loop = True
        self.playing = False

    def set_frames(self, frames: list[np.ndarray], *, fit: bool = True) -> None:
        self._frames = list(frames)
        self._index = 0
        if self._frames:
            self.canvas.set_image(self._frames[0])
            if fit:
                self.canvas.fit()
        else:
            self.canvas.set_image(None)

    def set_fps(self, fps: int) -> None:
        self.fps = max(1, min(60, int(fps)))
        if self.playing:
            self._timer.start(max(10, int(1000 / self.fps)))

    def play(self) -> None:
        if not self._frames:
            return
        self.playing = True
        self._timer.start(max(10, int(1000 / self.fps)))

    def pause(self) -> None:
        self.playing = False
        self._timer.stop()

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def step(self, delta: int = 1) -> None:
        if not self._frames:
            return
        self._index = (self._index + delta) % len(self._frames)
        self.canvas.set_image(self._frames[self._index])
        self.frame_changed.emit(self._index)

    def goto(self, index: int) -> None:
        if not self._frames:
            return
        self._index = max(0, min(len(self._frames) - 1, int(index)))
        self.canvas.set_image(self._frames[self._index])
        self.frame_changed.emit(self._index)

    def _tick(self) -> None:
        if not self._frames:
            return
        nxt = self._index + 1
        if nxt >= len(self._frames):
            if not self.loop:
                self.pause()
                return
            nxt = 0
        self.goto(nxt)


__all__ = ["PixelCanvas", "AnimationPlayer", "new_image"]
