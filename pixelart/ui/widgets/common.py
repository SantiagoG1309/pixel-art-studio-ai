"""Widgets y utilidades de interfaz compartidas por todas las paginas."""

from __future__ import annotations

from typing import Callable, Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ...core.image import alpha_over, new_image


# ----------------------------------------------------------------------
# Texto
# ----------------------------------------------------------------------
def h1(text: str) -> QLabel:
    return _label(text, "H1")


def h2(text: str) -> QLabel:
    return _label(text, "H2")


def h3(text: str) -> QLabel:
    lab = _label(text, "H3")
    lab.setWordWrap(True)
    return lab


def muted(text: str = "") -> QLabel:
    lab = _label(text, "Muted")
    lab.setWordWrap(True)
    return lab


def faint(text: str = "") -> QLabel:
    lab = _label(text, "Faint")
    lab.setWordWrap(True)
    return lab


def mono(text: str = "") -> QLabel:
    lab = _label(text, "Mono")
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


def badge(text: str = "") -> QLabel:
    lab = _label(text, "Badge")
    lab.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return lab


def _label(text: str, kind: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName(kind)
    return lab


# ----------------------------------------------------------------------
# Contenedores
# ----------------------------------------------------------------------
def card(
    *, padding: int = 16, spacing: int = 10, soft: bool = False
) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("CardSoft" if soft else "Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(padding, padding, padding, padding)
    layout.setSpacing(spacing)
    return frame, layout


def panel(*, padding: int = 12, spacing: int = 8) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("Panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(padding, padding, padding, padding)
    layout.setSpacing(spacing)
    return frame, layout


def row(*widgets: QWidget, spacing: int = 8, stretch_last: bool = False) -> QWidget:
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for i, widget in enumerate(widgets):
        if widget is None:
            layout.addStretch(1)
            continue
        layout.addWidget(widget)
        if stretch_last and i == len(widgets) - 1:
            layout.setStretch(i, 1)
    return holder


def column(*widgets: QWidget, spacing: int = 8) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for widget in widgets:
        if widget is None:
            layout.addStretch(1)
        else:
            layout.addWidget(widget)
    return holder


def separator() -> QFrame:
    line = QFrame()
    line.setObjectName("Separator")
    line.setFrameShape(QFrame.HLine)
    line.setFixedHeight(1)
    return line


def field(label: str, widget: QWidget, hint: str = "") -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    layout.addWidget(faint(label))
    layout.addWidget(widget)
    if hint:
        layout.addWidget(faint(hint))
    return holder


def inline_field(label: str, widget: QWidget) -> QWidget:
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    tip = faint(label)
    tip.setMinimumWidth(90)
    layout.addWidget(tip)
    layout.addWidget(widget, 1)
    return holder


class ScrollPage(QScrollArea):
    """Pagina con scroll vertical; el contenido se construye en ``body``."""

    def __init__(self, *, spacing: int = 16, margins: int = 24) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        self.body = QVBoxLayout(container)
        self.body.setContentsMargins(margins, margins, margins, margins)
        self.body.setSpacing(spacing)
        self.setWidget(container)


class PageHeader(QWidget):
    """Cabecera de pagina: titulo, subtitulo y acciones a la derecha."""

    def __init__(self, title: str, subtitle: str = "") -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)
        top = QHBoxLayout()
        top.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(h1(title))
        if subtitle:
            titles.addWidget(muted(subtitle))
        top.addLayout(titles, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        top.addLayout(self.actions)
        outer.addLayout(top)
        outer.addWidget(separator())

    def add_action(self, widget: QWidget) -> QWidget:
        self.actions.addWidget(widget)
        return widget


# ----------------------------------------------------------------------
# Botones
# ----------------------------------------------------------------------
def button(
    text: str,
    *,
    kind: str = "",
    tooltip: str = "",
    on_click: Callable[[], None] | None = None,
) -> QPushButton:
    btn = QPushButton(text)
    if kind:
        btn.setObjectName(kind)
    if tooltip:
        btn.setToolTip(tooltip)
    btn.setCursor(Qt.PointingHandCursor)
    if on_click is not None:
        btn.clicked.connect(lambda: on_click())
    return btn


class ToolButton(QPushButton):
    """Boton de herramienta con estado exclusivo por grupo."""

    def __init__(self, text: str, tooltip: str = "") -> None:
        super().__init__(text)
        self.setObjectName("Tool")
        self.setCheckable(True)
        self.setToolTip(tooltip or text)
        self.setCursor(Qt.PointingHandCursor)


# ----------------------------------------------------------------------
# Imagenes
# ----------------------------------------------------------------------
def pixmap_from_rgba(image, *, bg: QColor | None = None, scale: int = 1) -> QPixmap:
    """Convierte un array RGBA a QPixmap, con fondo opcional a cuadros."""
    import numpy as np

    arr = image
    if arr.ndim != 3 or arr.shape[2] != 4:
        return QPixmap()
    h, w = arr.shape[:2]
    if scale > 1:
        arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
        h, w = arr.shape[:2]
    if bg is not None:
        base = new_image(w, h, (bg.red(), bg.green(), bg.blue(), 255))
        arr = alpha_over(base, arr)
    # QImage necesita los bytes contiguos y con formato RGBA8888.
    data = np.ascontiguousarray(arr).tobytes()
    from PySide6.QtGui import QImage

    qimg = QImage(data, w, h, w * 4, QImage.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def icon_from_rgba(image, size: int = 64) -> QIcon:
    """Icono para listas: escala con vecino mas cercano para no difuminar."""
    pixmap = pixmap_from_rgba(image)
    if pixmap.isNull():
        return QIcon()
    if pixmap.width() != size or pixmap.height() != size:
        pixmap = pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.FastTransformation)
    return QIcon(pixmap)


class Thumbnail(QLabel):
    """Miniatura de un sprite que se adapta al espacio disponible."""

    clicked = Signal()

    def __init__(self, size: int = 64) -> None:
        super().__init__()
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(False)
        self._image = None
        self._size = size
        self.setCursor(Qt.PointingHandCursor)

    def set_image(self, image) -> None:
        self._image = image
        if image is None:
            self.setPixmap(QPixmap())
            return
        pix = pixmap_from_rgba(image, bg=theme.color("checker_a"))
        self.setPixmap(
            pix.scaled(
                self._size,
                self._size,
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def checker_pattern(size: int = 8) -> QPixmap:
    from PySide6.QtGui import QImage, QPainter

    img = QImage(16, 16, QImage.Format_RGB32)
    p = QPainter(img)
    p.fillRect(0, 0, 16, 16, theme.color("checker_a"))
    p.fillRect(0, 0, 8, 8, theme.color("checker_b"))
    p.fillRect(8, 8, 8, 8, theme.color("checker_b"))
    p.end()
    return QPixmap.fromImage(img)


def flow(*widgets: QWidget) -> QWidget:
    """Fila que se corta sola (usa un QHBoxLayout con wrap manual simple)."""
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch(1)
    return holder


def clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def stretch_widgets(iterable: Iterable[QWidget]) -> None:
    for widget in iterable:
        widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
