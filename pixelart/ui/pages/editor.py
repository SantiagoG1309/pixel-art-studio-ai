"""Editor de pixel art manual: herramientas, capas, paleta y seleccion."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...ai.tasks import make_selection_edit_task
from ...core.document import PixelDocument
from ...core.image import (
    alpha_over,
    draw_line,
    draw_rect,
    flip_h,
    flip_v,
    flood_fill,
    load_png,
    new_image,
    resize_nearest,
    rotate90,
    save_png,
)
from ...core.palette import BUILTIN_PALETTES, Palette, hex_to_rgba
from ...gfx.character import CharacterSpec
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    ToolButton,
    badge,
    button,
    card,
    faint,
    h3,
    mono,
    muted,
    separator,
)
from ..widgets.pixel_view import PixelCanvas


TOOLS = [
    ("pencil", "Lapiz", "Dibuja pixel a pixel"),
    ("eraser", "Borrador", "Borra pixeles de la capa activa"),
    ("line", "Linea", "Traza una linea recta"),
    ("rect", "Rectangulo", "Rectangulo sin relleno"),
    ("fill", "Relleno", "Rellena una zona del mismo color"),
    ("picker", "Cuentagotas", "Toma el color de un pixel"),
    ("select", "Seleccion", "Marca una zona para editar solo ahi"),
]


class EditorPage(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.tool = "pencil"
        self.brush = 1
        self.symmetry = False
        self.color = (255, 255, 255, 255)
        self.clipboard: np.ndarray | None = None
        self._drawing = False
        self._shape_start: tuple[int, int] | None = None
        self._updating_layers = False
        self._build()
        state.character_changed.connect(self.on_document_changed)
        self.on_document_changed()

    # ------------------------------------------------------------------
    @property
    def doc(self) -> PixelDocument | None:
        return self.state.character.document

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 14)
        outer.setSpacing(12)

        header = PageHeader(
            "Editor de pixel art",
            "Herramientas reales sobre capas RGBA. La IA solo puede editar la "
            "seleccion y nunca toca los pixeles de fuera.",
        )
        self.undo_btn = button("Deshacer", kind="Ghost", on_click=self.undo)
        self.redo_btn = button("Rehacer", kind="Ghost", on_click=self.redo)
        self.import_btn = button("Importar", kind="Ghost", on_click=self.import_image)
        self.export_btn = button("Exportar PNG", on_click=self.export_png)
        for btn in (self.undo_btn, self.redo_btn, self.import_btn, self.export_btn):
            header.add_action(btn)
        outer.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_tools())
        splitter.addWidget(self._build_canvas())
        splitter.addWidget(self._build_layers())
        splitter.setSizes([240, 620, 300])
        outer.addWidget(splitter, 1)

        self.status = faint("listo")
        outer.addWidget(self.status)

    def _build_tools(self) -> QWidget:
        frame, layout = card(padding=12, spacing=8)
        layout.addWidget(h3("Herramientas"))
        grid = QGridLayout()
        grid.setSpacing(4)
        self.tool_buttons: dict[str, ToolButton] = {}
        for index, (key, label, tip) in enumerate(TOOLS):
            btn = ToolButton(label, tip)
            btn.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            self.tool_buttons[key] = btn
            grid.addWidget(btn, index // 2, index % 2)
        layout.addLayout(grid)
        self.tool_buttons["pencil"].setChecked(True)

        layout.addWidget(separator())
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(1, 12)
        self.brush_spin.setValue(1)
        self.brush_spin.valueChanged.connect(lambda v: setattr(self, "brush", int(v)))
        layout.addWidget(_labeled("Grosor", self.brush_spin))
        self.symmetry_box = QCheckBox("Simetria horizontal")
        self.symmetry_box.toggled.connect(lambda v: setattr(self, "symmetry", bool(v)))
        layout.addWidget(self.symmetry_box)
        self.grid_box = QCheckBox("Rejilla")
        self.grid_box.setChecked(True)
        self.grid_box.toggled.connect(
            lambda v: setattr(self.canvas, "show_grid", bool(v))
        )
        layout.addWidget(self.grid_box)

        layout.addWidget(separator())
        layout.addWidget(h3("Paleta"))
        self.palette_combo = QComboBox()
        self.palette_combo.addItem("del documento", "doc")
        for name in BUILTIN_PALETTES:
            self.palette_combo.addItem(name, name)
        self.palette_combo.currentIndexChanged.connect(self.load_palette)
        layout.addWidget(self.palette_combo)

        self.colors = QListWidget()
        self.colors.setViewMode(QListWidget.IconMode)
        self.colors.setIconSize(QSize(22, 22))
        self.colors.setSpacing(3)
        self.colors.setResizeMode(QListWidget.Adjust)
        self.colors.currentRowChanged.connect(self.pick_palette_color)
        layout.addWidget(self.colors, 1)

        row = QHBoxLayout()
        self.color_preview = QLabel()
        self.color_preview.setFixedSize(28, 28)
        row.addWidget(self.color_preview)
        row.addWidget(button("Color...", kind="Ghost", on_click=self.pick_custom_color))
        layout.addLayout(row)

        layout.addWidget(separator())
        self.doc_info = mono("")
        layout.addWidget(self.doc_info)
        return frame

    def _build_canvas(self) -> QWidget:
        frame, layout = card(padding=12, spacing=6)
        top = QHBoxLayout()
        self.tool_label = badge("lapiz")
        self.pos_label = faint("—")
        top.addWidget(self.tool_label)
        top.addStretch(1)
        top.addWidget(self.pos_label)
        top.addStretch(1)
        top.addWidget(
            button("−", kind="Ghost", on_click=lambda: self.canvas.zoom_out())
        )
        top.addWidget(
            button("Ajustar", kind="Ghost", on_click=lambda: self.canvas.fit())
        )
        top.addWidget(button("+", kind="Ghost", on_click=lambda: self.canvas.zoom_in()))
        layout.addLayout(top)

        self.canvas = PixelCanvas(zoom=10)
        self.canvas.setMinimumSize(360, 360)
        self.canvas.pixel_pressed.connect(self.on_press)
        self.canvas.pixel_moved.connect(self.on_move)
        self.canvas.pixel_released.connect(self.on_release)
        self.canvas.pixel_hovered.connect(self.on_hover)
        layout.addWidget(self.canvas, 1)

        layout.addWidget(separator())
        layout.addWidget(h3("Seleccion"))
        sel = QHBoxLayout()
        sel.setSpacing(4)
        sel.addWidget(button("Copiar", kind="Ghost", on_click=self.copy_selection))
        sel.addWidget(button("Pegar", kind="Ghost", on_click=self.paste_selection))
        sel.addWidget(button("Borrar", kind="Ghost", on_click=self.clear_selection))
        sel.addWidget(button("Rotar", kind="Ghost", on_click=self.rotate_selection))
        sel.addWidget(button("Voltear", kind="Ghost", on_click=self.flip_selection))
        sel.addWidget(button("Quitar", kind="Ghost", on_click=self.drop_selection))
        layout.addLayout(sel)

        ai = QHBoxLayout()
        self.ai_prompt = QLineEdit()
        self.ai_prompt.setPlaceholderText("peticion para editar solo la seleccion")
        ai.addWidget(self.ai_prompt, 1)
        self.ai_btn = button("Editar con IA", on_click=self.edit_selection_with_ai)
        ai.addWidget(self.ai_btn)
        layout.addLayout(ai)
        self.ai_info = faint(
            "la IA propone operaciones; se aplican solo dentro de la seleccion"
        )
        layout.addWidget(self.ai_info)
        return frame

    def _build_layers(self) -> QWidget:
        frame, layout = card(padding=12, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Capas"))
        top.addStretch(1)
        self.layer_count = badge("0")
        top.addWidget(self.layer_count)
        layout.addLayout(top)

        self.layers = QListWidget()
        self.layers.currentRowChanged.connect(self.select_layer)
        self.layers.itemChanged.connect(self.layer_toggled)
        layout.addWidget(self.layers, 1)

        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(button("+", kind="Ghost", on_click=self.add_layer))
        row.addWidget(button("Duplicar", kind="Ghost", on_click=self.duplicate_layer))
        row.addWidget(button("Eliminar", kind="Ghost", on_click=self.delete_layer))
        layout.addLayout(row)
        row2 = QHBoxLayout()
        row2.setSpacing(4)
        row2.addWidget(
            button("Subir", kind="Ghost", on_click=lambda: self.move_layer(1))
        )
        row2.addWidget(
            button("Bajar", kind="Ghost", on_click=lambda: self.move_layer(-1))
        )
        layout.addLayout(row2)

        layout.addWidget(faint("Opacidad de la capa"))
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(100)
        self.opacity.valueChanged.connect(self.set_opacity)
        layout.addWidget(self.opacity)

        layout.addWidget(separator())
        layout.addWidget(h3("Documento"))
        self.size_label = mono("")
        layout.addWidget(self.size_label)
        row3 = QHBoxLayout()
        row3.setSpacing(4)
        row3.addWidget(button("Rotar 90", kind="Ghost", on_click=self.rotate_document))
        row3.addWidget(button("Voltear", kind="Ghost", on_click=self.flip_document))
        layout.addLayout(row3)
        row4 = QHBoxLayout()
        row4.setSpacing(4)
        row4.addWidget(button("Nuevo", kind="Ghost", on_click=self.new_document))
        row4.addWidget(
            button("Redimensionar", kind="Ghost", on_click=self.resize_document)
        )
        layout.addLayout(row4)
        return frame

    # ------------------------------------------------------------------
    # Documento
    # ------------------------------------------------------------------
    def ensure_document(self) -> PixelDocument:
        doc = self.doc
        if doc is None:
            doc = PixelDocument(64, 64, name="editor")
            doc.add_layer("fondo", filled=(0, 0, 0, 0))
            self.state.character.document = doc
        return doc

    def on_document_changed(self) -> None:
        doc = self.ensure_document()
        self.canvas.set_image(doc.composite())
        self.load_palette()
        self.refresh_layers()
        self.size_label.setText(
            f"{doc.width} x {doc.height} px · {len(doc.layers)} capas"
        )
        if not getattr(self, "_fitted", False):
            self.canvas.fit()
            self._fitted = True

    def new_document(self) -> None:
        size, ok = QInputDialog.getInt(
            self, "Nuevo documento", "Lado en pixeles", 64, 8, 512
        )
        if not ok:
            return
        doc = PixelDocument(size, size, name="nuevo")
        doc.add_layer("capa 1", filled=(0, 0, 0, 0))
        self.state.set_document(doc)
        self.status.setText(f"documento nuevo de {size}x{size}")
        self._fitted = False
        self.canvas.fit()

    def resize_document(self) -> None:
        doc = self.ensure_document()
        w, ok = QInputDialog.getInt(self, "Redimensionar", "Ancho", doc.width, 8, 512)
        if not ok:
            return
        h, ok = QInputDialog.getInt(self, "Redimensionar", "Alto", doc.height, 8, 512)
        if not ok:
            return
        doc.resize(w, h)
        self.canvas.set_image(doc.composite())
        self.size_label.setText(
            f"{doc.width} x {doc.height} px · {len(doc.layers)} capas"
        )
        self.canvas.fit()

    def rotate_document(self) -> None:
        doc = self.ensure_document()
        doc.rotate()
        self.canvas.set_image(doc.composite())
        self.canvas.fit()
        self.size_label.setText(
            f"{doc.width} x {doc.height} px · {len(doc.layers)} capas"
        )
        self.status.setText("documento rotado 90 grados")

    def flip_document(self) -> None:
        doc = self.ensure_document()
        doc.flip(horizontal=True)
        self.canvas.set_image(doc.composite())
        self.status.setText("documento volteado")

    def undo(self) -> None:
        doc = self.doc
        if doc is None:
            return
        label = doc.undo_step()
        if label:
            self.after_change(f"deshecho: {label}")

    def redo(self) -> None:
        doc = self.doc
        if doc is None:
            return
        label = doc.redo_step()
        if label:
            self.after_change(f"rehecho: {label}")

    def after_change(self, message: str = "") -> None:
        doc = self.ensure_document()
        self.canvas.set_image(doc.composite())
        self.refresh_layers()
        if message:
            self.status.setText(message)

    def import_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar imagen", "", "Imagenes (*.png *.gif *.bmp *.jpg *.jpeg)"
        )
        if not path:
            return
        try:
            image = load_png(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "No se pudo importar", str(exc))
            return
        doc = self.ensure_document()
        mode, ok = QInputDialog.getItem(
            self,
            "Importar",
            "Como quieres importarlo",
            ["como capa nueva (ajustada)", "reemplazar documento"],
            editable=False,
        )
        if not ok:
            return
        if mode.startswith("reemplazar"):
            new_doc = PixelDocument(image.shape[1], image.shape[0], name="importado")
            new_doc.add_layer("importado", filled=(0, 0, 0, 0))
            new_doc.layers[0].pixels = image.copy()
            self.state.set_document(new_doc)
            self._fitted = False
            self.canvas.fit()
        else:
            h, w = image.shape[:2]
            if (w, h) != (doc.width, doc.height):
                image = resize_nearest(image, doc.width, doc.height)
            layer = doc.add_layer("importado", filled=(0, 0, 0, 0))
            doc.begin_edit("importar capa")
            layer.pixels = image.copy()
            doc.commit_edit()
            self.after_change("imagen importada como capa")
        self.load_palette()

    def export_png(self) -> None:
        doc = self.ensure_document()
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar PNG", "sprite.png", "PNG (*.png)"
        )
        if not path:
            return
        save_png(doc.composite(), path)
        self.status.setText(f"exportado: {path}")

    # ------------------------------------------------------------------
    # Paleta
    # ------------------------------------------------------------------
    def load_palette(self, *_) -> None:
        doc = self.ensure_document()
        choice = self.palette_combo.currentData()
        if choice == "doc" and doc.palette is not None:
            colors = doc.palette.colors
        elif choice and choice != "doc":
            colors = [hex_to_rgba(h)[:3] for h in BUILTIN_PALETTES.get(choice, [])]
        else:
            colors = [(0, 0, 0), (255, 255, 255), (124, 92, 255), (255, 107, 129)]
        self.colors.clear()
        for color in colors:
            self.colors.addItem(QListWidgetItem(_swatch(color), ""))
        if colors:
            self.pick_palette_color(0)

    def pick_palette_color(self, row: int) -> None:
        doc = self.doc
        choice = self.palette_combo.currentData()
        if choice == "doc" and doc is not None and doc.palette is not None:
            colors = doc.palette.colors
        elif choice and choice != "doc":
            colors = [hex_to_rgba(h)[:3] for h in BUILTIN_PALETTES.get(choice, [])]
        else:
            colors = [(0, 0, 0), (255, 255, 255), (124, 92, 255), (255, 107, 129)]
        if 0 <= row < len(colors):
            r, g, b = colors[row][:3]
            self.color = (int(r), int(g), int(b), 255)
            self._update_color_preview()

    def pick_custom_color(self) -> None:
        from PySide6.QtWidgets import QColorDialog

        chosen = QColorDialog.getColor(QColor(*self.color[:3]), self, "Color de pincel")
        if chosen.isValid():
            self.color = (chosen.red(), chosen.green(), chosen.blue(), 255)
            self._update_color_preview()

    def _update_color_preview(self) -> None:
        self.color_preview.setStyleSheet(
            f"background: #{self.color[0]:02x}{self.color[1]:02x}{self.color[2]:02x};"
            "border: 1px solid #3b4360; border-radius: 6px;"
        )

    # ------------------------------------------------------------------
    # Herramientas
    # ------------------------------------------------------------------
    def set_tool(self, key: str) -> None:
        self.tool = key
        for name, btn in self.tool_buttons.items():
            btn.setChecked(name == key)
        label = dict((k, l) for k, l, _ in TOOLS).get(key, key)
        self.tool_label.setText(label.lower())
        self.status.setText(f"herramienta: {label}")

    def on_hover(self, x: int, y: int) -> None:
        self.pos_label.setText(f"x {x}  y {y}")

    def on_press(self, x: int, y: int, button: int) -> None:
        doc = self.ensure_document()
        if button != Qt.LeftButton.value:
            return
        if self.tool == "select":
            self._shape_start = (x, y)
            self.canvas.selection = QRect(x, y, 1, 1)
            self.canvas.update()
            return
        if self.tool == "picker":
            image = doc.composite()
            h, w = image.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                px = image[y, x]
                if px[3] > 0:
                    self.color = (int(px[0]), int(px[1]), int(px[2]), 255)
                    self._update_color_preview()
            return
        doc.begin_edit(self.tool)
        self._drawing = True
        if self.tool in ("line", "rect"):
            self._shape_start = (x, y)
        else:
            self._paint(x, y)

    def on_move(self, x: int, y: int, buttons: int) -> None:
        if not buttons & Qt.LeftButton.value:
            return
        if self.tool == "select" and self._shape_start is not None:
            sx, sy = self._shape_start
            self.canvas.selection = QRect(
                min(sx, x), min(sy, y), abs(x - sx) + 1, abs(y - sy) + 1
            )
            self.canvas.update()
            return
        if self._drawing and self.tool in ("pencil", "eraser"):
            self._paint(x, y)
        elif self._drawing and self._shape_start is not None:
            self._preview_shape(x, y)

    def on_release(self, x: int, y: int, button: int) -> None:
        doc = self.ensure_document()
        if self.tool == "select":
            if self._shape_start is not None:
                sx, sy = self._shape_start
                self.canvas.selection = QRect(
                    min(sx, x), min(sy, y), abs(x - sx) + 1, abs(y - sy) + 1
                )
                self.canvas.update()
                self.status.setText(
                    f"seleccion {self.canvas.selection.width()}x{self.canvas.selection.height()}"
                )
            self._shape_start = None
            return
        if not self._drawing:
            return
        self._drawing = False
        if self._shape_start is not None:
            sx, sy = self._shape_start
            self._shape_start = None
            self.canvas.set_overlay(None)
            self._shape(sx, sy, x, y)
        doc.commit_edit()
        self.after_change()

    def _paint(self, x: int, y: int) -> None:
        doc = self.ensure_document()
        layer = doc.layer
        image = layer.pixels
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h) or layer.locked:
            return
        points = [(x, y)]
        if self.symmetry:
            points.append((w - 1 - x, y))
        for px, py in points:
            if self.tool == "eraser":
                _stamp_square(image, px, py, (0, 0, 0, 0), self.brush)
            elif self.tool == "fill":
                flood_fill(image, px, py, self.color)
            else:
                _stamp_square(image, px, py, self.color, self.brush)
        self.canvas.set_image(doc.composite())

    def _shape(self, x0: int, y0: int, x1: int, y1: int) -> None:
        doc = self.ensure_document()
        layer = doc.layer
        if layer.locked:
            return
        image = layer.pixels
        if self.tool == "line":
            draw_line(image, (x0, y0), (x1, y1), self.color, brush=self.brush)
            if self.symmetry:
                w = image.shape[1]
                draw_line(
                    image,
                    (w - 1 - x0, y0),
                    (w - 1 - x1, y1),
                    self.color,
                    brush=self.brush,
                )
        elif self.tool == "rect":
            draw_rect(image, (x0, y0), (x1, y1), self.color, brush=self.brush)
            if self.symmetry:
                w = image.shape[1]
                draw_rect(
                    image,
                    (w - 1 - x0, y0),
                    (w - 1 - x1, y1),
                    self.color,
                    brush=self.brush,
                )
        self.canvas.set_image(doc.composite())

    def _preview_shape(self, x: int, y: int) -> None:
        doc = self.ensure_document()
        base = doc.composite()
        overlay = np.zeros_like(base)
        sx, sy = self._shape_start or (x, y)
        if self.tool == "line":
            draw_line(overlay, (sx, sy), (x, y), (124, 92, 255, 220), brush=self.brush)
        elif self.tool == "rect":
            draw_rect(overlay, (sx, sy), (x, y), (124, 92, 255, 220), brush=self.brush)
        self.canvas.set_overlay(overlay)

    # ------------------------------------------------------------------
    # Seleccion
    # ------------------------------------------------------------------
    def _selection_box(self) -> tuple[int, int, int, int] | None:
        sel = self.canvas.selection
        doc = self.ensure_document()
        if sel is None or sel.width() <= 0 or sel.height() <= 0:
            return None
        x0 = max(0, sel.x())
        y0 = max(0, sel.y())
        x1 = min(doc.width, sel.x() + sel.width())
        y1 = min(doc.height, sel.y() + sel.height())
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    def copy_selection(self) -> None:
        box = self._selection_box()
        if box is None:
            self.status.setText("no hay seleccion")
            return
        image = self.ensure_document().composite()
        x0, y0, x1, y1 = box
        self.clipboard = image[y0:y1, x0:x1].copy()
        self.status.setText(f"copiados {x1 - x0}x{y1 - y0} pixeles")

    def paste_selection(self) -> None:
        if self.clipboard is None:
            self.status.setText("el portapapeles esta vacio")
            return
        doc = self.ensure_document()
        box = self._selection_box()
        if box is not None:
            x0, y0, _, _ = box
        else:
            x0 = max(0, (doc.width - self.clipboard.shape[1]) // 2)
            y0 = max(0, (doc.height - self.clipboard.shape[0]) // 2)
        doc.begin_edit("pegar")
        layer = doc.layer
        h, w = self.clipboard.shape[:2]
        target = layer.pixels
        th, tw = target.shape[:2]
        pw = min(w, tw - x0)
        ph = min(h, th - y0)
        if pw > 0 and ph > 0:
            region = target[y0 : y0 + ph, x0 : x0 + pw]
            target[y0 : y0 + ph, x0 : x0 + pw] = alpha_over(
                region, self.clipboard[:ph, :pw]
            )
        doc.commit_edit()
        self.after_change("pegado")

    def clear_selection(self) -> None:
        box = self._selection_box()
        if box is None:
            self.status.setText("no hay seleccion")
            return
        doc = self.ensure_document()
        doc.begin_edit("borrar seleccion")
        layer = doc.layer
        x0, y0, x1, y1 = box
        layer.pixels[y0:y1, x0:x1] = (0, 0, 0, 0)
        doc.commit_edit()
        self.after_change("seleccion borrada")

    def rotate_selection(self) -> None:
        self._transform_selection(lambda a: rotate90(a, 1))

    def flip_selection(self) -> None:
        self._transform_selection(flip_h)

    def _transform_selection(self, fn) -> None:
        box = self._selection_box()
        if box is None:
            self.status.setText("no hay seleccion")
            return
        doc = self.ensure_document()
        x0, y0, x1, y1 = box
        doc.begin_edit("transformar seleccion")
        layer = doc.layer
        region = layer.pixels[y0:y1, x0:x1]
        transformed = fn(region.copy())
        if transformed.shape != region.shape:
            self.status.setText("esa transformacion cambia el tamano; usa el documento")
            doc.cancel_edit()
            return
        layer.pixels[y0:y1, x0:x1] = transformed
        doc.commit_edit()
        self.after_change("seleccion transformada")

    def drop_selection(self) -> None:
        self.canvas.selection = None
        self.canvas.update()
        self.status.setText("seleccion quitada")

    def edit_selection_with_ai(self) -> None:
        box = self._selection_box()
        if box is None:
            QMessageBox.information(
                self,
                "Seleccion requerida",
                "Marca primero una zona con la herramienta Seleccion.",
            )
            return
        request = self.ai_prompt.text().strip()
        if not request:
            QMessageBox.information(
                self, "Peticion vacia", "Escribe que quieres cambiar."
            )
            return
        doc = self.ensure_document()
        palette = doc.palette.colors if doc.palette is not None else []
        palette_text = ", ".join("#%02x%02x%02x" % c[:3] for c in palette) or "libre"
        task = make_selection_edit_task(
            selection_box=box, palette=palette_text, request=request
        )

        def done(result: dict) -> None:
            ops = result.get("operations") or []
            if not ops:
                self.status.setText("la IA no devolvio operaciones aplicables")
                return
            from ...core.edit_ops import apply_ops

            doc.begin_edit("edicion IA de seleccion")
            layer = doc.layer
            changed = apply_ops(
                layer.pixels,
                ops,
                box,
                palette=[tuple(c[:3]) for c in palette] or None,
            )
            doc.commit_edit()
            self.after_change(
                f"{changed} pixeles editados por IA dentro de la seleccion"
            )
            self.ai_info.setText(
                result.get("explanation")
                or "operaciones aplicadas dentro de la seleccion"
            )

        self.state.submit(
            "edicion de seleccion",
            task,
            on_done=done,
            on_error=lambda exc: self.status.setText(f"la IA fallo: {exc}"),
        )
        self.status.setText("consultando a la IA; nada fuera de la seleccion cambiara")

    # ------------------------------------------------------------------
    # Capas
    # ------------------------------------------------------------------
    def refresh_layers(self) -> None:
        doc = self.ensure_document()
        self._updating_layers = True
        self.layers.clear()
        for i, layer in enumerate(doc.layers):
            item = QListWidgetItem(layer.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if layer.visible else Qt.Unchecked)
            self.layers.addItem(item)
        self.layers.setCurrentRow(min(doc.active, len(doc.layers) - 1))
        self._updating_layers = False
        self.layer_count.setText(str(len(doc.layers)))
        if 0 <= doc.active < len(doc.layers):
            self.opacity.setValue(int(doc.layers[doc.active].opacity * 100))

    def select_layer(self, row: int) -> None:
        if self._updating_layers:
            return
        doc = self.ensure_document()
        if 0 <= row < len(doc.layers):
            doc.active = row
            self.opacity.setValue(int(doc.layers[row].opacity * 100))

    def layer_toggled(self, item: QListWidgetItem) -> None:
        if self._updating_layers:
            return
        doc = self.ensure_document()
        row = self.layers.row(item)
        if 0 <= row < len(doc.layers):
            doc.layers[row].visible = item.checkState() == Qt.Checked
            self.canvas.set_image(doc.composite())

    def set_opacity(self, value: int) -> None:
        doc = self.ensure_document()
        if 0 <= doc.active < len(doc.layers):
            doc.layers[doc.active].opacity = max(0.0, min(1.0, value / 100.0))
            self.canvas.set_image(doc.composite())

    def add_layer(self) -> None:
        doc = self.ensure_document()
        doc.add_layer(f"capa {len(doc.layers) + 1}")
        self.after_change("capa anadida")

    def duplicate_layer(self) -> None:
        doc = self.ensure_document()
        doc.duplicate_layer()
        self.after_change("capa duplicada")

    def delete_layer(self) -> None:
        doc = self.ensure_document()
        if len(doc.layers) <= 1:
            self.status.setText("el documento necesita al menos una capa")
            return
        doc.remove_layer()
        self.after_change("capa eliminada")

    def move_layer(self, delta: int) -> None:
        doc = self.ensure_document()
        doc.move_layer(doc.active, delta)
        self.after_change("capa movida")


# ----------------------------------------------------------------------
def _labeled(text: str, widget: QWidget) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    layout.addWidget(faint(text))
    layout.addWidget(widget)
    return holder


def _swatch(color) -> QIcon:
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor(*color[:3]))
    return QIcon(QPixmap.fromImage(img))


def _stamp_square(image: np.ndarray, x: int, y: int, color, size: int) -> None:
    h, w = image.shape[:2]
    half = size // 2
    x0 = max(0, x - half)
    y0 = max(0, y - half)
    x1 = min(w, x0 + size)
    y1 = min(h, y0 + size)
    if x1 > x0 and y1 > y0:
        image[y0:y1, x0:x1] = np.array(color, dtype=np.uint8)
