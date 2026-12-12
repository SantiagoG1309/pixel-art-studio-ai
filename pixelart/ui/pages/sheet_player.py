"""Reproductor de hojas de sprites: deteccion de rejilla, reordenado y bucle."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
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

from ...ai.tasks import make_sheet_analysis_task
from ...core.image import load_png, save_png
from ...core.spritesheet import (
    SheetGrid,
    build_sheet,
    detect_grid,
    extract_frames,
)
from ...qa.vision import encode_image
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
    pixmap_from_rgba,
    separator,
)
from ..widgets.pixel_view import AnimationPlayer


class SheetPlayerPage(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._build()
        state.sheet_changed.connect(self.on_sheet)
        state.animation_changed.connect(self.on_animation)
        state.busy_changed.connect(lambda busy: self.ai_btn.setEnabled(not busy))

    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 14)
        outer.setSpacing(12)

        header = PageHeader(
            "Sprite Sheet Player",
            "Carga una hoja, detecta la rejilla o ajustala a mano, reordena los "
            "fotogramas y comprueba el bucle antes de exportar.",
        )
        header.add_action(button("Abrir hoja", kind="Primary", on_click=self.open_file))
        header.add_action(button("Desde animacion", on_click=self.from_animation))
        header.add_action(
            button("Guardar", kind="Ghost", on_click=self.save_to_library)
        )
        header.add_action(
            button("Exportar hoja", kind="Ghost", on_click=self.export_sheet)
        )
        outer.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_grid())
        splitter.addWidget(self._build_player())
        splitter.addWidget(self._build_side())
        splitter.setSizes([280, 520, 340])
        outer.addWidget(splitter, 1)

        self.status = faint("abre una hoja o usa la animacion actual")
        outer.addWidget(self.status)

    def _build_grid(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        layout.addWidget(h3("Rejilla"))
        layout.addWidget(
            faint("La deteccion automatica busca cortes vacios entre celdas.")
        )
        layout.addWidget(
            button(
                "Detectar automaticamente", kind="Primary", on_click=self.auto_detect
            )
        )

        self.rows = _spin(1, 64, 1)
        self.cols = _spin(1, 64, 1)
        self.cell_w = _spin(0, 4096, 1)
        self.cell_h = _spin(0, 4096, 1)
        self.margin_x = _spin(0, 256, 0)
        self.margin_y = _spin(0, 256, 0)
        self.spacing_x = _spin(0, 256, 0)
        self.spacing_y = _spin(0, 256, 0)
        for label, widget in (
            ("Filas", self.rows),
            ("Columnas", self.cols),
            ("Ancho de celda", self.cell_w),
            ("Alto de celda", self.cell_h),
            ("Margen X", self.margin_x),
            ("Margen Y", self.margin_y),
            ("Separacion X", self.spacing_x),
            ("Separacion Y", self.spacing_y),
        ):
            layout.addWidget(field(label, widget))
        layout.addWidget(button("Aplicar rejilla", on_click=self.apply_grid))
        layout.addWidget(separator())

        self.sheet_info = mono("sin hoja cargada")
        layout.addWidget(self.sheet_info)

        layout.addWidget(faint("Fotogramas detectados"))
        self.frames_list = QListWidget()
        self.frames_list.setViewMode(QListWidget.IconMode)
        self.frames_list.setIconSize(QSize(46, 46))
        self.frames_list.setSpacing(3)
        self.frames_list.setMaximumHeight(150)
        self.frames_list.currentRowChanged.connect(self.select_frame)
        layout.addWidget(self.frames_list)

        row = QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(
            button("◀ mover", kind="Ghost", on_click=lambda: self.move_frame(-1))
        )
        row.addWidget(
            button("mover ▶", kind="Ghost", on_click=lambda: self.move_frame(1))
        )
        layout.addLayout(row)
        layout.addStretch(1)
        return frame

    def _build_player(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Reproduccion"))
        top.addStretch(1)
        self.frame_badge = badge("0/0")
        top.addWidget(self.frame_badge)
        layout.addLayout(top)

        self.player = AnimationPlayer(zoom=4)
        self.player.canvas.setMinimumSize(360, 360)
        layout.addWidget(self.player, 1)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.play_btn = button("Reproducir", on_click=self.toggle)
        controls.addWidget(self.play_btn)
        controls.addWidget(button("◀", kind="Ghost", on_click=lambda: self.step(-1)))
        controls.addWidget(button("▶", kind="Ghost", on_click=lambda: self.step(1)))
        self.loop_box = QCheckBox("bucle")
        self.loop_box.setChecked(True)
        self.loop_box.toggled.connect(self.sync)
        controls.addWidget(self.loop_box)
        controls.addStretch(1)
        self.fps = _spin(1, 60, 8)
        self.fps.valueChanged.connect(self.sync)
        controls.addWidget(faint("fps"))
        controls.addWidget(self.fps)
        layout.addLayout(controls)

        opts = QHBoxLayout()
        opts.setSpacing(8)
        self.bg_combo = QComboBox()
        self.bg_combo.addItem("cuadros", "checker")
        self.bg_combo.addItem("oscuro", "dark")
        self.bg_combo.addItem("claro", "light")
        self.bg_combo.currentIndexChanged.connect(self.apply_background)
        opts.addWidget(faint("fondo"))
        opts.addWidget(self.bg_combo)
        opts.addStretch(1)
        opts.addWidget(faint("zoom"))
        opts.addWidget(
            button("−", kind="Ghost", on_click=lambda: self.player.canvas.zoom_out())
        )
        opts.addWidget(
            button("Ajustar", kind="Ghost", on_click=lambda: self.player.canvas.fit())
        )
        opts.addWidget(
            button("+", kind="Ghost", on_click=lambda: self.player.canvas.zoom_in())
        )
        layout.addLayout(opts)
        return frame

    def _build_side(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        layout.addWidget(h3("Analisis"))
        self.ai_btn = button("Analizar con IA", on_click=self.analyse)
        layout.addWidget(self.ai_btn)
        layout.addWidget(
            faint(
                "El modelo de vision propone filas, animaciones y FPS. "
                "La deteccion geometrica siempre manda; la IA solo sugiere."
            )
        )
        self.analysis = QPlainTextEdit()
        self.analysis.setReadOnly(True)
        self.analysis.setObjectName("Mono")
        layout.addWidget(self.analysis, 1)
        return frame

    # ------------------------------------------------------------------
    def _current_grid(self) -> SheetGrid:
        return SheetGrid(
            rows=self.rows.value(),
            cols=self.cols.value(),
            cell_width=self.cell_w.value(),
            cell_height=self.cell_h.value(),
            margin_x=self.margin_x.value(),
            margin_y=self.margin_y.value(),
            spacing_x=self.spacing_x.value(),
            spacing_y=self.spacing_y.value(),
        )

    def _apply_grid_to(self, grid: SheetGrid) -> None:
        self.rows.setValue(grid.rows)
        self.cols.setValue(grid.cols)
        self.cell_w.setValue(grid.cell_width)
        self.cell_h.setValue(grid.cell_height)
        self.margin_x.setValue(grid.margin_x)
        self.margin_y.setValue(grid.margin_y)
        self.spacing_x.setValue(grid.spacing_x)
        self.spacing_y.setValue(grid.spacing_y)

    def _rebuild_frames(self, *, keep_order: bool = False) -> None:
        image = self.state.sheet_image
        if image is None:
            return
        grid = self._current_grid()
        frames = extract_frames(image, grid)
        if keep_order and self.state.sheet_frames:
            by_box = {tuple(f.box): f for f in frames}
            ordered = [
                by_box[tuple(old.box)]
                for old in self.state.sheet_frames
                if tuple(old.box) in by_box
            ]
            if ordered:
                seen = {id(f) for f in ordered}
                frames = ordered + [f for f in frames if id(f) not in seen]
        self.state.sheet_frames = frames
        self._refresh_list()
        self._refresh_player()
        h, w = image.shape[:2]
        self.sheet_info.setText(
            f"{w}x{h} px · rejilla {grid.cols}x{grid.rows} · celda "
            f"{grid.cell_width}x{grid.cell_height} · {len(frames)} fotogramas"
        )
        self.state.sheet_grid = grid

    def _refresh_list(self) -> None:
        self.frames_list.clear()
        for i, frame in enumerate(self.state.sheet_frames):
            item = QListWidgetItem(QIcon(pixmap_from_rgba(frame.image)), str(i + 1))
            item.setToolTip(f"fila {frame.row} columna {frame.col}")
            self.frames_list.addItem(item)

    def _refresh_player(self) -> None:
        frames = [f.image for f in self.state.sheet_frames]
        self.player.set_frames(frames)
        self.player.set_fps(self.fps.value())
        self.player.loop = self.loop_box.isChecked()
        self.frame_badge.setText(f"0/{len(frames)}")
        if frames:
            self.frames_list.setCurrentRow(0)

    def on_sheet(self) -> None:
        image = self.state.sheet_image
        if image is None:
            return
        self._apply_grid_to(self.state.sheet_grid)
        self._rebuild_frames()
        self.player.canvas.fit()

    def on_animation(self) -> None:
        animation = self.state.animation
        if animation is None:
            return
        sheet = animation.sprite_sheet()
        frames = animation.frames()
        _, grid = build_sheet(frames, cols=len(frames))
        self.state.set_sheet(
            sheet, grid, extract_frames(sheet, grid), name=animation.plan.action
        )

    # ------------------------------------------------------------------
    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Abrir hoja de sprites", "", "Imagenes (*.png *.bmp *.gif)"
        )
        if not path:
            return
        try:
            image = load_png(path)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"no se pudo abrir: {exc}")
            return
        grid = detect_grid(image)
        self.state.set_sheet(
            image,
            grid,
            extract_frames(image, grid),
            name=path.rsplit("\\", 1)[-1].rsplit(".", 1)[0],
        )
        self.status.setText(f"hoja cargada · {path}")
        self.player.canvas.fit()

    def from_animation(self) -> None:
        if self.state.animation is None:
            self.status.setText("no hay animacion generada todavia")
            return
        self.on_animation()
        self.status.setText("hoja construida desde la animacion actual")

    def auto_detect(self) -> None:
        image = self.state.sheet_image
        if image is None:
            self.status.setText("carga una hoja primero")
            return
        grid = detect_grid(image)
        self._apply_grid_to(grid)
        self._rebuild_frames()
        self.player.canvas.fit()
        self.status.setText(
            f"rejilla detectada: {grid.cols}x{grid.rows} celdas de {grid.cell_width}x{grid.cell_height}"
        )

    def apply_grid(self) -> None:
        if self.state.sheet_image is None:
            self.status.setText("carga una hoja primero")
            return
        self._rebuild_frames(keep_order=True)
        self.player.canvas.fit()
        self.status.setText("rejilla aplicada a mano")

    def select_frame(self, index: int) -> None:
        if 0 <= index < len(self.state.sheet_frames):
            self.player.goto(index)
            self.frame_badge.setText(f"{index + 1}/{len(self.state.sheet_frames)}")

    def move_frame(self, delta: int) -> None:
        index = self.frames_list.currentRow()
        frames = self.state.sheet_frames
        target = index + delta
        if not (0 <= index < len(frames)) or not (0 <= target < len(frames)):
            return
        frames[index], frames[target] = frames[target], frames[index]
        self._refresh_list()
        self._refresh_player()
        self.frames_list.setCurrentRow(target)
        self.status.setText("orden de fotogramas actualizado")

    def toggle(self) -> None:
        self.player.toggle()
        self.play_btn.setText("Pausar" if self.player.playing else "Reproducir")

    def step(self, delta: int) -> None:
        self.player.pause()
        self.play_btn.setText("Reproducir")
        self.player.step(delta)
        self.frames_list.setCurrentRow(self.player._index)

    def sync(self, *_) -> None:
        self.player.loop = self.loop_box.isChecked()
        self.player.set_fps(self.fps.value())
        self.apply_background()

    def apply_background(self, *_) -> None:
        mode = self.bg_combo.currentData()
        canvas = self.player.canvas
        from PySide6.QtGui import QColor

        canvas.checker = mode == "checker"
        if mode == "dark":
            canvas.canvas_color = QColor("#000000")
        elif mode == "light":
            canvas.canvas_color = QColor("#f2f4f8")
        else:
            from .. import theme

            canvas.canvas_color = theme.color("canvas_bg")
        canvas.update()

    def save_to_library(self) -> None:
        if self.state.sheet_image is None:
            self.status.setText("no hay hoja que guardar")
            return
        sid = self.state.save_sheet()
        if sid:
            self.status.setText(f"hoja guardada en la biblioteca ({sid})")

    def export_sheet(self) -> None:
        if self.state.sheet_image is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar hoja", "hoja.png", "PNG (*.png)"
        )
        if not path:
            return
        frames = [f.image for f in self.state.sheet_frames]
        if frames:
            sheet, _ = build_sheet(frames, cols=max(1, len(frames)))
        else:
            sheet = self.state.sheet_image
        save_png(sheet, path)
        self.status.setText(f"exportado: {path}")

    def analyse(self) -> None:
        image = self.state.sheet_image
        if image is None:
            self.status.setText("carga una hoja primero")
            return
        h, w = image.shape[:2]
        payload = encode_image(image, scale=max(1, min(4, 512 // max(1, w))))
        task = make_sheet_analysis_task(payload, f"{w}x{h}")

        def done(result: dict) -> None:
            lines = [
                f"filas: {result.get('rows')} · columnas: {result.get('cols')}",
                f"celda: {result.get('cell_width')}x{result.get('cell_height')}",
                "",
                "animaciones:",
            ]
            for anim in result.get("animations") or []:
                lines.append(
                    f"  - {anim.get('name')}: fila {anim.get('row')}, "
                    f"inicio {anim.get('start')}, {anim.get('count')} fotogramas a "
                    f"{anim.get('fps')} fps"
                )
            if result.get("notes"):
                lines.append("")
                lines.append(str(result["notes"]))
            self.analysis.setPlainText("\n".join(lines))
            self.status.setText("analisis de la hoja completado")

        self.state.submit(
            "analisis de hoja",
            task,
            on_done=done,
            on_error=lambda exc: self.status.setText(f"la IA fallo: {exc}"),
        )
        self.status.setText("analizando la hoja con el modelo de vision...")


def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    return spin
