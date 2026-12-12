"""Configuracion: Ollama, modelos, correccion, autoguardado y rutas."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ...core.config import app_data_dir, exports_dir, projects_dir, save_settings
from ..state import AppState
from ..widgets.common import (
    PageHeader,
    ScrollPage,
    badge,
    button,
    card,
    faint,
    h3,
    mono,
    separator,
)


class SettingsPage(ScrollPage):
    def __init__(self, state: AppState) -> None:
        super().__init__(spacing=14)
        self.state = state
        self._loading = True
        self._build()
        self.load_values()
        self._loading = False
        state.models_changed.connect(self.refresh_status)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        header = PageHeader(
            "Configuracion",
            "Ajustes persistentes del estudio. Se guardan en "
            "%APPDATA%/PixelArtStudioAI/settings.json.",
        )
        header.add_action(button("Guardar", kind="Primary", on_click=self.save))
        self.body.addWidget(header)

        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self._build_connection(), 3)
        row.addWidget(self._build_quality(), 2)
        self.body.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        row2.addWidget(self._build_paths(), 3)
        row2.addWidget(self._build_about(), 2)
        self.body.addLayout(row2)

        self.status = faint("")
        self.body.addWidget(self.status)
        self.body.addStretch(1)

    # ------------------------------------------------------------------
    def _build_connection(self) -> QWidget:
        frame, layout = card(padding=16, spacing=10)
        layout.addWidget(h3("Conexion con Ollama"))
        layout.addWidget(
            faint(
                "El servidor debe estar en marcha (`ollama serve`). Los modelos se "
                "ejecutan de uno en uno para no agotar la RAM."
            )
        )

        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText("http://127.0.0.1:11434")
        layout.addWidget(_field("Direccion del servidor", self.host_edit))

        self.main_model = QComboBox()
        self.vision_model = QComboBox()
        layout.addWidget(_field("Modelo principal (texto)", self.main_model))
        layout.addWidget(_field("Modelo de vision (imagenes)", self.vision_model))

        self.sequential = QCheckBox("Ejecutar un solo modelo a la vez (recomendado)")
        layout.addWidget(self.sequential)

        self.timeout = QSpinBox()
        self.timeout.setRange(30, 900)
        self.timeout.setSuffix(" s")
        layout.addWidget(_field("Tiempo maximo por peticion", self.timeout))

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(button("Probar conexion", on_click=self.test_connection))
        row.addWidget(
            button("Refrescar modelos", kind="Ghost", on_click=self.refresh_models)
        )
        row.addWidget(button("Liberar RAM", kind="Ghost", on_click=self.free_memory))
        layout.addLayout(row)

        layout.addWidget(separator())
        self.conn_state = mono("sin comprobar")
        layout.addWidget(self.conn_state)
        self.model_list = QPlainTextEdit()
        self.model_list.setReadOnly(True)
        self.model_list.setObjectName("Mono")
        self.model_list.setMaximumHeight(150)
        layout.addWidget(self.model_list)
        return frame

    def _build_quality(self) -> QWidget:
        frame, layout = card(padding=16, spacing=10)
        layout.addWidget(h3("Calidad y correccion"))

        self.cycles = QSpinBox()
        self.cycles.setRange(1, 5)
        layout.addWidget(
            _field(
                "Ciclos maximos de correccion",
                self.cycles,
                "1 a 5, nunca se declara perfeccion",
            )
        )

        self.strictness = QComboBox()
        for key, label in (
            ("lax", "Laxa (solo errores graves)"),
            ("normal", "Normal"),
            ("strict", "Estricta (revisa todo)"),
        ):
            self.strictness.addItem(label, key)
        layout.addWidget(_field("Exigencia anatomica", self.strictness))

        self.vision_enabled = QCheckBox(
            "Usar el modelo de vision en el control de calidad"
        )
        layout.addWidget(self.vision_enabled)

        self.autosave = QSpinBox()
        self.autosave.setRange(20, 900)
        self.autosave.setSuffix(" s")
        layout.addWidget(_field("Intervalo de autoguardado", self.autosave))

        self.keep_versions = QSpinBox()
        self.keep_versions.setRange(1, 200)
        layout.addWidget(_field("Versiones por personaje", self.keep_versions))

        layout.addWidget(separator())

        self.ppu = QSpinBox()
        self.ppu.setRange(1, 256)
        layout.addWidget(_field("Pixels Per Unit (Unity)", self.ppu))

        self.default_fps = QSpinBox()
        self.default_fps.setRange(1, 60)
        layout.addWidget(_field("FPS por defecto en animaciones", self.default_fps))

        self.target_height = QSpinBox()
        self.target_height.setRange(8, 512)
        self.target_height.setSuffix(" px")
        layout.addWidget(_field("Altura objetivo de sprite", self.target_height))
        return frame

    def _build_paths(self) -> QWidget:
        frame, layout = card(padding=16, spacing=10)
        layout.addWidget(h3("Datos y proyectos"))
        layout.addWidget(
            faint(
                "Todo se guarda en local. Puedes abrir las carpetas para hacer copias "
                "de seguridad; la base de datos es un unico archivo SQLite."
            )
        )
        self.data_label = mono("")
        self.database_label = mono("")
        self.exports_label = mono("")
        layout.addWidget(self.data_label)
        layout.addWidget(self.database_label)
        layout.addWidget(self.exports_label)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(
            button(
                "Carpeta de datos",
                kind="Ghost",
                on_click=lambda: self.open_path(app_data_dir()),
            )
        )
        row.addWidget(
            button(
                "Proyectos",
                kind="Ghost",
                on_click=lambda: self.open_path(projects_dir()),
            )
        )
        row.addWidget(
            button(
                "Exportaciones",
                kind="Ghost",
                on_click=lambda: self.open_path(exports_dir()),
            )
        )
        row.addWidget(
            button("Cambiar salida...", kind="Ghost", on_click=self.pick_exports)
        )
        layout.addLayout(row)

        layout.addWidget(separator())
        layout.addWidget(h3("Mantenimiento"))
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addWidget(
            button(
                "Guardar proyecto actual", kind="Ghost", on_click=self.save_character
            )
        )
        row2.addWidget(
            button("Comprobar base de datos", kind="Ghost", on_click=self.check_db)
        )
        layout.addLayout(row2)
        self.maint = faint("")
        layout.addWidget(self.maint)
        return frame

    def _build_about(self) -> QWidget:
        from ..._version import APP_NAME, __version__

        frame, layout = card(padding=16, spacing=8)
        layout.addWidget(h3("Acerca de"))
        title = QLabel(APP_NAME)
        title.setObjectName("H2")
        layout.addWidget(title)
        layout.addWidget(badge(f"version {__version__}"))
        layout.addWidget(
            faint(
                "Estudio de pixel art con IA local. La IA propone especificaciones, "
                "criticas y operaciones; el motor grafico dibuja los pixeles."
            )
        )
        layout.addWidget(separator())
        layout.addWidget(faint("Capas"))
        layout.addWidget(
            mono("core · ai · anatomy · gfx · anim · qa · export · db · ui")
        )
        layout.addWidget(separator())
        layout.addWidget(faint("Modelos recomendados en CPU"))
        layout.addWidget(mono("Texto: qwen3:4b\nVision: qwen2.5vl:3b"))
        layout.addStretch(1)
        return frame

    # ------------------------------------------------------------------
    def load_values(self) -> None:
        s = self.state.settings
        self.host_edit.setText(s.ollama_host)
        self.sequential.setChecked(s.sequential_models)
        self.timeout.setValue(max(30, min(900, s.request_timeout)))
        self.cycles.setValue(max(1, min(5, s.max_correction_cycles)))
        index = self.strictness.findData(s.anatomy_strictness)
        self.strictness.setCurrentIndex(index if index >= 0 else 1)
        self.vision_enabled.setChecked(s.vision_enabled)
        self.autosave.setValue(max(20, min(900, s.autosave_seconds)))
        self.keep_versions.setValue(max(1, s.keep_versions))
        self.ppu.setValue(max(1, s.pixels_per_unit))
        self.default_fps.setValue(max(1, min(60, s.default_fps)))
        self.target_height.setValue(max(8, min(512, s.sprite_target_height)))
        self._fill_models()
        self._refresh_paths()
        self.refresh_status()

    def _fill_models(self) -> None:
        installed = list(self.state.status.installed) or []
        current_main = self.state.main_model
        current_vision = self.state.vision_model
        for combo, current, label in (
            (self.main_model, current_main, "texto"),
            (self.vision_model, current_vision, "vision"),
        ):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("automatico (recomendado)", "")
            for name in installed:
                combo.addItem(name, name)
            combo.blockSignals(False)
            index = combo.findData(current)
            if index < 0 and current:
                combo.addItem(current, current)
                index = combo.count() - 1
            combo.setCurrentIndex(max(0, index))

    def refresh_status(self, *_) -> None:
        status = self.state.status
        if status.online:
            self.conn_state.setText(
                f"conectado · version {status.version or '?'} · "
                f"{len(status.installed)} modelos · RAM del servidor "
                f"{status.memory_mb / 1024:.1f} GB"
            )
        else:
            self.conn_state.setText(
                f"sin conexion · {status.message or 'servidor apagado'}"
            )
        lines = []
        for name in sorted(status.installed):
            info = self.state.models.find(name)
            vision = "vision" if (info and info.supports_vision) else "texto"
            size = f"{info.size / 1024**3:.1f} GB" if info and info.size else "?"
            lines.append(f"{name} · {vision} · {size}")
        self.model_list.setPlainText("\n".join(lines) or "sin modelos detectados")
        self._fill_models()

    def _refresh_paths(self) -> None:
        from ...core.config import CONFIG_PATH

        self.data_label.setText(f"Datos:      {app_data_dir()}")
        self.database_label.setText(f"Base:       {self.state.library.db.path}")
        self.exports_label.setText(f"Salida:     {self._exports_dir()}")
        self._config_path = CONFIG_PATH

    def _exports_dir(self) -> Path:
        custom = getattr(self.state, "export_dir", "")
        return Path(custom) if custom else exports_dir()

    # ------------------------------------------------------------------
    def save(self) -> None:
        s = self.state.settings
        s.ollama_host = self.host_edit.text().strip() or s.ollama_host
        s.main_model = str(self.main_model.currentData() or "")
        s.vision_model = str(self.vision_model.currentData() or "")
        s.sequential_models = self.sequential.isChecked()
        s.request_timeout = int(self.timeout.value())
        s.max_correction_cycles = int(self.cycles.value())
        s.anatomy_strictness = str(self.strictness.currentData() or "normal")
        s.vision_enabled = self.vision_enabled.isChecked()
        s.autosave_seconds = int(self.autosave.value())
        s.keep_versions = int(self.keep_versions.value())
        s.pixels_per_unit = int(self.ppu.value())
        s.default_fps = int(self.default_fps.value())
        s.sprite_target_height = int(self.target_height.value())
        save_settings(s)
        self.state.client.host = s.ollama_host
        self.state.client.timeout = s.request_timeout
        self.state._autosave.setInterval(max(20, s.autosave_seconds) * 1000)
        self.status.setText("configuracion guardada")
        self.state.models_changed.emit()

    def test_connection(self) -> None:
        self.status.setText("comprobando el servidor...")
        self.state.client.host = (
            self.host_edit.text().strip() or self.state.settings.ollama_host
        )
        status = self.state.refresh_models(blocking=True)
        if status.online:
            self.status.setText(f"conexion correcta · {len(status.installed)} modelos")
        else:
            self.status.setText(f"sin conexion: {status.message}")

    def refresh_models(self) -> None:
        self.status.setText("refrescando modelos...")
        self.state.refresh_models()

    def free_memory(self) -> None:
        try:
            freed = self.state.models.free_memory()
        except Exception as exc:  # noqa: BLE001
            self.status.setText(f"no se pudo liberar memoria: {exc}")
            return
        self.status.setText(
            f"modelos descargados: {', '.join(freed)}"
            if freed
            else "no habia modelos cargados"
        )
        self.state.refresh_models()

    def pick_exports(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Carpeta de exportacion", str(self._exports_dir())
        )
        if not path:
            return
        self.state.export_dir = path
        self._refresh_paths()
        self.status.setText(f"salida de exportacion: {path}")

    def open_path(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            self.status.setText(f"no se pudo abrir la carpeta: {exc}")

    def save_character(self) -> None:
        cid = self.state.save_character(note="guardado desde configuracion")
        self.maint.setText(
            f"proyecto guardado · id {cid}" if cid else "no hay personaje activo"
        )

    def check_db(self) -> None:
        try:
            stats = self.state.library.stats()
            summary = " · ".join(f"{key}: {value}" for key, value in stats.items())
            ok = self.state.library.db.integrity_check()
            self.maint.setText(
                summary + ("\nbase de datos integra" if ok else "\nrevision necesaria")
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Base de datos", str(exc))


def _field(label: str, widget: QWidget, hint: str = "") -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    layout.addWidget(faint(label))
    layout.addWidget(widget)
    if hint:
        layout.addWidget(faint(hint))
    return holder
