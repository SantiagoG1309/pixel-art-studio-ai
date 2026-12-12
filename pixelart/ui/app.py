"""Arranque de la aplicacion de escritorio."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .._version import APP_NAME, APP_SLUG, __version__
from ..core.config import app_data_dir
from . import theme
from .main_window import MainWindow
from .state import AppState


def create_app(argv: list[str] | None = None) -> QApplication:
    """Crea el ``QApplication`` con identidad, fuente y hoja de estilo."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setOrganizationName("PixelArtStudioAI")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName(APP_SLUG)
    app.setFont(theme.base_font())
    app.setStyleSheet(theme.stylesheet())
    app.setWindowIcon(_app_icon())
    return app


def _app_icon() -> QIcon:
    """Icono del estudio: usa ``assets/icon.ico`` si existe (motor propio)."""
    asset = Path(__file__).resolve().parents[2] / "assets" / "icon.ico"
    if asset.exists():
        return QIcon(str(asset))
    try:
        from ..core.image import new_image
        from ..gfx.character import CharacterSpec, build_character
        from .widgets.common import pixmap_from_rgba

        spec = CharacterSpec(
            species_id="human",
            body_type="chibi",
            resolution=32,
            height_px=28,
            clothing="tunic",
            seed=7,
        )
        document, _renderer = build_character(spec)
        image = document.composite()
        pixmap = pixmap_from_rgba(image, scale=2)
        return QIcon(pixmap)
    except Exception:  # noqa: BLE001 - un icono no debe impedir arrancar
        return QIcon()


def install_exception_hook() -> Path:
    """Registra errores no capturados en un log dentro de los datos de usuario."""
    log_path = app_data_dir() / "errors.log"

    def hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except OSError:
            pass
        print(text, file=sys.stderr)

    sys.excepthook = hook
    return log_path


def run(argv: list[str] | None = None) -> int:
    """Punto de entrada: crea estado, ventana principal y bucle de eventos."""
    install_exception_hook()
    app = create_app(argv)
    state = AppState()
    window = MainWindow(state)
    window.show()
    try:
        return app.exec()
    finally:
        # ``closeEvent`` ya guarda y cierra; esto cubre cierres forzados.
        try:
            state.shutdown()
        except Exception:  # noqa: BLE001
            pass


__all__ = ["create_app", "run", "install_exception_hook"]
