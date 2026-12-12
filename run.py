"""Lanzador de Pixel Art Studio AI.

Uso:

    .venv\\Scripts\\python.exe run.py

Tambien vale `python -m pixelart`. No requiere instalar el paquete: el lanzador
anade la carpeta del proyecto al `sys.path` si hace falta.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from pixelart.ui.app import run

    return run()


if __name__ == "__main__":
    raise SystemExit(main())
