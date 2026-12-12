"""Documento de pixeles con capas e historial de deshacer.

Un ``PixelDocument`` es el modelo de datos que comparten el editor manual,
el generador de personajes y el generador de animaciones. Las capas son
arrays RGBA independientes, de modo que cada elemento se puede editar solo.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from .image import (
    RGBA,
    alpha_bbox,
    alpha_mask,
    composite,
    crop,
    flip_h,
    flip_v,
    new_image,
    resize_nearest,
    rotate90,
)
from .palette import Palette


@dataclass
class Layer:
    name: str
    pixels: np.ndarray
    visible: bool = True
    opacity: float = 1.0
    locked: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def clone(self) -> "Layer":
        return Layer(
            self.name,
            self.pixels.copy(),
            self.visible,
            self.opacity,
            self.locked,
            self.id,
        )


# ----------------------------------------------------------------------
# Historial
# ----------------------------------------------------------------------
@dataclass
class _Snapshot:
    label: str
    layers: list[Layer]
    active: int


class UndoStack:
    """Historial por instantaneas de capa (rapido para lienzos pixel art)."""

    def __init__(self, limit: int = 60) -> None:
        self.limit = limit
        self._undo: list[_Snapshot] = []
        self._redo: list[_Snapshot] = []

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def push(self, label: str, layers: list[Layer], active: int) -> None:
        self._undo.append(_Snapshot(label, [layer.clone() for layer in layers], active))
        if len(self._undo) > self.limit:
            self._undo.pop(0)
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(
        self, layers: list[Layer], active: int
    ) -> tuple[list[Layer], int, str] | None:
        if not self._undo:
            return None
        snap = self._undo.pop()
        self._redo.append(_Snapshot(snap.label, [l.clone() for l in layers], active))
        return [l.clone() for l in snap.layers], snap.active, snap.label

    def redo(
        self, layers: list[Layer], active: int
    ) -> tuple[list[Layer], int, str] | None:
        if not self._redo:
            return None
        snap = self._redo.pop()
        self._undo.append(_Snapshot(snap.label, [l.clone() for l in layers], active))
        return [l.clone() for l in snap.layers], snap.active, snap.label

    def labels(self) -> list[str]:
        return [s.label for s in self._undo]


# ----------------------------------------------------------------------
# Documento
# ----------------------------------------------------------------------
class PixelDocument:
    """Lienzo pixel art con capas, paleta e historial."""

    def __init__(
        self,
        width: int = 64,
        height: int = 64,
        *,
        name: str = "sin titulo",
        palette: Palette | None = None,
        background: RGBA | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.name = name
        self.palette = palette or Palette.from_name("Sweetie 16")
        self.layers: list[Layer] = []
        self.active = 0
        self.undo = UndoStack()
        self.metadata: dict[str, Any] = {}
        self._edit_snapshot: tuple[str, list[Layer], int] | None = None
        if background is not None:
            self.add_layer("fondo", filled=background)
        self.add_layer("capa 1")

    # -- capas -------------------------------------------------------
    def add_layer(self, name: str | None = None, filled: RGBA | None = None) -> Layer:
        idx = len(self.layers) + 1
        layer = Layer(name or f"capa {idx}", new_image(self.width, self.height))
        if filled is not None:
            layer.pixels[:, :] = filled
        self.layers.append(layer)
        self.active = len(self.layers) - 1
        return layer

    def remove_layer(self, index: int | None = None) -> None:
        if len(self.layers) <= 1:
            return
        index = self.active if index is None else index
        if not (0 <= index < len(self.layers)):
            return
        self.layers.pop(index)
        self.active = min(index, len(self.layers) - 1)

    def move_layer(self, index: int, delta: int) -> None:
        target = index + delta
        if not (0 <= index < len(self.layers)) or not (0 <= target < len(self.layers)):
            return
        layer = self.layers.pop(index)
        self.layers.insert(target, layer)
        self.active = target

    def duplicate_layer(self, index: int | None = None) -> None:
        index = self.active if index is None else index
        if not (0 <= index < len(self.layers)):
            return
        clone = self.layers[index].clone()
        clone.name = f"{clone.name} copia"
        clone.id = uuid.uuid4().hex[:8]
        self.layers.insert(index + 1, clone)
        self.active = index + 1

    @property
    def layer(self) -> Layer:
        return self.layers[self.active]

    def layer_by_id(self, layer_id: str) -> Layer | None:
        for layer in self.layers:
            if layer.id == layer_id:
                return layer
        return None

    # -- render ------------------------------------------------------
    def composite(self, include_hidden: bool = False) -> np.ndarray:
        pieces = [
            (l.pixels, l.opacity) for l in self.layers if include_hidden or l.visible
        ]
        if not pieces:
            return new_image(self.width, self.height)
        return composite(pieces)

    def composite_region(self, box: tuple[int, int, int, int]) -> np.ndarray:
        return crop(self.composite(), box)

    def bounds(self) -> tuple[int, int, int, int] | None:
        return alpha_bbox(self.composite())

    # -- edicion transaccional --------------------------------------
    def begin_edit(self, label: str = "edicion") -> None:
        """Captura el estado *antes* del cambio (una vez por gesto)."""
        if self._edit_snapshot is None:
            self._edit_snapshot = (
                label,
                copy.deepcopy(self.layers),
                self.active,
            )

    def commit_edit(self, label: str | None = None) -> None:
        if self._edit_snapshot is None:
            return
        snap_label, layers, active = self._edit_snapshot
        self.undo.push(label or snap_label, layers, active)
        self._edit_snapshot = None

    def cancel_edit(self) -> None:
        if self._edit_snapshot is None:
            return
        _, layers, active = self._edit_snapshot
        self.layers = layers
        self.active = active
        self._edit_snapshot = None

    def undo_step(self) -> str | None:
        result = self.undo.undo(self.layers, self.active)
        if result is None:
            return None
        self.layers, self.active, label = result
        return label

    def redo_step(self) -> str | None:
        result = self.undo.redo(self.layers, self.active)
        if result is None:
            return None
        self.layers, self.active, label = result
        return label

    # -- transformaciones globales ----------------------------------
    def flip(self, horizontal: bool = True) -> None:
        self.begin_edit("voltear")
        for layer in self.layers:
            layer.pixels = flip_h(layer.pixels) if horizontal else flip_v(layer.pixels)
        self.commit_edit()

    def rotate(self) -> None:
        self.begin_edit("rotar 90")
        for layer in self.layers:
            layer.pixels = rotate90(layer.pixels, 1)
        self.width, self.height = self.height, self.width
        self.commit_edit()

    def resize(self, width: int, height: int) -> None:
        self.begin_edit("redimensionar")
        for layer in self.layers:
            layer.pixels = resize_nearest(layer.pixels, width, height)
        self.width, self.height = int(width), int(height)
        self.commit_edit()

    # -- serializacion ----------------------------------------------
    def snapshot_layers(self) -> list[Layer]:
        return [l.clone() for l in self.layers]

    def replace_content(
        self,
        layers: Iterable[Layer],
        width: int | None = None,
        height: int | None = None,
        *,
        label: str = "contenido",
    ) -> None:
        """Sustituye las capas (usado por el generador de IA/animaciones)."""
        self.begin_edit(label)
        self.layers = [l.clone() for l in layers]
        if width and height:
            self.width, self.height = int(width), int(height)
        self.active = min(self.active, len(self.layers) - 1) if self.layers else 0
        self.commit_edit()

    def to_dict(self) -> dict[str, Any]:
        """JSON con las capas en base64 PNG (para SQLite / guardado)."""
        import base64
        import io

        from PIL import Image

        encoded = []
        for layer in self.layers:
            buf = io.BytesIO()
            Image.fromarray(layer.pixels, "RGBA").save(buf, format="PNG")
            encoded.append(
                {
                    "name": layer.name,
                    "visible": layer.visible,
                    "opacity": layer.opacity,
                    "locked": layer.locked,
                    "id": layer.id,
                    "png": base64.b64encode(buf.getvalue()).decode("ascii"),
                }
            )
        return {
            "width": self.width,
            "height": self.height,
            "name": self.name,
            "palette": self.palette.to_hex_list(),
            "palette_roles": {k: list(v) for k, v in self.palette.roles.items()},
            "layers": encoded,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PixelDocument":
        import base64
        import io

        from PIL import Image

        pal_colors = [
            tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))
            for c in data.get("palette", [])
        ]
        roles = {k: tuple(v) for k, v in (data.get("palette_roles") or {}).items()}
        palette = Palette(
            data.get("name", "auto"), pal_colors or [(0, 0, 0), (255, 255, 255)], roles
        )
        doc = cls(
            int(data["width"]),
            int(data["height"]),
            name=data.get("name", ""),
            palette=palette,
        )
        doc.layers = []
        for entry in data.get("layers", []):
            raw = base64.b64decode(entry["png"])
            with Image.open(io.BytesIO(raw)) as im:
                pixels = np.array(im.convert("RGBA"), dtype=np.uint8)
            doc.layers.append(
                Layer(
                    entry.get("name", "capa"),
                    pixels,
                    entry.get("visible", True),
                    entry.get("opacity", 1.0),
                    entry.get("locked", False),
                    entry.get("id") or uuid.uuid4().hex[:8],
                )
            )
        if not doc.layers:
            doc.add_layer("capa 1")
        doc.active = len(doc.layers) - 1
        doc.metadata = data.get("metadata", {}) or {}
        return doc

    def save_file(self, path) -> None:
        from .image import save_png

        save_png(self.composite(), path)

    def summary(self) -> str:
        box = self.bounds()
        size = f"{self.width}x{self.height}"
        if box is None:
            return f"{self.name} · {size} · vacio"
        w, h = box[2] - box[0], box[3] - box[1]
        return f"{self.name} · {size} · contenido {w}x{h} · {len(self.layers)} capas"


# ----------------------------------------------------------------------
def document_from_frames(
    frames: list[np.ndarray],
    *,
    name: str = "animacion",
    palette: Palette | None = None,
) -> list[PixelDocument]:
    docs = []
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        doc = PixelDocument(w, h, name=f"{name} {i + 1}", palette=palette)
        doc.layers = []
        doc.add_layer(f"frame {i + 1}", filled=(0, 0, 0, 0))
        doc.layers[0].pixels = frame.copy()
        doc.active = 0
        docs.append(doc)
    return docs
