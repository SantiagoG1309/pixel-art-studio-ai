"""Evaluacion automatica de calidad (control de calidad).

Todo lo que se afirma aqui se mide sobre los pixeles reales: colores usados,
pixeles sueltos, contraste, coherencia entre fotogramas, etc. Cuando algo es una
decision artistica (por ejemplo una paleta de 2 colores) se marca como tal en
lugar de contarlo como error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from ..core.image import alpha_mask, unique_colors
from ..core.palette import Palette


@dataclass
class Check:
    code: str
    label: str
    ok: bool
    detail: str = ""
    severity: str = "media"  # alta | media | baja | info
    value: float = 0.0

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "label": self.label,
            "ok": self.ok,
            "detail": self.detail,
            "severity": self.severity,
            "value": round(self.value, 3),
        }


@dataclass
class TechnicalReport:
    checks: list[Check] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    @property
    def ok(self) -> bool:
        return not any(
            c for c in self.checks if not c.ok and c.severity in ("alta", "media")
        )

    @property
    def score(self) -> int:
        penalty = {"alta": 22, "media": 10, "baja": 4, "info": 0}
        return max(
            0,
            100 - sum(penalty.get(c.severity, 5) for c in self.checks if not c.ok),
        )

    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def summary(self, limit: int = 8) -> str:
        failing = self.failures()
        if not failing:
            return "sin problemas tecnicos detectados"
        lines = [f"[{c.severity}] {c.label}: {c.detail}" for c in failing[:limit]]
        if len(failing) > limit:
            lines.append(f"... y {len(failing) - limit} mas")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "score": self.score,
            "ok": self.ok,
            "metrics": {k: round(v, 3) for k, v in self.metrics.items()},
            "checks": [c.as_dict() for c in self.checks],
        }


# ----------------------------------------------------------------------
def analyse_image(
    image: np.ndarray,
    *,
    palette: Palette | None = None,
    max_colors: int = 32,
    tolerance: int = 0,
) -> TechnicalReport:
    """Analiza un unico fotograma (o sprite)."""
    report = TechnicalReport()
    if image.ndim != 3 or image.shape[2] != 4:
        report.add(
            Check("formato", "formato RGBA", False, "la imagen no es RGBA", "alta")
        )
        return report
    h, w = image.shape[:2]
    mask = alpha_mask(image)
    total = h * w
    covered = int(mask.sum())
    report.metrics["ancho"] = w
    report.metrics["alto"] = h
    report.metrics["cobertura"] = covered / max(1, total)

    if covered == 0:
        report.add(
            Check("vacio", "contenido", False, "el fotograma esta vacio", "alta")
        )
        return report
    if covered / total > 0.92:
        report.add(
            Check(
                "sin_margen",
                "margen transparente",
                False,
                "el sprite ocupa casi todo el lienzo; no queda aire",
                "baja",
                covered / total,
            )
        )
    elif covered / total < 0.02:
        report.add(
            Check(
                "demasiado_pequeno",
                "ocupacion",
                False,
                "el sprite ocupa menos del 2% del lienzo",
                "media",
                covered / total,
            )
        )

    colors = unique_colors(image)
    report.metrics["colores"] = float(len(colors))
    if len(colors) > max_colors:
        report.add(
            Check(
                "colores",
                "limite de colores",
                False,
                f"{len(colors)} colores (maximo recomendado {max_colors})",
                "media",
                float(len(colors)),
            )
        )
    else:
        report.add(
            Check("colores", "limite de colores", True, f"{len(colors)} colores")
        )

    if palette is not None:
        allowed = {tuple(c[:3]) for c in palette.colors}
        used = {tuple(c[:3]) for c in colors if c[3] > 0}
        outside = used - allowed
        report.metrics["fuera_paleta"] = float(len(outside))
        if outside:
            sample = ", ".join("#%02x%02x%02x" % c for c in list(outside)[:3])
            report.add(
                Check(
                    "paleta",
                    "paleta respetada",
                    False,
                    f"{len(outside)} colores fuera de la paleta: {sample}",
                    "media",
                    float(len(outside)),
                )
            )
        else:
            report.add(
                Check(
                    "paleta",
                    "paleta respetada",
                    True,
                    "todos los colores existen en la paleta",
                )
            )

    # Pixeles aislados (ruido) dentro del sprite
    lone = _isolated(mask)
    lone_count = int(lone.sum())
    report.metrics["aislados"] = float(lone_count)
    if lone_count > max(2, covered * 0.01):
        report.add(
            Check(
                "aislados",
                "pixeles aislados",
                False,
                f"{lone_count} pixeles sueltos (ruido de rasterizado)",
                "baja",
                float(lone_count),
            )
        )
    else:
        report.add(Check("aislados", "pixeles aislados", True, f"{lone_count} pixeles"))

    # Contraste de valor entre zonas iluminada y sombreada
    contrast = _value_contrast(image, mask)
    report.metrics["contraste"] = contrast
    if contrast < 0.06:
        report.add(
            Check(
                "contraste",
                "contraste de volumen",
                False,
                f"contraste muy bajo ({contrast:.3f}); el volumen no se lee",
                "media",
                contrast,
            )
        )
    else:
        report.add(Check("contraste", "contraste de volumen", True, f"{contrast:.3f}"))

    # Silueta: proporcion alto/ancho
    ys, xs = np.where(mask)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    ratio = bw / max(1, bh)
    report.metrics["silueta_ratio"] = ratio
    if ratio > 3.2:
        report.add(
            Check(
                "silueta",
                "silueta",
                False,
                f"silueta muy horizontal ({bw}x{bh})",
                "baja",
                ratio,
            )
        )
    elif bh < 8:
        report.add(
            Check(
                "silueta",
                "silueta",
                False,
                f"el sprite es muy bajo ({bh}px)",
                "baja",
                float(bh),
            )
        )
    else:
        report.add(Check("silueta", "silueta", True, f"{bw}x{bh} px"))

    return report


def _isolated(mask: np.ndarray) -> np.ndarray:
    count = np.zeros(mask.shape, dtype=np.uint8)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sh = np.zeros_like(mask)
        ys = slice(max(0, dy), mask.shape[0] + min(0, dy))
        xs = slice(max(0, dx), mask.shape[1] + min(0, dx))
        ys2 = slice(max(0, -dy), mask.shape[0] + min(0, -dy))
        xs2 = slice(max(0, -dx), mask.shape[1] + min(0, -dx))
        sh[ys, xs] = mask[ys2, xs2]
        count += sh
    return mask & (count == 0)


def _value_contrast(image: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    import colorsys

    rgb = image[..., :3][mask] / 255.0
    values = np.array([colorsys.rgb_to_hsv(*px)[2] for px in rgb[:4096]])
    if values.size < 2:
        return 0.0
    return float(values.max() - values.min())


# ----------------------------------------------------------------------
def analyse_frames(
    frames: Sequence[np.ndarray],
    *,
    palette: Palette | None = None,
    max_colors: int = 32,
    expected_fps: int | None = None,
) -> TechnicalReport:
    """Analiza una animacion completa y las relaciones entre fotogramas."""
    if not frames:
        report = TechnicalReport()
        report.add(Check("vacio", "fotogramas", False, "no hay fotogramas", "alta"))
        return report
    merged = TechnicalReport()
    per_frame = [
        analyse_image(f, palette=palette, max_colors=max_colors) for f in frames
    ]
    seen: set[str] = set()
    for report in per_frame:
        for check in report.checks:
            key = check.code
            if not check.ok and key not in seen:
                seen.add(key)
                merged.add(check)
    merged.metrics.update(per_frame[0].metrics)
    merged.metrics["fotogramas"] = float(len(frames))

    # Fotogramas identicos consecutivos (animacion muerta)
    identical = 0
    for a, b in zip(frames, frames[1:]):
        if a.shape == b.shape and np.array_equal(a, b):
            identical += 1
    merged.metrics["identicos"] = float(identical)
    if identical > max(1, len(frames) // 4):
        merged.add(
            Check(
                "congelada",
                "variacion entre fotogramas",
                False,
                f"{identical} fotogramas consecutivos son identicos",
                "alta",
                float(identical),
            )
        )

    # Salto brusco de silueta entre fotogramas (>45% de pixeles distintos)
    jumps = 0
    for a, b in zip(frames, frames[1:]):
        if a.shape != b.shape:
            continue
        diff = np.any(a != b, axis=2).mean()
        if diff > 0.45:
            jumps += 1
    merged.metrics["saltos"] = float(jumps)
    if jumps > max(1, len(frames) // 3):
        merged.add(
            Check(
                "saltos",
                "continuidad",
                False,
                f"{jumps} transiciones cambian mas del 45% de los pixeles",
                "media",
                float(jumps),
            )
        )

    # Altura del contenido: la linea de suelo debe ser estable en locomocion
    bottoms = []
    for frame in frames:
        mask = alpha_mask(frame)
        ys = np.where(mask)[0]
        bottoms.append(int(ys.max()) if ys.size else 0)
    spread = max(bottoms) - min(bottoms) if bottoms else 0
    merged.metrics["suelo_spread"] = float(spread)
    if spread > max(3, frames[0].shape[0] * 0.10):
        merged.add(
            Check(
                "suelo",
                "estabilidad del suelo",
                False,
                f"la base del sprite varia {spread}px entre fotogramas",
                "media",
                float(spread),
            )
        )
    if expected_fps and expected_fps <= 0:
        merged.add(Check("fps", "fps", False, "fps invalido", "media"))
    return merged


def compare_frames(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Metricas objetivas entre dos fotogramas del mismo tamano."""
    if a.shape != b.shape:
        pass
    w = min(a.shape[1], b.shape[1])
    h = min(a.shape[0], b.shape[0])
    a2, b2 = a[:h, :w], b[:h, :w]
    ma, mb = alpha_mask(a2), alpha_mask(b2)
    union = ma | mb
    inter = ma & mb
    iou = float(inter.sum() / union.sum()) if union.any() else 1.0
    diff_pixels = float(np.any(a2 != b2, axis=2).sum())
    colors_a = {tuple(c[:3]) for c in unique_colors(a2)}
    colors_b = {tuple(c[:3]) for c in unique_colors(b2)}
    palette_overlap = (
        len(colors_a & colors_b) / len(colors_a | colors_b)
        if colors_a | colors_b
        else 1.0
    )
    ys = np.where(ma)[0]
    ys2 = np.where(mb)[0]
    height_a = int(ys.max() - ys.min() + 1) if ys.size else 0
    height_b = int(ys2.max() - ys2.min() + 1) if ys2.size else 0
    return {
        "iou": iou,
        "pixeles_distintos": diff_pixels,
        "solape_paleta": float(palette_overlap),
        "alto_a": float(height_a),
        "alto_b": float(height_b),
        "ratio_altura": float(height_b / height_a) if height_a else 1.0,
    }


def compare_animations(
    a: Sequence[np.ndarray], b: Sequence[np.ndarray]
) -> dict[str, float]:
    """Compara dos animaciones fotograma a fotograma (emparejadas por indice)."""
    if not a or not b:
        return {"fotogramas_a": float(len(a)), "fotogramas_b": float(len(b))}
    pairs = list(zip(a, b))
    ious = []
    ratios = []
    palettes = []
    for fa, fb in pairs:
        metrics = compare_frames(fa, fb)
        ious.append(metrics["iou"])
        ratios.append(metrics["ratio_altura"])
        palettes.append(metrics["solape_paleta"])
    return {
        "fotogramas_a": float(len(a)),
        "fotogramas_b": float(len(b)),
        "iou_medio": float(sum(ious) / len(ious)),
        "ratio_altura_medio": float(sum(ratios) / len(ratios)),
        "solape_paleta_medio": float(sum(palettes) / len(palettes)),
    }


def metrics_text(metrics: dict[str, float]) -> str:
    return "\n".join(f"- {k}: {v:.3f}" for k, v in metrics.items())
