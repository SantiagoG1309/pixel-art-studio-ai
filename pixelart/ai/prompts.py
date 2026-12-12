"""Prompts del sistema para la IA local.

Todos los prompts exigen **JSON estricto** y prohiben inventar resultados. La
IA nunca dibuja: solo describe especificaciones que el motor grafico valida y
rasteriza.
"""

from __future__ import annotations

import json

from ..anatomy import species as species_lib

BASE_RULES = """Eres el asistente tecnico de Pixel Art Studio AI.
Reglas obligatorias:
1. Responde UNICAMENTE con un objeto JSON valido, sin markdown ni comentarios.
2. No inventes datos que no puedas deducir; si algo es incierto usa valores
   conservadores y dilo en "notes".
3. No generas imagenes: describes especificaciones para un motor de pixel art.
4. Respeta la anatomia de la especie indicada; no fuerces morfologia humana.
5. Usa solo los valores permitidos que se enumeran.
"""


def _species_catalog(ids: list[str] | None = None) -> str:
    rows = []
    for sp in species_lib.all_species():
        if ids and sp.id not in ids:
            continue
        rows.append(
            f"- {sp.id}: {sp.name} ({sp.family}, {sp.archetype}) "
            f"apoyos={sp.supports} locomocion={','.join(sp.locomotion)}"
        )
    return "\n".join(rows)


def character_system_prompt() -> str:
    return BASE_RULES + "\nCatalogo de especies disponibles:\n" + _species_catalog()


def character_user_prompt(
    description: str,
    *,
    species_id: str = "human",
    body_type: str = "balanced",
    style: str = "pixel",
    perspective: str = "three_quarter",
    resolution: int = 64,
    height_px: int = 48,
    seed: int = 0,
) -> str:
    return f"""Diseña un personaje de pixel art a partir de esta descripcion:

"{description}"

Restricciones de encargo:
- especie sugerida: {species_id}
- complexion: {body_type}
- estilo: {style}
- vista: {perspective}
- lienzo: {resolution}x{resolution} px
- altura objetivo: {height_px} px
- semilla: {seed}

Devuelve exactamente este esquema:
{{
  "species_id": "una del catalogo",
  "body_type": "balanced|chibi|heroic|slender|bulky|child",
  "style": "pixel|clean|chunky|minimal|detailed",
  "perspective": "side|three_quarter|front",
  "expression": "neutral|happy|angry|sad|surprised|focused|smug|scared",
  "description": "resumen de una frase",
  "palette_name": "auto o una paleta integrada",
  "hue": 0.0,
  "proportions": {{"head": 1.0, "torso": 1.0, "legs": 1.0, "arms": 1.0,
                   "build": 1.0, "muscle": 0.5}},
  "head": {{"shape": "round|oval|long|square|wide", "size": 1.0,
            "ears": "none|round|pointy|long|feather|fin|antenna",
            "snout": "none|short|long|beak|flat", "horns": "none|small|curved|antlers"}},
  "eyes": {{"count": 2, "style": "round|slit|glow|big", "color": "#rrggbb o vacio"}},
  "mouth": {{"style": "line|smile|frown|open|fangs|beak"}},
  "fur": {{"enabled": false, "pattern": "plain|spots|stripes|belly", "length": "short|long"}},
  "scales": {{"enabled": false, "pattern": "plain|scales|bands"}},
  "clothing": {{"type": "none|tunic|robe|armor|leather|uniform|dress|tribal|pants",
                "colors": "", "cape": false, "helmet": false}},
  "accessories": ["hasta 6 objetos"],
  "limbs": {{"legs": 2, "arms": 2, "wings": 0, "tail": 0}},
  "height_px": {height_px},
  "resolution": {resolution},
  "seed": {seed},
  "confidence": 0.0,
  "notes": "limitaciones o dudas"
}}"""


def animation_system_prompt() -> str:
    return BASE_RULES + "\nCatalogo de especies disponibles:\n" + _species_catalog()


def animation_plan_prompt(
    *,
    action: str,
    species_id: str,
    frame_count: int,
    fps: int,
    loop: bool,
    character_summary: str = "",
    extra: str = "",
) -> str:
    return f"""Planifica una animacion de pixel art ANTES de dibujar.

Accion: {action}
Especie: {species_id}
Fotogramas: {frame_count}
FPS: {fps}
Bucle: {loop}
Personaje: {character_summary or "sin ficha adicional"}
Indicaciones: {extra or "ninguna"}

Rellena los 10 puntos del plan:
1 accion, 2 especie, 3 estructura corporal, 4 movimiento principal,
5 contactos con el suelo, 6 anticipacion, 7 desarrollo, 8 recuperacion,
9 numero de fotogramas, 10 FPS.

Devuelve exactamente:
{{
  "action": "{action}",
  "species_id": "{species_id}",
  "body_structure": "que partes se mueven y cuales no",
  "main_motion": "trayectoria y ritmo",
  "contacts": ["contacto 1", "contacto 2"],
  "anticipation": "que pasa antes del gesto",
  "development": "que pasa durante",
  "recovery": "como vuelve al reposo",
  "frame_count": {frame_count},
  "fps": {fps},
  "loop": {str(loop).lower()},
  "notes": "riesgos tecnicos"
}}"""


def critique_prompt(
    *,
    kind: str,
    context: str,
    technical: str,
    anatomy: str,
) -> str:
    return f"""Evalua este resultado de pixel art y separa errores objetivos de
decisiones artisticas.

Tipo: {kind}
Contexto: {context}

Informe tecnico automatico:
{technical}

Informe anatomico automatico:
{anatomy}

Devuelve exactamente:
{{
  "score": 0,
  "verdict": "una frase",
  "anatomical_issues": ["problemas objetivos de anatomia"],
  "visual_issues": ["problemas objetivos de legibilidad, silueta, contraste"],
  "technical_issues": ["problems de pixel: ruido, bandas, colores fuera de paleta"],
  "artistic_decisions": ["cosas que son eleccion y no error"],
  "corrections": ["correccion concreta y accionable"],
  "frame_notes": ["notas por fotograma"],
  "confidence": 0.0
}}"""


def sheet_analysis_prompt(dimensions: str) -> str:
    return f"""Analiza esta hoja de sprites como si fueras un importador de motor.

Dimensiones de la imagen: {dimensions}

Devuelve exactamente:
{{
  "grid": {{"rows": 1, "cols": 1, "cell_width": 0, "cell_height": 0,
            "margin_x": 0, "margin_y": 0, "spacing_x": 0, "spacing_y": 0}},
  "animations": [{{"name": "idle", "row": 0, "start": 0, "count": 4, "fps": 8}}],
  "notes": "suposiciones"
}}"""


def comparison_prompt(
    *,
    left: str,
    right: str,
    metrics: str,
) -> str:
    return f"""Compara dos animaciones de pixel art.

A: {left}
B: {right}

Metricas automaticas (silueta, proporciones, posiciones, paleta):
{metrics}

Devuelve exactamente:
{{
  "summary": "una frase",
  "differences": ["diferencias concretas"],
  "proportion_notes": ["diferencias de proporcion"],
  "palette_notes": ["diferencias de paleta"],
  "recommendations": ["correcciones"],
  "scores": {{"anatomy": 0, "consistency": 0, "readability": 0}}
}}"""


def selection_edit_prompt(
    *,
    selection_box: tuple[int, int, int, int],
    palette: str,
    request: str,
) -> str:
    x0, y0, x1, y1 = selection_box
    return f"""Propón una edicion de pixel art LIMITADA a una seleccion.

Seleccion: x {x0}..{x1}, y {y0}..{y1}
Las coordenadas de las operaciones son RELATIVAS a la seleccion: (0,0) es su
esquina superior izquierda y el maximo es ({x1 - x0},{y1 - y0}).
Paleta permitida: {palette}
Peticion: "{request}"

Solo se permite rellenar, contornear, sombrear o limpiar pixeles dentro de la
seleccion. Nada fuera de ella puede cambiar.

Devuelve exactamente:
{{
  "operations": [
    {{
      "op": "fill|outline|shade|clean|dither|recolor|draw_line|draw_rect|clear",
      "color": "#rrggbb",
      "color2": "#rrggbb",
      "x0": 0, "y0": 0, "x1": 8, "y1": 8,
      "thickness": 1,
      "alpha": 255
    }}
  ],
  "explanation": "que cambia y por que"
}}"""


def json_hint(schema: dict) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2)
