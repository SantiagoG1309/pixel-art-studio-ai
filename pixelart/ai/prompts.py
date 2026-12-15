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
  "hue": 0.08,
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


# ----------------------------------------------------------------------
# Diseno por prompt unico (entender -> preguntar -> ficha -> corregir)
# ----------------------------------------------------------------------
DESIGN_BRIEF_SCHEMA = """{
  "summary": "una frase que resuma el personaje pedido",
  "species_id": "una especie del catalogo",
  "species_reason": "por que esa especie encaja con el encargo",
  "role": "funcion o arquetipo (guardian, explorador, jefe...)",
  "mood": "tono emocional del personaje",
  "must_have": ["elementos que el usuario pidio de forma explicita"],
  "avoid": ["cosas que el usuario rechazo o que romperian el encargo"],
  "body_type": "balanced|chibi|heroic|slender|bulky|child",
  "style": "pixel|clean|chunky|minimal|detailed",
  "perspective": "side|three_quarter|front",
  "expression": "neutral|happy|angry|sad|surprised|focused|smug|scared",
  "palette_hint": "idea de paleta descrita con palabras",
  "stance": "biped|quadruped|serpentine|flying|aquatic|custom",
  "confidence": 0.0,
  "questions": [
    {"id": "q1", "question": "pregunta corta y concreta",
     "why": "que cambia en el diseno segun la respuesta",
     "options": ["opcion A", "opcion B"], "allow_custom": true}
  ],
  "notes": "supuestos o riesgos que detectaste"
}"""

DESIGN_SPEC_SCHEMA = """{
  "species_id": "una del catalogo",
  "body_type": "balanced|chibi|heroic|slender|bulky|child",
  "style": "pixel|clean|chunky|minimal|detailed",
  "perspective": "side|three_quarter|front",
  "expression": "neutral|happy|angry|sad|surprised|focused|smug|scared",
  "description": "resumen de una frase de lo que se va a dibujar",
  "palette_name": "auto",
  "hue": 0.08,
  "proportions": {"head": 1.0, "torso": 1.0, "legs": 1.0, "arms": 1.0,
                  "build": 1.0, "muscle": 0.5},
  "head": {"shape": "round|oval|long|square|wide", "size": 1.0,
           "ears": "none|round|pointy|long|feather|fin|antenna",
           "snout": "none|short|long|beak|flat",
           "horns": "none|small|curved|antlers"},
  "eyes": {"count": 2, "style": "round|slit|glow|big", "color": "#rrggbb o vacio"},
  "mouth": {"style": "line|smile|frown|open|fangs|beak"},
  "fur": {"enabled": false, "pattern": "plain|spots|stripes|belly", "length": "short|long"},
  "scales": {"enabled": false, "pattern": "plain|scales|bands"},
  "clothing": {"type": "none|tunic|robe|armor|leather|uniform|dress|tribal|pants",
               "colors": "", "cape": false, "helmet": false},
  "accessories": ["hasta 6 objetos"],
  "traits": ["solo rasgos escritos literalmente por el usuario"],
  "limbs": {"legs": 2, "arms": 2, "wings": 0, "tail": 0},
  "height_px": 48,
  "resolution": 64,
  "seed": 0,
  "confidence": 0.0,
  "notes": "limitaciones o dudas"
}"""


def design_brief_system_prompt() -> str:
    return (
        BASE_RULES
        + "\nCatalogo de especies disponibles:\n"
        + _species_catalog()
        + """

Tu trabajo en esta fase es entender el encargo, no dibujarlo.
- Extrae solo lo que el usuario escribio o lo que se deduce sin riesgo.
- Pregunta UNICAMENTE cuando la respuesta cambie de forma visible el diseno
  (especie, silueta, equipo, epoca, tono). Nunca preguntes por cosas que
  puedes resolver con criterio propio (semilla, numero exacto de tonos).
- Maximo 3 preguntas, cada una con 2 a 4 opciones concretas y excluyentes.
- Si el encargo ya es claro, devuelve "questions": [].
- No escribas preguntas cuya respuesta ya este en el encargo.
- Antes de preguntar, comprueba si el catalogo o el sentido comun ya resuelven
  la duda (por ejemplo, "zorro" es el zorro terrestre del catalogo). No
  preguntes por taxonomia ni por la variante de una especie que ya esta en el
  catalogo: si dice "zorro", es el zorro del catalogo. No preguntes por
  detalles tecnicos que decide el motor.
- "stance" describe como se sostiene el personaje: un caballero, guerrero o
  aldeano es bipedo aunque tenga rasgos de animal; una criatura que camina a
  cuatro patas es cuadrupeda; un ave que vuela es "flying"; una serpiente es
  "serpentine".
"""
    )


def design_brief_user_prompt(
    request: str, *, resolution: int = 64, height_px: int = 48
) -> str:
    return f"""Encargo del usuario:
\"\"\"{request}\"\"\"

Lienzo previsto: {resolution}x{resolution} px · altura del sprite {height_px} px.

Analiza el encargo y devuelve exactamente este esquema:
{DESIGN_BRIEF_SCHEMA}

Recuerda: preguntas solo si son imprescindibles para no equivocarte."""


def design_spec_user_prompt(
    request: str,
    *,
    brief: dict,
    answers: dict[str, str],
    resolution: int = 64,
    height_px: int = 48,
) -> str:
    must = brief.get("must_have") or []
    avoid = brief.get("avoid") or []
    answer_lines = (
        "\n".join(f"- {question}: {answer}" for question, answer in answers.items())
        if answers
        else "- ninguna: decide tu con criterio y no inventes rasgos nuevos"
    )
    return f"""Convierte este encargo en una ficha tecnica de pixel art.

Encargo literal: "{request}"

Analisis previo:
- resumen: {brief.get("summary", "")}
- especie: {brief.get("species_id", "human")} ({brief.get("species_reason", "")})
- funcion: {brief.get("role", "")} · tono: {brief.get("mood", "")}
- obligatorio: {"; ".join(must) if must else "lo que diga el encargo"}
- evitar: {"; ".join(avoid) if avoid else "nada declarado"}
- paleta sugerida: {brief.get("palette_hint", "libre")}

Decisiones que el usuario ya tomo:
{answer_lines}

Pautas:
- parte de complexion {brief.get("body_type", "balanced")}, estilo
  {brief.get("style", "pixel")}, vista {brief.get("perspective", "three_quarter")},
  expresion {brief.get("expression", "neutral")}, postura {brief.get("stance", "biped")}.
- Si la postura es "biped" y el encargo describe un animal reconocible
  (zorro, lobo, gato, ave...), usa species_id "anthro": un animal erguido que
  conserva orejas, hocico, pelaje/escamas y cola. En "limbs" pon 2 piernas y
  2 brazos. No uses "custom" para un animal que existe en el catalogo.
- "accessories" solo objetos que el personaje lleva puestos o en la mano
  (linterna, bolsa, arma, capa). Nunca escenario: faro, rocas, agua, algas,
  suelo o edificios no son accesorios.
- La capa va en clothing.cape (true/false), nunca en accessories; el casco va
  en clothing.helmet. No repitas la capa ni el casco como accesorio.
- "hue" solo si el encargo pide un color concreto; si no, deja 0.08 y manda el
  tono natural de la especie.
- Usa las orejas reales del animal (zorro y lobo: pointy; conejo: long). No las
  cambies por round salvo que el encargo lo pida.
- "armadura ligera" se resuelve con clothing "leather" y helmet false; reserva
  "armor" para armaduras pesadas. Si el encargo no pide casco, helmet false.
- "description" resume el personaje en una frase; no describe el escenario.
- "traits" solo puede contener rasgos escritos literalmente por el usuario.
- Respeta la anatomia de la especie: no fuerces morfologia humana.
- Lienzo {resolution}x{resolution} px, altura del sprite {height_px} px.
- Las proporciones son multiplicadores: 1.0 es la referencia de la especie.

Devuelve exactamente este esquema, completo:
{DESIGN_SPEC_SCHEMA}"""


def design_revision_user_prompt(
    *,
    request: str,
    brief: dict,
    answers: dict[str, str],
    spec_json: str,
    findings: str,
    scores: str,
) -> str:
    answer_lines = (
        "\n".join(f"- {question}: {answer}" for question, answer in answers.items())
        if answers
        else "- sin preguntas: el usuario delego las decisiones"
    )
    return f"""Corrige esta ficha de personaje de pixel art usando SOLO los
problemas medidos y la critica visual. No cambies lo que ya funciona.

Encargo original: "{request}"
Resumen: {brief.get("summary", "")}
Respuestas del usuario:
{answer_lines}

Ficha actual (JSON):
{spec_json}

Puntuaciones de la ronda: {scores}

Problemas detectados:
{findings or "ninguno medido"}

Reglas de la correccion:
- Manten la especie, el numero de extremidades y los rasgos del usuario.
- Corrige solo los parametros relacionados con los problemas listados.
- Si un problema es una decision artistica, no lo toques.
- No inventes accesorios ni rasgos nuevos.
- Devuelve la ficha COMPLETA con el mismo esquema JSON, sin markdown.

Esquema:
{DESIGN_SPEC_SCHEMA}"""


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
