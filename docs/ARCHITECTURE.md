# Arquitectura

Este documento explica cómo está construido Pixel Art Studio AI, qué garantiza
cada capa y dónde tocar si quieres extenderlo.

## Principios

1. **La IA no dibuja.** Ollama devuelve especificaciones, planes y críticas en
   JSON. Un rasterizador propio convierte esos datos en píxeles RGBA reales.
2. **Nada simulado.** Todo lo que la interfaz muestra (estado, métricas,
   progreso, exportaciones) sale de una operación real o se marca como
   «sin datos».
3. **Qt solo en la UI.** `core`, `ai`, `anatomy`, `gfx`, `anim`, `design`,
   `qa`, `export` y `db` son Python puro + NumPy/Pillow. Se pueden probar sin
   ventana.
4. **Todo reversible.** El documento guarda capas, pila de deshacer y versiones;
   las operaciones destructivas se pueden deshacer y la base de datos se puede
   comprobar.
5. **Ajustes honestos.** La autoevaluación distingue errores medidos de
   decisiones artísticas y nunca declara perfección.

## Mapa de capas

```
┌──────────────────────────────────────────────────────────────────┐
│ ui/            PySide6: ventana, tema, widgets, estado, páginas   │
│  ├─ main_window.py  navegación perezosa + panel de asistencia    │
│  ├─ state.py        AppState: señales, guardados, documento vivo │
│  ├─ workers.py      hilos para trabajo pesado                    │
│  └─ pages/          inicio, diseñador, animación, editor, hoja,  │
│                     comparador, biblioteca, proyectos, ajustes   │
├──────────────────────────────────────────────────────────────────┤
│ qa/            7 etapas, ciclos, métricas técnicas y visión       │
│ design/        entender → preguntar → especificar → corregir      │
│ export/        Unity, Godot 4, GameMaker y exportación genérica   │
│ db/            SQLite: esquema, consultas y repositorio           │
├──────────────────────────────────────────────────────────────────┤
│ anim/          planes de 10 puntos + generador de animaciones     │
│ gfx/           transformaciones, rasterizador y personaje         │
│ anatomy/       33 especies, esqueletos 2D y validación            │
├──────────────────────────────────────────────────────────────────┤
│ ai/            cliente Ollama, modelos, esquemas y prompts        │
│ core/          ajustes, imagen RGBA, paletas, documento, hojas    │
└──────────────────────────────────────────────────────────────────┘
```

## Flujo del diseñador

`design/session.py` ejecuta el flujo completo sin Qt. La UI solo lanza el
trabajo en un hilo y pinta los eventos que llegan (`phase`, `log`, `preview`,
`measure`, `vision`, `correction`, `final`, `error`); no calcula nada por su
cuenta.

1. `analyse(request)` pide al modelo de texto un *brief* JSON con resumen,
   especie, rasgos obligatorios, cosas a evitar y hasta 3 preguntas. Cada
   pregunta debe traer motivo y 2–4 opciones; `ai/schemas.py` recorta lo que no
   cumple y `design/session.py` normaliza especie, complexión, estilo, vista y
   postura. Si no hay preguntas, se sigue sin interrumpir.
2. Con las respuestas, `design(request, brief, answers)` pide la ficha técnica
   (`ai/prompts.py`), la valida con `validate_character_spec` y la convierte con
   `gfx.character.spec_from_ai`. Si la postura es bípeda y el encargo describe
   un animal que debe ir de pie, se usa la especie `anthro` conservando orejas,
   hocico, pelaje, cola y tono del animal.
   El lienzo de entrega son 96×96 px con 88 px de alto y la ficha se normaliza
   con `_designer_spec`. Si la ficha no detalla orejas ni hocico, se heredan del
   perfil de la especie.
3. `anatomy.skeleton.build_skeleton` elige el constructor según el arquetipo de
   la especie (bípedo, cuadrúpedo, aviar, serpentino, insectoide, acuático,
   híbrido o custom) y crea huesos con longitud, ángulo, grosor y profundidad.
4. `gfx.character.CharacterRenderer` ajusta proporciones y complexión, resuelve
   la pose y dibuja por capas (`contorno`, `cuerpo`, `ropa`, `detalles`,
   `accesorios`).
5. Se mide con `qa.anatomy_checks` y `qa.technical`, y se revisa la imagen con
   `qa.vision` (si hay modelo con visión). La puntuación combinada es
   45 % anatomía + 55 % técnica, o 35/40/25 cuando hay revisión visual.
6. Si quedan problemas objetivos o la visión baja de 80, se pide al modelo una
   ficha corregida sobre la anterior. La respuesta se fusiona con la ficha
   vigente (`_merge_nested`) para no perder datos y se vuelve a dibujar. Límite:
   3 rondas (2 por defecto). Nunca se declara perfección: se entrega la mejor
   ronda medida y se explica el criterio de parada.
7. Los accesorios que el rasterizador no sabe dibujar se listan en el informe
   como pendientes (`unsupported_accessories`); no se finge que existen.

### Sistema de coordenadas

El esqueleto vive en **unidades normalizadas** (alto ≈ 1.0). La cámara aplica
una `Transform(scale, offset_x, offset_y)`:

- `raster.fit_transform` encaja el esqueleto en el lienzo según la altura pedida
  y el ancho disponible.
- `raster.fit_transform_to_content` dibuja primero con una transformación
  reducida (*probe*), mide la silueta real (incluye hocico, cola, cascos y
  contorno) y calcula la transformación definitiva. Así no se recortan
  extremidades cuando el cuerpo supera la caja de las articulaciones.
- `CharacterRenderer.base_transform` fija escala y suelo para **toda** una
  animación y reserva margen lateral y vertical para el movimiento. Sin esto,
  cada fotograma se encajaría distinto y la animación temblaría.

### Dibujo por capas

`_draw_pose` separa extremidades lejanas (detrás, sin contorno propio),
extremidades cercanas (con contorno de 1 px), torso, cabeza, cola, alas y
detalles. Después aplica patrón de pelaje/escamas, luz de borde, sombra de
contorno y accesorios. Las capas se guardan como arrays RGBA independientes y
nunca se mezclan hasta el `composite()`.

## Animación

`anim/plans.py` genera un plan de **10 puntos** (acción, especie, estructura,
movimiento, apoyos, amplitud, cadencia, bucle, notas y correcciones). El plan es
editable antes de dibujar. `anim/generator.py`:

- resuelve poses con `Skeleton.solve(angles, root)`,
- reutiliza una única transformación base,
- produce un `PixelDocument` por fotograma (editable en el editor),
- monta la hoja con `montage(..., bg=(0, 0, 0, 0))` para que la detección de
  rejilla encuentre separaciones transparentes.

## Autoevaluación (7 etapas)

Orden fijo, definido en `qa/pipeline.py`:

1. **Generación** — se construye el sprite o la animación real.
2. **Anatómica** — esqueleto, apoyos, simetría y coherencia de la especie.
3. **Visual** — revisión con el modelo de visión (opcional, se marca aparte).
4. **Técnica** — métricas sobre los píxeles: colores, píxeles sueltos,
   contraste, coherencia entre fotogramas.
5. **Comparación** — ciclo anterior o referencia.
6. **Corrección** — ajustes concretos y regeneración.
7. **Validación** — veredicto con puntuación; nunca «perfecto».

El límite de ciclos de `evaluate_character` sale de
`Settings.max_correction_cycles` (5 por defecto). El Diseñador usa su propio
límite de rondas (2 por defecto, 3 como máximo) y guarda las puntuaciones de
cada una. El informe separa problemas objetivos y notas artísticas.

## Integración con IA

- `ai/ollama.py`: cliente síncrono (`/api/tags`, `/api/show`, `/api/ps`,
  `/api/chat`, `/api/generate`) con timeouts y errores tipados.
- `ai/models.py`: detecta modelos, capacidades (`vision`, `tools`), elige el
  modelo principal y el de visión, y aplica ejecución secuencial para no cargar
  dos modelos a la vez en RAM. Las capacidades se cachean y se reaplican a cada
  listado nuevo.
- `ai/prompts.py` + `ai/schemas.py`: cada tarea tiene su prompt y su validador.
  Los JSON se reparan y se validan campo a campo antes de tocar el motor.
- `ai/tasks.py`: cola de tareas con progreso, cancelación y un solo trabajo
  pesado a la vez. La UI nunca llama a Ollama desde el hilo principal.

Tareas disponibles: personaje, plan de animación, crítica, análisis de hoja,
comparación, edición de selección y el flujo del Diseñador (brief con preguntas,
ficha, revisión y corrección), que vive en `design/session.py` y usa el mismo
cliente, modelos y esquemas.

## Persistencia

`db/schema.sql` define proyectos, personajes, versiones, animaciones, hojas,
assets, paletas, referencias, evaluaciones y ajustes clave-valor. Las imágenes se
guardan como PNG en base64 dentro del JSON del documento, así que un proyecto se
puede copiar como un único `.sqlite`.

`db/repository.py` traduce entre objetos del programa y filas; la UI nunca
construye SQL. Guardar un personaje crea una versión y recorta las antiguas según
`keep_versions`. Autoguardado cada 90 s por defecto.

## Interfaz

`main_window.py` monta la barra lateral, el área de páginas y el panel de
asistencia. Las páginas se crean de forma perezosa: un error en una página no
tumba la aplicación (se muestra el error y se puede seguir navegando).
`AppState` concentra el documento vivo, la biblioteca, el estado de Ollama, la
cola de tareas y las señales Qt; las páginas se suscriben a esas señales en vez
de consultarse entre sí.

`ui/theme.py` define la paleta y los estilos; `ui/widgets/` aporta visores de
píxeles con zoom por vecino más cercano, botones, tarjetas y el panel de
asistencia. Las miniaturas se escalan con vecino más cercano para no emborronar
el pixel art.

## Exportación

Todos los exportadores parten de la lista de fotogramas y de `build_sheet`, sin
reescalar:

- **Unity** — PNG + JSON (rects, pivote, PPU, animaciones) + guía Markdown.
- **Godot 4** — PNG + `.tres` con un `AtlasTexture` por fotograma + JSON.
- **GameMaker** — tira PNG + JSON + `.gml` con macros por animación.
- **Genérica** — fotogramas sueltos, hoja y JSON.

## Pruebas e invariantes

- `python -m compileall -q pixelart` debe pasar sin errores.
- El *smoke test* carga las 9 páginas y ejecuta las interacciones reales de cada
  una con `QT_QPA_PLATFORM=offscreen`, sin red obligatoria.
- Invariantes que no se deben romper:
  - `pixelart/core`, `gfx`, `anim`, `qa`, `db`, `export` no importan PySide6.
  - La edición IA solo modifica la región seleccionada.
  - La transformación de una animación es única para todos sus fotogramas.
  - La UI no inventa valores: si falta un dato, muestra «sin datos».

## Cómo extender

- **Nueva especie**: añádela a `anatomy/species.py` con arquetipo, apoyos,
  locomoción y proporciones. El resto del motor la consume sin cambios.
- **Nuevo arquetipo**: crea su constructor en `anatomy/skeleton.py` y añade el
  caso en `build_skeleton`.
- **Nueva acción**: amplía `anim/plans.py` con el plan de 10 puntos y sus curvas.
- **Nuevo exportador**: implementa una función como las de `export/` y añádela al
  selector de `ui/pages/projects.py`.
- **Nueva tarea de IA**: define prompt en `ai/prompts.py`, validador en
  `ai/schemas.py` y tarea en `ai/tasks.py`; llama desde un `Worker`.
