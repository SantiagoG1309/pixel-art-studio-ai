# Pixel Art Studio AI

Estudio de escritorio para crear, editar, animar y exportar pixel art. La IA local
(Ollama) **propone especificaciones, planes y críticas en JSON**; el motor gráfico
propio es quien dibuja los píxeles reales. No hay generación de imágenes por
difusión, ni servicios en la nube, ni resultados simulados.

![Inicio](docs/screenshots/home.png)

## Qué incluye

| Página | Qué hace |
| --- | --- |
| **Inicio** | Estado real de Ollama y de la RAM, personaje activo, proyectos recientes y flujo de trabajo en 10 fases. |
| **Diseñador** | Un solo cuadro de prompt: analiza el encargo, pregunta lo que falta, dibuja, se revisa con el modelo de visión y corrige hasta 3 rondas. Todo el proceso se ve en vivo. |
| **Estudio de animaciones** | Plan de 10 puntos, poses generadas sobre el esqueleto, reproducción con bucle, edición fotograma a fotograma y exportación de la hoja. |
| **Pixel Art Editor** | Lápiz, borrador, línea, rectángulo, relleno, cuentagotas y selección; capas con opacidad, deshacer/rehacer, simetría, rejilla y edición IA **solo dentro de la selección**. |
| **Sprite Sheet Player** | Carga una hoja, detecta la rejilla automáticamente (o a mano), reordena fotogramas, comprueba el bucle y exporta. |
| **Comparador** | Dos animaciones lado a lado, superposición ajustable y métricas objetivas (IoU, ratio de altura, solape de paleta). |
| **Biblioteca** | Proyectos, personajes, animaciones, hojas y referencias guardadas en SQLite, con versiones y borrado controlado. |
| **Proyectos** | Proyecto activo, guardado global y exportación a Unity, Godot y GameMaker conservando las dimensiones. |
| **Configuración** | Conexión con Ollama, modelos, RAM, ciclos de corrección, autoguardado, versiones, PPU, FPS y mantenimiento de la base de datos. |

Panel lateral **Asistencia IA** siempre visible: estado del servidor, modelos
cargados, RAM, cola de tareas, evaluación y historial.

### Diseñador

![Diseñador](docs/screenshots/designer.png)

La biblioteca anatómica cubre **33 especies en 6 familias** (mamíferos, aves,
reptiles, anfibios, artrópodos y fantasía), cada una con su arquetipo
(bípedo, cuadrúpedo, aviar, serpentino, insectoide, acuático, híbrido o custom),
número de apoyos, locomoción y proporciones. El esqueleto se construye con esos
datos.

Escribes la idea una vez y el **Diseñador** hace el resto:

1. **Entender** — el modelo de texto separa lo que el encargo ya dice de lo que
   falta, y redacta un resumen con lo obligatorio y lo que hay que evitar.
2. **Preguntar** — si hay una decisión que cambia el resultado, la app la
   pregunta (máximo 3) con opciones, texto libre o «decide la IA». Si no hay
   dudas reales, no pregunta nada.
3. **Especificar** — el modelo convierte el encargo en una ficha técnica con
   valores que el motor sabe dibujar.
4. **Dibujar** — el rasterizador propio construye el sprite por capas.
5. **Mirarse** — la imagen renderizada se revisa con el modelo de visión y se
   miden anatomía y píxeles.
6. **Corregir** — los problemas medidos vuelven al modelo, que ajusta la ficha;
   se vuelve a dibujar (2 rondas por defecto, 3 como máximo).
7. **Entregar** — se elige la mejor ronda medida. La app **nunca declara
   perfección**: separa errores objetivos de decisiones artísticas y muestra
   la puntuación real con el criterio de parada.

Si el encargo pide que un animal vaya de pie («un caballero zorro»), se dibuja
con la especie `anthro`: conserva orejas, hocico, pelaje y cola del animal y se
sostiene sobre dos piernas. Es una decisión del motor, no de la IA. Si la ficha
no detalla orejas ni hocico, se heredan del perfil anatómico de la especie para
que el animal no pierda sus rasgos. El lienzo de entrega es 96×96 px con el
sprite a 88 px de alto.

La ficha técnica, la evaluación por ronda y las miniaturas de cada iteración
quedan a la vista. La autoevaluación conserva las 7 etapas (generación →
anatómica → visual → técnica → comparación → corrección → validación) y guarda
las puntuaciones por ronda. Si el motor aún no dibuja un accesorio pedido, se
lista como pendiente en la evaluación en vez de fingir que está.

### Animación

![Estudio de animaciones](docs/screenshots/animation.png)

El plan de 10 puntos se calcula antes de dibujar y se puede editar. Cada pose se
resuelve sobre el esqueleto real y se rasteriza con la misma transformación
(escala y suelo fijos), de modo que la animación no “baila” entre fotogramas.
Incluye vista previa animada, miniaturas por fotograma y edición manual con
lápiz, borrador, relleno y cuentagotas.

### Editor

![Editor](docs/screenshots/editor.png)

Herramientas reales sobre capas RGBA. La edición con IA está restringida a la
selección: el modelo devuelve operaciones y el motor las aplica **solo** dentro
de los píxeles seleccionados; el resto del documento queda intacto por
construcción.

### Hojas de sprites y comparador

![Sprite Sheet Player](docs/screenshots/sheet.png)

![Comparador](docs/screenshots/comparator.png)

La detección de rejilla mide cortes vacíos reales (no adivina por metadatos) y
siempre se puede corregir a mano. El comparador calcula las métricas en el
programa; la IA solo redacta la explicación de las diferencias.

### Biblioteca y proyectos

![Biblioteca](docs/screenshots/library.png)

![Proyectos](docs/screenshots/projects.png)

SQLite guarda proyectos, personajes, animaciones, hojas y referencias, con
versiones por personaje y autoguardado. Las miniaturas de proyectos se montan en
2×2 para que se lean bien en las rejillas.

### Configuración

![Configuración](docs/screenshots/settings.png)

## Requisitos

- Windows 10/11 (probado en Windows 11).
- Python 3.11 o superior (el proyecto se desarrolló con 3.14).
- [Ollama](https://ollama.com/) en marcha en `http://127.0.0.1:11434`.
- Modelos recomendados para CPU con 16 GB de RAM:
  - `qwen3:4b` — especificaciones, planes y críticas de texto.
  - `qwen2.5vl:3b` — revisión visual (opcional, se puede desactivar).
- La app funciona sin Ollama para todo lo manual; solo la asistencia IA queda
  deshabilitada y se indica en la interfaz.

## Instalación

```powershell
cd PixelArtStudioAI
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

El instalador crea `.venv`, instala las dependencias, genera el icono y crea el
acceso directo en el escritorio. Para instalarlo a mano:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama serve
ollama pull qwen3:4b
ollama pull qwen2.5vl:3b
```

## Ejecución

```powershell
.venv\Scripts\python.exe run.py
# o bien
.venv\Scripts\python.exe -m pixelart
# tras instalar el paquete
pixel-art-studio
```

## Flujo rápido

1. **Diseñador** → escribe la idea y pulsa *Diseñar* (Ctrl+Enter). Responde las
   preguntas si aparecen y mira el proceso: cada ronda, su puntuación y el
   entregable final.
2. **Estudio de animaciones** → elige acción, fotogramas y FPS; *Replanificar*
   crea el plan de 10 puntos y *Generar animación* dibuja las poses.
3. **Pixel Art Editor** → retoca capas, selecciona una zona y usa *Editar con IA*
   si quieres un cambio puntual.
4. **Sprite Sheet Player** → *Desde animación*, detecta la rejilla y comprueba
   el bucle.
5. **Proyectos** → guarda y exporta a Unity, Godot o GameMaker.

## Exportadores

Cada exportación escribe archivos reales, sin reescalar ni recomprimir los
píxeles:

- **Unity**: `<nombre>.png` + `<nombre>.json` + `<nombre>_import.md` con la
  rejilla, el pivote, los FPS y los pasos de importación (Point, sin compresión,
  PPU).
- **Godot 4**: `<nombre>.png` + `<nombre>_frames.tres` (un `AtlasTexture` por
  fotograma) + `<nombre>.json`.
- **GameMaker**: `<nombre>_strip.png` + `<nombre>.json` + `<nombre>_setup.gml`
  con macros de inicio/fin/FPS por animación.

## Datos y rutas

| Dato | Ruta |
| --- | --- |
| Ajustes | `%APPDATA%\PixelArtStudioAI\settings.json` |
| Base de datos | `%APPDATA%\PixelArtStudioAI\projects\library.sqlite` |
| Caché | `%APPDATA%\PixelArtStudioAI\cache` |
| Exportaciones | `%USERPROFILE%\Documents\PixelArtStudioAI\exports` |

La base de datos se puede comprobar desde **Configuración → Mantenimiento**.

## Estructura del proyecto

```
pixelart/
  core/       configuración, imagen RGBA, paletas, documento por capas,
              operaciones de edición y hojas de sprites
  ai/         cliente de Ollama, modelos, esquemas JSON, prompts y cola de tareas
  anatomy/    especies, esqueletos 2D y validación anatómica
  gfx/        rasterizador, transformaciones y personaje por capas
  anim/       planes de animación y generador de fotogramas
  qa/         autoevaluación en 7 etapas, métricas técnicas y visión
  export/     Unity, Godot, GameMaker y exportación genérica
  db/         SQLite: esquema, consultas y repositorio de alto nivel
  ui/         PySide6: ventana, tema, widgets, estado y páginas
```

Detalle de capas y decisiones en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Pruebas

No hay servicios externos en las pruebas: el motor, la base de datos y la UI se
pueden ejercitar sin red. El *smoke test* usado durante el desarrollo carga las
9 páginas y ejecuta 24 interacciones reales (generar personaje, animación,
editar, detectar rejilla, comparar, exportar, guardar y comprobar la base de
datos) sin fallos:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.venv\Scripts\python.exe -m compileall -q pixelart
```

## Limitaciones honestas

- En CPU, los modelos pequeños pueden equivocarse al interpretar una descripción;
  por eso todo lo que producen se valida y se puede corregir a mano.
- La IA **no dibuja píxeles**: devuelve especificaciones y operaciones, y el
  rasterizador propio las ejecuta.
- La autoevaluación mide lo que puede medir (anatomía, apoyos, métricas de
  píxeles, bucle). Lo artístico se registra como decisión, no como error.
- El proyecto está pensado para Windows; el código no depende de APIs de Windows
  salvo las rutas de datos y los scripts de instalación.

## Licencia

MIT © Kevin Garcia. Consulta [`LICENSE`](LICENSE).
