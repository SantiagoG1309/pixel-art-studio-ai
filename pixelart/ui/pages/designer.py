"""Disenador de personajes: formulario, vista previa y ficha tecnica."""

from __future__ import annotations

import random

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...ai.tasks import make_critique_task
from ...anatomy.species import all_species, get as get_species
from ...core.image import save_png
from ...core.palette import palette_names
from ...gfx.character import BODY_TYPES, PERSPECTIVES, STYLES, CharacterSpec
from ...qa.pipeline import evaluate_character
from ..state import AppState
from ..workers import run_async
from ..widgets.common import (
    PageHeader,
    badge,
    button,
    card,
    faint,
    field,
    h3,
    muted,
    separator,
)
from ..widgets.pixel_view import PixelCanvas

FAMILY_LABEL = {
    "mammal": "Mamiferos",
    "bird": "Aves",
    "reptile": "Reptiles",
    "amphibian": "Anfibios",
    "arthropod": "Artropodos",
    "fantasy": "Fantasia",
    "hybrid": "Hibridos",
}

BODY_LABEL = {
    "balanced": "Equilibrado",
    "chibi": "Chibi (cabezon)",
    "heroic": "Heroico",
    "slender": "Esbelto",
    "bulky": "Corpulento",
    "child": "Infantil",
}

ACCESSORIES = [
    ("sword", "Espada"),
    ("shield", "Escudo"),
    ("staff", "Baston"),
    ("hat", "Sombrero"),
    ("backpack", "Mochila"),
    ("wings", "Alas decorativas"),
]


class DesignerPage(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._loading = False
        self._from_form = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.preview)
        self._build()

        self.state.character_changed.connect(self.on_character_changed)
        self.state.busy_changed.connect(lambda busy: self.ai_btn.setEnabled(not busy))
        if self.state.character.document is None:
            self.state.new_character(CharacterSpec(), name="Nuevo personaje")
        else:
            self.on_character_changed()

    # ------------------------------------------------------------------
    # Construccion
    # ------------------------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 14)
        outer.setSpacing(12)

        header = PageHeader(
            "Disenador de personajes",
            "Elige la anatomia, ajusta proporciones y describe el personaje. "
            "La IA propone la especificacion; los pixeles los dibuja el motor.",
        )
        self.generate_btn = button(
            "Generar sprite", kind="Primary", on_click=self.preview
        )
        self.ai_btn = button("Generar con IA", on_click=self.generate_with_ai)
        self.qa_btn = button("Evaluar", on_click=self.evaluate)
        self.save_btn = button("Guardar", kind="Ghost", on_click=self.save)
        self.export_btn = button("PNG", kind="Ghost", on_click=self.export_png)
        for btn in (
            self.generate_btn,
            self.ai_btn,
            self.qa_btn,
            self.save_btn,
            self.export_btn,
        ):
            header.add_action(btn)
        outer.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_form())
        splitter.addWidget(self._build_preview())
        splitter.addWidget(self._build_info())
        splitter.setSizes([340, 460, 320])
        outer.addWidget(splitter, 1)

        self.status = faint("listo")
        outer.addWidget(self.status)

    def _build_form(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMinimumWidth(320)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 10, 0)
        layout.setSpacing(10)

        # -- identidad -------------------------------------------------
        identity, ident_l = card(padding=14, spacing=8)
        ident_l.addWidget(h3("Identidad"))
        self.name_edit = QLineEdit("Nuevo personaje")
        ident_l.addWidget(field("Nombre", self.name_edit))
        self.species = QComboBox()
        for profile in sorted(all_species(), key=lambda s: (s.family, s.name)):
            self.species.addItem(
                f"{FAMILY_LABEL.get(profile.family, profile.family)} · {profile.name}",
                profile.id,
            )
        self.species.currentIndexChanged.connect(self._species_changed)
        ident_l.addWidget(field("Especie", self.species))
        self.family_hint = faint("")
        ident_l.addWidget(self.family_hint)
        layout.addWidget(identity)

        # -- cuerpo ----------------------------------------------------
        body_card, body_l = card(padding=14, spacing=8)
        body_l.addWidget(h3("Cuerpo"))
        form = QFormLayout()
        form.setSpacing(6)
        form.setLabelAlignment(Qt.AlignLeft)
        self.body_type = QComboBox()
        for key, label in BODY_LABEL.items():
            self.body_type.addItem(label, key)
        form.addRow("Tipo", self.body_type)
        self.perspective = QComboBox()
        for key, label in (
            ("three_quarter", "Tres cuartos"),
            ("side", "Lateral"),
            ("front", "Frontal"),
        ):
            self.perspective.addItem(label, key)
        form.addRow("Vista", self.perspective)
        self.style = QComboBox()
        for key in STYLES:
            self.style.addItem(key, key)
        form.addRow("Estilo", self.style)
        self.expression = QComboBox()
        for key in ("neutral", "happy", "angry", "sad", "surprised", "determined"):
            self.expression.addItem(key, key)
        form.addRow("Expresion", self.expression)
        body_l.addLayout(form)

        self.prop_head = _slider(0.5, 2.0, 0.05, 1.0)
        self.prop_torso = _slider(0.6, 1.6, 0.05, 1.0)
        self.prop_legs = _slider(0.5, 1.8, 0.05, 1.0)
        self.prop_arms = _slider(0.5, 1.8, 0.05, 1.0)
        self.prop_build = _slider(0.55, 1.7, 0.05, 1.0)
        for label, widget in (
            ("Cabeza", self.prop_head),
            ("Tronco", self.prop_torso),
            ("Piernas", self.prop_legs),
            ("Brazos", self.prop_arms),
            ("Complexion", self.prop_build),
        ):
            form.addRow(label, widget)
        layout.addWidget(body_card)

        # -- cabeza ----------------------------------------------------
        head_card, head_l = card(padding=14, spacing=8)
        head_l.addWidget(h3("Cabeza y rostro"))
        hform = QFormLayout()
        hform.setSpacing(6)
        self.head_shape = QComboBox()
        for key in ("round", "oval", "long", "square", "wide"):
            self.head_shape.addItem(key, key)
        hform.addRow("Forma", self.head_shape)
        self.head_size = _slider(0.7, 1.5, 0.05, 1.0)
        hform.addRow("Tamano", self.head_size)
        self.ears = QComboBox()
        for key in ("none", "pointed", "round", "long", "small", "fin"):
            self.ears.addItem(key, key)
        hform.addRow("Orejas", self.ears)
        self.snout = QComboBox()
        for key in ("none", "short", "long", "beak"):
            self.snout.addItem(key, key)
        hform.addRow("Hocico", self.snout)
        self.horns = QComboBox()
        for key in ("none", "small", "curved", "antlers", "spike"):
            self.horns.addItem(key, key)
        hform.addRow("Cuernos", self.horns)
        self.eye_count = QSpinBox()
        self.eye_count.setRange(0, 6)
        self.eye_count.setValue(2)
        hform.addRow("Ojos", self.eye_count)
        self.eye_style = QComboBox()
        for key in ("round", "narrow", "glow", "dot", "compound"):
            self.eye_style.addItem(key, key)
        hform.addRow("Estilo de ojo", self.eye_style)
        self.mouth_style = QComboBox()
        for key in ("line", "smile", "fangs", "beak", "none"):
            self.mouth_style.addItem(key, key)
        hform.addRow("Boca", self.mouth_style)
        head_l.addLayout(hform)
        layout.addWidget(head_card)

        # -- piel ------------------------------------------------------
        skin_card, skin_l = card(padding=14, spacing=8)
        skin_l.addWidget(h3("Piel, ropa y equipo"))
        sform = QFormLayout()
        sform.setSpacing(6)
        self.fur = QCheckBox("Pelaje")
        self.fur_pattern = QComboBox()
        for key in ("plain", "spots", "stripes", "belly", "mask"):
            self.fur_pattern.addItem(key, key)
        sform.addRow(self.fur, self.fur_pattern)
        self.scales = QCheckBox("Escamas")
        self.scale_pattern = QComboBox()
        for key in ("plain", "belly", "plates", "dots"):
            self.scale_pattern.addItem(key, key)
        sform.addRow(self.scales, self.scale_pattern)
        self.clothing = QComboBox()
        for key in (
            "none",
            "tunic",
            "armor",
            "leather",
            "robe",
            "uniform",
            "tribal",
            "knight",
        ):
            self.clothing.addItem(key, key)
        sform.addRow("Ropa", self.clothing)
        self.helmet = QCheckBox("Casco")
        self.cape = QCheckBox("Capa")
        sform.addRow(self.helmet, self.cape)
        skin_l.addLayout(sform)

        skin_l.addWidget(faint("Accesorios"))
        acc_row = QHBoxLayout()
        acc_row.setSpacing(6)
        self.accessory_boxes: dict[str, QCheckBox] = {}
        for key, label in ACCESSORIES:
            box = QCheckBox(label)
            self.accessory_boxes[key] = box
            acc_row.addWidget(box)
        acc_row.addStretch(1)
        skin_l.addLayout(acc_row)
        layout.addWidget(skin_card)

        # -- extremidades y salida ------------------------------------
        limbs_card, limbs_l = card(padding=14, spacing=8)
        limbs_l.addWidget(h3("Extremidades y salida"))
        lform = QFormLayout()
        lform.setSpacing(6)
        self.legs = QSpinBox()
        self.legs.setRange(0, 8)
        lform.addRow("Piernas", self.legs)
        self.arms = QSpinBox()
        self.arms.setRange(0, 6)
        lform.addRow("Brazos", self.arms)
        self.wings = QSpinBox()
        self.wings.setRange(0, 4)
        lform.addRow("Alas", self.wings)
        self.tail = QSpinBox()
        self.tail.setRange(0, 12)
        lform.addRow("Cola (segmentos)", self.tail)
        self.resolution = QComboBox()
        for res in (16, 24, 32, 48, 64, 96, 128):
            self.resolution.addItem(f"{res} x {res}", res)
        lform.addRow("Resolucion", self.resolution)
        self.height_px = QSpinBox()
        self.height_px.setRange(8, 512)
        self.height_px.setValue(48)
        lform.addRow("Altura del sprite", self.height_px)
        self.palette = QComboBox()
        self.palette.addItem("automatica", "auto")
        for name in palette_names():
            self.palette.addItem(name, name)
        lform.addRow("Paleta", self.palette)
        self.hue = _slider(0.0, 1.0, 0.01, 0.08)
        lform.addRow("Tono", self.hue)
        limbs_l.addLayout(lform)

        seed_row = QHBoxLayout()
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(1)
        seed_row.addWidget(self.seed, 1)
        seed_row.addWidget(
            button("Aleatoria", kind="Ghost", on_click=self.randomize_seed)
        )
        limbs_l.addLayout(seed_row)
        layout.addWidget(limbs_card)

        # -- descripcion y rasgos -------------------------------------
        desc_card, desc_l = card(padding=14, spacing=8)
        desc_l.addWidget(h3("Descripcion libre"))
        self.description = QPlainTextEdit()
        self.description.setPlaceholderText(
            "Ej.: lobo guardian de un bosque helado, con armadura ligera y mirada tranquila"
        )
        self.description.setMaximumHeight(90)
        desc_l.addWidget(self.description)

        desc_l.addWidget(h3("Caracteristicas originales"))
        trait_row = QHBoxLayout()
        self.trait_edit = QLineEdit()
        self.trait_edit.setPlaceholderText("anade un rasgo unico")
        trait_row.addWidget(self.trait_edit, 1)
        trait_row.addWidget(button("Anadir", kind="Ghost", on_click=self.add_trait))
        desc_l.addLayout(trait_row)
        self.traits = QListWidget()
        self.traits.setMaximumHeight(110)
        desc_l.addWidget(self.traits)
        desc_l.addWidget(
            button("Quitar seleccionado", kind="Ghost", on_click=self.remove_trait)
        )
        layout.addWidget(desc_card)

        layout.addStretch(1)
        scroll.setWidget(body)

        for widget in (
            self.body_type,
            self.perspective,
            self.style,
            self.expression,
            self.head_shape,
            self.ears,
            self.snout,
            self.horns,
            self.eye_style,
            self.mouth_style,
            self.fur_pattern,
            self.scale_pattern,
            self.clothing,
            self.resolution,
            self.palette,
        ):
            widget.currentIndexChanged.connect(self.schedule_preview)
        for box in (self.fur, self.scales, self.helmet, self.cape):
            box.toggled.connect(self.schedule_preview)
        for box in self.accessory_boxes.values():
            box.toggled.connect(self.schedule_preview)
        for spin in (
            self.eye_count,
            self.legs,
            self.arms,
            self.wings,
            self.tail,
            self.height_px,
            self.seed,
        ):
            spin.valueChanged.connect(self.schedule_preview)
        for slider in (
            self.prop_head,
            self.prop_torso,
            self.prop_legs,
            self.prop_arms,
            self.prop_build,
            self.head_size,
            self.hue,
        ):
            slider.valueChanged.connect(self.schedule_preview)
        self._species_changed()
        return scroll

    def _build_preview(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        top = QHBoxLayout()
        top.addWidget(h3("Vista previa"))
        top.addStretch(1)
        top.addWidget(
            button("−", kind="Ghost", on_click=lambda: self.canvas.zoom_out())
        )
        top.addWidget(
            button("Ajustar", kind="Ghost", on_click=lambda: self.canvas.fit())
        )
        top.addWidget(button("+", kind="Ghost", on_click=lambda: self.canvas.zoom_in()))
        layout.addLayout(top)

        self.canvas = PixelCanvas(zoom=8, interactive=False)
        self.canvas.setMinimumSize(300, 380)
        layout.addWidget(self.canvas, 1)

        self.canvas_info = faint("")
        layout.addWidget(self.canvas_info)

        layout.addWidget(separator())
        meta = QHBoxLayout()
        self.source_badge = badge("manual")
        self.species_badge = badge("")
        meta.addWidget(self.source_badge)
        meta.addWidget(self.species_badge)
        meta.addStretch(1)
        layout.addLayout(meta)
        return frame

    def _build_info(self) -> QWidget:
        frame, layout = card(padding=14, spacing=8)
        layout.addWidget(h3("Ficha tecnica"))
        self.ficha = QPlainTextEdit()
        self.ficha.setReadOnly(True)
        self.ficha.setObjectName("Mono")
        layout.addWidget(self.ficha, 1)

        layout.addWidget(separator())
        layout.addWidget(h3("Evaluacion"))
        self.qa_text = QPlainTextEdit()
        self.qa_text.setReadOnly(True)
        self.qa_text.setMaximumHeight(160)
        self.qa_text.setObjectName("Mono")
        layout.addWidget(self.qa_text)
        self.qa_score = muted("sin evaluar")
        layout.addWidget(self.qa_score)
        return frame

    # ------------------------------------------------------------------
    # Formulario <-> especificacion
    # ------------------------------------------------------------------
    def _species_changed(self) -> None:
        spec_id = self.species.currentData()
        if not spec_id:
            return
        profile = get_species(str(spec_id))
        self.family_hint.setText(
            f"{FAMILY_LABEL.get(profile.family, profile.family)} · arquetipo {profile.archetype} · "
            f"apoyos {profile.supports} · locomocion {', '.join(profile.locomotion)}"
        )
        if self._loading:
            return
        legs = max(0, profile.leg_pairs * 2)
        arms = max(0, profile.arm_pairs * 2)
        self.legs.setValue(legs)
        self.arms.setValue(arms)
        self.wings.setValue(profile.wings)
        self.tail.setValue(profile.tail_segments)
        self.ears.setCurrentIndex(max(0, self.ears.findData(profile.ears)))
        self.head_shape.setCurrentIndex(
            max(0, self.head_shape.findData(profile.head_shape))
        )
        self.head_size.setValue(profile.head / 0.13 if profile.head else 1.0)
        self.schedule_preview()

    def _set_combo(self, combo: QComboBox, value) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _spec(self) -> CharacterSpec:
        acc = [key for key, box in self.accessory_boxes.items() if box.isChecked()]
        traits = [self.traits.item(i).text() for i in range(self.traits.count())]
        return CharacterSpec(
            species_id=str(self.species.currentData() or "human"),
            body_type=str(self.body_type.currentData() or "balanced"),
            style=str(self.style.currentData() or "pixel"),
            perspective=str(self.perspective.currentData() or "three_quarter"),
            expression=str(self.expression.currentData() or "neutral"),
            description=self.description.toPlainText().strip(),
            palette_name=str(self.palette.currentData() or "auto"),
            hue=float(self.hue.value()),
            prop_head=float(self.prop_head.value()),
            prop_torso=float(self.prop_torso.value()),
            prop_legs=float(self.prop_legs.value()),
            prop_arms=float(self.prop_arms.value()),
            prop_build=float(self.prop_build.value()),
            muscle=0.5,
            head_shape=str(self.head_shape.currentData() or "round"),
            head_size=float(self.head_size.value()),
            ears=str(self.ears.currentData() or "none"),
            snout=str(self.snout.currentData() or "none"),
            horns=str(self.horns.currentData() or "none"),
            eye_count=int(self.eye_count.value()),
            eye_style=str(self.eye_style.currentData() or "round"),
            mouth_style=str(self.mouth_style.currentData() or "line"),
            fur=self.fur.isChecked(),
            fur_pattern=str(self.fur_pattern.currentData() or "plain"),
            scales=self.scales.isChecked(),
            scale_pattern=str(self.scale_pattern.currentData() or "plain"),
            clothing=str(self.clothing.currentData() or "none"),
            helmet=self.helmet.isChecked(),
            cape=self.cape.isChecked(),
            accessories=acc,
            traits=traits,
            legs=int(self.legs.value()),
            arms=int(self.arms.value()),
            wings=int(self.wings.value()),
            tail=int(self.tail.value()),
            height_px=int(self.height_px.value()),
            resolution=int(self.resolution.currentData() or 64),
            seed=int(self.seed.value()),
        )

    def _apply(self, spec: CharacterSpec) -> None:
        self._loading = True
        try:
            self.name_edit.setText(self.state.character.name)
            self._set_combo(self.species, spec.species_id)
            self._set_combo(self.body_type, spec.body_type)
            self._set_combo(self.perspective, spec.perspective)
            self._set_combo(self.style, spec.style)
            self._set_combo(self.expression, spec.expression)
            self._set_combo(self.head_shape, spec.head_shape)
            self._set_combo(self.ears, spec.ears)
            self._set_combo(self.snout, spec.snout)
            self._set_combo(self.horns, spec.horns)
            self._set_combo(self.eye_style, spec.eye_style)
            self._set_combo(self.mouth_style, spec.mouth_style)
            self._set_combo(self.fur_pattern, spec.fur_pattern)
            self._set_combo(self.scale_pattern, spec.scale_pattern)
            self._set_combo(self.clothing, spec.clothing)
            self._set_combo(self.palette, spec.palette_name)
            idx = self.resolution.findData(spec.resolution)
            if idx >= 0:
                self.resolution.setCurrentIndex(idx)
            self.prop_head.setValue(spec.prop_head)
            self.prop_torso.setValue(spec.prop_torso)
            self.prop_legs.setValue(spec.prop_legs)
            self.prop_arms.setValue(spec.prop_arms)
            self.prop_build.setValue(spec.prop_build)
            self.head_size.setValue(spec.head_size)
            self.eye_count.setValue(spec.eye_count)
            self.fur.setChecked(spec.fur)
            self.scales.setChecked(spec.scales)
            self.helmet.setChecked(spec.helmet)
            self.cape.setChecked(spec.cape)
            for key, box in self.accessory_boxes.items():
                box.setChecked(key in spec.accessories)
            self.legs.setValue(spec.legs)
            self.arms.setValue(spec.arms)
            self.wings.setValue(spec.wings)
            self.tail.setValue(spec.tail)
            self.height_px.setValue(spec.height_px)
            self.hue.setValue(spec.hue)
            self.seed.setValue(spec.seed)
            self.description.setPlainText(spec.description)
            self.traits.clear()
            for trait in spec.traits:
                self.traits.addItem(trait)
            profile = get_species(spec.species_id)
            self.family_hint.setText(
                f"{FAMILY_LABEL.get(profile.family, profile.family)} · arquetipo "
                f"{profile.archetype} · apoyos {profile.supports}"
            )
        finally:
            self._loading = False

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------
    def schedule_preview(self, *_) -> None:
        if self._loading:
            return
        self._timer.start()

    def preview(self) -> None:
        if self._loading:
            return
        spec = self._spec()
        self._from_form = True
        try:
            self.state.character.name = self.name_edit.text().strip() or "Sin nombre"
            self.state.render_character(spec)
            self.state.character.source = "manual"
        finally:
            self._from_form = False
        self.status.setText("sprite generado")

    def on_character_changed(self) -> None:
        if not self._from_form:
            self.name_edit.blockSignals(True)
            self._apply(self.state.character.spec)
            self.name_edit.blockSignals(False)
        image = self.state.character_image()
        self.canvas.set_image(image)
        if image is not None:
            h, w = image.shape[:2]
            self.canvas_info.setText(f"{w}x{h} px · zoom {self.canvas.zoom}x")
        self.refresh_view()
        self.ficha.setPlainText(self.state.character.spec.ficha())
        self.source_badge.setText(self.state.character.source)
        profile = get_species(self.state.character.spec.species_id)
        self.species_badge.setText(profile.name)

    def refresh_view(self) -> None:
        image = self.state.character_image()
        self.canvas.set_image(image)
        if image is not None and self.canvas.zoom <= 1:
            self.canvas.fit()

    def randomize_seed(self) -> None:
        self.seed.setValue(random.randint(0, 999999))
        self.preview()

    def add_trait(self) -> None:
        text = self.trait_edit.text().strip()
        if not text:
            return
        if not self.traits.findItems(text, Qt.MatchExactly):
            self.traits.addItem(text)
        self.trait_edit.clear()
        self.schedule_preview()

    def remove_trait(self) -> None:
        for item in self.traits.selectedItems():
            self.traits.takeItem(self.traits.row(item))
        self.schedule_preview()

    def generate_with_ai(self) -> None:
        description = self.description.toPlainText().strip()
        if not description:
            QMessageBox.information(
                self,
                "Descripcion vacia",
                "Escribe una descripcion para que la IA pueda proponer la ficha.",
            )
            return
        self.status.setText("consultando al modelo principal...")
        ok = self.state.generate_character_with_ai(
            description,
            species_id=str(self.species.currentData() or "human"),
            body_type=str(self.body_type.currentData() or "balanced"),
            style=str(self.style.currentData() or "pixel"),
            perspective=str(self.perspective.currentData() or "three_quarter"),
            resolution=int(self.resolution.currentData() or 64),
            height_px=int(self.height_px.value()),
            seed=int(self.seed.value()),
            on_done=lambda result: self.status.setText(
                "especificacion generada por IA y dibujada por el motor"
            ),
        )
        if not ok:
            self.status.setText("la IA no esta disponible")

    def evaluate(self) -> None:
        spec = self._spec()
        self.qa_btn.setEnabled(False)
        self.qa_text.setPlainText("evaluando en segundo plano...")
        use_vision = (
            bool(self.state.vision_model) and self.state.settings.vision_enabled
        )

        def work(report):
            from ...qa.pipeline import evaluate_character

            return evaluate_character(
                spec,
                client=self.state.client if use_vision else None,
                vision_model=self.state.vision_model if use_vision else "",
                max_cycles=self.state.settings.max_correction_cycles,
                strictness=self.state.settings.anatomy_strictness,
                progress=report,
            )

        run_async(
            self,
            work,
            on_done=self._evaluation_done,
            on_error=self._evaluation_failed,
            on_progress=lambda msg: self.status.setText(msg),
        )

    def _evaluation_done(self, report) -> None:
        self.qa_btn.setEnabled(True)
        self.qa_text.setPlainText(report.summary())
        self.qa_score.setText(f"puntuacion {report.score}/100 · {report.verdict}")
        self.status.setText("evaluacion completada")
        data = report.as_dict()
        self.state.last_evaluation = data
        self.state.library.save_evaluation("character", data)

    def _evaluation_failed(self, message: str) -> None:
        self.qa_btn.setEnabled(True)
        self.qa_text.setPlainText(f"error: {message}")
        self.status.setText("la evaluacion fallo")

    def save(self) -> None:
        if self.state.character.document is None:
            return
        self.state.character.name = self.name_edit.text().strip() or "Sin nombre"
        cid = self.state.save_character(note="guardado manual")
        if cid:
            self.status.setText(f"guardado con id {cid}")

    def export_png(self) -> None:
        image = self.state.character_image()
        if image is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar PNG", f"{self.state.character.name}.png", "PNG (*.png)"
        )
        if not path:
            return
        save_png(image, path)
        self.status.setText(f"exportado: {path}")


def _slider(
    minimum: float, maximum: float, step: float, value: float
) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(2)
    spin.setValue(value)
    return spin
