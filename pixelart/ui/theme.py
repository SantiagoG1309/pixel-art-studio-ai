"""Tema oscuro del estudio: colores, tipografia y hoja de estilo Qt.

Un unico sitio define la identidad visual. Los widgets no escriben colores a
mano: piden ``theme.color(...)`` o usan las clases de la hoja de estilo.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase

COLORS = {
    "bg": "#12141a",
    "bg_alt": "#161922",
    "panel": "#1b1f29",
    "panel_alt": "#212635",
    "panel_hi": "#2a3042",
    "border": "#2e3448",
    "border_hi": "#3b4360",
    "text": "#e7eaf3",
    "text_dim": "#9aa3b8",
    "text_faint": "#6b7386",
    "accent": "#7c5cff",
    "accent_hi": "#9b82ff",
    "accent_soft": "#2b2450",
    "ok": "#3ddc97",
    "warn": "#ffc861",
    "error": "#ff6b81",
    "info": "#57c8ff",
    "canvas_bg": "#0d0f14",
    "grid": "#39405a",
    "selection": "#7c5cff",
    "checker_a": "#1a1d26",
    "checker_b": "#222732",
}

FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Cascadia Mono"


def color(name: str) -> QColor:
    return QColor(COLORS.get(name, "#ff00ff"))


def stylesheet() -> str:
    c = COLORS
    return f"""
* {{
    outline: none;
}}
QWidget {{
    background-color: {c["bg"]};
    color: {c["text"]};
    font-family: "{FONT_FAMILY}", "Inter", sans-serif;
    font-size: 13px;
}}
QMainWindow, QDialog {{
    background-color: {c["bg"]};
}}
QToolTip {{
    background-color: {c["panel_hi"]};
    color: {c["text"]};
    border: 1px solid {c["border_hi"]};
    padding: 6px 8px;
    border-radius: 6px;
}}

/* ---- barra lateral ---- */
QFrame#Sidebar {{
    background-color: {c["bg_alt"]};
    border-right: 1px solid {c["border"]};
}}
QLabel#BrandTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {c["text"]};
}}
QLabel#BrandSub {{
    font-size: 10px;
    color: {c["text_faint"]};
    letter-spacing: 1px;
}}
QFrame#SidebarFooter {{
    background-color: {c["panel"]};
    border: 1px solid {c["border"]};
    border-radius: 8px;
}}
QPushButton#NavButton {{
    text-align: left;
    padding: 9px 12px;
    border: none;
    border-radius: 8px;
    background: transparent;
    color: {c["text_dim"]};
    font-size: 13px;
}}
QPushButton#NavButton:hover {{
    background-color: {c["panel"]};
    color: {c["text"]};
}}
QPushButton#NavButton:checked {{
    background-color: {c["accent_soft"]};
    color: {c["text"]};
    font-weight: 600;
}}
QPushButton#NavButton:checked:hover {{
    background-color: {c["accent_soft"]};
}}

/* ---- paneles ---- */
QFrame#Panel, QFrame#Card {{
    background-color: {c["panel"]};
    border: 1px solid {c["border"]};
    border-radius: 10px;
}}
QFrame#CardSoft {{
    background-color: {c["panel_alt"]};
    border: 1px solid {c["border"]};
    border-radius: 10px;
}}
QFrame#Separator {{
    background-color: {c["border"]};
    max-height: 1px;
    border: none;
}}
QLabel#H1 {{ font-size: 22px; font-weight: 700; }}
QLabel#H2 {{ font-size: 16px; font-weight: 600; }}
QLabel#H3 {{ font-size: 13px; font-weight: 600; color: {c["text"]}; }}
QLabel#Muted {{ color: {c["text_dim"]}; }}
QLabel#Faint {{ color: {c["text_faint"]}; font-size: 11px; }}
QLabel#Badge {{
    background-color: {c["accent_soft"]};
    color: {c["accent_hi"]};
    border-radius: 7px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#Mono {{
    font-family: "{MONO_FAMILY}", monospace;
    color: {c["text_dim"]};
    font-size: 12px;
}}

/* ---- botones ---- */
QPushButton {{
    background-color: {c["panel_alt"]};
    color: {c["text"]};
    border: 1px solid {c["border"]};
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
}}
QPushButton:hover {{
    background-color: {c["panel_hi"]};
    border-color: {c["border_hi"]};
}}
QPushButton:pressed {{
    background-color: {c["accent_soft"]};
}}
QPushButton:disabled {{
    color: {c["text_faint"]};
    background-color: {c["bg_alt"]};
    border-color: {c["border"]};
}}
QPushButton#Primary {{
    background-color: {c["accent"]};
    border: 1px solid {c["accent"]};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#Primary:hover {{ background-color: {c["accent_hi"]}; }}
QPushButton#Primary:disabled {{
    background-color: {c["accent_soft"]};
    border-color: {c["accent_soft"]};
    color: {c["text_faint"]};
}}
QPushButton#Danger {{
    background-color: transparent;
    border: 1px solid {c["error"]};
    color: {c["error"]};
}}
QPushButton#Danger:hover {{ background-color: rgba(255,107,129,0.12); }}
QPushButton#Ghost {{
    background: transparent;
    border: 1px solid {c["border"]};
    color: {c["text_dim"]};
}}
QPushButton#Ghost:hover {{ color: {c["text"]}; border-color: {c["border_hi"]}; }}
QPushButton#Tool {{
    padding: 6px;
    min-width: 30px;
    min-height: 28px;
    font-size: 12px;
}}
QPushButton#Tool:checked {{
    background-color: {c["accent_soft"]};
    border-color: {c["accent"]};
    color: {c["accent_hi"]};
}}

/* ---- miniaturas y opciones ---- */
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px;
    color: {c["text_faint"]};
    font-size: 10px;
}}
QToolButton:hover {{
    background-color: {c["panel_alt"]};
    border-color: {c["border"]};
    color: {c["text_dim"]};
}}
QToolButton:checked {{
    background-color: {c["accent_soft"]};
    border-color: {c["accent"]};
    color: {c["accent_hi"]};
}}
QRadioButton {{
    spacing: 8px;
    padding: 4px 2px;
    color: {c["text_dim"]};
}}
QRadioButton:hover {{ color: {c["text"]}; }}
QRadioButton::indicator {{
    width: 14px; height: 14px; border-radius: 7px;
    border: 1px solid {c["border_hi"]};
    background: {c["bg_alt"]};
}}
QRadioButton::indicator:checked {{
    border: 4px solid {c["accent"]};
    background: {c["text"]};
}}

/* ---- inputs ---- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background-color: {c["bg_alt"]};
    border: 1px solid {c["border"]};
    border-radius: 7px;
    padding: 6px 8px;
    color: {c["text"]};
    selection-background-color: {c["accent"]};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {c["accent"]};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background-color: {c["panel_alt"]};
    border: 1px solid {c["border_hi"]};
    selection-background-color: {c["accent_soft"]};
    selection-color: {c["text"]};
    outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button {{
    width: 16px;
    background: {c["panel_hi"]};
    border: none;
}}
QCheckBox {{ spacing: 8px; color: {c["text_dim"]}; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid {c["border_hi"]};
    background: {c["bg_alt"]};
}}
QCheckBox::indicator:checked {{
    background: {c["accent"]};
    border-color: {c["accent"]};
}}
QSlider::groove:horizontal {{
    height: 4px; background: {c["border"]}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {c["accent"]}; width: 12px; margin: -5px 0; border-radius: 6px;
}}
QSlider::sub-page:horizontal {{ background: {c["accent"]}; border-radius: 2px; }}

/* ---- listas y tablas ---- */
QListWidget, QTreeWidget, QTableWidget {{
    background-color: {c["bg_alt"]};
    border: 1px solid {c["border"]};
    border-radius: 8px;
    padding: 4px;
}}
QListWidget::item {{ padding: 5px 6px; border-radius: 6px; }}
QListWidget::item:selected {{
    background-color: {c["accent_soft"]};
    color: {c["text"]};
}}
QListWidget::item:hover {{ background-color: {c["panel_alt"]}; }}
QHeaderView::section {{
    background-color: {c["panel_alt"]};
    color: {c["text_dim"]};
    border: none;
    padding: 6px;
    font-size: 11px;
}}
QTreeWidget::item:selected, QTableWidget::item:selected {{
    background-color: {c["accent_soft"]};
}}

/* ---- pestañas ---- */
QTabWidget::pane {{
    border: 1px solid {c["border"]};
    border-radius: 8px;
    background: {c["panel"]};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {c["text_dim"]};
    padding: 7px 14px;
    border: none;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    color: {c["text"]};
    border-bottom: 2px solid {c["accent"]};
}}
QTabBar::tab:hover {{ color: {c["text"]}; }}

/* ---- barras ---- */
QScrollBar:vertical {{
    background: transparent; width: 10px; margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {c["border_hi"]}; border-radius: 5px; min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {c["accent"]}; }}
QScrollBar:horizontal {{
    background: transparent; height: 10px; margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {c["border_hi"]}; border-radius: 5px; min-width: 30px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QProgressBar {{
    background-color: {c["bg_alt"]};
    border: 1px solid {c["border"]};
    border-radius: 5px;
    height: 8px;
    text-align: center;
    font-size: 9px;
    color: transparent;
}}
QProgressBar::chunk {{
    background-color: {c["accent"]};
    border-radius: 4px;
}}
QSplitter::handle {{ background: {c["border"]}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QMenu {{
    background-color: {c["panel_alt"]};
    border: 1px solid {c["border_hi"]};
    border-radius: 8px;
    padding: 5px;
}}
QMenu::item {{ padding: 6px 20px; border-radius: 5px; }}
QMenu::item:selected {{ background-color: {c["accent_soft"]}; }}
QGroupBox {{
    border: 1px solid {c["border"]};
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 10px;
    color: {c["text_dim"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
"""


def base_font() -> QFont:
    families = set(QFontDatabase.families())
    for name in (FONT_FAMILY, "Inter", "Segoe UI Variable", "Arial"):
        if name in families:
            return QFont(name, 10)
    return QFont()
