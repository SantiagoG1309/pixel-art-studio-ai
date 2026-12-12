"""Paginas de la interfaz.

Cada modulo es independiente: recibe el ``AppState`` compartido y se suscribe a
sus senales. ``main_window`` las importa de forma perezosa para que un fallo en
una pagina no tumbe el resto de la aplicacion.
"""

from __future__ import annotations

__all__ = [
    "HomePage",
    "DesignerPage",
    "AnimationPage",
    "EditorPage",
    "SheetPlayerPage",
    "ComparatorPage",
    "LibraryPage",
    "ProjectsPage",
    "SettingsPage",
]


def _lazy(module: str, name: str):
    def loader(*args, **kwargs):
        import importlib

        mod = importlib.import_module(f".{module}", __name__)
        return getattr(mod, name)(*args, **kwargs)

    return loader


# Mapas de carga diferida: evitan importar Qt entero al arrancar y permiten que
# la ventana principal capture el error de una pagina concreta.
PAGES = {
    "home": ("home", "HomePage"),
    "designer": ("designer", "DesignerPage"),
    "animation": ("animation", "AnimationPage"),
    "editor": ("editor", "EditorPage"),
    "sheet": ("sheet_player", "SheetPlayerPage"),
    "comparator": ("comparator", "ComparatorPage"),
    "library": ("library", "LibraryPage"),
    "projects": ("projects", "ProjectsPage"),
    "settings": ("settings", "SettingsPage"),
}


def load_page(key: str, state, navigate):
    """Instancia una pagina por clave; devuelve ``None`` si falla el import."""
    import importlib

    module_name, class_name = PAGES[key]
    module = importlib.import_module(f".{module_name}", __name__)
    cls = getattr(module, class_name)
    page = cls(state, navigate) if _takes_navigate(cls) else cls(state)
    return page


def _takes_navigate(cls) -> bool:
    import inspect

    try:
        params = list(inspect.signature(cls.__init__).parameters)
    except (TypeError, ValueError):
        return False
    return "navigate" in params
