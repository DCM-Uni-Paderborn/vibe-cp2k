"""Use each public Viewer hook as soon as the installed host supplies it."""

from importlib import import_module

from . import _legacy_viewer as legacy

HOOKS = ("watch_state", "adopt_reader", "refresh_view", "clear_field_surfaces")


def plugins():
    try:
        return import_module("vibeviewer.engine_plugins")
    except ModuleNotFoundError as exc:
        if exc.name not in ("vibeviewer", "vibeviewer.engine_plugins"):
            raise
        return None


def public_hooks(api):
    return {name: callable(getattr(api, name, None)) for name in HOOKS}


def hook(name, fallback):
    operation = getattr(plugins(), name, None)
    return operation if callable(operation) else fallback


def watch(viewer, *keys):
    return hook("watch_state", legacy.watch)(viewer, *keys)


def adopt(viewer, reader):
    hook("adopt_reader", legacy.adopt)(viewer, reader)


def refresh(plotter):
    hook("refresh_view", legacy.refresh)(plotter)


def surface_name(suffix):
    api = plugins()
    if not callable(getattr(api, "clear_field_surfaces", None)):
        return legacy.surface_name(suffix)
    return api.fields()["CP2K"].surface_prefix + suffix


def clear_surfaces(plotter, *, bloch=False):
    clear = hook("clear_field_surfaces", None)
    if clear is None:
        legacy.clear_surfaces(plotter, bloch=bloch)
    elif bloch:
        clear(plotter, bloch=True)
    else:
        clear(plotter, provider="CP2K")
