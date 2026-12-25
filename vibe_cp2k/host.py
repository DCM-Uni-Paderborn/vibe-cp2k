"""Public Viewer operations. Never access a private controller on an older host."""

from importlib import import_module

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


def hook(name):
    operation = getattr(plugins(), name, None)
    if operation is None or not callable(operation):
        raise RuntimeError(
            f"Viewer does not provide vibeviewer.engine_plugins.{name}. Update the Viewer or use the standalone CP2K tools."
        )
    return operation


def watch(viewer, *keys):
    return hook("watch_state")(viewer, *keys)


def adopt(viewer, reader):
    hook("adopt_reader")(viewer, reader)


def refresh(plotter):
    hook("refresh_view")(plotter)


def surface_name(suffix):
    return hook("fields")()["CP2K"].surface_prefix + suffix


def clear_surfaces(plotter, *, bloch=False):
    clear = hook("clear_field_surfaces")
    if bloch:
        clear(plotter, bloch=True)
    else:
        clear(plotter, provider="CP2K")
