"""Compatibility for earlier Viewer v1 builds without public scene operations."""


def watch(viewer, *keys):
    # The lifecycle controller also unregisters callbacks on application restart.
    lifecycle = viewer.lifecycle
    callback = getattr(lifecycle, "watch_state", None) or lifecycle._watch_state
    return callback(*keys)


def adopt(viewer, reader):
    callback = getattr(viewer.files, "adopt_reader", None) or viewer.files._adopt_reader
    callback(reader)


def refresh(plotter):
    from vibeviewer.app import helpers

    update = getattr(helpers, "push_view", None) or helpers._push_view
    plotter.render()
    update(plotter)


def surface_name(suffix):
    return "traj_volume_wf_" + suffix


def clear_surfaces(plotter, *, bloch=False):
    from vibeviewer.app import helpers

    # Keep outline actors in sync with their parent surfaces.
    remove = getattr(helpers, "remove_actors_by_prefix", None) or helpers._remove_actors_by_prefix
    prefix = surface_name("")
    if bloch:
        prefix = getattr(helpers, "BLOCH_PREFIX", None) or helpers._Actors.BLOCH
    remove(plotter, prefix)
