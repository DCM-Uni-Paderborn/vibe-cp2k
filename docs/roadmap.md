# Roadmap

## Available in {{ release }}

The plugin generates inputs from current structures, launches calculations
and imports results into compatible desktop applications. The
[response interfaces](response.md) are selected per executable. Users can
keep the older response build while testing the new CP2K keywords.

## Upstream work

The [native QVF writer](https://github.com/cp2k/cp2k/pull/7535) and the
three response proposals are tracked in CP2K. Support in a particular
installation depends on the executable used for the job. Inspect its
capabilities before selecting these features.

Integrated menus, job submission and field layers depend on the public
interfaces of the installed Sketcher and Viewer versions. The workbench
launchers remain available while those interfaces evolve.

## Scientific scope

Extensions under consideration include more general reference states,
periodic gradients and larger distributed response calculations.
The current analytical examples cover specific molecular references and
projected embedding. Validate new systems against independent calculations.
