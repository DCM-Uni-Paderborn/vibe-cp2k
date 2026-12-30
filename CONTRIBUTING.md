# Contributing to vibe-cp2k

Development takes place on [GitLab](https://gitlab.peintinger.com/vibyverse/vibe-cp2k).
Describe the affected workflow, the expected result and the tests you ran.
Use small, shareable fixtures. Keep personal paths, credentials and private
calculation data out of patches and logs.

Install the development tools with `python -m pip install -e '.[dev,docs]'`.
From the repository root, run the checks relevant to the change.

```sh
ruff format vibe_cp2k integration tests
ruff check vibe_cp2k integration tests
python -m unittest discover -s tests
SPHINX_STRICT=1 ./scripts/build_site.sh
```

See [TESTING.md](TESTING.md) for installed-wheel checks and tests requiring
CP2K, optional solvers or desktop packages. Keep the shared theme and menu
in `docs/_ext/` unchanged. Add user-visible changes as one paragraph per
file in `changelog.d/`, for example `57-cell-labels.fixed.md`. Choose
`added`, `changed`, `deprecated`, `removed`, `fixed` or `security`.
At release time move the entries into [CHANGELOG.md](CHANGELOG.md).

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing and attribution.
