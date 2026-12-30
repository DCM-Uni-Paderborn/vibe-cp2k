# Vibyverse Sphinx theme

The canonical theme lives in `vibyverse/vibyverse:shared/vibyverse_sphinx_theme`.
Each product commits a complete copy under `docs/_ext/vibyverse_sphinx_theme`,
alongside the existing `vibyverse_navigation` bundle. Builds use those local
copies and never fetch a theme at build time or call a navigation service.

The theme inherits Furo, retaining its search, navigation, keyboard controls
and syntax highlighting. Its shared header offers Light/Dark, following the
browser preference until a visitor chooses. It uses Furo's existing `theme`
storage key across website/manual pages; the original three-state buttons are
hidden once the shared control is ready. Blocked storage still permits switching.
It uses the Vibyverse design
artifacts for palette, Manrope typography, spacing, radii and product icons.
The shared navigation bundle supplies the licensed Manrope font. Its font
license must accompany every copy. Furo is a build dependency, not copied code.
New theme code is MPL-2.0; existing design assets retain their ownership/notices.

## Configure a manual

Install the project's existing Sphinx/Furo documentation dependencies, add
`docs/_ext` to `sys.path`, and configure:

```python
extensions.append("vibyverse_sphinx_theme")
html_theme = "vibyverse"
vibyverse_product = "vibe-viewer"
```

Accepted products are `vibe-qc`, `vibe-viewer`, `vibe-sketcher`,
`vibe-scheduler`, `qvf` and `vibe-cp2k`. vibe-cp2k has no colour or icon in the
brand system, so its manual uses the text colour and the Vibyverse logo.
Keep the navigation extension's existing `base.html`
integration: the child theme deliberately defines no `base.html`, preserving
product Open Graph/Twitter blocks and the single global header. An already
listed `vibyverse_navigation` extension is harmless; Sphinx loads it once.
Do not put `furo` in `extensions`: inheritance loads it for HTML builds.

The shared theme supersedes `vibyverse/brand.css` when loading styles, while
retaining `custom.css` for product figures and special documentation content.
The QC-hosted `qvf`/`qvf/**` pages receive QVF colours and identity, including
the mobile home link and browser title, without
changing their URLs, schemas, inventories or deployment routing.

## Update and pin copies

Change the canonical theme in the website repository. If the design artifacts
change, run `python3 scripts/sync_sphinx_theme.py --refresh-design`, inspect the
result and increment `VERSION` for a new theme release. Validate with a strict
Sphinx build and browser checks before committing the canonical change.

From a committed website checkout:

```sh
python3 scripts/sync_sphinx_theme.py --check-design
python3 scripts/sync_sphinx_theme.py --docs /path/to/product/docs
python3 scripts/sync_sphinx_theme.py --docs /path/to/product/docs --check
```

Commit both bundles, `docs/_ext/vibyverse_theme.lock.json` and any required
`conf.py` change in each product. The lock records the canonical commit,
theme version and SHA256 of every bundled file. The sync command refuses
unrecorded edits, so a consumer-specific change must be reconciled with the
canonical source rather than silently overwritten. This command does not
fetch, commit, push, build or deploy anything.

Keep captures, API inventories, scientific tables/math, nested pages, search,
anchors, custom metadata and mobile/dark/print rendering in the acceptance
sample. Test parent-theme upgrades against the same sample. The initial theme
was checked with Sphinx 9.1 and Furo 2025.12.19. Deploy each manual through its
existing documentation pipeline; a theme update does not require a software
release or a change to public-mirror settings.
