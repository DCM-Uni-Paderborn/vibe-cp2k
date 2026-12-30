# Shared website navigation

This directory is the source for the Vibyverse header: markup, links, typography,
responsive menu and keyboard behavior. The static website imports `render_header`.
The published Sphinx manuals vendor this directory under
`docs/_ext/vibyverse_navigation` and enable the `vibyverse_navigation` extension.
Copy the complete directory when updating consumers; no runtime download is needed.

Sphinx templates that override `base.html` must render `vibyverse_header | safe`
in their body block after `super()`, preserving their existing metadata blocks.
The extension uses local relative asset URLs on nested pages and offline builds.
Furo-specific layout offsets live in `docs.css`; the core header is theme independent.
The Manrope font retains its included SIL Open Font License.

The Programs disclosure links directly to the four applications and QVF, plus
the software overview. The Documentation disclosure beside it has one row per
product: its manual, then its tutorials, roadmap and changelog, and below the
rows the documentation overview. `DOCUMENTATION` in `__init__.py` is the only
definition of those targets; the website and every manual render it, so a new
standing page is added there and nowhere else. A manual marks its own row as
the current page. Both disclosures work without JavaScript; with
JavaScript, only one is open at a time, Escape closes it and returns focus to
its summary, and clicking outside closes it. On mobile they expand inside the
main Menu. Keep these behaviors when updating
the shared header or copying the bundle into a manual.

GitHub links to the public organization. Get started leads to task-based
installation help. Support leads to all payment platforms, while Sponsors
lists contributors and corporate opportunities. On phones the wordmark stays
visible. Opening Menu focuses Programs. Escape and Shift+Tab on the first
item return to Menu. Test these interactions with the keyboard on a small
viewport as well as running `node --test tests/test_navigation.cjs`.
