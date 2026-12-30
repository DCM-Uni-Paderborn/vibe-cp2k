"""Vibyverse's vendored Furo child theme. SPDX-License-Identifier: MPL-2.0"""
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
VERSION = "1.5.0"
PRODUCTS = {
    "vibe-qc": ("vibe-qc", "tool-qc"),
    "vibe-viewer": ("vibe-viewer", "tool-viewer"),
    "vibe-sketcher": ("vibe-sketcher", "tool-sketcher"),
    "vibe-scheduler": ("vibe-scheduler", "tool-scheduler"),
    "qvf": ("QVF", "tool-qvf"),
    # An optional package without a brand colour or icon of its own: the brand
    # system allows five tool colours, so it uses the text colour and the logo.
    "vibe-cp2k": ("vibe-cp2k", "ink"),
}
TOKENS = json.loads((PACKAGE / "tokens.json").read_text())
# Former token names, kept as aliases for documentation CSS written before the rename.
LEGACY_TOKENS = {"tool-sketch": "tool-sketcher", "tool-queue": "tool-scheduler", "tool-view": "tool-viewer"}


def variables(mode, product):
    """Translate Lynn's design tokens into Furo's supported CSS variables."""
    colors = {t["name"]: t["value"][mode] for t in TOKENS["color"]["tokens"]}
    accent = colors[PRODUCTS[product][1]]
    values = {"vv-" + name: value for name, value in colors.items()}
    values.update({"vv-" + old: colors[new] for old, new in LEGACY_TOKENS.items()})
    for section in ("spacing", "radius"):
        values.update({"vv-" + t["name"]: t["value"] for t in TOKENS[section]["tokens"]})
    values.update({
        "vv-accent": accent,
        "font-stack": 'VibyverseNav, Manrope, system-ui, sans-serif',
        "font-stack--headings": 'VibyverseNav, Manrope, system-ui, sans-serif',
        "color-brand-primary": accent,
        "color-brand-content": accent,
        "color-brand-visited": accent,
        "color-foreground-primary": colors["ink"],
        "color-foreground-secondary": colors["ink-muted"],
        "color-foreground-muted": colors["ink-muted"],
        "color-background-primary": colors["surface"],
        "color-background-secondary": colors["surface-mist"],
        "color-background-hover": colors["surface-mist"],
        "color-background-border": colors["line"],
        "color-sidebar-background": colors["surface"],
        "color-sidebar-background-border": colors["line"],
        "color-sidebar-brand-text": colors["ink"],
        "color-sidebar-caption-text": colors["ink-muted"],
        "color-sidebar-link-text": colors["ink-muted"],
        "color-sidebar-link-text--top-level": colors["ink"],
        "color-sidebar-item-background--hover": colors["surface-mist"],
        "color-sidebar-item-expander-background--hover": colors["surface-mist"],
        "color-sidebar-search-background": colors["surface-mist"],
        "color-sidebar-search-background--focus": colors["surface"],
        "color-sidebar-search-border": colors["line"],
        "color-sidebar-search-border--focus": accent,
        "color-sidebar-search-foreground": colors["ink"],
        "color-sidebar-search-icon": colors["ink-muted"],
        "color-toc-background": colors["surface"],
        "color-toc-title-text": colors["ink-muted"],
        "color-toc-item-text": colors["ink-muted"],
        "color-toc-item-text--active": accent,
        "color-header-background": colors["surface"],
        "color-header-border": colors["line"],
        "color-header-text": colors["ink"],
        "color-highlight-on-target": colors["surface-mist"],
        "color-inline-code-background": colors["surface-mist"],
        "color-inline-code-border": colors["line"],
        "color-code-background": colors["surface-mist"],
        "color-code-foreground": colors["ink"],
        "color-api-background": colors["surface-mist"],
        "color-api-background-hover": colors["surface-mist"],
        "color-admonition-background": colors["surface-mist"],
        "color-table-header-background": colors["surface-mist"],
        "color-table-border": colors["line"],
        "color-announcement-background": colors["surface-mist"],
        "color-announcement-text": colors["ink"],
    })
    for kind in ("admonition-todo", "attention", "caution", "danger", "error", "hint",
                 "important", "note", "seealso", "tip", "warning"):
        semantic = colors["tool-scheduler"] if kind in {"attention", "caution", "danger", "error", "warning"} else accent
        values["color-admonition-title--" + kind] = semantic
        values["color-admonition-title-background--" + kind] = colors["surface-mist"]
    return values


def _configure(app, config):
    if config.vibyverse_product not in PRODUCTS:
        from sphinx.errors import ConfigError
        raise ConfigError("Set vibyverse_product to a current Vibyverse product slug")
    try:
        relative = PACKAGE.relative_to(Path(app.srcdir))
    except ValueError:
        pass
    else:
        config.exclude_patterns = list(config.exclude_patterns) + [relative.as_posix() + "/**"]
    # Supersede the earlier per-project palette without removing image styles.
    config.html_css_files = [entry for entry in config.html_css_files
                             if (entry[0] if isinstance(entry, tuple) else entry) != "vibyverse/brand.css"]


def _page_context(app, pagename, templatename, context, doctree):
    product = app.config.vibyverse_product
    # The QC publisher also hosts its QVF wrapper and the pinned nested pages.
    if product == "vibe-qc" and (pagename == "qvf" or pagename.startswith("qvf/")):
        product = "qvf"
        # Furo also uses these for its mobile home link and browser title.
        context.update(docstitle="QVF documentation", master_doc="qvf/index")
    context.update(vibyverse_product=product, vibyverse_product_name=PRODUCTS[product][0],
                   vibyverse_theme_version=VERSION,
                   vibyverse_release=context.get("release") if product == app.config.vibyverse_product else None)
    for mode in ("light", "dark"):
        key = "theme_" + mode + "_css_variables"
        context[key] = {**(context.get(key) or {}), **variables(mode, product)}
    context["metatags"] = context.get("metatags", "") + f'\n<meta name="vibyverse-theme" content="{VERSION}">'


def setup(app):
    # Furo is loaded by theme inheritance, only for HTML builders.
    app.setup_extension("vibyverse_navigation")
    app.add_html_theme("vibyverse", str(PACKAGE / "theme"))
    app.add_config_value("vibyverse_product", "vibe-qc", "html", types=[str])
    app.connect("config-inited", _configure, priority=700)
    app.connect("html-page-context", _page_context, priority=700)
    app.add_css_file("vibyverse-theme/theme.css", priority=900)
    return {"version": VERSION, "parallel_read_safe": True, "parallel_write_safe": True}
