"""Shared Vibyverse website navigation and its offline Sphinx integration."""
from hashlib import sha256
from html import escape
from pathlib import Path
from string import Template

PACKAGE = Path(__file__).resolve().parent
STATIC = PACKAGE / "static" / "vibyverse-navigation"
VERSION = sha256(b"".join(path.read_bytes() for path in sorted(STATIC.iterdir()) if path.is_file())).hexdigest()[:12]
LINKS = (("/#ecosystem", "The ecosystem"), ("/documentation/", "Documentation"),
         ("/get-started/", "Get started"), ("/research/", "Research"), ("/journal/", "News"),
         ("/sponsors/", "Sponsors"), ("/download/", "Downloads"), ("/support/", "Support"))
PROGRAMS = (("/vibe-qc", "vibe-qc"), ("/vibe-viewer", "vibe-viewer"),
            ("/vibe-sketcher", "vibe-sketcher"), ("/vibe-scheduler", "vibe-scheduler"),
            ("/qvf", "QVF"))
GITHUB_QVF = "https://github.com/vibyverse/qvf/blob/main/"
# One group per product in the Documentation menu: its manual, then the pages a
# reader must reach from every page (tutorials, roadmap, changelog). The website
# and every manual render this one table; a manual never defines its own header.
DOCUMENTATION = (
    ("vibe-qc", "/vibe-qc/docs/", (("Tutorials", "/vibe-qc/docs/tutorial/index.html"),
                                   ("Roadmap", "/vibe-qc/docs/roadmap.html"),
                                   ("Changelog", "/vibe-qc/docs/changelog.html"))),
    ("vibe-viewer", "/vibe-viewer/docs/", (("Tutorials", "/vibe-viewer/docs/tutorials/index.html"),
                                           ("Roadmap", "/vibe-viewer/docs/roadmap.html"),
                                           ("Changelog", "/vibe-viewer/docs/changelog.html"))),
    ("vibe-sketcher", "/vibe-sketcher/docs/", (("Tutorials", "/vibe-sketcher/docs/tutorials.html"),
                                               ("Roadmap", "/vibe-sketcher/docs/roadmap.html"),
                                               ("Changelog", "/vibe-sketcher/docs/changelog.html"))),
    ("vibe-scheduler", "/vibe-scheduler/docs/", (("Tutorials", "/vibe-scheduler/docs/user/tutorials.html"),
                                                 ("Roadmap", "/vibe-scheduler/docs/roadmap.html"),
                                                 ("Changelog", "/vibe-scheduler/docs/changelog.html"))),
    ("QVF", "/qvf/docs/index.html", (("Tutorials", "/vibe-qc/docs/tutorial/qvf_adapt_and_writer.html"),
                                     ("Roadmap", GITHUB_QVF + "ROADMAP.md"),
                                     ("Changelog", GITHUB_QVF + "CHANGELOG.md"))),
)
MANUALS = tuple((manual, name + " manual") for name, manual, _pages in DOCUMENTATION)
# The manual a Sphinx build marks as the current page, by its vibyverse_product.
MANUAL_OF = {"vibe-qc": "/vibe-qc/docs/", "vibe-viewer": "/vibe-viewer/docs/",
             "vibe-sketcher": "/vibe-sketcher/docs/", "vibe-scheduler": "/vibe-scheduler/docs/",
             "qvf": "/qvf/docs/index.html"}
DROPDOWNS = {"/#ecosystem": ("vv-programs", "Programs", PROGRAMS, "Software overview"),
             "/documentation/": ("vv-docs", "Documentation", MANUALS, "All documentation")}


def _href(site_url, route):
    return escape(route if "://" in route else site_url + route, quote=True)


def _documentation_groups(site_url, active):
    """The Documentation menu: per product, its manual and its three standing pages."""
    current = active.rstrip("/")
    groups = []
    for name, manual, pages in DOCUMENTATION:
        mark = ' aria-current="page"' if current == manual.rstrip("/") else ""
        pages_html = "".join(
            f'<a href="{_href(site_url, route)}" aria-label="{escape(name + " " + label.lower(), quote=True)}">'
            + label + (' <span aria-hidden="true">↗</span>' if "://" in route else "") + "</a>"
            for label, route in pages)
        groups.append(f'<div class="vv-doc-group"><a class="vv-doc-manual" href="{_href(site_url, manual)}"{mark}>'
                      f'{name} manual</a><span class="vv-doc-pages">{pages_html}</span></div>')
    return "".join(groups)


def render_theme_head(asset_base):
    """Resolve the saved colour preference before the first paint."""
    url = escape(asset_base.rstrip("/") + "/theme.js?v=" + VERSION, quote=True)
    return f'<script src="{url}"></script>'


def render_header(asset_base, *, site_url="", active="", skip_target="main"):
    """Render the same navigation for site pages and nested/offline manuals."""
    site_url = site_url.rstrip("/")
    links = []
    for path, label in LINKS:
        if path in DROPDOWNS:
            css, summary, entries, overview = DROPDOWNS[path]
            if path == "/documentation/":
                items = _documentation_groups(site_url, active)
            else:
                items = ''.join(
                    f'<a href="{escape(site_url + route, quote=True)}"'
                    + (' aria-current="page"' if active.rstrip('/') == route.rstrip('/') else '')
                    + f'>{name}</a>' for route, name in entries)
            items += (f'<a class="vv-dropdown-overview" href="{escape(site_url + path, quote=True)}"'
                      + (' aria-current="page"' if active == path else '') + f'>{overview}</a>')
            links.append(f'<details class="vv-dropdown {css}"><summary>{summary}</summary>'
                         f'<div class="vv-dropdown-links">{items}</div></details>')
            continue
        current = ' aria-current="page"' if active == path else ""
        links.append(f'<a href="{escape(site_url + path, quote=True)}"{current}>{label}</a>')
    return Template((PACKAGE / "header.html").read_text()).substitute(
        home=escape(site_url + "/", quote=True),
        logo=escape(asset_base.rstrip("/") + "/logo.svg?v=" + VERSION, quote=True),
        links="".join(links), skip=escape(skip_target, quote=True))


def _configure(app, config):
    # A vendored component's README is implementation guidance, not a manual page.
    try:
        relative = PACKAGE.relative_to(Path(app.srcdir))
    except ValueError:
        pass
    else:
        config.exclude_patterns = list(config.exclude_patterns) + [relative.as_posix() + "/**"]
    config.html_static_path = list(config.html_static_path) + [str(PACKAGE / "static")]
    # Product templates can retain metadata and extend our body hook explicitly.
    config.templates_path = list(config.templates_path) + [str(PACKAGE / "templates")]


def _page_context(app, pagename, templatename, context, doctree):
    base = context["pathto"]("_static/vibyverse-navigation", 1)
    context["vibyverse_theme_head"] = render_theme_head(base)
    # The theme sets vibyverse_product; QVF pages hosted in the vibe-qc manual are QVF's.
    product = getattr(app.config, "vibyverse_product", None)
    if product == "vibe-qc" and (pagename == "qvf" or pagename.startswith("qvf/")):
        product = "qvf"
    context["vibyverse_header"] = render_header(base, site_url="https://vibyverse.com",
                                               active=MANUAL_OF.get(product, "/documentation/"),
                                               skip_target="furo-main-content")


def setup(app):
    app.connect("config-inited", _configure)
    app.connect("html-page-context", _page_context)
    app.add_css_file("vibyverse-navigation/navigation.css")
    app.add_css_file("vibyverse-navigation/docs.css")
    app.add_js_file("vibyverse-navigation/navigation.js", defer="defer")
    return {"version": VERSION, "parallel_read_safe": True, "parallel_write_safe": True}
