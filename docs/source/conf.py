import os
import sys

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath("../../rgpycrumbs"))

# -- Project information -----------------------------------------------------
project = "rgpycrumbs"
copyright = "2025, Rohit Goswami"
author = "Rohit Goswami"
html_logo = "../../branding/logo/pycrumbs_notext.svg"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx_ookcite",
    "sphinx_click",  # Generates the CLI reference (Options/Args)
    "sphinxcontrib.programoutput",  # Runs 'uv run ...' for dynamic examples
    # Include autodoc since sphinx-click relies on its mocking machinery.
    "sphinx.ext.autodoc",  # Needed for mocking machinery
    "sphinx.ext.viewcode",  # Adds '[source]' links
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",  # Google and NumPy docstring sections
    "autoapi.extension",
    "sphinxcontrib.autodoc_pydantic",
    "sphinx_sitemap",
    "sphinx_design",  # grids, cards, tabs, dropdowns (Shibuya-friendly)
    "sphinxcontrib.mermaid",  # architecture / data-flow diagrams
]

ookcite_collections = {"eon": "vHUlEf95XzN2"}
ookcite_strict = True
ookcite_timeout = 25.0

templates_path = ["_templates"]
exclude_patterns = ["_static/tutorial/**", "_static/gallery/**"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eon": ("https://eondocs.org", None),
    # Link to other rgpkgs packages
    "pychum": ("https://pychum.rgoswami.me", None),
    "chemparseplot": ("https://chemparseplot.rgoswami.me", None),
}

# -- Mocking Dependencies ----------------------------------------------------
# Necessary for the dispatch architecture.
# Allows Sphinx to pretend these modules exist to read the Click definitions
# without crashing on missing imports.
autodoc_mock_imports = [
    "matplotlib",
    "scipy",
    "cmcrameri",
    "polars",
    "ovito",
    "chemfiles",
    "pyvista",
    "featomic",
    "sklearn",
    "skmatter",
    "pypotlib",
    "pyprotochemgp",
    "h5py",
    "pandas",
    "plotnine",
    "chemparseplot",
    "tomli",
]

# -- Options for HTML output -------------------------------------------------
html_theme = "shibuya"
html_static_path = ["_static"]
html_extra_path = [
    "llms.txt",
    "../../llms-full.txt",
    "robots.txt",
    "_figures/interactive/pentamer.html",
    "_figures/interactive/bicyclobutane.html",
    "_figures/interactive/grignard.html",
    "_figures/interactive/cycloaddition.html",
]
html_css_files = ["figures.css"]
html_js_files = ["reading.js"]  # Antics loads from extra-head.html

html_context = {
    "source_type": "github",
    "source_user": "HaoZeke",
    "source_repo": "rgpycrumbs",
    "source_version": "main",
    "source_docs_path": "/docs/source/",
}

# Mermaid: use default CDN; diagrams authorable via ``.. mermaid::`` (from Org RST export).
mermaid_version = "11.4.0"
mermaid_init_js = "mermaid.initialize({startOnLoad:true, theme:'neutral'});"

html_theme_options = {
    "show_ai_links": False,
    "og_image_url": "https://rgpycrumbs.rgoswami.me/_images/reaction-web.png",
    "github_url": "https://github.com/HaoZeke/rgpycrumbs",
    "accent_color": "teal",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "toctree_collapse": True,
    "toctree_maxdepth": 3,
    "toctree_titles_only": True,
    "nav_links": [
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me",
                    "summary": "Parsing and plotting for computational chemistry",
                    "external": True,
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Long-timescale molecular dynamics engine, primary consumer",
                    "external": True,
                },
                {
                    "title": "pychum",
                    "url": "https://pychum.rgoswami.me",
                    "summary": "Input file generation for ORCA and NWChem",
                    "external": True,
                },
                {
                    "title": "readcon-core",
                    "url": "https://github.com/lode-org/readcon-core",
                    "summary": "CON/convel I/O (Rust core; PyPI: readcon)",
                    "external": True,
                },
            ],
        },
        {
            "title": "PyPI",
            "url": "https://pypi.org/project/rgpycrumbs/",
            "external": True,
        },
    ],
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

# Keep source backlinks attached to the module defining a re-exported object.
viewcode_follow_imported_members = False
autoapi_dirs = ["../../rgpycrumbs"]
html_baseurl = "https://rgpycrumbs.rgoswami.me/"
sitemap_url_scheme = "{link}"
sitemap_locales = [None]
