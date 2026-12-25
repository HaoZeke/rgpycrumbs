"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = [
    "sphinx_ookcite",
    "sphinx_click",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "autoapi.extension",
    "sphinxcontrib.mermaid",
    "meerkat.sphinx_site",
]

ookcite_collections = {"eon": "vHUlEf95XzN2"}
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "eon": ("https://eondocs.org", None),
    # Link to other rgpkgs packages
    "pychum": ("https://pychum.rgoswami.me", None),
    "chemparseplot": ("https://chemparseplot.rgoswami.me", None),
}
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
autoapi_dirs = ["../../rgpycrumbs"]

html_theme_options = {
    "og_image_url": "https://rgpycrumbs.rgoswami.me/_images/reaction-web.png"
}

# A name that a module exports again links to the module that defines it.
viewcode_follow_imported_members = False

# Each viewer is a page of its own.
html_extra_path = [
    f"_figures/interactive/{name}.html"
    for name in ("diels-alder", "pentamer", "bicyclobutane", "grignard", "cycloaddition")
]

meerkat_nav_links = [
    {
        "title": "PyPI",
        "url": "https://pypi.org/project/rgpycrumbs/",
        "external": True,
    },
]
