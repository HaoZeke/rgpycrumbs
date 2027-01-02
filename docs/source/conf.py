import base64
import hashlib
import html as _html
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote

from docutils import nodes

# -- Path setup --------------------------------------------------------------
sys.path.insert(0, os.path.abspath("../../rgpycrumbs"))

# -- Project information -----------------------------------------------------
project = "rgpycrumbs"
copyright = "2025-2026, Rohit Goswami"
_metadata = json.loads(
    (Path(__file__).resolve().parents[2] / "codemeta.json").read_text(encoding="utf-8")
)
version = release = _metadata["version"]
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
    "404.html",
    "_headers",
    "_routes.json",
    "llms.txt",
    "../../llms-full.txt",
    "robots.txt",
    "_figures/interactive/diels-alder.html",
    "_figures/interactive/pentamer.html",
    "_figures/interactive/bicyclobutane.html",
    "_figures/interactive/grignard.html",
    "_figures/interactive/cycloaddition.html",
]
html_css_files = ["figures.css"]
html_js_files = ["reading.js"]  # Antics loads from extra-head.html

html_context = {
    "software_version": _metadata["version"],
    "software_date": _metadata["datePublished"],
    "source_type": "github",
    "source_user": "HaoZeke",
    "source_repo": "rgpycrumbs",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
    "seo_fallback_description": (
        "A dispatcher-based analytical and computational suite for chemical physics"
    ),
}

# Mermaid: use default CDN; diagrams authorable via ``.. mermaid::`` (from Org RST export).
mermaid_version = "11.4.0"
# The extension imports the module only for its own start line and draws by itself.
mermaid_init_js = (
    'import mermaid from "https://cdn.jsdelivr.net/npm/'
    f'mermaid@{mermaid_version}/dist/mermaid.esm.min.mjs";'
    "mermaid.initialize({startOnLoad:false, theme:'neutral'});"
)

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
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me/software/",
                    "summary": "Software portfolio, adoption stats, and papers",
                    "external": True,
                },
                {
                    "title": "SciMap",
                    "url": "https://scimap.rgoswami.me/",
                    "summary": "Interactive research & software map",
                    "external": True,
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org/",
                    "summary": "Long-timescale atomistic kinetics and saddle searches",
                    "external": True,
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me/",
                    "summary": "Gaussian-process surrogate saddle-point acceleration",
                    "external": True,
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me/",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                    "external": True,
                },
                {
                    "title": "rgconf",
                    "url": "https://rgconf.rgoswami.me/",
                    "summary": "Cap'n Proto configuration schema and deterministic resolver",
                    "external": True,
                },
                {
                    "title": "rgdesc",
                    "url": "https://rgdesc.rgoswami.me/",
                    "summary": "Atomistic structural descriptors (SOAP, ACE, pair, Steinhardt)",
                    "external": True,
                },
                {
                    "title": "rgmin",
                    "url": "https://rgmin.rgoswami.me/",
                    "summary": "Local first-order minimization",
                    "external": True,
                },
                {
                    "title": "rgsaddle",
                    "url": "https://rgsaddle.rgoswami.me/",
                    "summary": "Band, minimum-mode, and IRC saddle sessions",
                    "external": True,
                },
                {
                    "title": "cpmdc",
                    "url": "https://cpmdc.rgoswami.me/",
                    "summary": "Stable C ABI and Cap'n Proto interface for OpenCPMD",
                    "external": True,
                },
                {
                    "title": "rgsafemath",
                    "url": "https://rgsafemath.rgoswami.me/",
                    "summary": "Certified IEEE-754 kernels & Q16.112 Ozaki-II GEMM",
                    "external": True,
                },
                {
                    "title": "d-SEAMS",
                    "url": "https://docs.dseams.info/",
                    "summary": "Deferred structural elucidation for molecular trajectories",
                    "external": True,
                },
                {
                    "title": "chemparseplot",
                    "url": "https://chemparseplot.rgoswami.me/",
                    "summary": "Publication plots for NEB, surfaces, and trajectories",
                    "external": True,
                },
                {
                    "title": "anneal",
                    "url": "https://anneal.rgoswami.me/",
                    "summary": "Simulated annealing, nested sampling & HMC in Rust",
                    "external": True,
                },
                {
                    "title": "rsx-rs",
                    "url": "https://rsx.rgoswami.me/",
                    "summary": "Exact Gram and certified statistical genetics kernels",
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
sitemap_excludes = ["search.html", "genindex.html", "404.html"]


def _seo_clip(text, limit=155):
    """Collapse whitespace and clip to ``limit`` characters."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    room = limit - 3
    trimmed = collapsed[:room].rsplit(" ", 1)[0].rstrip(".,;:")
    if not trimmed:
        trimmed = collapsed[:room].rstrip()
    clipped = trimmed + "..."
    if len(clipped) > limit:
        clipped = collapsed[:room].rstrip() + "..."
    return clipped


def _seo_explicit_description(context):
    meta = context.get("meta") or {}
    for key in ("description", "Description"):
        value = meta.get(key)
        if value:
            return " ".join(str(value).split())
    return ""


def _seo_first_paragraph(doctree):
    if doctree is None:
        return ""

    finder = getattr(doctree, "findall", None)
    paragraphs = finder(nodes.paragraph) if finder else doctree.traverse(nodes.paragraph)
    for node in paragraphs:
        text = node.astext().strip()
        if text:
            return text
    return ""


def _seo_html_page_context(app, pagename, _templatename, context, doctree):
    explicit = _seo_explicit_description(context)
    if explicit:
        description = _seo_clip(explicit)
        meta = context.get("meta")
        if isinstance(meta, dict):
            meta["description"] = description
    else:
        paragraph = _seo_first_paragraph(doctree)
        fallback = context.get("seo_fallback_description") or app.config.project
        description = _seo_clip(paragraph or fallback)
    context["seo_description"] = description
    if pagename == "index":
        context["seo_canonical_url"] = "/"
    else:
        context["seo_canonical_url"] = "/" + pagename + ".html"


def _keep_content_ids(_app, doctree, _docname):
    """Keep permalinks on tables and equations inside Shibuya scroll containers."""
    for box in doctree.findall(nodes.container):
        if len(box) != 1 or not box["ids"]:
            continue
        if not {"table-wrapper", "math-wrapper"}.intersection(box["classes"]):
            continue
        child = box[0]
        if isinstance(child, nodes.table | nodes.math_block):
            box["ids"] = [key for key in box["ids"] if key not in child["ids"]]


def _register_previews(app, env):
    """Keep each preview beside its image, including Sphinx's numbered duplicates."""
    if app.builder.format != "html":
        return
    pin = Path(__file__).resolve().parents[2] / "docs" / "figures.pin"
    rows = pin.read_text(encoding="utf-8").splitlines()[1:]
    pinned = {"_figures/" + row.split()[1] for row in rows if row.strip()}
    for source, (_, name) in env.images.items():
        if source not in pinned or not source.endswith(".png"):
            continue
        for scheme in ("light", "dark"):
            variant = f"{source.removesuffix('.png')}-{scheme}.png"
            if variant in pinned:
                stem = name.removesuffix(".png")
                app.builder.images[variant] = f"{stem}-{scheme}.png"


def _preview_html(app, _page, _template, context, _tree):
    """Preserve the fallback image, its alternative text and the print link."""
    body = context.get("body", "")
    if "_images/" not in body:
        return
    choices = {}
    for source, name in app.builder.images.items():
        if "_figures/" not in source or not source.endswith(("-light.png", "-dark.png")):
            continue
        base, suffix = name.rsplit("-", 1)
        url = context["pathto"](f"{app.builder.imagedir}/{base}.png", resource=True)
        if url in body:
            preview = url.removesuffix(".png") + "-" + suffix
            choices[url] = (suffix.removesuffix(".png"), preview)

    def picture(match):
        url = match.group(1)
        if url not in choices:
            return match[0]
        scheme, variant = choices[url]
        return (
            f'<picture><source data-scheme="{scheme}" '
            f'media="(prefers-color-scheme: {scheme})" srcset="{variant}">'
            f"{match[0]}</picture>"
        )

    body = re.sub(r'<img\b[^>]*?\ssrc="([^"]+)"[^>]*>', picture, body)
    for url, (scheme, variant) in choices.items():
        body = body.replace(
            f'poster="{url}"',
            f'poster="{url}" data-scheme="{scheme}" data-preview="{variant}"',
        )
    context["body"] = body


def _link_org_chapter(app, pagename, _templatename, context, _doctree):
    """Point the edit link at the chapter, omitting generated reference pages."""
    chapter = Path(app.srcdir).parent / "orgmode" / f"{pagename}.org"
    if context.get("page_source_suffix"):
        context["page_source_suffix"] = ".org" if chapter.is_file() else None


def _add_viewer_services(app, exception):
    """Decorate only the published copies of the pinned interactive figures."""
    if exception is not None or app.builder.name != "html":
        return

    def pathto(name, resource=False):
        return name if resource else app.builder.get_target_uri(name)

    context = {"pathto": pathto}
    head = app.builder.templates.render("partials/reader-head.html", context)
    tools = app.builder.templates.render("partials/reader-tools.html", context)
    footer = (
        '<div class="viewer-services" role="group" aria-label="Manual tools">\n'
        f'<a href="{pathto(app.config.root_doc)}">Back to the manual</a>\n'
        f"{tools}\n</div>\n"
    )
    for entry in app.config.html_extra_path:
        source = Path(app.srcdir) / entry
        if source.parent.name != "interactive" or source.suffix != ".html":
            continue
        html = source.read_text(encoding="utf-8")
        if html.count("</head>") != 1 or html.count("</main>") != 1:
            raise ValueError(f"Unexpected figure layout in {source.name}")
        page = html.replace("</head>", head + "\n</head>")
        page = page.replace("</main>", footer + "</main>")
        (Path(app.outdir) / source.name).write_text(page, encoding="utf-8")


def _write_agent_skills(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    out_dir = Path(app.outdir)
    base_url = (getattr(app.config, "html_baseurl", "") or "").rstrip("/")
    skill_slug = "rgpycrumbs"
    skill_desc = (
        "Look up rgpycrumbs CLI reference, dispatcher architecture, "
        "and scientific Python workflow utilities."
    )
    skill_md = "\n".join(
        [
            "---",
            f"name: {skill_slug}",
            f"description: {skill_desc}",
            "version: 1.0.0",
            "---",
            "",
            "# rgpycrumbs Guide",
            "",
            "Use this skill when invoking rgpycrumbs CLI commands, plotting helpers, or computational chemistry utilities.",
            "",
            "## Discovery endpoints",
            "",
            f"- Concise guide: `{base_url}/llms.txt`",
            f"- Full manual: `{base_url}/llms-full.txt`",
            f"- Security contact (RFC 9116): `{base_url}/.well-known/security.txt`",
            f"- XML sitemap: `{base_url}/sitemap.xml`",
            "",
            "## Content negotiation",
            "",
            f"Request public pages on `{base_url}/` with `Accept: text/markdown` to receive Markdown with `x-markdown-tokens`, `Vary: Accept`, `Content-Signal`, and RFC 8288 `Link` headers.",
            "",
        ]
    )
    well_known = out_dir / ".well-known" / "agent-skills"
    skill_dir = well_known / skill_slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(skill_md, encoding="utf-8")
    digest = hashlib.sha256(skill_path.read_bytes()).hexdigest()
    payload = {
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": [
            {
                "name": skill_slug,
                "type": "skill-md",
                "description": skill_desc,
                "url": f"{base_url}/.well-known/agent-skills/{skill_slug}/SKILL.md",
                "digest": f"sha256:{digest}",
            }
        ],
    }
    (well_known / "index.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / ".well-known" / "security.txt").write_text(
        "-----BEGIN PGP SIGNED MESSAGE-----\n"
        "Hash: SHA512\n"
        "\n"
        "Contact: mailto:rgoswami@ieee.org\n"
        "Expires: 2027-12-31T23:59:59Z\n"
        "Encryption: openpgp4fpr:74b1f67d8e43a94a755407689ccce36402cb49a6\n"
        "Preferred-Languages: en\n"
        "Canonical: https://rgpycrumbs.rgoswami.me/.well-known/security.txt\n"
        "\n"
        "-----BEGIN PGP SIGNATURE-----\n"
        "\n"
        "iHUEARYKAB0WIQTLWnIjE7Jxfx+YNxaG0nKo6W94UwUCazcYogAKCRCG0nKo6W94\n"
        "U75YAQDTuNDhDQOy3txm3WWx9qJChv8rMOVfRAKwQpH9tmcVaAD/TOsQ1PidYPn3\n"
        "TIdYVn7nHfRd7GTbsRdrlqrjyc/WwAk=\n"
        "=/e2h\n"
        "-----END PGP SIGNATURE-----\n",
        encoding="utf-8",
    )


_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.IGNORECASE | re.DOTALL)
_SCRIPT_ATTR_RE = re.compile(
    r"""([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?"""
)
_EXECUTABLE_SCRIPT_TYPES = frozenset(
    {
        "",
        "text/javascript",
        "application/javascript",
        "text/ecmascript",
        "application/ecmascript",
        "module",
    }
)
_FINGERPRINTED_ASSET_RE = re.compile(r"\.[0-9a-f]{8,}\.(?:css|js)$", re.IGNORECASE)
_CSP_HEADER_RE = re.compile(
    r"^([ \t]*Content-Security-Policy:[ \t]*)(.+)$", re.IGNORECASE | re.MULTILINE
)


def _parse_script_attrs(attr_text):
    attrs = {}
    for m in _SCRIPT_ATTR_RE.finditer(attr_text):
        key = m.group(1).lower()
        val = (
            m.group(2)
            if m.group(2) is not None
            else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        )
        attrs[key] = _html.unescape(val)
    return attrs


def _harden_scripts_and_headers(app, exception):
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    root = Path(app.outdir).resolve()
    sri_cache = {}
    inline_hashes = set()
    for page in sorted(root.rglob("*.html")):
        rel = page.relative_to(root)
        if rel.parts and rel.parts[0] in ("_static", "_sources"):
            continue
        original = page.read_text(encoding="utf-8")
        page_dir = page.parent.resolve()

        def replace(match, _page_dir=page_dir):
            attrs_text, body = match.group(1), match.group(2)
            attrs = _parse_script_attrs(attrs_text)
            if "src" not in attrs:
                stype = attrs.get("type", "").split(";", 1)[0].strip().lower()
                if stype in _EXECUTABLE_SCRIPT_TYPES and body:
                    digest = base64.b64encode(
                        hashlib.sha256(body.encode("utf-8")).digest()
                    ).decode("ascii")
                    inline_hashes.add(f"'sha256-{digest}'")
                return match.group(0)
            src = attrs.get("src", "").strip()
            if not src or src.startswith(
                ("http://", "https://", "//", "data:", "blob:")
            ):
                return match.group(0)
            clean_src = unquote(src.split("?", 1)[0].split("#", 1)[0])
            if not clean_src:
                return match.group(0)
            target = (
                root / clean_src.lstrip("/")
                if clean_src.startswith("/")
                else _page_dir / clean_src
            )
            try:
                resolved = target.resolve()
            except OSError:
                return match.group(0)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                return match.group(0)
            integrity = sri_cache.get(resolved)
            if integrity is None:
                integrity = "sha384-" + base64.b64encode(
                    hashlib.sha384(resolved.read_bytes()).digest()
                ).decode("ascii")
                sri_cache[resolved] = integrity
            if "integrity" in attrs:
                if attrs["integrity"] == integrity:
                    return match.group(0)
                updated_attrs = re.sub(
                    r"""\bintegrity\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+)""",
                    f'integrity="{integrity}"',
                    attrs_text,
                    count=1,
                    flags=re.IGNORECASE,
                )
                return f"<script{updated_attrs}>{body}</script>"
            return f'<script{attrs_text} integrity="{integrity}">{body}</script>'

        updated = _SCRIPT_TAG_RE.sub(replace, original)
        if updated != original:
            page.write_text(updated, encoding="utf-8")

    headers_path = root / "_headers"
    if not headers_path.is_file():
        return
    sorted_hashes = sorted(inline_hashes)

    def rewrite_policy(match):
        prefix, policy = match.group(1), match.group(2)
        out_directives = []
        for directive in (d.strip() for d in policy.split(";") if d.strip()):
            parts = directive.split()
            if parts and parts[0].lower() == "script-src":
                filtered = [
                    tok for tok in parts[1:] if tok.lower() != "'unsafe-inline'"
                ]
                new_tokens = []
                inserted = False
                for tok in filtered:
                    new_tokens.append(tok)
                    if not inserted and tok.lower() == "'self'":
                        for h in sorted_hashes:
                            if h not in filtered:
                                new_tokens.append(h)
                        inserted = True
                if not inserted:
                    for h in sorted_hashes:
                        if h not in new_tokens:
                            new_tokens.append(h)
                out_directives.append("script-src " + " ".join(new_tokens))
            else:
                out_directives.append(directive)
        return prefix + "; ".join(out_directives)

    text = headers_path.read_text(encoding="utf-8")
    rewritten = _CSP_HEADER_RE.sub(rewrite_policy, text)
    existing_headings = {
        line.strip()
        for line in rewritten.splitlines()
        if line and not line[0].isspace()
    }
    static_dir = root / "_static"
    additions = []
    if static_dir.is_dir():
        for asset in sorted(static_dir.rglob("*")):
            if asset.is_file() and _FINGERPRINTED_ASSET_RE.search(asset.name):
                rel_path = "/" + asset.relative_to(root).as_posix()
                if rel_path not in existing_headings:
                    additions.append(
                        f"{rel_path}\n"
                        "  ! Cache-Control\n"
                        "  Cache-Control: public, max-age=31536000, immutable"
                    )
    if additions:
        rewritten = rewritten.rstrip("\n") + "\n\n" + "\n\n".join(additions) + "\n"
    if rewritten != text:
        headers_path.write_text(rewritten, encoding="utf-8")


def setup(app):
    app.connect("build-finished", _add_viewer_services)
    app.connect("build-finished", _write_agent_skills)
    app.connect("build-finished", _harden_scripts_and_headers, priority=950)
    app.connect("html-page-context", _link_org_chapter)
    app.connect("env-updated", _register_previews)
    app.connect("html-page-context", _preview_html)
    app.connect("doctree-resolved", _keep_content_ids)
    app.connect("html-page-context", _seo_html_page_context)
