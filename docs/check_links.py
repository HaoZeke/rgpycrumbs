"""Verify the links, media and visible markup of a built Sphinx manual."""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Skip literal examples, including documentation about writing the manual.
LITERAL = {"code", "pre", "script", "style", "svg", "math", "noscript"}
MARKUP = re.compile(
    r"#\+(?:begin|end|options|caption|attr|name|title|include|author|toc|html|property)"
    r"|(?:\bcite:\[|\[cite:@|:cite:\x60)|@@(?:rst|html|md):|(?:^|\s)\.\. [a-z][\w:-]*::"
    r"|:(?:py:)?(?:ref|doc|meth|data|attr|mod|class|func|download|term|exc|obj|const|code|command|math):[\x60\u2018]"
    r"|\[\[(?:https?:|file:|#)|\]\[[^]]{1,100}\]\]|(?:^|\s)\*{2}[^ *][^*]{1,120}\*{2}"
    r"|(?<!\w)=[A-Za-z][A-Za-z0-9._()/:-]+=($|[\s.,)?:])|(?:^|\s)~[A-Za-z][\w./()_-]+~"
    r"|(?<!\\)\[.{1,140}\]\((?:https?://|[^ ]+\.html|[^ ]+\.org|[^ ]+\.md)|\x60\x60\x60",
    re.IGNORECASE,
)


class Document(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.names = set()
        self.links = set()
        self.schemes = set()
        self.issues = []
        self.depth = 0
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in LITERAL:
            self.depth += 1
        if key := values.get("id"):
            if key in self.ids:
                self.issues.append(f"line {self.getpos()[0]}: duplicate id {key!r}")
            self.ids.add(key)
        if tag == "a" and values.get("name"):
            self.names.add(values["name"])
        if tag in {"source", "video"} and "data-scheme" in values:
            scheme = values["data-scheme"]
            attr = "srcset" if tag == "source" else "data-preview"
            preview = values.get(attr) or ""
            if scheme not in {"light", "dark"} or not preview.endswith(f"-{scheme}.png"):
                self.issues.append(f"line {self.getpos()[0]}: invalid {attr} {preview!r}")
            else:
                self.links.add(preview)
                self.schemes.add(scheme)
            media = f"(prefers-color-scheme: {scheme})"
            if tag == "source" and values.get("media") != media:
                self.issues.append(f"line {self.getpos()[0]}: wrong preview media query")
        for attr in ("href", "src", "poster"):
            if values.get(attr):
                self.links.add(values[attr])

    def handle_endtag(self, tag):
        if tag in LITERAL:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth and (match := MARKUP.search(data)):
            excerpt = data[match.start() : match.end() + 50].strip().splitlines()[0]
            self.issues.append(f"line {self.getpos()[0]}: exposed markup {excerpt!r}")


def local_target(root, page, path):
    if not path:
        return page
    target = (
        root / path.lstrip("/") if path.startswith("/") else page.parent / path
    ).resolve()
    if target.is_dir():
        return target / "index.html"
    return target


def check_links(root):
    root = Path(root).resolve()
    if not (root / "index.html").is_file():
        message = f"Missing home page in {root}"
        raise SystemExit(message)
    documents = {path: Document(path) for path in root.rglob("*.html")}
    errors = set()
    for page, document in documents.items():
        name = page.relative_to(root)
        errors.update(f"{name}: {issue}" for issue in document.issues)
        for href in document.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = local_target(root, page, unquote(url.path))
            fragment = unquote(url.fragment)
            if not target.is_relative_to(root) or not target.is_file():
                errors.add(f"{name}: missing file for {href}")
            elif (
                fragment
                and target in documents
                and fragment not in documents[target].ids
                and fragment not in documents[target].names
            ):
                errors.add(f"{name}: missing anchor for {href}")
    for scheme in ("light", "dark"):
        if not any(scheme in doc.schemes for doc in documents.values()):
            errors.add(f"No {scheme} previews found in the manual")
    if errors:
        raise SystemExit("\n".join(sorted(errors)))
    sys.stdout.write(
        f"Verified files, anchors and markup in {len(documents)} HTML pages.\n"
    )


if __name__ == "__main__":
    check_links(sys.argv[1])
