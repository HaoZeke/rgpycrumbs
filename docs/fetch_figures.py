"""Fetch the manual's figures by revision and verify the bytes before use.

Run with --offline to check an existing cache without any network requests.
The small, reviewed figures.pin is the trust anchor for the entire build.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

PIN = Path(__file__).with_name("figures.pin")
HUB = "https://huggingface.co/datasets"
ATTEMPTS = 3
MAX_BYTES = 32 * 1024 * 1024


class SecureRedirect(HTTPRedirectHandler):
    """Follow Hub storage redirects over HTTPS only."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            reason = "The figure store redirected outside HTTPS"
            raise ValueError(reason)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_pin(pin: Path):
    """Read one immutable dataset revision and one SHA-256 per figure."""
    header, *rows = pin.read_text(encoding="utf-8").splitlines()
    repo, revision = header.split()
    if not re.fullmatch(r"[\w-]+/[\w-]+", repo) or not re.fullmatch(
        r"[a-f0-9]{40}", revision
    ):
        msg = f"{pin} needs a dataset name and a full revision"
        raise ValueError(msg)
    entries = {}
    for row in rows:
        digest, name = row.split()
        if (
            not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not (
                re.fullmatch(r"(?:[\w-]+/)*[\w.-]+\.(?:png|webp|svg|jpg)", name)
                or re.fullmatch(r"interactive/[\w-]+\.html", name)
            )
            or name in entries
        ):
            msg = f"Invalid or duplicate entry in {pin}: {row}"
            raise ValueError(msg)
        entries[name] = digest
    if not entries:
        msg = f"No figures in {pin}"
        raise ValueError(msg)
    return f"{HUB}/{repo}/resolve/{revision}", entries


def fetch_figures(output: Path, *, pin: Path = PIN, offline: bool = False):
    """Install verified images and standalone viewers in a dedicated directory, preserving relative paths."""
    base, entries = read_pin(pin)
    root = output.resolve()

    def install(name):
        target = root / name
        if not target.resolve().is_relative_to(root):
            msg = f"Path outside the figure directory: {name}"
            raise ValueError(msg)
        expected = entries[name]
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected
        ):
            return
        if offline:
            msg = f"Missing figure or SHA-256 mismatch: {target}"
            raise ValueError(msg)
        target.parent.mkdir(parents=True, exist_ok=True)
        opener = build_opener(SecureRedirect)
        for attempt in range(ATTEMPTS):
            try:
                with opener.open(f"{base}/{name}", timeout=45) as response:
                    data = response.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    msg = f"{name} exceeds the figure size limit"
                    raise ValueError(msg)
                break
            except OSError:
                if attempt + 1 == ATTEMPTS:
                    raise
                time.sleep(2**attempt)
        if hashlib.sha256(data).hexdigest() != expected:
            msg = f"SHA-256 mismatch for {name} at {base}"
            raise ValueError(msg)
        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            handle.write(data)
        tmp = Path(handle.name)
        try:
            tmp.chmod(0o644)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(install, entries))
    sys.stdout.write(f"Verified {len(entries)} figures at {base}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fetch_figures(args.output, offline=args.offline)
