"""Fetch the manual's figures by revision and verify the bytes before use.

Run with --offline to check an existing cache without any network requests.
The small, reviewed figures.pin is the trust anchor for the entire build.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

PIN = Path(__file__).with_name("figures.pin")
HUB = "https://huggingface.co/datasets"


def read_pin(pin: Path):
    """Read one immutable dataset revision and one SHA-256 per figure."""
    header, *rows = pin.read_text(encoding="utf-8").splitlines()
    repo, revision = header.split()
    if not re.fullmatch(r"[\w-]+/[\w-]+", repo) or not re.fullmatch(
        r"[a-f0-9]{40}", revision
    ):
        raise ValueError(f"{pin} needs a dataset name and a full revision")
    entries = {}
    for row in rows:
        digest, name = row.split()
        if (
            not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not re.fullmatch(r"(?:[\w-]+/)*[\w.-]+\.(?:png|webp|svg|jpg)", name)
            or name in entries
        ):
            raise ValueError(f"Invalid or duplicate entry in {pin}: {row}")
        entries[name] = digest
    if not entries:
        raise ValueError(f"No figures in {pin}")
    return f"{HUB}/{repo}/resolve/{revision}", entries


def fetch_figures(output: Path, *, pin: Path = PIN, offline: bool = False):
    """Install verified images in a dedicated directory, preserving relative paths."""
    base, entries = read_pin(pin)
    root = output.resolve()

    def install(name):
        target = root / name
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"Path outside the figure directory: {name}")
        expected = entries[name]
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected
        ):
            return
        if offline:
            raise ValueError(f"Missing figure or SHA-256 mismatch: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urlopen(f"{base}/{name}", timeout=45) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name} at {base}")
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
    print(f"Verified {len(entries)} figures at {base}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fetch_figures(args.output, offline=args.offline)
