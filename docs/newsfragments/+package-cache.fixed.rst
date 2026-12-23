Packages that ``ensure_import`` installs at run time go to a directory of their own
for each Python version, ``~/.cache/rgpycrumbs/deps/TAG``.
With one directory for all versions, a compiled package such as h5py that was
installed under Python 3.11 failed to import under 3.12.
Packages installed by an earlier release are installed again on first use, and the
old files directly in ``deps`` can be deleted.
