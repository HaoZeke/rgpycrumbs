# Security Policy

## Supported versions

Security fixes are released on the newest `vX.Y.Z` tag of `main` and on PyPI.
Please upgrade to the newest release before you report a problem that
`CHANGELOG.rst` already lists as fixed.

## Reporting a vulnerability

Please do not open a public GitHub issue for a vulnerability that is not fixed.
Write to the maintainer, Rohit Goswami, at `rgoswami@ieee.org` and include:

- the affected version, tag or commit;
- the steps that reproduce the problem, or a minimal example;
- the effect you observed and, if you have one, a proposed fix.

A report is answered within two working days and gets a first assessment within
five working days.

## Scope

In scope are problems that an input file from somebody else can cause through
the commands and the library: running code, reading or writing outside the
paths that the caller gave, or starting another program with arguments taken
from the file. The installation of a package that neither the header of a
script nor a lock file names is in scope too.

Out of scope are the packages that a script header names, and a file that
makes a command stop with an error.
