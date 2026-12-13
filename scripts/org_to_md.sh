#!/bin/bash

# Org to Markdown Exporter
# Converts an Org-mode file to Markdown format using Emacs in batch mode.
#
# Usage:
#   ./org_to_md.sh <input-org-file> [output-markdown-file]
#
# If the output file is not provided, the script uses the input file's name with a .md extension.
#
# Author: Rohit Goswami (HaoZeke)
# License: MIT
# Website: https://rgoswami.me

set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 <input-org-file> [output-markdown-file]" >&2
    exit 2
fi
test -f "$1"
export OUTPUT_MD
OUTPUT_MD=$(realpath -m -- "${2:-${1%.org}.md}")
if [[ "$1" -ef "$OUTPUT_MD" ]]; then
    echo "Choose a separate Markdown output file" >&2
    exit 2
fi

# An absolute destination keeps the export independent of the buffer's directory.
emacs -Q --batch "$1" \
    -l "$(cd "$(dirname "$0")" && pwd)/org_to_md.el" \
    --eval "(let ((org-export-use-babel nil)) (org-export-to-file 'md (getenv \"OUTPUT_MD\")))"
test -s "$OUTPUT_MD"
printf 'Exported to %s\n' "$OUTPUT_MD"
