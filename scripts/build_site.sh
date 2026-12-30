#!/bin/bash
# Build the manual into public/. SPHINX_STRICT=1 turns warnings into errors.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-public}"
STRICT=""
[ "${SPHINX_STRICT:-0}" = 1 ] && STRICT="-W"
if [[ -e "$OUT" && ! -f "$OUT/.buildinfo" ]] && [[ -n "$(ls -A -- "$OUT")" ]]; then
    echo "Choose an empty directory or a previous Sphinx output directory." >&2
    exit 1
fi
# shellcheck disable=SC2086  # STRICT is empty or one word
sphinx-build -E -a -b html --keep-going $STRICT docs "$OUT"
