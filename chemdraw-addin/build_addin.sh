#!/usr/bin/env bash
# Package the add-in as a .chemdrawaddin bundle (a zip with the files at
# its root), ready for ChemDraw's Add-ins > Add-in Manager > Install.
set -euo pipefail
cd "$(dirname "$0")"
OUT="pKa-Predictor-umapka.chemdrawaddin"
rm -f "$OUT"
cd addin
zip -q -X "../$OUT" chemdraw-addin-metadata.json main.html pka-addin.js
cd ..
echo "built $(pwd)/$OUT"
unzip -l "$OUT"
