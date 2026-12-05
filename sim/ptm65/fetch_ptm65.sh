#!/bin/bash
# Fetch the PTM 65 nm bulk CMOS model card (Predictive Technology Model, public) from the official link on
# https://mec.umn.edu/ptm ("65 nm PTM: model", a Google Drive file) and check it against the recorded SHA-256.
# Destination: ../tools/dl/ptm65/65nm_bulk.pm next to the repo (override with PTM65_MODEL for ptm65.py).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dst="$here/../../../tools/dl/ptm65"
mkdir -p "$dst"
curl -sSL -m 120 -o "$dst/65nm_bulk.pm" "https://drive.google.com/uc?export=download&id=1S7-gVqEXho0P1nFpuDIlt_7ute53ijOF"
echo "80ad3c0ea55ff0eaf345fe382b89c78ff2770f7eff8dfac4082a801c78b59e86  $dst/65nm_bulk.pm" | sha256sum -c -
