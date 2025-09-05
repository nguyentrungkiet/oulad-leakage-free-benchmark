#!/usr/bin/env bash
set -euo pipefail
mkdir -p manifests
# Tạo checksum cho toàn bộ CSV/PNG/TEX sinh ra để đưa kèm lên Zenodo
if [ -d outputs ]; then
  ( cd outputs && find . -type f \( -name "*.csv" -o -name "*.png" -o -name "*.tex" \) -print0 \
      | sort -z | xargs -0 sha256sum ) > manifests/CHECKSUMS.sha256
fi
# Self-check hash của chính manifest
sha256sum manifests/CHECKSUMS.sha256 > manifests/CHECKSUMS.sha256.sha256
echo "Checksums written to manifests/."
