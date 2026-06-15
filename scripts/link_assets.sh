#!/usr/bin/env bash
# Recreate the heavy data/weight symlinks that IUPPose needs but does not bundle.
# Edit SRC if your data lives elsewhere; re-run after cloning/moving the project.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Source location of the large assets (defaults to the original HiSplat repo).
SRC="${HISPLAT_SRC:-/mnt/data/jun.wang03/HiSplat}"

link() {  # link <target> <linkname>
  if [ ! -e "$1" ]; then echo "WARN: source missing: $1 (skipping $2)"; return; fi
  ln -sfn "$1" "${PROJECT_ROOT}/$2"
  echo "linked  $2  ->  $1"
}

# Model weights (dinov2 backbone loaded as ./checkpoints/dinov2_vitb14_pretrain.pth, etc.)
link "${SRC}/checkpoints"              "checkpoints"
# ScanNet-1500 evaluation data (1.9 TB — never copy).
link "${SRC}/OpenDataLab___ScanNet_v2" "OpenDataLab___ScanNet_v2"
# reloc3r weights (only used by the vit enhancer variant / reloc3r_preprocess.py).
link "${SRC}/third_party/reloc3r"      "third_party/reloc3r"

echo "Done. (MegaDepth train/eval roots are set via env-vars in scripts/env.sh.)"
