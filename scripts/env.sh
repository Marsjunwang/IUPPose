#!/usr/bin/env bash
# Common environment for the IUPPose project.
# Source this from every entry script:  source "$(dirname "$0")/env.sh"
#
# It defines PROJECT_ROOT, PYTHONPATH and the dataset env-vars used by
# training / evaluation. Override any DATA_* path by exporting it before
# calling a script, e.g.  MEGADEPTH_DIR=/my/path scripts/eval.sh ...

# ---- project root (independent of caller's cwd) -----------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

# ---- prefer the uv-managed venv (so `bash scripts/*.sh` needs no `uv run`) ---
if [ -x "${PROJECT_ROOT}/.venv/bin/python" ]; then
    export VIRTUAL_ENV="${PROJECT_ROOT}/.venv"
    export PATH="${PROJECT_ROOT}/.venv/bin:${PATH}"
fi

# ---- import path -------------------------------------------------------------
# `modules.*` lives under third_party/accelerated_features; `src.*` / `pose_tools.*`
# live at the project root. Mirrors the original HiSplat launch environment.
export PYTHONPATH="${PROJECT_ROOT}/third_party/accelerated_features:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# ---- datasets (edit these to match your machine) ----------------------------
# Training (MegaDepth): root that contains MegaDepth_v1 + train_data indices.
export MEGADEPTH_ROOT="${MEGADEPTH_ROOT:-/mnt/data/jun.wang03/xfeat_data}"
# Evaluation (MegaDepth-1500): root that contains megadepth_test_1500 + megadepth_indices.
export MEGADEPTH_DIR="${MEGADEPTH_DIR:-/mnt/data/jun.wang03/megadepth}"
# Evaluation (ScanNet-1500): symlinked into the project by scripts/link_assets.sh.
export SCANNET_ROOT="${SCANNET_ROOT:-${PROJECT_ROOT}/OpenDataLab___ScanNet_v2}"
export SCANNET1500_DIR="${SCANNET1500_DIR:-${SCANNET_ROOT}}"

# ---- misc --------------------------------------------------------------------
export HYDRA_FULL_ERROR=1

cd "${PROJECT_ROOT}"
