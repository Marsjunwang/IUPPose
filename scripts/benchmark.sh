#!/usr/bin/env bash
# IUPPose — benchmark + visualization entry point.
# Runs pose_tools/benchmark_posenet.py: measures per-module inference timing and
# writes visual plots (module_timings.png, speed/accuracy figures) under outputs/.
#
# Usage:   scripts/benchmark.sh <checkpoint.pth> [megadepth|scannet] [extra hydra overrides...]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

CKPT="${1:?usage: benchmark.sh <checkpoint.pth> [megadepth|scannet] [overrides...]}"
DATASET="${2:-megadepth}"
shift || true; shift || true

if [ ! -f "${CKPT}" ]; then echo "ERROR: checkpoint not found: ${CKPT}"; exit 1; fi

python ./pose_tools/benchmark_posenet.py \
    +experiment=acid_enhancer \
    output_dir="posenet_benchmark_${DATASET}" \
    +benchmark.eval_dataset="${DATASET}" \
    checkpointing.load="${CKPT}" \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.use_norm_xy=true \
    model.enhancer.pose_enhancer.depth_branch=false \
    model.enhancer.pose_enhancer.feat_attn.sppf_kernel=3 \
    model.enhancer.pose_enhancer.pose_decoder.name=pose_decoder_depth_aware \
    model.enhancer.pose_enhancer.pose_decoder.feat_index=-1 \
    model.enhancer.pose_enhancer.pose_decoder.adapter_k=2 \
    'model.enhancer.pose_enhancer.pose_decoder.stride=[1,1,1]' \
    model.enhancer.pose_enhancer.pose_decoder.use_rot_context=true \
    model.enhancer.pose_enhancer.pose_decoder.use_score_head=true \
    model.enhancer.pose_enhancer.pose_decoder.view_fused_dict.type=conv3d_efficient \
    model.enhancer.pose_enhancer.pose_decoder.view_fused_dict.view_fused=false \
    model.enhancer.pose_enhancer.pose_decoder_rotation.feat_index=-2 \
    model.enhancer.pose_enhancer.pose_decoder_rotation.adapter_k=2 \
    model.enhancer.pose_enhancer.pose_decoder_rotation.predict_rot_uncertainty=true \
    model.enhancer.pose_enhancer.pose_decoder_rotation.use_rot_context=true \
    model.enhancer.pose_enhancer.pose_decoder_rotation.view_fused_dict.type=conv3d_efficient \
    model.enhancer.pose_enhancer.pose_decoder_rotation.view_fused_dict.view_fused=false \
    "$@"

echo "Done. Plots + timing under outputs/posenet_benchmark_${DATASET}/"
