#!/usr/bin/env bash
# IUPPose — evaluation entry point (MegaDepth-1500 / ScanNet-1500).
#
# Usage:   scripts/eval.sh <checkpoint.pth> [megadepth|scannet] [extra hydra overrides...]
# Example: scripts/eval.sh outputs/posenet_md_train_hier_homo_0212/.../checkpoints/posenet_md_step_160000.pth megadepth
#
# The model overrides below MATCH scripts/train.sh so a checkpoint trained with
# train.sh loads with strict=True. Datasets resolve from scripts/env.sh.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

CKPT="${1:?usage: eval.sh <checkpoint.pth> [megadepth|scannet] [overrides...]}"
DATASET="${2:-megadepth}"
shift || true; shift || true   # drop $1,$2 (ignore if absent)

if [ ! -f "${CKPT}" ]; then echo "ERROR: checkpoint not found: ${CKPT}"; exit 1; fi

python ./pose_tools/eval_posenet.py \
    +experiment=acid_enhancer \
    output_dir="posenet_eval_${DATASET}" \
    +eval_dataset="${DATASET}" \
    checkpointing.load="${CKPT}" \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.use_norm_xy=true \
    model.enhancer.pose_enhancer.trans_use_gt_anneal_steps=0 \
    model.enhancer.pose_enhancer.debug_translation_use_gt_rotation=false \
    model.enhancer.pose_enhancer.depth_branch=false \
    model.enhancer.pose_enhancer.feat_attn.sppf_kernel=3 \
    model.enhancer.pose_enhancer.pose_decoder.name=pose_decoder_depth_aware \
    model.enhancer.pose_enhancer.pose_decoder.abs_pos_encoding=false \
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
    model.enhancer.pose_enhancer.pose_decoder_rotation.use_uncertainty_weighted_pooling=false \
    model.enhancer.pose_enhancer.pose_decoder_rotation.view_fused_dict.type=conv3d_efficient \
    model.enhancer.pose_enhancer.pose_decoder_rotation.view_fused_dict.view_fused=false \
    posenet_train.freeze.encoder=false \
    posenet_train.freeze.rotation_decoders=false \
    posenet_train.freeze.final_decoder=false \
    posenet_train.freeze.fusion_modules=false \
    "$@"

echo "Done. Results under outputs/posenet_eval_${DATASET}/"
