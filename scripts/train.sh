#!/usr/bin/env bash
# IUPPose — training entry point.
# Canonical training recipe (4 GPU, hierarchical homography enhancer).
#
# Usage:   scripts/train.sh [extra hydra overrides...]
# Example: scripts/train.sh posenet_train.steps=80000 output_dir=my_run
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

NPROC="${NPROC:-4}"
PORT="$(python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')"

torchrun --nproc_per_node="${NPROC}" --master_port="${PORT}" ./pose_tools/train_posenet.py \
    +experiment=acid_enhancer \
    output_dir=posenet_md_train_hier_homo_0212 \
    loss.pose_relative.weight_trans_dir=3.0 \
    loss.pose_relative.weight_trans_scale=0.0 \
    posenet_train=posenet_train \
    posenet_train.grad_clip=5.0 \
    posenet_train.steps=160000 \
    posenet_train.save_every=10000 \
    posenet_train.optimizer.lr=2.e-4 \
    posenet_train.optimizer.warm_up_steps=2000 \
    posenet_train.freeze.encoder=false \
    posenet_train.freeze.rotation_decoders=false \
    posenet_train.freeze.final_decoder=false \
    posenet_train.freeze.fusion_modules=false \
    posenet_train.augmentation=null \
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
    checkpointing.load=/mnt/data/jun.wang03/IUPPose/outputs/posenet_md_train_hier_homo_0212/2026_06_13-13_50_20/checkpoints/posenet_md_step_60000.pth \
    "$@"
