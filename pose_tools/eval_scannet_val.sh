#!/bin/bash
export PYTHONPATH=/mnt/data/jun.wang03/IUPPose/third_party/accelerated_features:/mnt/data/jun.wang03/IUPPose
export SCANNET_ROOT=/mnt/data/jun.wang03/IUPPose/OpenDataLab___ScanNet_v2
export HYDRA_FULL_ERROR=1

CKPT_PATH="/mnt/data/jun.wang03/IUPPose/outputs/posenet_scannet_train_hier_homo/2026_02_02-10_27_46/checkpoints/posenet_md_step_110000.pth"

echo "评估 ScanNet 验证集: $CKPT_PATH"

python ./pose_tools/eval_scannet_val.py \
    +experiment=acid_enhancer \
    output_dir=posenet_scannet_eval_val \
    checkpointing.load="$CKPT_PATH" \
    \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.use_norm_xy=true \
    model.enhancer.pose_enhancer.depth_branch=true \
    model.enhancer.pose_enhancer.debug_translation_use_gt_rotation=false \
    model.enhancer.pose_enhancer.enable_feature_warping=true \
    \
    model.enhancer.pose_enhancer.pose_decoder.name=pose_decoder_depth_aware \
    model.enhancer.pose_enhancer.pose_decoder.feat_index=-1 \
    model.enhancer.pose_enhancer.pose_decoder.adapter_k=2 \
    model.enhancer.pose_enhancer.pose_decoder.stride=[2,1,1] \
    model.enhancer.pose_enhancer.pose_decoder.abs_pos_encoding=false \
    model.enhancer.pose_enhancer.pose_decoder.use_rot_context=true \
    model.enhancer.pose_enhancer.pose_decoder.view_fused_dict.type=conv3d_efficient \
    \
    model.enhancer.pose_enhancer.pose_decoder_rotation.feat_index=-1 \
    model.enhancer.pose_enhancer.pose_decoder_rotation.adapter_k=2 \
    model.enhancer.pose_enhancer.pose_decoder_rotation.predict_rot_uncertainty=true \
    model.enhancer.pose_enhancer.pose_decoder_rotation.use_rot_context=true \
    model.enhancer.pose_enhancer.pose_decoder_rotation.view_fused_dict.type=conv3d_efficient \
    \
    model.enhancer.pose_enhancer.feat_attn.use_attn_pos_enc=true \
    model.enhancer.pose_enhancer.feat_attn.attn_pos_enc_mode=weighted

echo "验证集评估完成！"

