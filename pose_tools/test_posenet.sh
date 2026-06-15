#!/bin/bash
# 测试 PoseNet checkpoint 的评估脚本

export PYTHONPATH=/mnt/data/jun.wang03/IUPPose/third_party/accelerated_features:/mnt/data/jun.wang03/IUPPose
export MEGADEPTH_DIR=/mnt/data/jun.wang03/megadepth
export HYDRA_FULL_ERROR=1

# Checkpoint 路径
CKPT_PATH="/mnt/data/jun.wang03/IUPPose/outputs/posenet_md_train_hier_homo_1110/2026_02_09-15_33_16/checkpoints/posenet_md_step_20000.pth"

# 检查 checkpoint 是否存在
if [ ! -f "$CKPT_PATH" ]; then
    echo "错误: Checkpoint 文件不存在: $CKPT_PATH"
    exit 1
fi

echo "开始评估 PoseNet checkpoint: $CKPT_PATH"

# 运行评估脚本，使用与训练时相同的配置参数
python ./pose_tools/eval_posenet.py \
    +experiment=acid_enhancer \
    output_dir=posenet_md_eval_hier_homo_1110_step190000 \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.feat_fusion=null \
    model.enhancer.pose_enhancer.pose_decoder.learnable_pos_encoding=false \
    model.enhancer.pose_enhancer.trans_use_gt_anneal_steps=0 \
    model.enhancer.pose_enhancer.debug_translation_use_gt_rotation=false \
    model.enhancer.pose_enhancer.pose_decoder.feat_index=-1 \
    model.enhancer.pose_enhancer.pose_decoder_rotation.feat_index=-1 \
    model.enhancer.pose_enhancer.pose_decoder.adapter_k=2 \
    model.enhancer.pose_enhancer.pose_decoder_rotation.adapter_k=2 \
    model.enhancer.pose_enhancer.enable_trans_ccl_enhance=false \
    model.enhancer.pose_enhancer.pose_decoder.stride=[2,1,1] \
    model.enhancer.pose_enhancer.pose_decoder.name=pose_decoder_depth_aware \
    model.enhancer.pose_enhancer.use_norm_xy=true \
    model.enhancer.pose_enhancer.pose_decoder.view_fused_dict.type=conv3d_efficient \
    model.enhancer.pose_enhancer.pose_decoder_rotation.view_fused_dict.type=conv3d_efficient \
    posenet_train.freeze.encoder=false \
    posenet_train.freeze.rotation_decoders=false \
    posenet_train.freeze.final_decoder=false \
    posenet_train.freeze.fusion_modules=false \
    model.enhancer.pose_enhancer.pose_decoder.use_rot_context=true \
    model.enhancer.pose_enhancer.pose_decoder_rotation.predict_rot_uncertainty=true \
    model.enhancer.pose_enhancer.pose_decoder_rotation.use_rot_context=true \
    checkpointing.load="$CKPT_PATH"

echo "评估完成！结果保存在 outputs/posenet_md_eval_hier_homo_1110_step190000/"

