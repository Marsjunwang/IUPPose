export PYTHONPATH=/mnt/data/jun.wang03/IUPPose/third_party/accelerated_features:/mnt/data/jun.wang03/IUPPose
export MEGADEPTH_ROOT=/mnt/data/jun.wang03/xfeat_data
export HYDRA_FULL_ERROR=1
PORT=$(python -c 'import socket,sys; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
LR_SWEEP_ONCE=1 LR_SWEEP_ONLY=1 LR_MIN=1e-6 LR_MAX=1e-1 LR_SWEEP_STEPS=500 \
torchrun --nproc_per_node=4 --master_port=$PORT /mnt/data/jun.wang03/IUPPose/pose_tools/train_posenet.py \
    +experiment=acid_enhancer \
    output_dir=posenet_md_train_hier_homo_1110 \
    loss.pose_relative.weight_trans_dir=3.0 \
    loss.pose_relative.weight_trans_scale=0.0 \
    posenet_train.steps=320_000 \
    posenet_train.optimizer.warm_up_steps=40000 \
    posenet_train.optimizer.lr=1.e-3 \
    model/enhancer=enhancer_hier_homo_ff  \
    model.enhancer.pose_enhancer.feat_attn=null \
    model.enhancer.pose_enhancer.feat_fusion=null \
    model.enhancer.pose_enhancer.pose_decoder.abs_pos_encoding=false \
    model.enhancer.pose_enhancer.trans_use_gt_anneal_steps=0 \
    model.enhancer.pose_enhancer.debug_translation_use_gt_rotation=true \
    model.enhancer.pose_enhancer.pose_decoder.feat_index=-2