from numpy import AxisError
from .enhancer import PoseEnhancer
from .encoder.feat_fusion import FEAT_FUSION
from dataclasses import dataclass
from typing import List, Dict, Sequence
from .encoder.resnet_encoder import ResnetEncoder
from .encoder.resnet_encoder_v2 import ResnetHierarchicalEncoder
from .encoder.homo_ccl import HomoCCL, HomoCCLS
from .encoder.homo_model.ccl import CCL_Module
import torch.nn.functional as F
import torch

from .decoder import (PoseDecoder, PoseDecoderV2, PoseCNN, PoseDecoderHomo, 
                      PoseDecoderRotation, PoseDecoderDepthAware,
                      PoseDecoderDepthAwareV2, PoseDecoderDepthAwareV3)
from .decoder.pose_decoder_sparse import PoseDecoderSparse
from .encoder.xfeat_sparse_encoder import XFeatSparseEncoder
from einops import rearrange
from .utils.transformation_pose import transformation_from_parameters
from .utils.pose_alignment import (align_world_to_view0, relative_pose_0_to_1, 
                                   split_pred_relative_two_directions)
from .utils.homo_rot import homo_rot, homo_rot_features
from .utils.sample_gaussian_noise import log_var_for_noise, sample_so3_gaussian_noise
import numpy as np
from .utils.transformation_pose import rot_from_axisangle
from .encoder.feat_attn import PairwiseFeatAttention
import torch.nn as nn
from .encoder.view_interaction import VIEW_INTERACTION
from src.model.enhancer.utils.model import EfficientConv3DViewFusion
from src.model.enhancer.depth_head import DepthHeadUpsample
from src.model.enhancer.utils.homo_rot import (
            homo_rot_features_indoor, 
            pad_features_to_match
        )
from src.loss.warp_utils import invert_pose
import os
import cv2
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import logging
from src.loss.loss_pose_relative import LossPoseRelative
logger = logging.getLogger(__name__)
POSE_ENCODERS = {
    "resnet": ResnetEncoder,
    "resnet_hier": ResnetHierarchicalEncoder,
}

HOMO_ENCODERS = {
    "homo_ccl": HomoCCL,
    "homo_ccls": HomoCCLS,
}

POSE_DECODERS = {
    "pose_decoder": PoseDecoder,
    "pose_decoder_v2": PoseDecoderV2,
    "pose_decoder_homo": PoseDecoderHomo,
    "pose_decoder_rotation": PoseDecoderRotation,
    "pose_decoder_depth_aware": PoseDecoderDepthAware,
    "pose_decoder_depth_aware_v2": PoseDecoderDepthAwareV2,
    "pose_decoder_depth_aware_v3": PoseDecoderDepthAwareV3,
}

@dataclass
class PoseEnhancerIterCfg:
    """迭代式姿态估计配置"""
    num_iterations: int = 2
    feat_indices: list = None  # 每次迭代的特征索引，如 [4, 3]
    decoder_shared: bool = False  # False = 独立解码器
    fusion_strategy: str = "add"  # add/concat/weighted_add/attention
    warp_resolution: str = "high_res"  # decoder_input/high_res
    output_all_iterations: bool = True  # 输出所有迭代用于多级监督
    
    def __post_init__(self):
        if self.feat_indices is None:
            self.feat_indices = [4, 3]

@dataclass
class PoseEnhancerCfg:
    name: str
    input_data: str
    use_norm_xy: bool
    limit_pose_to_fov_overlap: bool
    fov_overlap_epsilon_deg: float
    pose_encoder: dict
    pose_decoder: dict
    pose_decoder_rotation: dict | None
    pose_decoder_rotation_fine: dict | None
    feat_fusion: dict | None
    vit_encoder: dict | None
    feat_attn: dict | None
    view_interaction: dict | None
    enable_upsample_and_feature_interaction: bool | None
    debug_translation_use_gt_rotation: bool | None
    trans_use_gt_anneal_steps: int | None
    trans_use_gt_blend: bool | None
    enable_trans_ccl_enhance: bool | None
    trans_gate_warmup_steps: int | None
    trans_gate_tau_start_deg: float | None
    trans_gate_tau_end_deg: float | None
    trans_gate_tf_start: float | None
    trans_gate_tf_end: float | None
    enable_bidir_wrap_train: bool | None
    group_feature_interaction: bool | None
    depth_branch: bool | None
    use_raw_features: bool | None
    predict_rot_uncertainty: bool | None
    predict_trans_uncertainty: bool | None
    enable_feature_warping: bool | None
    use_dynamic_warp: bool | None
    dynamic_warp_margin: int | None
    rotation_stage1_mode: str | None
    rotation_noise_enabled: bool | None
    rotation_noise_sigma_deg: float | None
    fm_rotation_enabled: bool | None = None
    fm_rotation_n_steps: int | None = None
    fm_rotation_n_coarse: int | None = None
    fm_rotation_tf_start: float | None = None
    fm_rotation_tf_end: float | None = None
    fm_rotation_tf_warmup: int | None = None
    fm_rotation_tf_anneal: int | None = None
    iter_cfg: PoseEnhancerIterCfg | None = None
    fm_rotation_residual_supervision: bool | None = None
    fm_rotation_residual_loss_weight: float | None = None

class PoseSeparateEnhancer(PoseEnhancer):
    def __init__(self, cfg: PoseEnhancerCfg):
        super().__init__(cfg)
        norm_xy_channels = 2 if cfg.use_norm_xy else 0
        cfg.pose_encoder.update(channels=cfg.pose_encoder["channels"] + norm_xy_channels)
        self._init_model(cfg)

        if self.cfg.input_data == "image":
            assert self.pose_encoder.channels == 3 + norm_xy_channels
        elif self.cfg.input_data == "feat":
            assert self.pose_encoder.channels == 128 + norm_xy_channels
        elif self.cfg.input_data == "feat_backbone":
            assert self.pose_encoder.channels == 32 + norm_xy_channels

        self.limit_pose_to_fov_overlap = cfg.limit_pose_to_fov_overlap
        self.fov_overlap_epsilon_deg = cfg.fov_overlap_epsilon_deg
    
    def _init_model(self, cfg: PoseEnhancerCfg):
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](**cfg.pose_encoder)
        cfg.pose_decoder.update(num_ch_enc=self.pose_encoder.num_ch_enc)
        self.pose_decoder = POSE_DECODERS[cfg.pose_decoder["name"]](**cfg.pose_decoder)
        
    def freeze(self, 
               encoder: bool = True, 
               rotation_decoders: bool = True, 
               final_decoder: bool = True, 
               fusion_modules: bool = True):
        """
        冻结模型的特定部分。
        Args:
            encoder: 是否冻结 pose_encoder
            rotation_decoders: 是否冻结旋转相关的 decoder (coarse & fine)
            final_decoder: 是否冻结最终的 translation/pose decoder
            fusion_modules: 是否冻结特征融合、注意力、CCL 及交互模块
        """
        
        def _set_requires_grad(module, requires_grad=False):
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = requires_grad
                # 通常冻结也意味着进入 eval 模式（影响 BatchNorm/Dropout）
                if not requires_grad:
                    module.eval()

        # 1. 冻结 Encoder
        if encoder:
            _set_requires_grad(self.pose_encoder, False)
            print("=> Pose Encoder frozen.")

        # 2. 冻结旋转阶段的 Decoders
        if rotation_decoders:
            _set_requires_grad(self.pose_decoder_rotation, False)
            if self.pose_decoder_rotation_fine is not None:
                _set_requires_grad(self.pose_decoder_rotation_fine, False)
            print("=> Rotation Decoders frozen.")

        # 3. 冻结最终的 Translation/Pose Decoder
        if final_decoder:
            _set_requires_grad(self.pose_decoder, False)
            if self.depth_branch is not None:
                _set_requires_grad(self.depth_branch, False)
            print("=> Final Pose Decoder and Depth Branch frozen.")

        # 4. 冻结所有中间件和融合模块
        if fusion_modules:
            # 基础融合与注意力
            _set_requires_grad(self.feat_fusion, False)
            _set_requires_grad(self.feat_attn, False)
            
            # 分层融合块
            if hasattr(self, "_adjacent_fuse"):
                _set_requires_grad(self._adjacent_fuse, False)
            
            # 视图交互模块
            if hasattr(self, "view_interactions"):
                _set_requires_grad(self.view_interactions, False)
                
            # CCL 增强相关
            if self.enable_trans_ccl_enhance:
                _set_requires_grad(self.trans_flow_encoder, False)
                _set_requires_grad(self.trans_ccl, False)
            
            # Group Feature Interaction
            _set_requires_grad(self.group_feature_interaction_rotation, False)
            _set_requires_grad(self.group_feature_interaction_translation, False)
            print("=> All Fusion and Interaction modules frozen.")
   
    
    def _get_RT_matrix(self, 
                       axisangle, 
                       translation, 
                       invert=False, 
                       intrinsics=None,
                       near=None,
                       far=None,
                       image_size=None):
        if False:
            from src.model.enhancer.utils.pose_overlap_viz import visualize_fov_overlap, export_fov_overlap_obj
            img = visualize_fov_overlap(axisangle, 
                                        translation, 
                                        intrinsics, 
                                        invert=False, 
                                        epsilon_deg=0.5, 
                                        resolution=256,
                                        image_size=image_size,
                                        near=near,
                                        far=far,
                                        save_to="fov_overlap.png",
                                        pair_mode="both")
            export_fov_overlap_obj(axisangle, translation, intrinsics, "fov_overlap.obj", invert=False, epsilon_deg=0.5)
            exit()
        transformation = transformation_from_parameters(axisangle, translation, 
                                                        invert=invert, intrinsics=intrinsics,
                                                        near=near,
                                                        far=far,
                                                        image_size=image_size,
                                                        limit_pose_to_fov_overlap=self.limit_pose_to_fov_overlap,
                                                        fov_overlap_epsilon_deg=self.fov_overlap_epsilon_deg)
        return transformation
    
    def forward(
        self,
        context: dict,
        features: Sequence) -> tuple[Dict, Sequence]:
        if self.cfg.input_data == "image":
            input_data = rearrange(context["image"], "b v c h w -> b (v c) h w")
        elif self.cfg.input_data == "feat":  # feat from transformer b v 128 64 64
            input_data = rearrange(features[1], "b v c h w -> b (v c) h w")
        elif self.cfg.input_data == "feat_backbone":  # feat from backbone (b v) 128 32 32
            input_data = rearrange(features[0][-1], "(b v) c h w -> b (v c) h w", b=context["image"].shape[0])
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")

        if self.cfg.use_norm_xy:
            norm_xy = rearrange(context["norm_xy"], "b v c h w -> b (v c) h w")
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(norm_xy, size=input_data.shape[-2:], mode="bilinear", align_corners=False)
            input_data = torch.cat([input_data, norm_xy], dim=1)
        pose_feature = self.pose_encoder(input_data)
        axisangle, translation = self.pose_decoder(pose_feature)

        # Build SE3 with optional FOV overlap constraint
        pred_pose = self._get_RT_matrix(
            axisangle,
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )
        # Compute predicted relative poses (0->1 and 1->0)
        pred_01, pred_10 = split_pred_relative_two_directions(pred_pose)

        # Align GT extrinsics to view 0 for consistency with the required world frame.
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(context["extrinsics"]) # [B, V, 4, 4]
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)  # [B, 4, 4]
        # 将预测返回给上层，避免修改 batch。
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "gt_pose_0to1": gt_pose_0to1,
        }
        return context, features

class PoseHierarchicalEnhancer(PoseSeparateEnhancer):
    def __init__(self, cfg: PoseEnhancerCfg):
        super().__init__(cfg)
    
    def _init_model(self, cfg: PoseEnhancerCfg):
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](
            **cfg.pose_encoder)
        cfg.pose_decoder.update(num_ch_enc=self.pose_encoder.num_ch_enc)
        self.pose_decoder = POSE_DECODERS[cfg.pose_decoder["name"]](**cfg.pose_decoder)
    
    def forward(
        self,
        context: dict,
        features: Sequence) -> tuple[Dict, Sequence]:
        if self.cfg.input_data == "image":
            input_data = context["image"]
        elif self.cfg.input_data == "feat":  # feat from transformer b v 128 64 64
            input_data = features[1]
        elif self.cfg.input_data == "feat_backbone":  # feat from backbone (b v) 128 32 32
            input_data = rearrange(features[0][-1], "(b v) c h w -> b v c h w", 
                                   b=context["image"].shape[0])
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        

        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(norm_xy, size=input_data.shape[-2:], 
                                        mode="bilinear", align_corners=False)
            input_data_0 = torch.cat([input_data[:,0:1], norm_xy[:,0:1]], dim=2)
            input_data_1 = torch.cat([input_data[:,1:2], norm_xy[:,1:2]], dim=2)
            input_data = torch.cat([input_data_0, input_data_1], dim=1)
        input_data = rearrange(input_data, "b v c h w -> (b v) c h w")
        pose_feature = self.pose_encoder(input_data,
            norm_xy=rearrange(context["norm_xy"], "b v c h w -> (b v) c h w"))
        axisangle, translation = self.pose_decoder(pose_feature)

        # Build SE3 with optional FOV overlap constraint
        pred_pose = self._get_RT_matrix(
            axisangle,
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )
        # Compute predicted relative poses (0->1 and 1->0)
        pred_01, pred_10 = split_pred_relative_two_directions(pred_pose)

        # homo_rot(context["image"][:,0], context["image"][:,1], 
        #     context["intrinsics"][:,0], context["intrinsics"][:,1], 
        #     pred_01, save_path="homo_rot.png", alpha=0.5)
        # exit()
        # Align GT extrinsics to view 0 for consistency with the required world frame.
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(context["extrinsics"]) # [B, V, 4, 4]
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)  # [B, 4, 4]
        # 将预测返回给上层，避免修改 batch。
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "gt_pose_0to1": gt_pose_0to1,
        }
        return context, features

class PoseJointEnhancer(PoseSeparateEnhancer):
    """
    单 Decoder 联合预测旋转和平移的 Pose Enhancer。
    相比分阶段的层次化方法，这个类使用一个统一的 decoder 同时输出
    旋转和平移，简化了流程。
    """
    def _init_model(self, cfg: PoseEnhancerCfg):
        # Encoder
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](
            **cfg.pose_encoder
        )
        
        # Decoder（同时预测旋转和平移）
        self.pose_decoder = POSE_DECODERS[
            cfg.pose_decoder["name"]
        ](**cfg.pose_decoder)
        
        self.feat_index = cfg.pose_decoder.get("feat_index", -2)
        
        # 可选的特征融合模块
        if cfg.feat_fusion:
            feat_fusion_cfg = dict(cfg.feat_fusion)
            feat_fusion_cfg.update(num_ch_enc=self.pose_encoder.num_ch_enc)
            self.feat_fusion = FEAT_FUSION[feat_fusion_cfg["name"]](
                **feat_fusion_cfg
            )
        else:
            self.feat_fusion = None
        
        # 可选的特征注意力模块
        if cfg.feat_attn:
            feat_attn_cfg = dict(cfg.feat_attn)
            self.feat_attn = PairwiseFeatAttention(**feat_attn_cfg)
        else:
            self.feat_attn = None
        
        # 可选的深度分支
        self.depth_branch = None
        if bool(getattr(cfg, "depth_branch", False)):
            self.depth_branch = DepthHeadUpsample(
                in_channels=self.pose_encoder.num_ch_enc[self.feat_index]
            )
        
        # 可选的组特征交互
        self.group_feature_interaction = None
        if bool(getattr(cfg, "group_feature_interaction", False)):
            channel_num = self.pose_encoder.num_ch_enc[self.feat_index]
            self.group_feature_interaction = EfficientConv3DViewFusion(
                channels=int(channel_num),
                num_views=2,
                cross_view_strength='medium',
                use_intra_att=True,
                view_branch=True,
                view_fused=False,
            )
    
    def _get_pose_feature(self, pose_feature):
        """应用特征注意力和融合"""
        if self.feat_attn is not None:
            last_feat = pose_feature[-1]
            B = last_feat.shape[0] // 2
            last_feat_5d = last_feat.view(B, 2, *last_feat.shape[1:])
            attn_out = self.feat_attn(last_feat_5d)
            pose_feature[-1] = attn_out.view_as(last_feat) + last_feat
        
        if self.feat_fusion is not None:
            pose_feature = self.feat_fusion(pose_feature)
        
        return pose_feature
    
    def _group_feature_interaction_apply(self, pose_features):
        """应用组特征交互（仅最后一层）"""
        if self.group_feature_interaction is None:
            return pose_features
        
        last_feat = pose_features[-1]
        if last_feat.dim() == 4:
            last_feat = rearrange(
                last_feat, "(b v) c h w -> b c v h w", v=2
            )
        elif last_feat.dim() == 5:
            last_feat = rearrange(last_feat, "b v c h w -> b c v h w")
        
        last_feat, _ = self.group_feature_interaction(last_feat)
        last_feat = rearrange(last_feat, "b c v h w -> b v c h w", v=2)
        pose_features[-1] = last_feat
        return pose_features
    
    def forward(
        self,
        context: dict,
        features: Sequence
    ) -> tuple[Dict, Sequence]:
        """
        前向传播：使用单个 decoder 同时预测旋转和平移
        
        Args:
            context: 包含 image, intrinsics, extrinsics 等信息的字典
            features: 预提取的特征（本实现中未使用，保持接口一致）
        
        Returns:
            context: 更新后的 context，包含 _enhancer_outputs
            features: 原始 features（未修改）
        """
        # 构建输入
        if self.cfg.input_data == "image":
            input_data = context["image"]  # [B, V, 3, H, W]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        
        # 可选：添加归一化坐标
        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]),
                    size=input_data.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                ).view_as(input_data)
            input_data = torch.cat([input_data, norm_xy], dim=2)
        
        # Reshape: [B, V, C, H, W] -> [B*V, C, H, W]
        B, V = input_data.shape[:2]
        input_data = input_data.reshape(B * V, *input_data.shape[2:])
        
        # Encoder
        pose_features = self.pose_encoder(input_data)
        pose_features = self._get_pose_feature(pose_features)
        
        # 可选：深度预测
        inv_depth_map_based = None
        if self.depth_branch is not None:
            inv_depth_map_based = self.depth_branch(
                pose_features[self.feat_index]
            )
        
        # 可选：组特征交互
        if self.group_feature_interaction is not None:
            pose_features = self._group_feature_interaction_apply(
                pose_features
            )
        
        # Decoder：同时预测旋转和平移
        # 注意：复用 PoseDecoderRotation 时不需要 rot_context
        decoder_output = self.pose_decoder(
            pose_features,
            context['intrinsics'],
            rot_context=None
        )
        
        # 判断是否为多级监督输出（list of tuples）
        is_multi_stage = (
            isinstance(decoder_output, list) and
            len(decoder_output) > 0 and
            isinstance(decoder_output[0], (tuple, list))
        )
        
        if is_multi_stage:
            # 多级监督：处理每个预测
            all_predictions = []
            for stage_output in decoder_output:
                pred_01, pred_10 = self._process_single_prediction(
                    stage_output, context
                )
                all_predictions.append((pred_01, pred_10))
            
            # 训练时返回所有预测，推理时返回最后一个
            if self.training:
                # 将所有预测存储到 _enhancer_outputs
                pred_01_list = [p[0] for p in all_predictions]
                pred_10_list = [p[1] for p in all_predictions]
                
                # 获取 GT 位姿
                gt_pose_0to1 = None
                if "extrinsics" in context:
                    extrinsics_aligned = align_world_to_view0(
                        context["extrinsics"]
                    )
                    if extrinsics_aligned.shape[1] >= 2:
                        gt_pose_0to1 = relative_pose_0_to_1(
                            extrinsics_aligned
                        )
                
                context["_enhancer_outputs"] = {
                    "pred_pose_0to1": pred_01_list,
                    "pred_pose_1to0": pred_10_list,
                    "gt_pose_0to1": gt_pose_0to1,
                    "is_multi_stage": True,
                }
            else:
                # 推理时只返回最后一个预测
                pred_01, pred_10 = all_predictions[-1]
                gt_pose_0to1 = None
                if "extrinsics" in context:
                    extrinsics_aligned = align_world_to_view0(
                        context["extrinsics"]
                    )
                    if extrinsics_aligned.shape[1] >= 2:
                        gt_pose_0to1 = relative_pose_0_to_1(
                            extrinsics_aligned
                        )
                
                context["_enhancer_outputs"] = {
                    "pred_pose_0to1": pred_01,
                    "pred_pose_1to0": pred_10,
                    "gt_pose_0to1": gt_pose_0to1,
                    "is_multi_stage": False,
                }
        else:
            # 单级预测：原始逻辑
            pred_01, pred_10 = self._process_single_prediction(
                decoder_output, context
            )
            
            # 获取 GT 位姿
            gt_pose_0to1 = None
            if "extrinsics" in context:
                extrinsics_aligned = align_world_to_view0(
                    context["extrinsics"]
                )
                if extrinsics_aligned.shape[1] >= 2:
                    gt_pose_0to1 = relative_pose_0_to_1(
                        extrinsics_aligned
                    )
            
            context["_enhancer_outputs"] = {
                "pred_pose_0to1": pred_01,
                "pred_pose_1to0": pred_10,
                "gt_pose_0to1": gt_pose_0to1,
                "is_multi_stage": False,
            }
        
        return context, features
    
    def _process_single_prediction(
        self, decoder_output, context
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        处理单个 decoder 输出，返回 (pred_01, pred_10)
        
        Args:
            decoder_output: decoder 的输出（tuple 或 dict）
            context: 上下文字典
            
        Returns:
            (pred_01, pred_10): 两个方向的预测位姿
        """
        
        # 解析 decoder 输出
        # PoseDecoderRotation 返回 (rotation, translation, rot_log_var)
        if isinstance(decoder_output, dict):
            # Decoder 返回字典（支持更灵活的输出）
            rotation = decoder_output.get("rotation")
            translation = decoder_output.get("translation")
            rotation_log_var = decoder_output.get("rotation_log_var")
            translation_log_var = decoder_output.get("translation_log_var")
        elif isinstance(decoder_output, (tuple, list)):
            # Decoder 返回元组
            if len(decoder_output) == 2:
                rotation, translation = decoder_output
                rotation_log_var = None
                translation_log_var = None
            elif len(decoder_output) == 3:
                # PoseDecoderRotation 格式
                rotation, translation, rotation_log_var = decoder_output
                translation_log_var = None
            elif len(decoder_output) == 4:
                (rotation, translation, 
                 rotation_log_var, translation_log_var) = decoder_output
            else:
                raise ValueError(
                    f"Unexpected decoder output length: "
                    f"{len(decoder_output)}"
                )
        else:
            raise ValueError(
                f"Unexpected decoder output type: {type(decoder_output)}"
            )
        
        # 处理旋转输出格式
        if rotation.dim() >= 4 and rotation.shape[-2:] == (3, 3):
            # 输出是旋转矩阵 [B, F, 3, 3]
            R = rotation
            axisangle = None
        elif rotation.shape[-1] == 9:
            # 输出是 9D 旋转表示
            from src.model.enhancer.decoder.rotation_decoder import (
                rotation_9d_to_matrix
            )
            R = rotation_9d_to_matrix(rotation)
            axisangle = None
        else:
            # 输出是 axis-angle [B, F, 3]
            axisangle = rotation
            R_full = rot_from_axisangle(axisangle)
            R = R_full[..., :3, :3].contiguous()
        
        # 构建 4x4 位姿矩阵（只包含平移）
        pred_pose = self._get_RT_matrix(
            torch.zeros_like(translation),
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )
        
        # 构建旋转矩阵
        B_actual = R.shape[0]
        Fdim = R.shape[1] if R.dim() == 4 else 1
        eye = torch.eye(
            4, dtype=pred_pose.dtype, device=pred_pose.device
        ).unsqueeze(0).unsqueeze(0)
        pred_rot = eye.repeat(B_actual, Fdim, 1, 1)
        
        if R.dim() == 4:
            pred_rot[:, :, :3, :3] = R
        else:
            pred_rot[:, 0, :3, :3] = R
        
        # 组合：先旋转再平移（pred_pose @ pred_rot）
        pred_pose_final = pred_pose @ pred_rot
        
        # 分离双向预测
        pred_01, pred_10 = split_pred_relative_two_directions(
            pred_pose_final
        )
        
        return pred_01, pred_10

    def _so3_log(self, R: torch.Tensor) -> torch.Tensor:
        """SO(3) 对数映射：旋转矩阵 -> axis-angle"""
        tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cos_theta)
        
        vx = R[..., 2, 1] - R[..., 1, 2]
        vy = R[..., 0, 2] - R[..., 2, 0]
        vz = R[..., 1, 0] - R[..., 0, 1]
        v = torch.stack([vx, vy, vz], dim=-1)
        
        sin_theta = torch.sin(theta)
        scale = torch.where(
            sin_theta.abs() < 1e-6,
            torch.full_like(theta, 0.5),
            theta / (2.0 * sin_theta + 1e-9)
        )
        return scale.unsqueeze(-1) * v

class PoseJointEnhancerV2(PoseJointEnhancer):
    """
    使用 PoseDecoderDepthAwareV2 同时预测 R、T、深度图的 Enhancer
    支持输出 depth_map 和 depth_uncertainty
    注意：不支持多级监督模式
    """
    
    def _process_single_prediction(
        self, decoder_output, context
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        处理 PoseDecoderDepthAwareV2 的输出：
        (rotation, translation, depth_map, depth_uncertainty)
        
        Args:
            decoder_output: decoder 的输出（4 元组）
            context: 上下文字典
            
        Returns:
            (pred_01, pred_10): 两个方向的预测位姿
        """
        
        # 解析 4 个返回值
        if isinstance(decoder_output, (tuple, list)):
            if len(decoder_output) != 6:
                raise ValueError(
                    f"Expected 6 outputs from PoseDecoderDepthAwareV2, "
                    f"got {len(decoder_output)}"
                )
            (rotation, translation, 
             depth_map, depth_uncertainty, 
             last_features_0, last_features_1) = decoder_output
        else:
            raise ValueError(
                f"Unexpected decoder output type: {type(decoder_output)}"
            )
        
        # 存储深度图到实例变量（稍后放入 context）
        self._current_depth_map = depth_map
        self._current_depth_uncertainty = depth_uncertainty
        
        # 处理旋转 (axis-angle -> 旋转矩阵)
        axisangle = rotation  # [B, F, 1, 3]
        R_full = rot_from_axisangle(axisangle)
        R = R_full[..., :3, :3].contiguous()
        
        # 构建 4x4 位姿矩阵（只包含平移）
        pred_pose = self._get_RT_matrix(
            torch.zeros_like(translation),
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )
        
        # 构建旋转矩阵
        B_actual = R.shape[0]
        Fdim = R.shape[1] if R.dim() == 4 else 1
        eye = torch.eye(
            4, dtype=pred_pose.dtype, device=pred_pose.device
        ).unsqueeze(0).unsqueeze(0)
        pred_rot = eye.repeat(B_actual, Fdim, 1, 1)
        
        if R.dim() == 4:
            pred_rot[:, :, :3, :3] = R
        else:
            pred_rot[:, 0, :3, :3] = R
        
        # 组合：先旋转再平移
        pred_pose_final = pred_pose @ pred_rot
        
        # 分离双向预测
        pred_01, pred_10 = split_pred_relative_two_directions(
            pred_pose_final
        )
        
        return pred_01, pred_10
    
    def forward(
        self,
        context: dict,
        features: Sequence
    ) -> tuple[Dict, Sequence]:
        """
        前向传播：同时预测 R、T、深度图
        
        Args:
            context: 包含 image, intrinsics, extrinsics 等信息的字典
            features: 预提取的特征（本实现中未使用，保持接口一致）
        
        Returns:
            context: 更新后的 context，包含 _enhancer_outputs
            features: 原始 features（未修改）
        """
        # 构建输入
        if self.cfg.input_data == "image":
            input_data = context["image"]  # [B, V, 3, H, W]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        
        # 可选：添加归一化坐标
        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]),
                    size=input_data.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                ).view_as(input_data)
            input_data = torch.cat([input_data, norm_xy], dim=2)
        
        # Reshape: [B, V, C, H, W] -> [B*V, C, H, W]
        B, V = input_data.shape[:2]
        input_data = input_data.reshape(B * V, *input_data.shape[2:])
        
        # Encoder
        pose_features = self.pose_encoder(input_data)
        pose_features = self._get_pose_feature(pose_features)
        
        # 可选：深度预测 (来自独立分支)
        inv_depth_map_based = None
        if self.depth_branch is not None:
            inv_depth_map_based = self.depth_branch(
                pose_features[self.feat_index]
            )
        
        # 可选：组特征交互
        if self.group_feature_interaction is not None:
            pose_features = self._group_feature_interaction_apply(
                pose_features
            )
        
        # Decoder：同时预测旋转、平移、深度图
        decoder_output = self.pose_decoder(
            pose_features,
            context['intrinsics'],
            rot_context=None
        )
        
        # 处理输出
        pred_01, pred_10 = self._process_single_prediction(
            decoder_output, context
        )
        
        # 获取 GT 位姿
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(
                context["extrinsics"]
            )
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(
                    extrinsics_aligned
                )
        
        # 组装输出
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "gt_pose_0to1": gt_pose_0to1,
            "is_multi_stage": False,
            # 新增深度图输出
            "depth_map": self._current_depth_map,
            "depth_uncertainty": self._current_depth_uncertainty,
        }
        
        return context, features

class PoseHierarchicalHomoEnhancer(PoseSeparateEnhancer):
    def _init_model(self, cfg: PoseEnhancerCfg):
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](**cfg.pose_encoder)
        
        # 应用rotation_mode配置
        self.stage1_mode = getattr(cfg, "rotation_stage1_mode", "full")
        
        self.pose_decoder_rotation = POSE_DECODERS[cfg.pose_decoder_rotation["name"]](**cfg.pose_decoder_rotation)
        
        # Optional finer rotation stage (e.g., stride=16 with feat_index=-2)
        self.pose_decoder_rotation_fine = None
        if getattr(cfg, "pose_decoder_rotation_fine", None):
            self.pose_decoder_rotation_fine = POSE_DECODERS[cfg.pose_decoder_rotation_fine["name"]](
                **cfg.pose_decoder_rotation_fine)
        
        # Stage2 decoder (精细旋转+平移)
        self.pose_decoder = POSE_DECODERS[cfg.pose_decoder["name"]](**cfg.pose_decoder)
        self.feat_index = cfg.pose_decoder.get("feat_index", -2)
        self.pose_decoder_name = cfg.pose_decoder["name"]
    
        
        if cfg.feat_fusion:
            feat_fusion_cfg = dict(cfg.feat_fusion)
            feat_fusion_cfg.update(num_ch_enc=self.pose_encoder.num_ch_enc)
            self.feat_fusion = FEAT_FUSION[feat_fusion_cfg["name"]](**feat_fusion_cfg)
        else:
            self.feat_fusion = None
            
        if cfg.feat_attn:
            feat_attn_cfg = dict(cfg.feat_attn)
            self.feat_attn = PairwiseFeatAttention(**feat_attn_cfg)
        else:
            self.feat_attn = None
        # Prepare fusion blocks for the needed adjacent pairs along the path:
        # merge [-1] (idx+1) -> [-2] (idx), then [-2] -> [-3], ... until feat_index
        # Flag to enable/disable upsample + feature interaction (configurable)
        self.enable_upsample_and_feature_interaction = bool(
            getattr(cfg, "enable_upsample_and_feature_interaction", True)
        )
        self._adjacent_fuse = None
        self.view_interactions = None
        if self.enable_upsample_and_feature_interaction:
            num_ch = list(self.pose_encoder.num_ch_enc)
            n_levels = len(num_ch)
            # Build fusion blocks for the full path needed by both the fine-rotation stage and final decoder
            target_final = self.feat_index if self.feat_index >= 0 else n_levels + self.feat_index
            target_fine = None
            if self.pose_decoder_rotation_fine is not None and hasattr(self.pose_decoder_rotation_fine, "feat_index"):
                fi = int(self.pose_decoder_rotation_fine.feat_index)
                target_fine = fi if fi >= 0 else n_levels + fi
            min_target = target_final if target_fine is None else min(target_final, target_fine)
            self._adjacent_fuse = nn.ModuleDict()
            if 0 <= min_target < n_levels - 1:
                for i in range(min_target, n_levels - 1):
                    c_i = int(num_ch[i])
                    c_ip1 = int(num_ch[i + 1])
                    self._adjacent_fuse[str(i)] = nn.Sequential(
                        nn.Conv2d(c_i + c_ip1, c_i, kernel_size=3, padding=1, bias=False),
                        nn.BatchNorm2d(c_i),
                        nn.ReLU(inplace=True),
                    )
            # Optional view interaction per fused level
            vi_cfg = getattr(cfg, "view_interaction", None)
            self.view_interactions = nn.ModuleDict()
            if vi_cfg and 0 <= min_target < n_levels:
                vi_cfg = dict(vi_cfg)
                vi_type = vi_cfg.pop("type", "3d_conv")
                for i in range(min_target, n_levels - 1):
                    vi_channels = int(num_ch[i])
                    self.view_interactions[str(i)] = VIEW_INTERACTION[vi_type](
                        channels=vi_channels, **vi_cfg)
        # Optional: CCL enhancement for translation features at final decoder level
        self.enable_trans_ccl_enhance = bool(getattr(cfg, "enable_trans_ccl_enhance", False))
        self.trans_flow_encoder = None
        self.trans_ccl = None
        if self.enable_trans_ccl_enhance:
            # Flow encoder to inject flow (2ch) into feature channel space at final target level
            num_ch = list(self.pose_encoder.num_ch_enc)
            n_levels = len(num_ch)
            final_idx = self.feat_index if self.feat_index >= 0 else n_levels + self.feat_index
            c_final = int(num_ch[final_idx])
            self.trans_flow_encoder = nn.Conv2d(2, c_final, kernel_size=3, padding=1, bias=True)
            # Build CCL module (global by default)
            self.trans_ccl = CCL_Module(ccl_mode="local", 
                                        return_bidir=True, 
                                        return_fused=True,
                                        softmax_scale=1,
                                        kernel_size=3,
                                        dilation=1,
                                        tile_h=5,
                                        tile_w=5)

        self.group_feature_interaction_rotation = None
        self.group_feature_interaction_translation = None
        
        if bool(getattr(cfg, "group_feature_interaction", False)):
            channel_num = self.pose_encoder.num_ch_enc[self.feat_index]
            self.group_feature_interaction_rotation = EfficientConv3DViewFusion(
                channels=int(channel_num),
                num_views=2,
                cross_view_strength='medium',
                use_intra_att=True,
                view_branch=True,
                view_fused=False,
            )
            self.group_feature_interaction_translation = EfficientConv3DViewFusion(
                channels=int(channel_num),
                num_views=2,
                cross_view_strength='medium',
                use_intra_att=True,
                view_branch=True,
                view_fused=False,
            )
        self.use_raw_features = bool(getattr(cfg, "use_raw_features", False))
        assert self.pose_decoder.use_raw_features == self.use_raw_features
        
        # 控制特征warping功能的开关（默认启用以保持向后兼容）
        self.enable_feature_warping = bool(
            getattr(cfg, "enable_feature_warping", True)
        )
        
        self.use_dynamic_warp = bool(getattr(cfg, "use_dynamic_warp", False))
        self.dynamic_warp_margin = int(getattr(cfg, "dynamic_warp_margin", 10))
        
        # 初始化 ViT encoder（可选）
        self.vit_encoder = None
        self.vit_projector = None
        if getattr(cfg, "vit_encoder", None):
            from reloc3r.reloc3r_relpose import (
                Reloc3rRelpose
            )
            from reloc3r.vit_encoder import (
                extract_encoder_from_reloc3r
            )
            from .encoder.vit_feature_projector import (
                VitFeatureProjector
            )
            
            vit_cfg = dict(cfg.vit_encoder)
            model_path = vit_cfg.pop("model_path", None)
            img_size = vit_cfg.get("img_size", 512)
            fusion_layers = vit_cfg.get("fusion_layers", [3, 4])
            from_huggingface = vit_cfg.get("from_huggingface", False)
            
            # 加载并提取 encoder
            if from_huggingface:
                # 从 Hugging Face Hub 加载
                print(
                    f"Loading ViT encoder from Hugging Face: "
                    f"{model_path}..."
                )
                reloc3r = Reloc3rRelpose.from_pretrained(
                    model_path, img_size=img_size
                )
                self.vit_encoder = extract_encoder_from_reloc3r(reloc3r)
                print("✓ Loaded from Hugging Face Hub")
            else:
                # 从本地文件加载
                print(f"Loading ViT encoder from local: {model_path}...")
                reloc3r = Reloc3rRelpose(img_size=img_size)
                state_dict = torch.load(
                    model_path, map_location="cpu"
                )
                reloc3r.load_state_dict(state_dict)
                self.vit_encoder = extract_encoder_from_reloc3r(reloc3r)
                print("✓ Loaded from local file")
            
            # 冻结 ViT encoder
            for param in self.vit_encoder.parameters():
                param.requires_grad = False
            self.vit_encoder.eval()
            print("✓ ViT encoder frozen")
            
            # 创建投影模块
            target_channels = []
            target_strides = []
            for layer_idx in fusion_layers:
                target_channels.append(
                    int(self.pose_encoder.num_ch_enc[layer_idx])
                )
                # layer3: stride=16, layer4: stride=32
                target_strides.append(2 ** (layer_idx + 1))
            
            self.vit_projector = VitFeatureProjector(
                vit_embed_dim=self.vit_encoder.enc_embed_dim,
                target_channels=target_channels,
                patch_size=self.vit_encoder.patch_size,
                target_strides=target_strides,
                fusion_layers=fusion_layers,
            )
            
            # 更新 encoder 通道数（融合后通道数翻倍）
            updated_ch = list(self.pose_encoder.num_ch_enc)
            for layer_idx in fusion_layers:
                updated_ch[layer_idx] *= 2
            self.pose_encoder.num_ch_enc = np.array(updated_ch)
            print(f"Updated num_ch_enc: {self.pose_encoder.num_ch_enc}")
            
        self.depth_branch = None
        if bool(getattr(cfg, "depth_branch", False)):
            self.depth_branch = DepthHeadUpsample(
                in_channels=self.pose_encoder.num_ch_enc[self.feat_index])
    def _get_pose_feature(self, pose_feature):
        if self.feat_attn is not None:
            # 优化：减少重排列，使用 view/reshape 代替 rearrange
            last_feat = pose_feature[-1]
            B = last_feat.shape[0] // 2
            # reshape 比 rearrange 快
            last_feat_5d = last_feat.view(B, 2, *last_feat.shape[1:])
            attn_out = self.feat_attn(last_feat_5d)
            # 残差连接：直接 reshape 回去
            pose_feature[-1] = (attn_out.view_as(last_feat) + last_feat)
        
        if self.feat_fusion is not None:
            pose_feature = self.feat_fusion(pose_feature)
        return pose_feature
    
    def _extract_vit_features(
        self, images: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        提取 ViT 特征
        
        Args:
            images: [B, V, 3, H, W] 或 [B*V, 3, H, W]
        
        Returns:
            vit_features: [B*V, N, C]
            true_shapes: [B*V, 2]
        """
        if self.vit_encoder is None:
            return None, None
        
        if images.dim() == 5:
            B, V, C, H, W = images.shape
            images_flat = images.reshape(B * V, C, H, W)
        else:
            images_flat = images
        
        # 准备 true_shape
        H, W = images_flat.shape[-2:]
        true_shapes = torch.tensor(
            [[H, W]] * images_flat.shape[0],
            dtype=torch.int32,
            device=images_flat.device
        )
        
        # ViT 需要原始像素值 [0, 1]，不需要额外归一化
        with torch.no_grad():
            vit_feats, _, _ = self.vit_encoder(
                images_flat, true_shapes
            )
        
        return vit_feats, true_shapes
    
    def _visualize_features_pca(
        self, features: torch.Tensor, h: int, w: int
        ) -> np.ndarray:
        """
        使用 PCA 将高维特征降维到 3 维并可视化为 RGB 图像
        
        参数:
            features: (N, C) 特征张量
            h, w: 空间尺寸
        
        返回:
            np.ndarray: (h, w, 3) RGB 图像，值域 [0, 255]
        """
        feat_np = features.cpu().numpy()
        
        # PCA 降维到 3 维
        pca = PCA(n_components=3)
        feat_pca = pca.fit_transform(feat_np)
        
        # Reshape 到空间维度
        feat_pca = feat_pca.reshape(h, w, 3)
        
        # 归一化到 [0, 255]
        for i in range(3):
            channel = feat_pca[:, :, i]
            min_val = channel.min()
            max_val = channel.max()
            if max_val > min_val:
                feat_pca[:, :, i] = (
                    (channel - min_val) / (max_val - min_val) * 255
                )
            else:
                feat_pca[:, :, i] = 0
        
        return feat_pca.astype(np.uint8)
    
    def _visualize_feature_channels(
        self, features: torch.Tensor, h: int, w: int, num_channels: int = 32
    ) -> np.ndarray:
        """
        可视化多个特征通道
        
        参数:
            features: (N, C) 特征张量
            h, w: 空间尺寸
            num_channels: 显示前多少个通道
        
        返回:
            np.ndarray: 网格排列的特征图
        """
        feat_np = features.cpu().numpy()
        C = feat_np.shape[1]
        
        # Reshape 为 (C, h, w)
        feat_maps = feat_np.T.reshape(C, h, w)
        
        # 选择前 num_channels 个通道
        num_channels = min(num_channels, C)
        feat_maps = feat_maps[:num_channels]
        
        # 计算网格布局
        n_cols = 8
        n_rows = (num_channels + n_cols - 1) // n_cols
        
        # 创建画布
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(n_cols * 2, n_rows * 2)
        )
        axes = (
            axes.flatten() if num_channels > 1 else [axes]
        )
        
        for i in range(num_channels):
            ax = axes[i]
            feat_map = feat_maps[i]
            
            # 归一化
            vmin, vmax = feat_map.min(), feat_map.max()
            if vmax > vmin:
                feat_map_norm = (feat_map - vmin) / (vmax - vmin)
            else:
                feat_map_norm = np.zeros_like(feat_map)
            
            ax.imshow(feat_map_norm, cmap='viridis')
            ax.set_title(f'Ch {i}', fontsize=8)
            ax.axis('off')
        
        # 隐藏多余的子图
        for i in range(num_channels, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        # 转换为图像
        fig.canvas.draw()
        img = np.frombuffer(
            fig.canvas.tostring_rgb(), dtype=np.uint8
        )
        w_fig, h_fig = fig.canvas.get_width_height()
        img = img.reshape(h_fig, w_fig, 3)
        plt.close(fig)
        
        return img
    
    def _get_wrapped_features(
        self, pose_features, intrinsics, axisangle, R_gt=None, feat_index=-1
    ):
        """
        只计算最后一个特征的 wrapped features
        支持动态尺寸变换（可选）
        """
        if not getattr(self, 'enable_feature_warping', True):
            return pose_features, None, None
        
        # 支持 axisangle 或直接传入旋转矩阵 R_gt
        if axisangle is None and R_gt is None:
            return pose_features, None, None
        wrapped_features_all = []
        valids = []
        
        # 预计算一次，避免循环内重复
        if R_gt is not None:
            R0 = (R_gt[:, 0] if (R_gt.dim() == 4 and 
                  R_gt.shape[-2:] == (3, 3)) else R_gt)
        
        last_feat = pose_features[feat_index]
        if last_feat.dim() == 4:
            B = last_feat.shape[0] // 2
            feats_lv = last_feat.view(B, 2, *last_feat.shape[1:])
        else:
            feats_lv = last_feat
            
        if R_gt is not None:
            B_actual = feats_lv.size(0)
            aa0 = torch.zeros(
                B_actual, 3, 
                device=feats_lv.device, 
                dtype=feats_lv.dtype
            )
        
        # 检查是否启用动态尺寸（可通过配置控制）
        use_dynamic = self.use_dynamic_warp
        
        if use_dynamic:
            # 使用动态尺寸 warp
            wrapped_last_feat, valid_warped, metadata = (
                homo_rot_features_indoor(
                    feats_lv[:, 0], 
                    intrinsics[:, 0], 
                    intrinsics[:, 1], 
                    aa0, 
                    R_gt=R0.detach(),
                    use_dynamic_size=True,
                    margin=self.dynamic_warp_margin
                )
            )
            
            # Padding features1 对齐
            feat1_padded, feat1_mask = pad_features_to_match(
                feats_lv[:, 1], metadata
            )
            
            # Stack 配对
            pair_lv = torch.stack(
                [wrapped_last_feat, feat1_padded], dim=1
            )
            pose_features[feat_index] = pair_lv
            
            # 合并 valid masks
            valid_combined = valid_warped * feat1_mask
            return pose_features, [valid_combined],metadata
        else:
            # 保持原有行为（固定尺寸）
            wrapped_last_feat, valid, metadata = homo_rot_features_indoor(
                feats_lv[:, 0], 
                intrinsics[:, 0], 
                intrinsics[:, 1], 
                aa0, 
                R_gt=R0.detach(),
                use_dynamic_size=False
            )
            pair_lv = torch.stack(
                [wrapped_last_feat, feats_lv[:, 1]], dim=1
            )
            pose_features[feat_index] = pair_lv
            return pose_features, [valid], metadata

    def _get_wrapped_features_backup(self, pose_features, intrinsics, axisangle, R_gt=None):
        # 支持 axisangle 或直接传入旋转矩阵 R_gt
        if axisangle is None and R_gt is None:
            return pose_features, None
        wrapped_features_all = []
        valids = []
        
        # 预计算一次，避免循环内重复
        if R_gt is not None:
            R0 = (R_gt[:, 0] if (R_gt.dim() == 4 and 
                  R_gt.shape[-2:] == (3, 3)) else R_gt)
        
        for lvl, feat in enumerate(pose_features):
            # 优化：减少条件判断，使用 view 代替 rearrange
            if feat.dim() == 4:
                B = feat.shape[0] // 2
                feats_lv = feat.view(B, 2, *feat.shape[1:])
            else:
                feats_lv = feat
            
            if R_gt is not None:
                B_actual = feats_lv.size(0)
                aa0 = torch.zeros(B_actual, 3, 
                                 device=feats_lv.device, 
                                 dtype=feats_lv.dtype)
                wrapped0_lv, valid = homo_rot_features(
                    feats_lv[:, 0], intrinsics[:, 0], 
                    intrinsics[:, 1], aa0, R_gt=R0.detach())
            else:
                wrapped0_lv, valid = homo_rot_features(
                    feats_lv[:, 0], intrinsics[:, 0], 
                    intrinsics[:, 1], axisangle[:, 0].detach(), R_gt=None)
            
            # 优化：直接 stack 而不是先 list 再拼接
            pair_lv = torch.stack([wrapped0_lv, feats_lv[:, 1]], dim=1)
            wrapped_features_all.append(pair_lv)
            valids.append(valid)
        return wrapped_features_all, valids
    
    def _swap_views_in_context(self, context: Dict) -> Dict:
        """
        Create a shallow-copied context dict with views swapped: 0<->1.
        Also remap gt_pose_0to1 to original gt_pose_1to0 for correct supervision.
        """
        ctx = dict(context)
        if "image" in ctx and ctx["image"] is not None:
            ctx["image"] = ctx["image"][:, [1, 0]]
        if "intrinsics" in ctx and ctx["intrinsics"] is not None:
            ctx["intrinsics"] = ctx["intrinsics"][:, [1, 0]]
        if "near" in ctx and ctx["near"] is not None:
            ctx["near"] = ctx["near"][:, [1, 0]]
        if "far" in ctx and ctx["far"] is not None:
            ctx["far"] = ctx["far"][:, [1, 0]]
        if "norm_xy" in ctx and ctx["norm_xy"] is not None:
            nx = ctx["norm_xy"]
            if nx.dim() >= 5:
                ctx["norm_xy"] = nx[:, [1, 0]]
        if "gt_pose_1to0" in ctx and ctx["gt_pose_1to0"] is not None:
            tmp_gt_pose_0to1 = ctx["gt_pose_0to1"] 
            ctx["gt_pose_0to1"] = ctx["gt_pose_1to0"]
            ctx["gt_pose_1to0"] = tmp_gt_pose_0to1
        if "gt_depth1" in ctx and ctx["gt_depth1"] is not None:
            tmp_gt_depth0 = ctx["gt_depth0"]
            ctx["gt_depth0"] = ctx["gt_depth1"]
            ctx["gt_depth1"] = tmp_gt_depth0
        return ctx
    
    def _group_feature_interaction(self, pose_features, mode:str = "rotation"):
        """""
        Group feature interaction
        Now just support -1 level
        """
        last_feat = pose_features[-1]
        if last_feat.dim() == 4:
            last_feat = rearrange(last_feat, "(b v) c h w -> b c v h w", v=2)
        elif last_feat.dim() == 5:
            last_feat = rearrange(last_feat, "b v c h w -> b c v h w")
        if mode == "rotation":
            last_feat, _ = self.group_feature_interaction_rotation(last_feat)
        elif mode == "translation":
            last_feat, _ = self.group_feature_interaction_translation(last_feat)
        else:
            raise ValueError(f"Invalid mode: {mode}")
        last_feat = rearrange(last_feat, "b c v h w -> b v c h w", v=2)
        pose_features[-1] = last_feat
        return pose_features
    
    def _prepare_rot_context(self, axisangle, rot_matrix, log_var):
        """
        Flatten axisangle/log_var to [B,3] vectors; derive axisangle from rotation matrix if needed.
        """
        axis_vec = None
        if axisangle is not None:
            axis_vec = axisangle.view(axisangle.shape[0], -1, 3)[:, 0]
        elif rot_matrix is not None:
            rot_use = rot_matrix
            if rot_use.dim() == 4:
                rot_use = rot_use[:, 0]
            axis_vec = self._so3_log(rot_use)
        log_vec = None
        if log_var is not None:
            log_vec = log_var.view(log_var.shape[0], -1, 3)[:, 0]
        return axis_vec, log_vec
    
    def _build_rot_context_vector(self, axis_vec, log_vec, batch_size):
        if axis_vec is None:
            return None
        if log_vec is None:
            log_vec = torch.zeros_like(axis_vec)
        return torch.cat([axis_vec, log_vec], dim=-1)
    
    def _compute_combined_uncertainty(
        self,
        rot0_log_var,
        rot1_log_var,
        R1,
        direction_idx=0
    ):
        """
        计算组合不确定性: Sigma_total = Sigma1 + R1 @ Sigma0 @ R1^T
        
        Args:
            rot0_log_var: [B, F, 1, 3] coarse 不确定性（log variance）
            rot1_log_var: [B, F, 1, 3] refined 不确定性（log variance）
            R1: [B, F, 3, 3] refined 旋转矩阵
            direction_idx: 0 for 0->1, 1 for 1->0
        
        Returns:
            combined_log_var: [B, 3] 组合后的 log variance
        """
        if rot0_log_var is None or rot1_log_var is None or R1 is None:
            return None
        
        # 提取指定方向
        lv0 = rot0_log_var.view(rot0_log_var.shape[0], -1, 3)[
            :, direction_idx
        ]
        lv1 = rot1_log_var.view(rot1_log_var.shape[0], -1, 3)[
            :, direction_idx
        ]
        R1_use = R1[:, direction_idx] if R1.dim() == 4 else R1
        
        # 计算组合不确定性
        var0 = lv0.exp()
        var1 = lv1.exp()
        Sigma0 = torch.diag_embed(var0)
        Sigma1 = torch.diag_embed(var1)
        
        R1_detached = R1_use.detach()
        Sigma0_rot = torch.bmm(
            torch.bmm(R1_detached, Sigma0.detach()),
            R1_detached.transpose(-2, -1)
        )
        Sigma_total = Sigma1 + Sigma0_rot
        var_total = torch.diagonal(Sigma_total, dim1=-2, dim2=-1)
        combined_log_var = (var_total + 1e-8).log()
        
        return combined_log_var
    
    def _predict_rotation(
        self, 
        pose_features, 
        intrinsics, 
        rot_context=None
    ) -> dict:
        """
        执行旋转预测（coarse + refine），支持单/多 stage。
        
        Args:
            pose_features: 姿态特征
            intrinsics: 相机内参
            rot_context: 旋转上下文（可选）
            
        Returns:
            dict with:
                - is_multi_stage: bool，是否为多级监督
                - R0_list: list of [B, F, 3, 3]，coarse 旋转列表
                - R1_list: list of [B, F, 3, 3]，refined 旋转列表
                - axisangle0_list: list，coarse axis-angle 列表
                - axisangle1_list: list，refined axis-angle 列表
                - rot0_log_var_list: list，coarse 不确定性列表
                - rot1_log_var_list: list，refined 不确定性列表
        """
        # Stage 0: coarse rotation
        use_rot_ctx_input = getattr(
            self.pose_decoder_rotation, "use_rot_context", False
        )
        
        decoder_output = self.pose_decoder_rotation(
            pose_features, intrinsics, rot_context=rot_context
        )
        
        # 判断是否为多 stage
        is_multi_stage = (
            isinstance(decoder_output, list) and
            len(decoder_output) > 0 and
            isinstance(decoder_output[0], (tuple, list))
        )
        
        R0_list = []
        R1_list = []
        axisangle0_list = []
        axisangle1_list = []
        rot0_log_var_list = []
        rot1_log_var_list = []
        
        if is_multi_stage:
            # 多级监督：对每个 stage 都进行 coarse + refine
            for stage_idx, stage_output in enumerate(decoder_output):
                # 解析 coarse rotation
                rot0_or_axisangle0, _, rot0_log_var = stage_output
                
                # 转换为旋转矩阵
                if (rot0_or_axisangle0.dim() >= 4 and 
                    rot0_or_axisangle0.shape[-2:] == (3, 3)):
                    R0 = rot0_or_axisangle0.contiguous()
                    axisangle0 = None
                else:
                    axisangle0 = rot0_or_axisangle0
                    R0_full = rot_from_axisangle(axisangle0)
                    R0 = R0_full[..., :3, :3].contiguous()
                
                R0_list.append(R0)
                axisangle0_list.append(axisangle0)
                rot0_log_var_list.append(rot0_log_var)
                
                # Warp features with R0
                pose_features_warped, _, metadata = (
                    self._get_wrapped_features(
                        pose_features, intrinsics, None, R_gt=R0,
                        feat_index=self.pose_decoder_rotation.feat_index
                    )
                )
                
                # Prepare context for refine stage
                rot_context_stage = None
                if use_rot_ctx_input:
                    rot_ctx, rot_log = self._prepare_rot_context(
                        axisangle0, R0, rot0_log_var
                    )
                    rot_context_stage = self._build_rot_context_vector(
                        rot_ctx, rot_log, pose_features[0].shape[0]
                    )
                
                # Stage 1: refine rotation
                if self.pose_decoder_rotation_fine is not None:
                    # 使用独立的 fine decoder
                    use_fine_rot_ctx = getattr(
                        self.pose_decoder_rotation_fine, 
                        "use_rot_context", 
                        False
                    )
                    fine_rot_ctx = (
                        rot_context_stage if use_fine_rot_ctx else None
                    )
                    
                    rot1_output = self.pose_decoder_rotation_fine(
                        pose_features_warped,
                        intrinsics[:, 1:2].repeat(1, 2, 1, 1),
                        rot_context=fine_rot_ctx,
                    )
                    
                    # 处理可能的多级输出（fine decoder 也可能是多级）
                    if isinstance(rot1_output, list):
                        rot1_output = rot1_output[-1]
                    
                    rot1_or_axisangle1, _, rot1_log_var = rot1_output
                else:
                    # 使用共享 decoder 进行 refine
                    rot1_output = self.pose_decoder_rotation(
                        pose_features_warped,
                        (intrinsics[:, 1:2].repeat(1, 2, 1, 1) 
                         if metadata is None else 
                         metadata['K1_adjusted_norm'][:, None, :, :]
                         .repeat(1, 2, 1, 1)),
                        rot_context=(
                            rot_context_stage.detach() 
                            if rot_context_stage is not None else None
                        ),
                    )
                    
                    # 处理可能的多级输出
                    if isinstance(rot1_output, list):
                        rot1_output = rot1_output[-1]
                    
                    rot1_or_axisangle1, _, rot1_log_var = rot1_output
                
                # 转换为旋转矩阵
                if (rot1_or_axisangle1.dim() >= 4 and 
                    rot1_or_axisangle1.shape[-2:] == (3, 3)):
                    R1 = rot1_or_axisangle1.contiguous()
                    axisangle1 = None
                else:
                    axisangle1 = rot1_or_axisangle1
                    R1_full = rot_from_axisangle(axisangle1)
                    R1 = R1_full[..., :3, :3].contiguous()
                
                R1_list.append(R1)
                axisangle1_list.append(axisangle1)
                rot1_log_var_list.append(rot1_log_var)
        else:
            # 单级预测：执行原有逻辑
            rot0_or_axisangle0, _, rot0_log_var = decoder_output
            
            # 转换为旋转矩阵
            if (rot0_or_axisangle0.dim() >= 4 and 
                rot0_or_axisangle0.shape[-2:] == (3, 3)):
                R0 = rot0_or_axisangle0.contiguous()
                axisangle0 = None
            else:
                axisangle0 = rot0_or_axisangle0
                R0_full = rot_from_axisangle(axisangle0)
                R0 = R0_full[..., :3, :3].contiguous()
            
            R0_list.append(R0)
            axisangle0_list.append(axisangle0)
            rot0_log_var_list.append(rot0_log_var)
            
            # Warp features
            pose_features_warped, _, metadata = (
                self._get_wrapped_features(
                    pose_features, intrinsics, None, R_gt=R0,
                    feat_index=self.pose_decoder_rotation.feat_index \
                        if self.pose_decoder_rotation_fine is None else self.pose_decoder_rotation_fine.feat_index
                )
            )
            
            # Prepare context
            rot_context_stage = None
            if use_rot_ctx_input:
                rot_ctx, rot_log = self._prepare_rot_context(
                    axisangle0, R0, rot0_log_var
                )
                rot_context_stage = self._build_rot_context_vector(
                    rot_ctx, rot_log, pose_features[0].shape[0]
                )
            
            # Refine
            if self.pose_decoder_rotation_fine is not None:
                use_fine_rot_ctx = getattr(
                    self.pose_decoder_rotation_fine, 
                    "use_rot_context", 
                    False
                )
                fine_rot_ctx = (
                    rot_context_stage if use_fine_rot_ctx else None
                )
                
                rot1_or_axisangle1, _, rot1_log_var = (
                    self.pose_decoder_rotation_fine(
                        pose_features_warped,
                        intrinsics[:, 1:2].repeat(1, 2, 1, 1),
                        rot_context=fine_rot_ctx,
                    )
                )
            else:
                rot1_or_axisangle1, _, rot1_log_var = (
                    self.pose_decoder_rotation(
                        pose_features_warped,
                        (intrinsics[:, 1:2].repeat(1, 2, 1, 1) 
                         if metadata is None else 
                         metadata['K1_adjusted_norm'][:, None, :, :]
                         .repeat(1, 2, 1, 1)),
                        rot_context=(
                            rot_context_stage.detach() 
                            if rot_context_stage is not None else None
                        ),
                    )
                )
            
            # 转换为旋转矩阵
            if (rot1_or_axisangle1.dim() >= 4 and 
                rot1_or_axisangle1.shape[-2:] == (3, 3)):
                R1 = rot1_or_axisangle1.contiguous()
                axisangle1 = None
            else:
                axisangle1 = rot1_or_axisangle1
                R1_full = rot_from_axisangle(axisangle1)
                R1 = R1_full[..., :3, :3].contiguous()
            
            R1_list.append(R1)
            axisangle1_list.append(axisangle1)
            rot1_log_var_list.append(rot1_log_var)
        
        return {
            'is_multi_stage': is_multi_stage,
            'R0_list': R0_list,
            'R1_list': R1_list,
            'axisangle0_list': axisangle0_list,
            'axisangle1_list': axisangle1_list,
            'rot0_log_var_list': rot0_log_var_list,
            'rot1_log_var_list': rot1_log_var_list,
        }
    def _compute_noise_rotation(self, R_gt: torch.Tensor, sigma_deg: float = 3.0) -> torch.Tensor:
        """
        Compute the noise rotation for the given rotation matrix.
        """
        B = R_gt.shape[0]
        log_var_oracle = log_var_for_noise(
            noise_type="gaussian",
            sigma_deg=sigma_deg,
            batch_size=B,
            oracle_mode="fixed",
            device=R_gt.device
        )
        noise_rotation = sample_so3_gaussian_noise(B, sigma_deg=sigma_deg, device=R_gt.device)
        return noise_rotation@R_gt, noise_rotation, log_var_oracle
     
    def _forward_once_direction(self, context: Dict) -> Dict:
        """
        Run the full 0->1 pipeline for the given context view ordering.
        Returns a dict of enhancer outputs for this direction only.
        """
        # Build input
        if self.cfg.input_data == "image":
            input_data = context["image"]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        
        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            # 优化：避免不必要的插值和拼接
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]), 
                    size=input_data.shape[-2:], 
                    mode="bilinear", 
                    align_corners=False
                ).view_as(input_data)
            # 使用原地拼接，减少内存分配
            input_data = torch.cat([input_data, norm_xy], dim=2)
        
        # 优化：使用 reshape 代替 rearrange（更快）
        B, V = input_data.shape[:2]
        input_data = input_data.reshape(B * V, *input_data.shape[2:])
        
        pose_features = self.pose_encoder(input_data)
        
        # 提取并融合 ViT 特征
        if self.vit_encoder is not None and self.vit_projector is not None:
            vit_feats, true_shapes = self._extract_vit_features(
                context["image_vit"]
            )
            
            # Debug: 可视化 ViT 特征
            if False and vit_feats is not None:
                # 只处理第一个视图
                feat_0 = vit_feats[0]  # (N, C)
                
                # 推断空间尺寸
                N = feat_0.shape[0]
                patch_size = self.vit_encoder.patch_size
                true_h, true_w = true_shapes[0].tolist()
                h = true_h // patch_size
                w = true_w // patch_size
                
                # 确保 N == h * w
                if N == h * w:
                    # 创建输出目录
                    output_dir = "debug_output"
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # PCA 可视化
                    pca_img = self._visualize_features_pca(
                        feat_0, h, w
                    )
                    
                    # 通道可视化
                    channels_img = self._visualize_feature_channels(
                        feat_0, h, w, num_channels=32
                    )
                    
                    # 获取原始图像 (取第一个 batch 的第一个视图)
                    img_tensor = context["image"][0, 0]  # [3, H, W]
                    img_np = img_tensor.cpu().numpy()
                    img_np = np.transpose(img_np, (1, 2, 0))
                    img_np = (img_np * 255).astype(np.uint8)
                    
                    # 拼接可视化结果
                    target_width = 800
                    
                    # Resize 原始图像
                    img_h, img_w = img_np.shape[:2]
                    orig_h = int(img_h * target_width / img_w)
                    orig_resized = cv2.resize(
                        img_np, (target_width, orig_h)
                    )
                    
                    # Resize PCA 图
                    pca_w = target_width // 2 - 10
                    pca_h = int(h * pca_w / w)
                    pca_resized = cv2.resize(
                        pca_img, (pca_w, pca_h)
                    )
                    
                    # Resize 通道网格图
                    ch_w = target_width // 2 - 10
                    ch_h = int(
                        channels_img.shape[0] * ch_w / 
                        channels_img.shape[1]
                    )
                    ch_resized = cv2.resize(
                        channels_img, (ch_w, ch_h)
                    )
                    
                    # 确保两个下方图像高度一致
                    max_h = max(pca_h, ch_h)
                    if pca_h < max_h:
                        pad = max_h - pca_h
                        pca_resized = np.pad(
                            pca_resized, ((0, pad), (0, 0), (0, 0)),
                            constant_values=255
                        )
                    if ch_h < max_h:
                        pad = max_h - ch_h
                        ch_resized = np.pad(
                            ch_resized, ((0, pad), (0, 0), (0, 0)),
                            constant_values=255
                        )
                    
                    # 水平拼接下方两张图
                    white_sep = np.ones(
                        (max_h, 20, 3), dtype=np.uint8
                    ) * 255
                    bottom_row = np.hstack(
                        [pca_resized, white_sep, ch_resized]
                    )
                    
                    # 垂直拼接上下两行
                    white_bar = np.ones(
                        (20, target_width, 3), dtype=np.uint8
                    ) * 255
                    final_img = np.vstack(
                        [orig_resized, white_bar, bottom_row]
                    )
                    
                    # 保存拼接结果
                    output_path = os.path.join(
                        output_dir, "vit_features_combined.png"
                    )
                    cv2.imwrite(
                        output_path,
                        cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
                    )
                    print(
                        f"[DEBUG] ViT features saved to "
                        f"{output_path}"
                    )
            
            # 投影并融合到 ResNet 特征
            pose_features = self.vit_projector.fuse_features(
                pose_features, vit_feats, true_shapes
            )
        
        pose_features = self._get_pose_feature(pose_features)
        pose_features_base = list(pose_features)
        # Stage 1: coarse rotation（支持返回 axisangle 或 9D->R）
        # if self.group_feature_interaction_rotation is not None:
        #     pose_features = self._group_feature_interaction(pose_features, mode="rotation")
            
        inv_depth_map_based = None
        if self.depth_branch is not None:
            inv_depth_map_based = self.depth_branch(
                pose_features[self.feat_index]
            )
        
        # 使用新的旋转预测方法（支持多 stage 密集监督）
        rot_pred_result = self._predict_rotation(
            pose_features, 
            context['intrinsics'], 
            rot_context=None
        )
        
        is_multi_stage_rot = rot_pred_result['is_multi_stage']
        
        # 使用最后一个 stage 的预测用于后续平移预测
        R0 = rot_pred_result['R0_list'][-1]
        R1 = rot_pred_result['R1_list'][-1]
        axisangle0 = rot_pred_result['axisangle0_list'][-1]
        axisangle1 = rot_pred_result['axisangle1_list'][-1]
        rot0_log_var = rot_pred_result['rot0_log_var_list'][-1]
        rot1_log_var = rot_pred_result['rot1_log_var_list'][-1]

        trans_pose_features = None
        gt_pose_0to1 = context.get("gt_pose_0to1", None)
        use_pred_mask_tf = None
        noise_rotation = None  # initialise here; may be overwritten in GT branch
        
        # 优化：预先计算默认旋转，避免重复计算
        R0_use = R0[:, 0] if R0.dim() == 4 else R0
        # 当使用 pose_decoder_rotation_fine 时，平移预测只使用 R0
        if R1 is not None and self.stage1_mode == "full":
            R1_use = R1[:, 0] if R1.dim() == 4 else R1
            # 优化：使用 bmm 代替 einsum（更快）
            R_default = torch.bmm(R1_use, R0_use)
        else:
            R_default = R0_use
            
        if gt_pose_0to1 is not None:
            # 使用矩阵进行教师引导评分
            # 当使用 pose_decoder_rotation_fine 时，平移预测只使用 R0
            if R1 is not None and self.stage1_mode == "full":
                # 优化：使用 bmm 代替 einsum
                R1_use = R1[:, 0] if R1.dim() == 4 else R1
                R_pred = torch.bmm(R1_use, R0_use)
            else:
                R_pred = R0_use
            R_pred = R_pred.detach()
            R_gt = gt_pose_0to1[..., :3, :3]
            # Schedules
            step_val = context.get("global_step", None)
            global_step_val = int(step_val.item()) if (torch.is_tensor(step_val)) else int(step_val) if step_val is not None else 0
            warmup_steps = int(getattr(self.cfg, "trans_gate_warmup_steps", 0) or 0)
            anneal_steps = int(getattr(self.cfg, "trans_use_gt_anneal_steps", 0) or 0)
            if not self.training:
                warmup_steps = 0
                anneal_steps = 0
            # Angle threshold schedule (deg)
            tau0 = float(getattr(self.cfg, "trans_gate_tau_start_deg", 20.0))
            tau1 = float(getattr(self.cfg, "trans_gate_tau_end_deg", 5.0))
            r = 1.0 if anneal_steps <= 0 else min(1.0, max(0.0, (global_step_val - warmup_steps) / float(max(1, anneal_steps))))
            tau = tau0 + (tau1 - tau0) * r
            # Teacher forcing prob schedule (prob of using GT)
            p0 = float(getattr(self.cfg, "trans_gate_tf_start", 1.0))
            p1 = float(getattr(self.cfg, "trans_gate_tf_end", 0.0))
            p_tf = p0 + (p1 - p0) * r
            # 评测时强制使用预测值，避免GT污染
            if not self.training:
                tau = 180.0  # 设置极大阈值，确保总是 ang < tau
                p_tf = 0.0   # 不使用GT的概率100%
            # Debug flag: force GT
            force_gt = bool(getattr(self.cfg, "debug_translation_use_gt_rotation", False))
            # Decide per-sample rotation to use
            B = R_gt.shape[0]
            if (self.training and global_step_val < warmup_steps) or force_gt:
                # 预热期：全部使用GT
                use_pred_mask_tf = torch.zeros(
                    B, dtype=torch.bool, device=R_gt.device)
            elif p_tf <= 0.0:
                # 退火完成（p_tf=0）：强制100%使用预测，忽略tau阈值
                use_pred_mask_tf = torch.ones(
                    B, dtype=torch.bool, device=R_gt.device)
            else:
                # 退火期：基于误差和随机采样混合使用
                ang = self._geodesic_angle_deg(R_pred, R_gt)  # [B]
                by_err = (ang < tau)
                bern = torch.rand_like(ang) > p_tf  # True -> try predicted
                use_pred_mask_tf = by_err & bern
            mask = use_pred_mask_tf.view(-1, 1, 1)
            R_use = torch.where(mask, R_pred, R_gt)
            # 从配置读取参数，提供默认值
            noise_enabled = bool(
                getattr(self.cfg, "rotation_noise_enabled", False)
            )
            sigma_deg = float(
                getattr(self.cfg, "rotation_noise_sigma_deg", 3.0)
            )
            # 综合条件：training + force_gt + config开关
            if self.training and noise_enabled:
                R_use, noise_rotation, _ = self._compute_noise_rotation(
                    R_use, sigma_deg=sigma_deg
                )
            else:
                noise_rotation = None

            # just for debug
            trans_pose_features, valid_masks, metadata_trans = self._get_wrapped_features(
                pose_features_base,
                context['intrinsics'],
                None,
                R_gt=R_use,
                feat_index=self.pose_decoder.feat_index
            )
            # Fuse to final decoder feat_index for translation
            if self.enable_upsample_and_feature_interaction:
                final_target = self.feat_index if self.feat_index >= 0 else len(trans_pose_features) + self.feat_index
                trans_pose_features = self._upsample_and_feature_interaction(trans_pose_features, target_idx=final_target)
        else:
            # 没有GT时：使用预测旋转进行warping
            trans_pose_features, valid_masks, metadata_trans = self._get_wrapped_features(
                pose_features_base,
                context['intrinsics'],
                None,
                R_gt=R_default,
                feat_index=self.pose_decoder.feat_index
            )
                        
        # just for debug
        # homo_rot(
        #     context["image"][0, 0],
        #     context["image"][0, 1],
        #     context["intrinsics"][0, 0],
        #     context["intrinsics"][0, 1],
        #     R_use[0],  # R_use[0]
        #     save_path=(
        #         "homo_rot.png"
        #     ),
        #     alpha=0.5,
        #     flow12=(locals().get("flow12", None)[0]
        #             if locals().get("flow12", None) is not None else None),
        #     flow21=(locals().get("flow21", None)[0]
        #             if locals().get("flow21", None) is not None else None),
        # )
        # exit()

        # Build rotation context for translation:
        rot_context_vec = None
        rot_log_var_vec = None
        use_pred_mask = None  # Per-sample mask: True if predicted R used
        
        # 确定实际使用的旋转（teacher forcing选择的或纯预测的）
        if gt_pose_0to1 is not None and use_pred_mask_tf is not None:
            # Teacher forcing was applied, R_use contains mix of pred/GT
            R_total = R_use
            use_pred_mask = use_pred_mask_tf
        else:
            # No teacher forcing: all samples use predicted rotation
            R_total = R_default
            use_pred_mask = torch.ones(
                R_total.shape[0], dtype=torch.bool, device=R_total.device
            )
        
        # 提取 R1_use 用于不确定性传播
        if R1 is not None:
            R1_use = R1[:, 0] if R1.dim() == 4 else R1
        
        rot_context_vec = self._so3_log(R_total)

        # Compute uncertainty based on rotation prediction uncertainty
        predict_rot_unc = getattr(
            self.cfg, "predict_rot_uncertainty", False
        ) or getattr(
            self.pose_decoder_rotation, "predict_rot_uncertainty", False
        )
        
        if predict_rot_unc and rot0_log_var is not None:
            lv0 = rot0_log_var.view(rot0_log_var.shape[0], -1, 3)[:, 0]
            if rot1_log_var is not None and R1 is not None and self.stage1_mode == "full":
                lv1 = rot1_log_var.view(rot1_log_var.shape[0], -1, 3)[:, 0]
                # 优化：使用 exp_() 原地操作
                var0 = lv0.exp()
                var1 = lv1.exp()
                Sigma0 = torch.diag_embed(var0)
                Sigma1 = torch.diag_embed(var1)
                # 优化：使用 bmm 链式调用代替 einsum（更快）
                R1_detached = R1_use.detach()
                Sigma0_rot = torch.bmm(
                    torch.bmm(R1_detached, Sigma0.detach()),
                    R1_detached.transpose(-2, -1)
                )
                Sigma_total = Sigma1 + Sigma0_rot
                var_total = torch.diagonal(Sigma_total, dim1=-2, dim2=-1)
                rot_log_var_vec = (var_total + 1e-8).log()
            else:
                rot_log_var_vec = lv0
            
            # Per-sample: for GT-used samples, set very low uncertainty
            if use_pred_mask is not None:
                # 优化：避免 full_like，直接使用标量广播
                rot_log_var_vec = torch.where(
                    use_pred_mask.view(-1, 1),
                    rot_log_var_vec,
                    torch.tensor(-5.0, device=rot_log_var_vec.device, 
                                dtype=rot_log_var_vec.dtype),
                )

        rot_context_input = None
        predict_trans_unc = getattr(
            self.cfg, "predict_trans_uncertainty", False
        ) or getattr(
            self.pose_decoder, "use_rot_context", False
        )
        use_rot_ctx = getattr(self.pose_decoder, "use_rot_context", False)
        
        if use_rot_ctx and rot_context_vec is not None:
            # Only include uncertainty in context if trans decoder uses it
            if predict_trans_unc:
                if rot_log_var_vec is None:
                    rot_log_var_vec = torch.zeros_like(rot_context_vec)
                rot_context_combined = torch.cat(
                    [rot_context_vec, rot_log_var_vec], dim=-1
                )
            else:
                # If trans doesn't use uncertainty, just pass rotation
                rot_context_combined = torch.cat(
                    [rot_context_vec, torch.zeros_like(rot_context_vec)],
                    dim=-1
                )
            rot_context_input = rot_context_combined.detach()
        if self.pose_decoder_name == "pose_decoder_depth_aware":
            axisangle_res, translation, inv_depth_map, score_map = self.pose_decoder(
                trans_pose_features, context['intrinsics'][:,1:2].repeat(1,2,1,1) if metadata_trans is None else metadata_trans['K1_adjusted_norm'][:,None,:,:].repeat(1,2,1,1), 
                valid_masks, rot_context=rot_context_input)
        else:
            axisangle_res, translation = self.pose_decoder(
                trans_pose_features, context['intrinsics'][:,1:2].repeat(1,2,1,1) if metadata_trans is None else metadata_trans['K1_adjusted_norm'][:,None,:,:].repeat(1,2,1,1))
            inv_depth_map = None
            score_map = None
        assert inv_depth_map_based is None or inv_depth_map is None, \
            "inv_depth_map_based and inv_depth_map cannot be both not None"
            
        if self.stage1_mode == "yaw_only" and self.pose_decoder_rotation_fine is None:
            decoupled_rot_trans = False
        elif self.stage1_mode == "yaw_only" and self.pose_decoder_rotation_fine is not None:
            decoupled_rot_trans = True
        elif self.stage1_mode == "full":
            decoupled_rot_trans = True
        axisangle_use = torch.zeros_like(axisangle_res) \
            if decoupled_rot_trans and noise_rotation is None else axisangle_res
        pred_pose = self._get_RT_matrix(
            axisangle_use,
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )
        
        pred_pose_final = pred_pose
        # 将 R0/R1 嵌入 4x4
        B = R0.shape[0]
        Fdim = R0.shape[1] if R0.dim() == 4 else 1
        eye = torch.eye(4, dtype=pred_pose.dtype, device=pred_pose.device).unsqueeze(0).unsqueeze(0)
        pred_rot_coarse0 = eye.repeat(B, Fdim, 1, 1)
        if R0.dim() == 4:
            pred_rot_coarse0[:, :, :3, :3] = R0
        else:
            pred_rot_coarse0[:, 0, :3, :3] = R0
        pred_rot_coarse1 = None
        if R1 is not None:
            F1 = R1.shape[1] if R1.dim() == 4 else 1
            pred_rot_coarse1 = eye.repeat(B, F1, 1, 1)
            if R1.dim() == 4:
                pred_rot_coarse1[:, :, :3, :3] = R1
            else:
                pred_rot_coarse1[:, 0, :3, :3] = R1
            pred_pose_final = pred_pose_final @ pred_rot_coarse1.detach()

        pred_pose_final = pred_pose_final @ pred_rot_coarse0.detach()
        
        # Apply noise rotation if enabled
        # R_use = noise_rotation @ R_gt (from line 1976-1977)
        # We want pred_pose to predict the residual that cancels the noise
        if noise_rotation is not None:
            # Build 4x4 matrix with R_use (which already contains the noise)
            R_use_4x4 = torch.eye(
                4, dtype=pred_pose.dtype, device=pred_pose.device
            ).unsqueeze(0).repeat(B, 1, 1)
            R_use_4x4[:, :3, :3] = R_use
            pred_pose_final[:, 0] = pred_pose[:, 0] @ R_use_4x4
        
        pred_01, pred_10 = split_pred_relative_two_directions(pred_pose_final)
        eo = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "pred_rot_coarse_0to1": pred_rot_coarse0[:, 0],
            "pred_rot_coarse_1to0": pred_rot_coarse0[:, 1],
            "inv_depth_map": inv_depth_map,
            "inv_depth_map_based": inv_depth_map_based,
            "score_map": score_map,
        }
        
        # 如果是多级监督，添加所有阶段的旋转预测
        if is_multi_stage_rot:
            # 保存所有阶段的 coarse 和 refined 旋转预测
            all_R0_4x4 = []
            all_R1_4x4 = []
            
            for idx, (R0_stage, R1_stage) in enumerate(
                zip(
                    rot_pred_result['R0_list'], 
                    rot_pred_result['R1_list']
                )
            ):
                # 将 R0 嵌入 4x4
                B = R0_stage.shape[0]
                Fdim = R0_stage.shape[1] if R0_stage.dim() == 4 else 1
                eye_stage = torch.eye(
                    4, dtype=R0_stage.dtype, device=R0_stage.device
                ).unsqueeze(0).unsqueeze(0)
                
                R0_4x4 = eye_stage.repeat(B, Fdim, 1, 1)
                if R0_stage.dim() == 4:
                    R0_4x4[:, :, :3, :3] = R0_stage
                else:
                    R0_4x4[:, 0, :3, :3] = R0_stage
                all_R0_4x4.append(R0_4x4)
                
                # 将 R1 嵌入 4x4
                if R1_stage is not None:
                    F1 = R1_stage.shape[1] if R1_stage.dim() == 4 else 1
                    R1_4x4 = eye_stage.repeat(B, F1, 1, 1)
                    if R1_stage.dim() == 4:
                        R1_4x4[:, :, :3, :3] = R1_stage
                    else:
                        R1_4x4[:, 0, :3, :3] = R1_stage
                    all_R1_4x4.append(R1_4x4)
                else:
                    all_R1_4x4.append(None)
            
            # 保存所有 stage 的 coarse 和 refined 旋转
            eo["all_pred_rot_coarse_0to1"] = [
                r[:, 0] for r in all_R0_4x4
            ]
            eo["all_pred_rot_coarse_1to0"] = [
                r[:, 1] for r in all_R0_4x4
            ]
            
            if all(r is not None for r in all_R1_4x4):
                eo["all_pred_rot_refined_0to1"] = [
                    r[:, 0] for r in all_R1_4x4
                ]
                eo["all_pred_rot_refined_1to0"] = [
                    r[:, 1] for r in all_R1_4x4
                ]
            
            # 保存不确定性信息（如果有）
            if rot_pred_result['rot0_log_var_list'][0] is not None:
                eo["all_rot0_log_var_0to1"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 0] 
                    if lv is not None else None
                    for lv in rot_pred_result['rot0_log_var_list']
                ]
                eo["all_rot0_log_var_1to0"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 1] 
                    if lv is not None and lv.shape[1] >= 2 else None
                    for lv in rot_pred_result['rot0_log_var_list']
                ]
            
            if (rot_pred_result['rot1_log_var_list'][0] is not None and
                all(lv is not None for lv in 
                    rot_pred_result['rot1_log_var_list'])):
                eo["all_rot1_log_var_0to1"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 0]
                    for lv in rot_pred_result['rot1_log_var_list']
                ]
                eo["all_rot1_log_var_1to0"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 1]
                    if lv.shape[1] >= 2 else None
                    for lv in rot_pred_result['rot1_log_var_list']
                ]
                
                # 计算组合不确定性（refined = R1 @ R0）
                eo["all_rot_combined_log_var_0to1"] = []
                eo["all_rot_combined_log_var_1to0"] = []
                
                for stage_idx in range(len(rot_pred_result['R0_list'])):
                    rot0_lv = rot_pred_result['rot0_log_var_list'][stage_idx]
                    rot1_lv = rot_pred_result['rot1_log_var_list'][stage_idx]
                    R1 = rot_pred_result['R1_list'][stage_idx]
                    
                    # 0->1 方向
                    combined_0to1 = self._compute_combined_uncertainty(
                        rot0_lv, rot1_lv, R1, direction_idx=0
                    )
                    eo["all_rot_combined_log_var_0to1"].append(combined_0to1)
                    
                    # 1->0 方向（如果有）
                    if (rot0_lv is not None and rot0_lv.shape[1] >= 2 and 
                        R1 is not None and R1.shape[1] >= 2):
                        combined_1to0 = self._compute_combined_uncertainty(
                            rot0_lv, rot1_lv, R1, direction_idx=1
                        )
                        eo["all_rot_combined_log_var_1to0"].append(
                            combined_1to0
                        )
                    else:
                        eo["all_rot_combined_log_var_1to0"].append(None)
            
            eo["is_multi_stage_rot"] = True
        else:
            eo["is_multi_stage_rot"] = False
        # Only pass uncertainty to loss if rotation uncertainty is enabled
        if predict_rot_unc:
            # Final combined uncertainty (for translation)
            if rot_context_vec is not None:
                eo["rot_axisangle"] = rot_context_vec
            if rot_log_var_vec is not None:
                eo["rot_log_var"] = rot_log_var_vec
            
            # Stage-0 coarse uncertainty (for stage-wise supervision)
            if rot0_log_var is not None:
                rot0_log_var_out = rot0_log_var.view(
                    rot0_log_var.shape[0], -1, 3
                )[:, 0]  # [B, 3]
                eo["rot0_log_var_0to1"] = rot0_log_var_out
                if rot0_log_var.shape[1] >= 2:
                    eo["rot0_log_var_1to0"] = rot0_log_var.view(
                        rot0_log_var.shape[0], -1, 3
                    )[:, 1]
            
        if pred_rot_coarse1 is not None:
            eo["pred_rot_coarse_fine_0to1"] = pred_rot_coarse1[:, 0]
            eo["pred_rot_coarse_fine_1to0"] = pred_rot_coarse1[:, 1]
            
            # Stage-1 fine uncertainty (if exists)
            if predict_rot_unc and rot1_log_var is not None:
                rot1_log_var_out = rot1_log_var.view(
                    rot1_log_var.shape[0], -1, 3
                )[:, 0]  # [B, 3]
                eo["rot1_log_var_0to1"] = rot1_log_var_out
                if rot1_log_var.shape[1] >= 2:
                    eo["rot1_log_var_1to0"] = rot1_log_var.view(
                        rot1_log_var.shape[0], -1, 3
                    )[:, 1]
                
                # 保存组合不确定性
                if rot0_log_var is not None and pred_rot_coarse1 is not None:
                    combined_0to1 = self._compute_combined_uncertainty(
                        rot0_log_var, rot1_log_var,
                        pred_rot_coarse1[:, :, :3, :3], direction_idx=0
                    )
                    eo["rot_combined_log_var_0to1"] = combined_0to1
                    
                    if rot0_log_var.shape[1] >= 2:
                        combined_1to0 = self._compute_combined_uncertainty(
                            rot0_log_var, rot1_log_var,
                            pred_rot_coarse1[:, :, :3, :3], direction_idx=1
                        )
                        eo["rot_combined_log_var_1to0"] = combined_1to0
        return eo
    
    def _get_wrapped_features_reverse(self, pose_features, intrinsics, axisangle, R_gt=None):
        """
        Reverse-direction wrap: warp view-1 to view-0 using rotation 1->0, then pair as [feat0, wrapped1].
        
        可通过 self.enable_feature_warping 配置项关闭此功能
        """
        # 如果禁用了特征warping，直接返回原始特征
        if not getattr(self, 'enable_feature_warping', True):
            return pose_features, None
        
        if axisangle is None:
            return pose_features, None
        wrapped_features_all = []
        valids = []
        for lvl, feat in enumerate(pose_features):
            if feat.dim() == 4:
                feats_lv = rearrange(feat, "(b v) c h w -> b v c h w", v=2)
            else:
                feats_lv = feat
            # Use axisangle[:, 1] if available; otherwise fall back to inverse of [:, 0]
            try:
                axis_10 = axisangle[:, 1]
                use_inv = False
            except Exception:
                axis_10 = axisangle[:, 0]
                use_inv = True
            if use_inv:
                # rot_from_axisangle returns [B, 2, 4, 4] or [B, 1, 4, 4]; take 0 and invert
                R_full = rot_from_axisangle(axisangle)
                if R_full.dim() == 5:
                    R_full = R_full.squeeze(-3)
                R = R_full[:, 0, :3, :3].transpose(-2, -1).contiguous().detach()
                # homo_rot_features expects axisangle; approximate by direct R via R_gt
                wrapped1_lv, valid = homo_rot_features(
                    feats_lv[:, 1], intrinsics[:, 1],
                    intrinsics[:, 0], axis_10.detach(), R_gt=R)
            else:
                wrapped1_lv, valid = homo_rot_features(
                    feats_lv[:, 1], intrinsics[:, 1],
                    intrinsics[:, 0], axis_10.detach(), R_gt=R_gt)
            pair_lv = torch.stack([feats_lv[:, 0], wrapped1_lv], dim=1)  # [B,2,C,H,W]
            wrapped_features_all.append(pair_lv)
            valids.append(valid)
        return wrapped_features_all, valids
    
    def _so3_log(self, R: torch.Tensor) -> torch.Tensor:
        """
        Matrix logarithm on SO(3) returning axis-angle vector (shape [..., 3]).
        """
        # trace in [-1,3]
        tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cos_theta)
        # Skew-symmetric part
        vx = R[..., 2, 1] - R[..., 1, 2]
        vy = R[..., 0, 2] - R[..., 2, 0]
        vz = R[..., 1, 0] - R[..., 0, 1]
        v = torch.stack([vx, vy, vz], dim=-1)
        sin_theta = torch.sin(theta)
        # scale = theta / (2*sin(theta)); small-angle -> 0.5
        scale = torch.where(sin_theta.abs() < 1e-6, torch.full_like(theta, 0.5), theta / (2.0 * sin_theta + 1e-9))
        return (scale.unsqueeze(-1) * v)

    def _so3_exp(self, vec: torch.Tensor) -> torch.Tensor:
        """
        Matrix exponential on SO(3) from axis-angle vector (shape [..., 3]) to rotation matrix [..., 3, 3].
        """
        R4 = rot_from_axisangle(vec)[..., :3, :3]
        return R4

    def _slerp_rotation(self, R_start: torch.Tensor, R_end: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """
        Geodesic interpolation on SO(3): R(t) = exp(t * log(R_end R_start^T)) R_start
        t in [0,1]
        """
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=R_start.dtype, device=R_start.device)
        # Broadcast t to batch if needed
        while t.dim() < R_start.dim() - 2:
            t = t.unsqueeze(0)
        Rt = torch.einsum("...ij,...kj->...ik", R_end, R_start.transpose(-2, -1))
        v = self._so3_log(Rt)  # [..., 3]
        v_scaled = v * t
        R_step = self._so3_exp(v_scaled)  # [..., 3, 3]
        return torch.einsum("...ij,...jk->...ik", R_step, R_start)
    
    def _geodesic_angle_deg(self, R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
        """
        Geodesic angle between two rotation matrices (in degrees).
        Shapes: [...,3,3]
        """
        R_rel = torch.einsum("...ji,...jk->...ik", R_a, R_b)  # R_a^T R_b
        trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
        cos = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        ang = torch.acos(cos)
        return torch.rad2deg(ang)
    
    def _upsample_and_feature_interaction(self, pose_features, target_idx: int | None = None, start_from_idx: int | None = None):
        """
        Bottom-up sequential fusion from coarsest toward `feat_index`:
        - Fuse [-1]→[-2], then [-2]→[-3], ... until target `feat_index`
        - At each step: upsample higher level to current level size, concat+conv -> C_current
        - Apply optional view interaction per step
        - Return updated feature list with fused features at indices [target_idx ... start_from_idx]
        
        Args:
            pose_features: list of feature maps per level
            target_idx: fine level index to fuse down to (inclusive)
            start_from_idx: start i for adjacent fusion (defaults to n_levels-2).
                Only fuse pairs for i in [start_from_idx, target_idx] descending,
                preventing re-fusing levels already fused in a previous stage.
        """
        assert isinstance(pose_features, (list, tuple)) and len(pose_features) >= 2
        n_levels = len(pose_features)
        # Normalize feat_index to [0, n_levels-1]
        if target_idx is None:
            idx = self.feat_index if self.feat_index >= 0 else n_levels + self.feat_index
        else:
            idx = target_idx if target_idx >= 0 else n_levels + target_idx
        # Normalize start_from_idx
        start_i = (n_levels - 2) if (start_from_idx is None) else (start_from_idx if start_from_idx >= 0 else n_levels + start_from_idx)
        # If no coarser level to fuse from, skip
        if idx < 0 or idx >= n_levels - 1 or len(self._adjacent_fuse) == 0 or start_i < idx:
            return pose_features
        out = list(pose_features)
        # iterate from start_i down to target idx
        for i in range(start_i, idx - 1, -1):
            if str(i) not in self._adjacent_fuse:
                continue
            f_mid = out[i]        # [B,2,Cm,Hm,Wm]
            f_coarse = out[i + 1] # [B,2,Cc,Hc,Wc]
            b, v, cm, hm, wm = f_mid.shape
            f_mid_4d = rearrange(f_mid, "b v c h w -> (b v) c h w")
            f_coarse_4d = rearrange(f_coarse, "b v c h w -> (b v) c h w")
            f_coarse_up = F.interpolate(f_coarse_4d, size=(hm, wm), mode="bilinear", align_corners=False)
            fuse_block = self._adjacent_fuse[str(i)]
            fused_4d = fuse_block(torch.cat([f_mid_4d, f_coarse_up], dim=1))  # [B*V, Cm, Hm, Wm]
            fused = rearrange(fused_4d, "(b v) c h w -> b v c h w", v=v)
            # per-level view interaction (if configured)
            vi = None
            if hasattr(self, "view_interactions") and (str(i) in self.view_interactions):
                vi = self.view_interactions[str(i)]
            if vi is not None:
                fused = vi(fused)
            out[i] = fused
        return out
    
    def forward(
        self,
        context: dict,
        features: Sequence) -> tuple[Dict, Sequence]:
        
        # Run base direction (0->1) once
        eo_main = self._forward_once_direction(context)
        # Optional reverse pass during training; use its 0->1 as original 1->0
        enable_bidir_wrap = bool(getattr(self.cfg, "enable_bidir_wrap_train", False))
        eo_rev = None
        if enable_bidir_wrap and self.training:
            ctx_swapped = self._swap_views_in_context(context)
            eo_rev = self._forward_once_direction(ctx_swapped)
        # Align GT extrinsics to view0 for logging/eval
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(context["extrinsics"]) # [B, V, 4, 4]
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)  # [B, 4, 4]
        # Export enhancer outputs
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": eo_main["pred_pose_0to1"],
            "pred_pose_1to0": (eo_rev["pred_pose_0to1"] if (eo_rev is not None) else eo_main["pred_pose_1to0"]),
            "gt_pose_0to1": gt_pose_0to1,
            "pred_rot_coarse_0to1": eo_main["pred_rot_coarse_0to1"],
            "pred_rot_coarse_1to0": eo_rev["pred_rot_coarse_0to1"] if (eo_rev is not None) else eo_main["pred_rot_coarse_1to0"],
            "inv_depth_map": eo_main["inv_depth_map"], 
            "inv_depth_map_rev": eo_rev["inv_depth_map"] if (eo_rev is not None) else None,
            "inv_depth_map_based": eo_main["inv_depth_map_based"],
            "inv_depth_map_based_rev": eo_rev["inv_depth_map_based"] if (eo_rev is not None) else None,
            "score_map": eo_main.get("score_map"),
        } 
        if "rot_axisangle" in eo_main:
            context["_enhancer_outputs"]["rot_axisangle"] = eo_main["rot_axisangle"]
        if "rot_log_var" in eo_main:
            context["_enhancer_outputs"]["rot_log_var"] = eo_main["rot_log_var"]
        if "rot0_log_var_0to1" in eo_main:
            context["_enhancer_outputs"]["rot0_log_var_0to1"] = eo_main["rot0_log_var_0to1"]
        if "rot0_log_var_1to0" in eo_main:
            context["_enhancer_outputs"]["rot0_log_var_1to0"] = eo_main["rot0_log_var_1to0"]
        if "rot1_log_var_0to1" in eo_main:
            context["_enhancer_outputs"]["rot1_log_var_0to1"] = eo_main["rot1_log_var_0to1"]
        if "rot1_log_var_1to0" in eo_main:
            context["_enhancer_outputs"]["rot1_log_var_1to0"] = eo_main["rot1_log_var_1to0"]
        if "pred_rot_coarse_fine_0to1" in eo_main:
            context["_enhancer_outputs"]["pred_rot_coarse_fine_0to1"] = eo_main["pred_rot_coarse_fine_0to1"]
        if eo_rev is not None and "pred_rot_coarse_fine_0to1" in eo_rev:
            context["_enhancer_outputs"]["pred_rot_coarse_fine_1to0"] = eo_rev["pred_rot_coarse_fine_0to1"]
        
        # 保存多级监督相关输出
        if eo_main.get("is_multi_stage_rot", False):
            context["_enhancer_outputs"]["is_multi_stage_rot"] = True
            
            # 保存所有阶段的旋转预测
            if "all_pred_rot_coarse_0to1" in eo_main:
                context["_enhancer_outputs"]["all_pred_rot_coarse_0to1"] = (
                    eo_main["all_pred_rot_coarse_0to1"]
                )
            if "all_pred_rot_coarse_1to0" in eo_main:
                context["_enhancer_outputs"]["all_pred_rot_coarse_1to0"] = (
                    eo_main["all_pred_rot_coarse_1to0"]
                )
            
            # 保存精细旋转（如果有）
            if "all_pred_rot_refined_0to1" in eo_main:
                context["_enhancer_outputs"]["all_pred_rot_refined_0to1"] = (
                    eo_main["all_pred_rot_refined_0to1"]
                )
            if "all_pred_rot_refined_1to0" in eo_main:
                context["_enhancer_outputs"]["all_pred_rot_refined_1to0"] = (
                    eo_main["all_pred_rot_refined_1to0"]
                )
            
            # 保存不确定性（如果有）
            if "all_rot0_log_var_0to1" in eo_main:
                context["_enhancer_outputs"]["all_rot0_log_var_0to1"] = (
                    eo_main["all_rot0_log_var_0to1"]
                )
            if "all_rot0_log_var_1to0" in eo_main:
                context["_enhancer_outputs"]["all_rot0_log_var_1to0"] = (
                    eo_main["all_rot0_log_var_1to0"]
                )
            if "all_rot1_log_var_0to1" in eo_main:
                context["_enhancer_outputs"]["all_rot1_log_var_0to1"] = (
                    eo_main["all_rot1_log_var_0to1"]
                )
            if "all_rot1_log_var_1to0" in eo_main:
                context["_enhancer_outputs"]["all_rot1_log_var_1to0"] = (
                    eo_main["all_rot1_log_var_1to0"]
                )
            if "all_rot_combined_log_var_0to1" in eo_main:
                context["_enhancer_outputs"]["all_rot_combined_log_var_0to1"] = (
                    eo_main["all_rot_combined_log_var_0to1"]
                )
            if "all_rot_combined_log_var_1to0" in eo_main:
                context["_enhancer_outputs"]["all_rot_combined_log_var_1to0"] = (
                    eo_main["all_rot_combined_log_var_1to0"]
                )
        else:
            context["_enhancer_outputs"]["is_multi_stage_rot"] = False
        
        return context, features

    def freeze(self, 
               encoder: bool = True, 
               rotation_decoders: bool = True, 
               final_decoder: bool = True, 
               fusion_modules: bool = True):
        """
        冻结模型的特定部分。
        Args:
            encoder: 是否冻结 pose_encoder
            rotation_decoders: 是否冻结旋转相关的 decoder (coarse & fine)
            final_decoder: 是否冻结最终的 translation/pose decoder
            fusion_modules: 是否冻结特征融合、注意力、CCL 及交互模块
        """
        
        def _set_requires_grad(module, requires_grad=False):
            if module is not None:
                for param in module.parameters():
                    param.requires_grad = requires_grad
                # 通常冻结也意味着进入 eval 模式（影响 BatchNorm/Dropout）
                if not requires_grad:
                    module.eval()

        # 1. 冻结 Encoder
        if encoder:
            _set_requires_grad(self.pose_encoder, False)
            print("=> Pose Encoder frozen.")

        # 2. 冻结旋转阶段的 Decoders
        if rotation_decoders:
            _set_requires_grad(self.pose_decoder_rotation, False)
            if self.pose_decoder_rotation_fine is not None:
                _set_requires_grad(self.pose_decoder_rotation_fine, False)
            print("=> Rotation Decoders frozen.")

        # 3. 冻结最终的 Translation/Pose Decoder
        if final_decoder:
            _set_requires_grad(self.pose_decoder, False)
            if self.depth_branch is not None:
                _set_requires_grad(self.depth_branch, False)
            print("=> Final Pose Decoder and Depth Branch frozen.")

        # 4. 冻结所有中间件和融合模块
        if fusion_modules:
            # 基础融合与注意力
            _set_requires_grad(self.feat_fusion, False)
            _set_requires_grad(self.feat_attn, False)
            
            # 分层融合块
            if hasattr(self, "_adjacent_fuse"):
                _set_requires_grad(self._adjacent_fuse, False)
            
            # 视图交互模块
            if hasattr(self, "view_interactions"):
                _set_requires_grad(self.view_interactions, False)
                
            # CCL 增强相关
            if self.enable_trans_ccl_enhance:
                _set_requires_grad(self.trans_flow_encoder, False)
                _set_requires_grad(self.trans_ccl, False)
            
            # Group Feature Interaction
            _set_requires_grad(self.group_feature_interaction_rotation, False)
            _set_requires_grad(self.group_feature_interaction_translation, False)
            print("=> All Fusion and Interaction modules frozen.")


# ---------------------------------------------------------------------------
# V2: refactored, phase-decomposed version of PoseHierarchicalHomoEnhancer.
# Bidirectional supervision (enable_bidir_wrap_train) is removed; both pose
# directions are derived from a single forward pass via
# split_pred_relative_two_directions (which is what V1 already does when bidir
# is disabled).  All modules (_init_model) and helper methods are inherited
# unchanged from V1.
# ---------------------------------------------------------------------------
class PoseHierarchicalHomoEnhancerV2(PoseHierarchicalHomoEnhancer):
    """Phase-decomposed re-implementation of PoseHierarchicalHomoEnhancer.

    The public interface (forward signature, context["_enhancer_outputs"] keys)
    is identical to V1.  The internal logic is split into eight narrow phase
    methods so that each can be unit-tested in isolation.

    Phase call graph (all called from _forward_once_direction_v2):
        _phase_inputs          → input_data  [B*V, C, H, W]
        _phase_features        → pose_features, pose_features_base,
                                  inv_depth_map_based
        _phase_rotation        → rot_result dict (R0, R1, log_var lists …)
        _phase_teacher_forcing → R_use, noise_rotation, use_pred_mask_tf
        _phase_trans_features  → trans_pose_features, valid_masks,
                                  metadata_trans
        _phase_rot_context     → rot_context_input, rot_context_vec,
                                  rot_log_var_vec, use_pred_mask
        _phase_translation     → axisangle_res, translation,
                                  inv_depth_map, score_map
        _phase_compose         → eo dict  (identical to V1 _forward_once_direction)
    """

    # ------------------------------------------------------------------
    # Phase 1 – input preparation
    # ------------------------------------------------------------------
    def _phase_inputs(self, context: Dict) -> torch.Tensor:
        """Prepare flat [B*V, C, H, W] input tensor from context."""
        if self.cfg.input_data == "image":
            input_data = context["image"]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")

        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]),
                    size=input_data.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).view_as(input_data)
            input_data = torch.cat([input_data, norm_xy], dim=2)

        B, V = input_data.shape[:2]
        return input_data.reshape(B * V, *input_data.shape[2:])

    # ------------------------------------------------------------------
    # Phase 2 – feature extraction & enhancement
    # ------------------------------------------------------------------
    def _phase_features(
        self, context: Dict, input_data: torch.Tensor
    ) -> tuple:
        """Run encoder, optional ViT fusion, attention and fusion modules.

        Returns:
            pose_features       : enhanced feature list (potentially 5-D per level)
            pose_features_base  : shallow copy saved before any rotation-specific
                                  processing (used later by the translation branch)
            inv_depth_map_based : [B, 1, H, W] or None  (from depth_branch)
        """
        pose_features = self.pose_encoder(input_data)

        if self.vit_encoder is not None and self.vit_projector is not None:
            vit_feats, true_shapes = self._extract_vit_features(
                context["image_vit"]
            )
            pose_features = self.vit_projector.fuse_features(
                pose_features, vit_feats, true_shapes
            )

        pose_features = self._get_pose_feature(pose_features)
        pose_features_base = list(pose_features)

        inv_depth_map_based = None
        if self.depth_branch is not None:
            inv_depth_map_based = self.depth_branch(
                pose_features[self.feat_index]
            )

        return pose_features, pose_features_base, inv_depth_map_based

    # ------------------------------------------------------------------
    # FM helpers
    # ------------------------------------------------------------------
    def _fm_decide_warp_rotation(
        self,
        R_accum: torch.Tensor,
        R_gt_views: torch.Tensor | None,
        k: int,
        N: int,
        global_step: int,
    ) -> torch.Tensor:
        """Return the rotation used for warping at FM step *k*.

        During training, with a probability that anneals from
        ``fm_rotation_tf_start`` to ``fm_rotation_tf_end``, the GT SLERP
        intermediate rotation ``slerp(I, R_gt, k/N)`` is used instead of
        the predicted ``R_accum``.
        """
        if not self.training or R_gt_views is None:
            return R_accum
        if getattr(self.cfg, "fm_rotation_residual_supervision", False):
            return R_accum

        warmup = int(getattr(self.cfg, "fm_rotation_tf_warmup", 0) or 0)
        anneal = int(getattr(self.cfg, "fm_rotation_tf_anneal", 0) or 0)
        p0 = float(getattr(self.cfg, "fm_rotation_tf_start", 1.0))
        p1 = float(getattr(self.cfg, "fm_rotation_tf_end", 0.0))

        r = (
            1.0 if anneal <= 0
            else min(1.0, max(0.0,
                              (global_step - warmup) / float(max(1, anneal))))
        )
        p_tf = p0 + (p1 - p0) * r

        if torch.rand(1).item() < p_tf:
            B = R_accum.shape[0]
            device = R_accum.device
            dtype = R_accum.dtype
            I3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(
                B, -1, -1
            )
            t_k = k / N
            # R_gt_views is [B, 3, 3] (from gt_pose_0to1[:, :3, :3])
            R_gt_0 = R_gt_views
            R_slerp_0 = self._slerp_rotation(I3, R_gt_0, t_k)
            R_warp = R_accum.clone()
            R_warp[:, 0] = R_slerp_0
            return R_warp

        return R_accum

    def _predict_rotation_fm(
        self,
        pose_features: list,
        intrinsics: torch.Tensor,
        context: Dict,
        rot_context=None,
    ) -> dict:
        """Flow-Matching-inspired iterative rotation prediction.

        Instead of a single coarse + refine pass the rotation is predicted
        in ``N`` small incremental steps.  Steps ``0 .. n_coarse-1`` use
        ``pose_decoder_rotation``; steps ``n_coarse .. N-1`` use
        ``pose_decoder_rotation_fine`` (falling back to the coarse decoder
        if the fine decoder is not defined).

        Returns a dict with the same V1-compatible keys as
        ``_predict_rotation`` plus FM-specific intermediate data.
        """
        cfg = self.cfg
        N = int(getattr(cfg, "fm_rotation_n_steps", 4) or 4)
        n_coarse = int(getattr(cfg, "fm_rotation_n_coarse", 3) or 3)

        # Resolve first feature to obtain B
        feat0 = pose_features[0]
        if feat0.dim() == 4:
            B = feat0.shape[0] // 2
        else:
            B = feat0.shape[0]
        device = feat0.device
        dtype = feat0.dtype

        # Per-view identity initialisation
        I3 = torch.eye(3, device=device, dtype=dtype)
        R_accum = (
            I3.unsqueeze(0).unsqueeze(0).expand(B, 2, -1, -1).contiguous()
        )

        # GT rotation (if available, for intra-loop teacher forcing)
        gt_pose = context.get("gt_pose_0to1", None)
        R_gt_views = gt_pose[..., :3, :3] if gt_pose is not None else None

        step_val = context.get("global_step", None)
        global_step_val = (
            int(step_val.item()) if torch.is_tensor(step_val)
            else int(step_val) if step_val is not None
            else 0
        )

        use_rot_ctx = getattr(
            self.pose_decoder_rotation, "use_rot_context", False
        )

        all_delta_R: list[torch.Tensor] = []
        all_R_accum: list[torch.Tensor] = []
        all_axisangle: list[torch.Tensor | None] = []
        all_log_var: list[torch.Tensor | None] = []
        # all_log_var_accum: list[torch.Tensor | None] = [] #Todo:按照现在逻辑，每次求解的log_var不需要累加，已经是预测和真值的不确定性了

        for step_k in range(N):
            # --- 1. Select decoder ---
            if step_k < n_coarse:
                decoder = self.pose_decoder_rotation
            else:
                decoder = (
                    self.pose_decoder_rotation_fine
                    if self.pose_decoder_rotation_fine is not None
                    else self.pose_decoder_rotation
                )

            # --- 2. Prepare features & intrinsics ---
            if step_k == 0:
                features_k = pose_features
                K_step = intrinsics
            else:
                R_warp = self._fm_decide_warp_rotation(
                    R_accum, R_gt_views, step_k, N, global_step_val,
                )
                features_k, _, metadata_k = self._get_wrapped_features(
                    pose_features, intrinsics, None,
                    R_gt=R_warp, feat_index=decoder.feat_index,
                )
                if metadata_k is not None:
                    K_step = (
                        metadata_k["K1_adjusted_norm"][:, None, :, :]
                        .repeat(1, 2, 1, 1)
                    )
                else:
                    K_step = intrinsics[:, 1:2].repeat(1, 2, 1, 1)
                
                # R_warp = self._fm_decide_warp_rotation(
                #     R_accum, R_gt_views, step_k, N, global_step_val,
                # )
                # features_k, _, metadata_k = self._get_wrapped_features(
                #     pose_features, intrinsics[:, 0:1].repeat(1, 2, 1, 1), None,
                #     R_gt=R_warp, feat_index=decoder.feat_index,
                # )
                # if metadata_k is not None:
                #     K_step = (
                #         metadata_k["K1_adjusted_norm"][:, None, :, :]
                #         .repeat(1, 2, 1, 1)
                #     )
                # else:
                #     K_step = intrinsics

            # --- 3. Prepare rot_context ---
            rot_ctx_k = None
            if use_rot_ctx and step_k > 0:
                axis_vec = self._so3_log(R_accum[:, 0])
                log_var = all_log_var[-1][:,0,0]
                rot_ctx_k = self._build_rot_context_vector(
                    axis_vec, log_var, B,
                )

            # --- 4. Call decoder ---
            step_fraction = step_k / N
            decoder_output = decoder(
                features_k, K_step,
                rot_context=rot_ctx_k,
                step_fraction=step_fraction,
            )

            if isinstance(decoder_output, list):
                decoder_output = decoder_output[-1]

            delta_rot_raw, _, log_var_k = decoder_output

            # --- 5. Convert to rotation matrix ---
            if (delta_rot_raw.dim() >= 4
                    and delta_rot_raw.shape[-2:] == (3, 3)):
                delta_R_k = delta_rot_raw.contiguous()
                axisangle_k = None
            else:
                axisangle_k = delta_rot_raw  # 由于会做特征对齐，所以需要除以步数 / (N - step_k)
                delta_R_k = rot_from_axisangle(axisangle_k)[
                    ..., :3, :3
                ].contiguous()

            # Reshape to [B, 2, 3, 3] if needed
            if delta_R_k.dim() == 3:
                delta_R_k = delta_R_k.unsqueeze(1)

            # --- 6. Accumulate per-view ---
            # Detach previous step so each step's loss only trains current
            # delta_R_k (progressive refinement); avoids gradient through
            # long chain. See e.g. staged refinement / step-wise FM.
            R_accum = torch.einsum(
                "bvij,bvjk->bvik", delta_R_k, R_accum.detach()
            )
            # log_var_accum = self._compute_combined_uncertainty(
            #     all_log_var_accum[-1], log_var_k, delta_R_k
            # ) if step_k > 0 else log_var_k[:,0,0]
            

            all_delta_R.append(delta_R_k)
            all_R_accum.append(R_accum.clone())
            all_axisangle.append(axisangle_k)
            all_log_var.append(log_var_k)
            # all_log_var_accum.append(log_var_accum)

        # ----- Build V1-compatible return dict -----
        R_coarse = all_R_accum[n_coarse - 1]  # [B, 2, 3, 3]
        if n_coarse < N:
            R_fine_delta = all_delta_R[n_coarse]
            fine_axisangle = all_axisangle[n_coarse]
            fine_log_var = all_log_var[n_coarse]
        else:
            R_fine_delta = None
            fine_axisangle = None
            fine_log_var = None

        coarse_log_var = all_log_var[n_coarse - 1]

        return {
            "is_multi_stage": False,
            "R0_list": [R_coarse],
            "R1_list": [R_fine_delta],
            "axisangle0_list": [all_axisangle[n_coarse - 1]], #Todo:这里应该用accm的R反求
            "axisangle1_list": [fine_axisangle],
            "rot0_log_var_list": [coarse_log_var],
            "rot1_log_var_list": [fine_log_var],
            # FM-specific
            "fm_enabled": True,
            "fm_all_R_accum": all_R_accum,
            "fm_all_delta_R": all_delta_R,
            "fm_all_log_var": all_log_var,
            # "fm_all_log_var_accum": all_log_var_accum,
            "fm_n_steps": N,
        }

    # ------------------------------------------------------------------
    # Phase 3 – rotation prediction
    # ------------------------------------------------------------------
    def _phase_rotation(
        self, pose_features: list, context: Dict
    ) -> dict:
        """Run rotation prediction (FM iterative or legacy V1 path).

        Dispatches to ``_predict_rotation_fm`` when
        ``cfg.fm_rotation_enabled`` is set, otherwise falls back to the
        inherited ``_predict_rotation``.
        """
        fm_enabled = bool(getattr(self.cfg, "fm_rotation_enabled", False))
        if fm_enabled:
            rot_result = self._predict_rotation_fm(
                pose_features, context["intrinsics"], context,
                rot_context=None,
            )
        else:
            rot_result = self._predict_rotation(
                pose_features, context["intrinsics"], rot_context=None,
            )

        R0 = rot_result["R0_list"][-1]
        R1 = rot_result["R1_list"][-1]
        rot_result["R0"] = R0
        rot_result["R1"] = R1
        rot_result["rot0_log_var"] = rot_result["rot0_log_var_list"][-1]
        rot_result["rot1_log_var"] = rot_result["rot1_log_var_list"][-1]

        R0_use = R0[:, 0] if R0.dim() == 4 else R0
        if R1 is not None and self.stage1_mode == "full":
            R1_use = R1[:, 0] if R1.dim() == 4 else R1
            R_default = torch.bmm(R1_use, R0_use)
        else:
            R_default = R0_use
        rot_result["R_default"] = R_default

        return rot_result

    # ------------------------------------------------------------------
    # Phase 4 – teacher-forcing gate
    # ------------------------------------------------------------------
    def _phase_teacher_forcing(
        self, rot_result: dict, context: Dict
    ) -> tuple:
        """Decide per-sample whether to use predicted or GT rotation.

        Returns:
            R_use          : [B, 3, 3]  selected rotation per sample
            noise_rotation : [B, 3, 3] or None
            use_pred_mask_tf: [B] bool tensor (True = prediction used) or None
                              None means no GT was available (all pred)
        """
        gt_pose_0to1 = context.get("gt_pose_0to1", None)
        R_default = rot_result["R_default"]
        R0 = rot_result["R0"]
        R1 = rot_result["R1"]
        R0_use = R0[:, 0] if R0.dim() == 4 else R0

        if gt_pose_0to1 is None:
            return R_default, None, None

        # Compute the combined predicted rotation (same logic as V1)
        if R1 is not None and self.stage1_mode == "full":
            R1_use = R1[:, 0] if R1.dim() == 4 else R1
            R_pred = torch.bmm(R1_use, R0_use)
        else:
            R_pred = R0_use
        R_pred = R_pred.detach()
        R_gt = gt_pose_0to1[..., :3, :3]

        step_val = context.get("global_step", None)
        global_step_val = (
            int(step_val.item()) if torch.is_tensor(step_val)
            else int(step_val) if step_val is not None
            else 0
        )
        warmup_steps = int(getattr(self.cfg, "trans_gate_warmup_steps", 0) or 0)
        anneal_steps = int(getattr(self.cfg, "trans_use_gt_anneal_steps", 0) or 0)
        if not self.training:
            warmup_steps = 0
            anneal_steps = 0

        tau0 = float(getattr(self.cfg, "trans_gate_tau_start_deg", 20.0))
        tau1 = float(getattr(self.cfg, "trans_gate_tau_end_deg", 5.0))
        r = (
            1.0 if anneal_steps <= 0
            else min(1.0, max(0.0,
                (global_step_val - warmup_steps) / float(max(1, anneal_steps))))
        )
        tau = tau0 + (tau1 - tau0) * r

        p0 = float(getattr(self.cfg, "trans_gate_tf_start", 1.0))
        p1 = float(getattr(self.cfg, "trans_gate_tf_end", 0.0))
        p_tf = p0 + (p1 - p0) * r

        if not self.training:
            tau = 180.0
            p_tf = 0.0

        force_gt = bool(getattr(self.cfg, "debug_translation_use_gt_rotation", False))
        B = R_gt.shape[0]

        if (self.training and global_step_val < warmup_steps) or force_gt:
            use_pred_mask_tf = torch.zeros(B, dtype=torch.bool, device=R_gt.device)
        elif p_tf <= 0.0:
            use_pred_mask_tf = torch.ones(B, dtype=torch.bool, device=R_gt.device)
        else:
            ang = self._geodesic_angle_deg(R_pred, R_gt)
            by_err = ang < tau
            bern = torch.rand_like(ang) > p_tf
            use_pred_mask_tf = by_err & bern

        mask = use_pred_mask_tf.view(-1, 1, 1)
        R_use = torch.where(mask, R_pred, R_gt)

        noise_enabled = bool(getattr(self.cfg, "rotation_noise_enabled", False))
        sigma_deg = float(getattr(self.cfg, "rotation_noise_sigma_deg", 3.0))
        noise_rotation = None
        if self.training and noise_enabled:
            R_use, noise_rotation, _ = self._compute_noise_rotation(
                R_use, sigma_deg=sigma_deg
            )

        return R_use, noise_rotation, use_pred_mask_tf

    # ------------------------------------------------------------------
    # Phase 5 – translation feature warping
    # ------------------------------------------------------------------
    def _phase_trans_features(
        self,
        pose_features_base: list,
        R_use: torch.Tensor,
        context: Dict,
    ) -> tuple:
        """Warp features with the selected rotation and apply FPN fusion.

        Returns:
            trans_pose_features : warped feature list
            valid_masks         : list of validity masks or None
            metadata_trans      : homography metadata or None
        """
        trans_pose_features, valid_masks, metadata_trans = (
            self._get_wrapped_features(
                pose_features_base,
                context["intrinsics"],
                None,
                R_gt=R_use,
                feat_index=self.pose_decoder.feat_index,
            )
        )

        if self.enable_upsample_and_feature_interaction:
            final_target = (
                self.feat_index if self.feat_index >= 0
                else len(trans_pose_features) + self.feat_index
            )
            trans_pose_features = self._upsample_and_feature_interaction(
                trans_pose_features, target_idx=final_target
            )

        return trans_pose_features, valid_masks, metadata_trans

    # ------------------------------------------------------------------
    # Phase 6 – rotation context vector for translation decoder
    # ------------------------------------------------------------------
    def _phase_rot_context(
        self,
        rot_result: dict,
        R_use: torch.Tensor,
        use_pred_mask_tf,
    ) -> tuple:
        """Compute the rotation context vector passed to the translation decoder.

        Returns:
            rot_context_input : [B, 6] detached tensor or None
            rot_context_vec   : [B, 3] SO3 log-map of R_use
            rot_log_var_vec   : [B, 3] log-variance or None
            use_pred_mask     : [B] bool tensor
        """
        R0 = rot_result["R0"]
        R1 = rot_result["R1"]
        R_default = rot_result["R_default"]
        rot0_log_var = rot_result["rot0_log_var"]
        rot1_log_var = rot_result["rot1_log_var"]

        # Determine the actual rotation used and per-sample mask
        if use_pred_mask_tf is not None:
            R_total = R_use
            use_pred_mask = use_pred_mask_tf
        else:
            R_total = R_default
            use_pred_mask = torch.ones(
                R_total.shape[0], dtype=torch.bool, device=R_total.device
            )

        rot_context_vec = self._so3_log(R_total)
        rot_log_var_vec = None

        predict_rot_unc = getattr(
            self.cfg, "predict_rot_uncertainty", False
        ) or getattr(
            self.pose_decoder_rotation, "predict_rot_uncertainty", False
        )

        if predict_rot_unc and rot0_log_var is not None:
            lv0 = rot0_log_var.view(rot0_log_var.shape[0], -1, 3)[:, 0]
            if (rot1_log_var is not None
                    and R1 is not None
                    and self.stage1_mode == "full"):
                # R1_use_unc = R1[:, 0] if R1.dim() == 4 else R1
                # lv1 = rot1_log_var.view(rot1_log_var.shape[0], -1, 3)[:, 0]
                # var0 = lv0.exp()
                # var1 = lv1.exp()
                # Sigma0 = torch.diag_embed(var0)
                # Sigma1 = torch.diag_embed(var1)
                # R1d = R1_use_unc.detach()
                # Sigma0_rot = torch.bmm(
                #     torch.bmm(R1d, Sigma0.detach()),
                #     R1d.transpose(-2, -1),
                # )
                # Sigma_total = Sigma1 + Sigma0_rot
                # var_total = torch.diagonal(Sigma_total, dim1=-2, dim2=-1)
                # rot_log_var_vec = (var_total + 1e-8).log()
                rot_log_var_vec = rot1_log_var[:,0,0]
            else:
                rot_log_var_vec = lv0

            if use_pred_mask is not None:
                rot_log_var_vec = torch.where(
                    use_pred_mask.view(-1, 1),
                    rot_log_var_vec,
                    torch.tensor(
                        -5.0,
                        device=rot_log_var_vec.device,
                        dtype=rot_log_var_vec.dtype,
                    ),
                )

        predict_trans_unc = getattr(
            self.cfg, "predict_trans_uncertainty", False
        ) or getattr(self.pose_decoder, "use_rot_context", False)
        use_rot_ctx = getattr(self.pose_decoder, "use_rot_context", False)

        rot_context_input = None
        if use_rot_ctx and rot_context_vec is not None:
            if predict_trans_unc:
                lv = (
                    rot_log_var_vec
                    if rot_log_var_vec is not None
                    else torch.zeros_like(rot_context_vec)
                )
                rot_context_combined = torch.cat([rot_context_vec, lv], dim=-1)
            else:
                rot_context_combined = torch.cat(
                    [rot_context_vec, torch.zeros_like(rot_context_vec)],
                    dim=-1,
                )
            rot_context_input = rot_context_combined.detach()

        return rot_context_input, rot_context_vec, rot_log_var_vec, use_pred_mask

    # ------------------------------------------------------------------
    # Phase 7 – translation prediction
    # ------------------------------------------------------------------
    def _phase_translation(
        self,
        trans_pose_features: list,
        metadata_trans,
        rot_context_input,
        context: Dict,
    ) -> tuple:
        """Call the translation (and optional depth) decoder.

        Returns:
            axisangle_res  : [B, 2, 1, 3]
            translation    : [B, 2, 1, 3]
            inv_depth_map  : [B, 1, H, W] or None
            score_map      : [B, 1, H, W] or None
        """
        K1 = (
            context["intrinsics"][:, 1:2].repeat(1, 2, 1, 1)
            if metadata_trans is None
            else metadata_trans["K1_adjusted_norm"][:, None, :, :].repeat(1, 2, 1, 1)
        )

        if self.pose_decoder_name == "pose_decoder_depth_aware":
            axisangle_res, translation, inv_depth_map, score_map = (
                self.pose_decoder(
                    trans_pose_features, K1, None, rot_context=rot_context_input
                )
            )
        else:
            axisangle_res, translation = self.pose_decoder(
                trans_pose_features, K1
            )
            inv_depth_map = None
            score_map = None

        return axisangle_res, translation, inv_depth_map, score_map

    # ------------------------------------------------------------------
    # Phase 8 – SE3 composition and output dict assembly
    # ------------------------------------------------------------------
    def _phase_compose(
        self,
        rot_result: dict,
        axisangle_res: torch.Tensor,
        translation: torch.Tensor,
        noise_rotation,
        R_use: torch.Tensor,
        rot_context_vec,
        rot_log_var_vec,
        use_pred_mask,
        inv_depth_map,
        inv_depth_map_based,
        score_map,
        context: Dict,
    ) -> Dict:
        """Compose rotation and translation into final SE3 poses.

        Returns the ``eo`` dict with the same keys as V1's
        _forward_once_direction.
        """
        R0 = rot_result["R0"]
        R1 = rot_result["R1"]
        rot0_log_var = rot_result["rot0_log_var"]
        rot1_log_var = rot_result["rot1_log_var"]
        is_multi_stage_rot = rot_result["is_multi_stage"]

        predict_rot_unc = getattr(
            self.cfg, "predict_rot_uncertainty", False
        ) or getattr(
            self.pose_decoder_rotation, "predict_rot_uncertainty", False
        )

        # Decide whether the residual axisangle from the translation decoder
        # contributes to the final rotation (decoupled vs. joint mode).
        if self.stage1_mode == "yaw_only" and self.pose_decoder_rotation_fine is None:
            decoupled_rot_trans = False
        elif self.stage1_mode == "yaw_only" and self.pose_decoder_rotation_fine is not None:
            decoupled_rot_trans = True
        else:  # "full"
            decoupled_rot_trans = True

        axisangle_use = (
            torch.zeros_like(axisangle_res)
            if decoupled_rot_trans and noise_rotation is None
            else axisangle_res
        )

        pred_pose = self._get_RT_matrix(
            axisangle_use,
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )

        # Embed R0 / R1 into 4×4 matrices
        B = R0.shape[0]
        Fdim = R0.shape[1] if R0.dim() == 4 else 1
        eye = (
            torch.eye(4, dtype=pred_pose.dtype, device=pred_pose.device)
            .unsqueeze(0).unsqueeze(0)
        )
        pred_rot_coarse0 = eye.repeat(B, Fdim, 1, 1)
        if R0.dim() == 4:
            pred_rot_coarse0[:, :, :3, :3] = R0
        else:
            pred_rot_coarse0[:, 0, :3, :3] = R0

        pred_rot_coarse1 = None
        pred_pose_final = pred_pose
        if R1 is not None:
            F1 = R1.shape[1] if R1.dim() == 4 else 1
            pred_rot_coarse1 = eye.repeat(B, F1, 1, 1)
            if R1.dim() == 4:
                pred_rot_coarse1[:, :, :3, :3] = R1
            else:
                pred_rot_coarse1[:, 0, :3, :3] = R1
            pred_pose_final = pred_pose_final @ pred_rot_coarse1.detach()

        pred_pose_final = pred_pose_final @ pred_rot_coarse0.detach()

        if noise_rotation is not None:
            R_use_4x4 = (
                torch.eye(4, dtype=pred_pose.dtype, device=pred_pose.device)
                .unsqueeze(0).repeat(B, 1, 1)
            )
            R_use_4x4[:, :3, :3] = R_use
            pred_pose_final[:, 0] = pred_pose[:, 0] @ R_use_4x4

        pred_01, pred_10 = split_pred_relative_two_directions(pred_pose_final)
        assert inv_depth_map_based is None or inv_depth_map is None, (
            "inv_depth_map_based and inv_depth_map cannot both be not None"
        )
        eo = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "pred_rot_coarse_0to1": pred_rot_coarse0[:, 0],
            "pred_rot_coarse_1to0": pred_rot_coarse0[:, 1],
            "inv_depth_map": inv_depth_map,
            "inv_depth_map_based": inv_depth_map_based,
            "score_map": score_map,
        }

        # Multi-stage rotation supervision keys
        if is_multi_stage_rot:
            all_R0_4x4 = []
            all_R1_4x4 = []
            for R0_stage, R1_stage in zip(
                rot_result["R0_list"], rot_result["R1_list"]
            ):
                Bs = R0_stage.shape[0]
                Fds = R0_stage.shape[1] if R0_stage.dim() == 4 else 1
                eye_s = (
                    torch.eye(4, dtype=R0_stage.dtype, device=R0_stage.device)
                    .unsqueeze(0).unsqueeze(0)
                )
                R0_4x4 = eye_s.repeat(Bs, Fds, 1, 1)
                if R0_stage.dim() == 4:
                    R0_4x4[:, :, :3, :3] = R0_stage
                else:
                    R0_4x4[:, 0, :3, :3] = R0_stage
                all_R0_4x4.append(R0_4x4)

                if R1_stage is not None:
                    F1s = R1_stage.shape[1] if R1_stage.dim() == 4 else 1
                    R1_4x4 = eye_s.repeat(Bs, F1s, 1, 1)
                    if R1_stage.dim() == 4:
                        R1_4x4[:, :, :3, :3] = R1_stage
                    else:
                        R1_4x4[:, 0, :3, :3] = R1_stage
                    all_R1_4x4.append(R1_4x4)
                else:
                    all_R1_4x4.append(None)

            eo["all_pred_rot_coarse_0to1"] = [r[:, 0] for r in all_R0_4x4]
            eo["all_pred_rot_coarse_1to0"] = [r[:, 1] for r in all_R0_4x4]

            if all(r is not None for r in all_R1_4x4):
                eo["all_pred_rot_refined_0to1"] = [r[:, 0] for r in all_R1_4x4]
                eo["all_pred_rot_refined_1to0"] = [r[:, 1] for r in all_R1_4x4]

            if rot_result["rot0_log_var_list"][0] is not None:
                eo["all_rot0_log_var_0to1"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 0]
                    if lv is not None else None
                    for lv in rot_result["rot0_log_var_list"]
                ]
                eo["all_rot0_log_var_1to0"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 1]
                    if lv is not None and lv.shape[1] >= 2 else None
                    for lv in rot_result["rot0_log_var_list"]
                ]

            if (rot_result["rot1_log_var_list"][0] is not None and
                    all(lv is not None for lv in rot_result["rot1_log_var_list"])):
                eo["all_rot1_log_var_0to1"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 0]
                    for lv in rot_result["rot1_log_var_list"]
                ]
                eo["all_rot1_log_var_1to0"] = [
                    lv.view(lv.shape[0], -1, 3)[:, 1]
                    if lv.shape[1] >= 2 else None
                    for lv in rot_result["rot1_log_var_list"]
                ]

                eo["all_rot_combined_log_var_0to1"] = []
                eo["all_rot_combined_log_var_1to0"] = []
                for stage_idx in range(len(rot_result["R0_list"])):
                    rot0_lv = rot_result["rot0_log_var_list"][stage_idx]
                    rot1_lv = rot_result["rot1_log_var_list"][stage_idx]
                    R1_s = rot_result["R1_list"][stage_idx]
                    eo["all_rot_combined_log_var_0to1"].append(
                        self._compute_combined_uncertainty(
                            rot0_lv, rot1_lv, R1_s, direction_idx=0
                        )
                    )
                    if (rot0_lv is not None
                            and rot0_lv.shape[1] >= 2
                            and R1_s is not None
                            and R1_s.shape[1] >= 2):
                        eo["all_rot_combined_log_var_1to0"].append(
                            self._compute_combined_uncertainty(
                                rot0_lv, rot1_lv, R1_s, direction_idx=1
                            )
                        )
                    else:
                        eo["all_rot_combined_log_var_1to0"].append(None)

            eo["is_multi_stage_rot"] = True
        else:
            eo["is_multi_stage_rot"] = False

        # Rotation uncertainty outputs
        if predict_rot_unc:
            if rot_context_vec is not None:
                eo["rot_axisangle"] = rot_context_vec
            if rot_log_var_vec is not None:
                eo["rot_log_var"] = rot_log_var_vec

            if rot0_log_var is not None:
                rot0_lv_out = rot0_log_var.view(rot0_log_var.shape[0], -1, 3)[:, 0]
                eo["rot0_log_var_0to1"] = rot0_lv_out
                if rot0_log_var.dim() >2 and rot0_log_var.shape[1] >= 2:
                    eo["rot0_log_var_1to0"] = (
                        rot0_log_var.view(rot0_log_var.shape[0], -1, 3)[:, 1]
                    )

        if pred_rot_coarse1 is not None:
            eo["pred_rot_coarse_fine_0to1"] = pred_rot_coarse1[:, 0]
            eo["pred_rot_coarse_fine_1to0"] = pred_rot_coarse1[:, 1]

            if predict_rot_unc and rot1_log_var is not None:
                rot1_lv_out = rot1_log_var.view(rot1_log_var.shape[0], -1, 3)[:, 0]
                eo["rot1_log_var_0to1"] = rot1_lv_out
                if rot1_log_var.shape[1] >= 2:
                    eo["rot1_log_var_1to0"] = (
                        rot1_log_var.view(rot1_log_var.shape[0], -1, 3)[:, 1]
                    )

                if rot0_log_var is not None:
                    eo["rot_combined_log_var_0to1"] = (
                        self._compute_combined_uncertainty(
                            rot0_log_var, rot1_log_var,
                            pred_rot_coarse1[:, :, :3, :3], direction_idx=0,
                        )
                    )
                    if rot0_log_var.dim() > 2 and rot0_log_var.shape[1] >= 2:
                        eo["rot_combined_log_var_1to0"] = (
                            self._compute_combined_uncertainty(
                                rot0_log_var, rot1_log_var,
                                pred_rot_coarse1[:, :, :3, :3], direction_idx=1,
                            )
                        )

        # FM intermediate rotation data
        if rot_result.get("fm_enabled", False):
            eo["fm_enabled"] = True
            eo["fm_n_steps"] = rot_result["fm_n_steps"]
            fm_rot_0to1 = []
            fm_rot_1to0 = []
            for R_step in rot_result["fm_all_R_accum"]:
                eye4 = torch.eye(
                    4, device=R_step.device, dtype=R_step.dtype
                )
                R4_fwd = (
                    eye4.unsqueeze(0).expand(R_step.shape[0], -1, -1).clone()
                )
                R4_fwd[:, :3, :3] = R_step[:, 0]
                fm_rot_0to1.append(R4_fwd)

                R4_rev = (
                    eye4.unsqueeze(0).expand(R_step.shape[0], -1, -1).clone()
                )
                R4_rev[:, :3, :3] = R_step[:, 1]
                fm_rot_1to0.append(R4_rev)
            eo["fm_step_rot_0to1"] = fm_rot_0to1
            eo["fm_step_rot_1to0"] = fm_rot_1to0
            # eo["fm_step_log_var_accum"] = rot_result["fm_all_log_var_accum"]
            eo["fm_step_log_var"] = rot_result["fm_all_log_var"]
        return eo

    # ------------------------------------------------------------------
    # Chained pipeline
    # ------------------------------------------------------------------
    def _forward_once_direction_v2(self, context: Dict) -> Dict:
        """Run the full 0->1 pipeline using the phase-decomposed methods.

        The returned ``eo`` dict is identical in structure to V1's
        ``_forward_once_direction``.
        """
        # Phase 1 – inputs
        input_data = self._phase_inputs(context)

        # Phase 2 – features
        pose_features, pose_features_base, inv_depth_map_based = (
            self._phase_features(context, input_data)
        )

        # Phase 3 – rotation
        rot_result = self._phase_rotation(pose_features, context)

        # Phase 4 – teacher forcing / GT gate
        R_use, noise_rotation, use_pred_mask_tf = (
            self._phase_teacher_forcing(rot_result, context)
        )

        # Phase 5 – translation feature warping
        trans_pose_features, valid_masks, metadata_trans = (
            self._phase_trans_features(pose_features_base, R_use, context)
        )

        # Phase 6 – rotation context for translation decoder
        rot_context_input, rot_context_vec, rot_log_var_vec, use_pred_mask = (
            self._phase_rot_context(rot_result, R_use, use_pred_mask_tf)
        )

        # Phase 7 – translation prediction
        axisangle_res, translation, inv_depth_map, score_map = (
            self._phase_translation(
                trans_pose_features, metadata_trans, rot_context_input, context
            )
        )

        # Phase 8 – SE3 composition and output dict
        eo = self._phase_compose(
            rot_result=rot_result,
            axisangle_res=axisangle_res,
            translation=translation,
            noise_rotation=noise_rotation,
            R_use=R_use,
            rot_context_vec=rot_context_vec,
            rot_log_var_vec=rot_log_var_vec,
            use_pred_mask=use_pred_mask,
            inv_depth_map=inv_depth_map,
            inv_depth_map_based=inv_depth_map_based,
            score_map=score_map,
            context=context,
        )

        return eo

    # ------------------------------------------------------------------
    # Forward (no bidir pass)
    # ------------------------------------------------------------------
    def forward(
        self,
        context: dict,
        features: Sequence,
    ) -> tuple:
        """Single-pass forward; bidirectional outputs from one encoder pass.

        Both ``pred_pose_0to1`` and ``pred_pose_1to0`` come from
        ``split_pred_relative_two_directions`` applied to the single forward
        pass, exactly as V1 does when ``enable_bidir_wrap_train=False``.
        """
        eo = self._forward_once_direction_v2(context)

        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(context["extrinsics"])
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)

        context["_enhancer_outputs"] = {
            "pred_pose_0to1": eo["pred_pose_0to1"],
            "pred_pose_1to0": eo["pred_pose_1to0"],
            "gt_pose_0to1": gt_pose_0to1,
            "pred_rot_coarse_0to1": eo["pred_rot_coarse_0to1"],
            "pred_rot_coarse_1to0": eo["pred_rot_coarse_1to0"],
            "inv_depth_map": eo["inv_depth_map"],
            "inv_depth_map_rev": None,
            "inv_depth_map_based": eo["inv_depth_map_based"],
            "inv_depth_map_based_rev": None,
            "score_map": eo.get("score_map"),
        }

        for key in (
            "rot_axisangle", "rot_log_var",
            "rot0_log_var_0to1", "rot0_log_var_1to0",
            "rot1_log_var_0to1", "rot1_log_var_1to0",
            "pred_rot_coarse_fine_0to1", "pred_rot_coarse_fine_1to0",
            "rot_combined_log_var_0to1", "rot_combined_log_var_1to0",
        ):
            if key in eo:
                context["_enhancer_outputs"][key] = eo[key]

        if eo.get("is_multi_stage_rot", False):
            context["_enhancer_outputs"]["is_multi_stage_rot"] = True
            for key in (
                "all_pred_rot_coarse_0to1", "all_pred_rot_coarse_1to0",
                "all_pred_rot_refined_0to1", "all_pred_rot_refined_1to0",
                "all_rot0_log_var_0to1", "all_rot0_log_var_1to0",
                "all_rot1_log_var_0to1", "all_rot1_log_var_1to0",
                "all_rot_combined_log_var_0to1", "all_rot_combined_log_var_1to0",
            ):
                if key in eo:
                    context["_enhancer_outputs"][key] = eo[key]
        else:
            context["_enhancer_outputs"]["is_multi_stage_rot"] = False

        if eo.get("fm_enabled", False):
            context["_enhancer_outputs"]["fm_enabled"] = True
            context["_enhancer_outputs"]["fm_n_steps"] = eo["fm_n_steps"]
            context["_enhancer_outputs"]["fm_step_rot_0to1"] = (
                eo["fm_step_rot_0to1"]
            )
            context["_enhancer_outputs"]["fm_step_rot_1to0"] = (
                eo["fm_step_rot_1to0"]
            )
            context["_enhancer_outputs"]["fm_step_log_var"] = (
                eo.get("fm_step_log_var")
            )
            context["_enhancer_outputs"]["fm_rotation_residual_supervision"] = (
                getattr(self.cfg, "fm_rotation_residual_supervision", False)
            )
            context["_enhancer_outputs"]["fm_rotation_residual_loss_weight"] = (
                getattr(self.cfg, "fm_rotation_residual_loss_weight", 0.0)
            )

        return context, features

    # ------------------------------------------------------------------
    # Alignment validation helper (inherits V1 path, compares with V2)
    # ------------------------------------------------------------------
    def debug_compare_v1_v2(self, context: Dict) -> bool:
        """Assert that V1 and V2 pipelines produce numerically identical outputs.

        Since V2 inherits all modules from V1, both paths share the exact same
        weights.  Run in eval mode with torch.no_grad to avoid stochastic
        teacher-forcing randomness.

        Returns True when all tensor outputs match within atol=1e-5.
        Raises AssertionError on the first mismatch with a descriptive message.
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                eo_v1 = self._forward_once_direction(context)
                eo_v2 = self._forward_once_direction_v2(context)
        finally:
            if was_training:
                self.train()

        mismatches = []
        for key, v1_val in eo_v1.items():
            v2_val = eo_v2.get(key)
            if v2_val is None and v1_val is None:
                continue
            if torch.is_tensor(v1_val) and torch.is_tensor(v2_val):
                if not torch.allclose(v1_val.float(), v2_val.float(), atol=1e-5):
                    max_diff = (v1_val.float() - v2_val.float()).abs().max().item()
                    mismatches.append(f"  key='{key}'  max_diff={max_diff:.2e}")
            elif isinstance(v1_val, list) and isinstance(v2_val, list):
                for i, (a, b) in enumerate(zip(v1_val, v2_val)):
                    if torch.is_tensor(a) and torch.is_tensor(b):
                        if not torch.allclose(a.float(), b.float(), atol=1e-5):
                            max_diff = (a.float() - b.float()).abs().max().item()
                            mismatches.append(
                                f"  key='{key}[{i}]'  max_diff={max_diff:.2e}"
                            )
            elif v1_val != v2_val:
                mismatches.append(
                    f"  key='{key}'  v1={v1_val}  v2={v2_val}"
                )

        # Check V2 has no extra keys absent from V1
        extra = set(eo_v2.keys()) - set(eo_v1.keys())
        if extra:
            mismatches.append(f"  V2 has extra keys not in V1: {extra}")

        assert not mismatches, (
            "V1/V2 output mismatch:\n" + "\n".join(mismatches)
        )
        return True


class PoseHierarchicalCCLEnhancer(PoseSeparateEnhancer):
    def __init__(self, cfg: PoseEnhancerCfg):
        super().__init__(cfg)  
        homo_encoder_cfg = cfg.pose_encoder.get('homo_ccl', None)
        if homo_encoder_cfg is None:
            raise ValueError(f"homo_ccl is not configured in {cfg.pose_encoder}")
        self.homo_ccl = HOMO_ENCODERS[homo_encoder_cfg['name']](
            **homo_encoder_cfg)
    
    def forward(
        self,
        context: dict,
        features: Sequence) -> tuple[Dict, Sequence]:
        if self.cfg.input_data == "image":
            input_data = context["image"]
        elif self.cfg.input_data == "feat":  # feat from transformer b v 128 64 64
            input_data = features[1]
        elif self.cfg.input_data == "feat_backbone":  # feat from backbone (b v) 128 32 32
            input_data = rearrange(features[0][-1], "(b v) c h w -> b v c h w", 
                                   b=context["image"].shape[0])
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        

        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(norm_xy, size=input_data.shape[-2:], 
                                        mode="bilinear", align_corners=False)
            input_data_0 = torch.cat([input_data[:,0:1], norm_xy[:,0:1]], dim=2)
            input_data_1 = torch.cat([input_data[:,1:2], norm_xy[:,1:2]], dim=2)
            input_data = torch.cat([input_data_0, input_data_1], dim=1)
        input_data = rearrange(input_data, "b v c h w -> (b v) c h w")
        pose_feature = self.pose_encoder(input_data)

        # B = context["image"].shape[0]
        # homo_feature = pose_feature[-2]
        # feature_0 = homo_feature[:B,:,:,:]
        # feature_1 = homo_feature[B:,:,:,:]
        # H_motions01, wrap_images10 = self.homo_ccl(feature_0, feature_1, context["image"][:,1])
        # H_motions10, wrap_images01 = self.homo_ccl(feature_1, feature_0, context["image"][:,0])
        _, wrap_images = self.homo_ccl(pose_feature, context["image"])
        axisangle, translation = self.pose_decoder(pose_feature)

        # Build SE3 with optional FOV overlap constraint
        pred_pose = self._get_RT_matrix(
            axisangle,
            translation,
            intrinsics=context["intrinsics"],
            near=context["near"],
            far=context["far"],
            image_size=context["image"].shape[-2:],
        )
        # Compute predicted relative poses (0->1 and 1->0)
        pred_01, pred_10 = split_pred_relative_two_directions(pred_pose)

        # Align GT extrinsics to view 0 for consistency with the required world frame.
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(context["extrinsics"]) # [B, V, 4, 4]
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)  # [B, 4, 4]
        # 将预测返回给上层，避免修改 batch。
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "gt_pose_0to1": gt_pose_0to1,
            # "homo_res01": wrap_images01,
            # "homo_res10": wrap_images10,
            "homo_res": wrap_images,
            "gt_images": context["image"]
        }
        return context, features
   
class PoseXfeatEnhancer(PoseEnhancer):
    def __init__(self, cfg: PoseEnhancerCfg):
        super().__init__(cfg)
        # XFeat sparse pipeline
        self.pose_encoder = XFeatSparseEncoder(
            weights=cfg.pose_encoder.get("weights", None),
            detection_threshold=cfg.pose_encoder.get("detection_threshold", 0.0),
            top_k=cfg.pose_encoder.get("top_k", 8000),
        )
        self.pose_decoder = PoseDecoderSparse(
            cfg.pose_decoder.get("choose_closest", False))

    def forward(
        self,
        context: dict,
        features: Sequence) -> tuple[Dict, Sequence]:
        kpts0, kpts1, conf, t_scale = self.pose_encoder(context) 
        K = context["intrinsics"][:, :2]  # [B,2,3,3]

        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(context["extrinsics"])  
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)
        pred = self.pose_decoder(kpts0, kpts1, conf, t_scale, K, gt_pose_0to1)  
        pred_01 = pred[:, 0]
        pred_10 = pred[:, 1]
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": pred_01,
            "pred_pose_1to0": pred_10,
            "gt_pose_0to1": gt_pose_0to1,
        }
        return context, features


class UpConvFPN(nn.Module):
    """
    自底向上的特征金字塔网络，统一输出256通道
    
    从encoder输出的多尺度特征（不同通道数）自底向上融合，
    每层上采样+融合后输出统一的256通道特征。
    
    Args:
        input_channels: 各层输入通道数列表，从深到浅，如[512,256,128,64]
        output_channels: 统一输出通道数，默认256
    """
    
    def __init__(self, input_channels: List[int], output_channels: int = 256):
        super().__init__()
        self.num_levels = len(input_channels)
        self.output_channels = output_channels
        
        # 为每一层创建融合模块
        self.lateral_convs = nn.ModuleList()
        self.fusion_convs = nn.ModuleList()
        
        for i, in_ch in enumerate(input_channels):
            # Lateral connection: 1x1降维到output_channels
            lateral = nn.Sequential(
                nn.Conv2d(in_ch, output_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True)
            )
            self.lateral_convs.append(lateral)
            
            # Fusion conv: 3x3平滑融合特征（第一层除外）
            if i > 0:
                fusion = nn.Sequential(
                    nn.Conv2d(
                        output_channels,
                        output_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False
                    ),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True)
                )
                self.fusion_convs.append(fusion)
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        自底向上融合特征
        
        Args:
            features: 从深到浅的特征列表 [feat_deep, ..., feat_shallow]
                     如 [feat_4, feat_3, feat_2, feat_1]
        
        Returns:
            fpn_features: 统一256通道的特征列表
                         [fpn_4, fpn_3, fpn_2, fpn_1]
        """
        assert len(features) == self.num_levels
        
        # 第一步：对所有层应用lateral connection
        lateral_outs = []
        for i, feat in enumerate(features):
            lateral_outs.append(self.lateral_convs[i](feat))
        
        # 第二步：自底向上融合
        fpn_outs = [lateral_outs[-1]]  # 最深层直接输出
        
        for i in range(1, self.num_levels):
            # 上采样下一层
            prev_feat = fpn_outs[-i]
            H, W = lateral_outs[-i-1].shape[-2:]
            upsampled = F.interpolate(
                prev_feat,
                size=(H, W),
                mode='bilinear',
                align_corners=False
            )
            
            # 与当前层lateral特征相加
            fused = upsampled + lateral_outs[-i-1]
            
            # 应用fusion conv平滑
            fused = self.fusion_convs[-i](fused)
            
            fpn_outs.append(fused)
        
        return fpn_outs[::-1]


class FeatureFusion(nn.Module):
    """
    跨迭代特征融合模块
    
    将低分辨率、高通道数特征融合到高分辨率、低通道数特征
    
    流程:
    1. 上采样源特征到目标分辨率
    2. Concatenate 两个特征
    3. 分组卷积处理（减少参数）
    4. 1x1 卷积降维到目标通道数
    5. 残差连接
    
    Args:
        in_channels_target: 目标特征通道数（输出通道数）
        in_channels_source: 源特征通道数
        groups: 分组卷积的组数，默认64
        use_bn: 是否使用 BatchNorm
        use_relu: 是否使用 ReLU
        residual: 是否使用残差连接
    """
    
    def __init__(
        self,
        in_channels_target: int,
        in_channels_source: int,
        groups: int = 64,
        use_bn: bool = True,
        use_relu: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        
        self.in_channels_target = in_channels_target
        self.in_channels_source = in_channels_source
        self.residual = residual
        
        # Concat 后的通道数
        concat_channels = in_channels_target + in_channels_source
        
        # 确保通道数可以被 groups 整除
        assert concat_channels % groups == 0, (
            f"concat_channels ({concat_channels}) must be divisible "
            f"by groups ({groups})"
        )
        
        # 分组卷积（减少参数量，保持表达能力）
        layers_group = [
            nn.Conv2d(
                concat_channels,
                concat_channels,
                kernel_size=3,
                padding=1,
                groups=groups,
                bias=False
            )
        ]
        if use_bn:
            layers_group.append(nn.BatchNorm2d(concat_channels))
        if use_relu:
            layers_group.append(nn.ReLU(inplace=True))
        
        self.group_conv = nn.Sequential(*layers_group)
        
        # 1x1 卷积降维到目标通道数
        layers_1x1 = [
            nn.Conv2d(
                concat_channels,
                in_channels_target,
                kernel_size=1,
                bias=False
            )
        ]
        if use_bn:
            layers_1x1.append(nn.BatchNorm2d(in_channels_target))
        if use_relu:
            layers_1x1.append(nn.ReLU(inplace=True))
        
        self.conv_1x1 = nn.Sequential(*layers_1x1)
    
    def forward(
        self,
        feat_target: torch.Tensor,
        feat_source: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            feat_target: [B, C1, H, W] 目标特征（高分辨率）
            feat_source: [B, C2, H', W'] 源特征（低分辨率）
        
        Returns:
            fused_feat: [B, C1, H, W] 融合后的特征
        """
        B, C1, H, W = feat_target.shape
        
        # 1. 上采样源特征到目标分辨率
        if feat_source.shape[-2:] != (H, W):
            feat_source_up = F.interpolate(
                feat_source,
                size=(H, W),
                mode='bilinear',
                align_corners=False
            )
        else:
            feat_source_up = feat_source
        
        # 2. Concatenate
        feat_concat = torch.cat([feat_target, feat_source_up], dim=1)
        
        # 3. 分组卷积
        feat_group = self.group_conv(feat_concat)
        
        # 4. 1x1 卷积降维
        feat_out = self.conv_1x1(feat_group)
        
        # 5. 残差连接
        if self.residual:
            feat_out = feat_out + feat_target
        
        return feat_out

class PoseJointEnhancerIter(PoseJointEnhancerV2):
    """
    迭代式姿态估计器：基于 PoseJointEnhancerV2 实现多次迭代 coarse-to-fine
    
    核心思路：
    1. 第一次迭代：在低分辨率特征上预测初始 R, T, D
    2. Feature Warping：使用预测的 R, T, D1 将 Feature0 warp 到 
       Feature1 空间
    3. 第二次迭代：融合 warped feature 和原始 Feature1 在高分辨率特征上
       精化预测
    """
    
    def _init_model(self, cfg: PoseEnhancerCfg):
        """初始化编码器和多个解码器"""
        # 初始化共享编码器
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](
            **cfg.pose_encoder
        )
        
        # 获取迭代配置
        if cfg.iter_cfg is None:
            raise ValueError("iter_cfg is required for PoseJointEnhancerIter")
        
        self.num_iterations = cfg.iter_cfg.num_iterations
        self.feat_indices = cfg.iter_cfg.feat_indices
        self.fusion_strategy = cfg.iter_cfg.fusion_strategy
        self.output_all_iterations = cfg.iter_cfg.output_all_iterations
        
        # 向后兼容性处理和配置验证
        view_fused_config = cfg.pose_decoder.get("view_fused_dict")
        view_fused_list = cfg.pose_decoder.get("view_fused_dicts")
        
        if view_fused_list is None and view_fused_config is not None:
            # 旧配置：所有迭代共享同一个配置
            logger.info(
                "使用旧配置格式 view_fused_dict，"
                "所有迭代将共享相同的 view fusion 配置"
            )
        elif view_fused_list is not None:
            # 新配置：验证列表长度
            if len(view_fused_list) < self.num_iterations:
                logger.warning(
                    f"view_fused_dicts 长度 "
                    f"({len(view_fused_list)}) < "
                    f"迭代次数 ({self.num_iterations})，"
                    f"将重用最后一个配置"
                )
        else:
            raise ValueError(
                "Either view_fused_dict or view_fused_dicts "
                "must be provided in pose_decoder config"
            )
        
        # 初始化 N 个独立解码器（或共享）
        self.decoders = nn.ModuleList()
        self.feature_fusion = nn.ModuleList()
        
        for i in range(self.num_iterations):
            # 每个解码器可能使用不同分辨率的特征
            feat_idx = self.feat_indices[i]
            decoder_cfg = dict(cfg.pose_decoder)
            decoder_cfg.update(
                num_ch_enc=self.pose_encoder.num_ch_enc,
                feat_index=feat_idx
            )
            
            # 支持每个迭代独立的 view_fused_dict
            if "view_fused_dicts" in decoder_cfg:
                # 使用列表中对应的配置
                if i < len(decoder_cfg["view_fused_dicts"]):
                    decoder_cfg["view_fused_dict"] = (
                        decoder_cfg["view_fused_dicts"][i]
                    )
                else:
                    # 超出列表长度，重用最后一个
                    decoder_cfg["view_fused_dict"] = (
                        decoder_cfg["view_fused_dicts"][-1]
                    )
                # 删除列表键，避免传入 decoder
                del decoder_cfg["view_fused_dicts"]
            
            if cfg.iter_cfg.decoder_shared and i > 0:
                # 共享解码器：重用第一个
                self.decoders.append(self.decoders[0])
            else:
                # 独立解码器
                self.decoders.append(
                    POSE_DECODERS[decoder_cfg["name"]](**decoder_cfg)
                )
            
            # 特征融合模块（每次迭代一个）
            if i > 0:  # 第一次迭代不需要融合
                prev_feat_idx = self.feat_indices[i - 1]
                curr_feat_idx = self.feat_indices[i]
                
                # 通道数：ResNet encoder 的 num_ch_enc
                ch_prev = self.pose_encoder.num_ch_enc[prev_feat_idx]
                ch_curr = self.pose_encoder.num_ch_enc[curr_feat_idx]
                
                if self.fusion_strategy == "concat_conv":
                    # 使用可学习的 FeatureFusion
                    self.feature_fusion.append(
                        FeatureFusion(
                            in_channels_target=ch_curr,
                            in_channels_source=ch_prev,
                            groups=32,
                            use_bn=True,
                            use_relu=True,
                            residual=True
                        )
                    )
                else:
                    self.feature_fusion.append(None)
            else:
                # 第一次迭代占位
                self.feature_fusion.append(None)
        
        # 其他组件（与父类相同）
        self.feat_index = cfg.pose_decoder.get("feat_index", -2)
        
        # 可选的特征融合模块
        if cfg.feat_fusion:
            feat_fusion_cfg = dict(cfg.feat_fusion)
            feat_fusion_cfg.update(num_ch_enc=self.pose_encoder.num_ch_enc)
            self.feat_fusion = FEAT_FUSION[feat_fusion_cfg["name"]](
                **feat_fusion_cfg
            )
        else:
            self.feat_fusion = None
        
        # 可选的特征注意力模块
        if cfg.feat_attn:
            feat_attn_cfg = dict(cfg.feat_attn)
            self.feat_attn = PairwiseFeatAttention(**feat_attn_cfg)
        else:
            self.feat_attn = None
        
        # 可选的组特征交互  暂时不使用
        self.group_feature_interaction = None
        if bool(getattr(cfg, "group_feature_interaction", False)):
            channel_num = self.pose_encoder.num_ch_enc[self.feat_index]
            self.group_feature_interaction = (
                EfficientConv3DViewFusion(
                    channels=int(channel_num),
                    num_views=2,
                    cross_view_strength='medium',
                    use_intra_att=True,
                    view_branch=True,
                    view_fused=False,
                )
            )
        
        # 深度分支设为 None（使用 decoder 内部的深度预测）
        self.depth_branch = None
    
    def _warp_feature(
        self,
        feat_0: torch.Tensor,
        depth_1: torch.Tensor,
        T_0to1: torch.Tensor,
        K0: torch.Tensor,
        K1: torch.Tensor,
        target_size: tuple = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        将 Feature0 warp 到 Feature1 的空间
        使用 warp_image 的几何变换
        
        Args:
            feat_0: [B, C, H0, W0] Feature0
            depth_1: [B, 1, H1, W1] 或 [B, H1, W1] Feature1 的深度
            T_0to1: [B, 4, 4] 从 view0 到 view1 的变换
            K0, K1: [B, 3, 3] 相机内参
            target_size: 目标分辨率 (H, W)，如果需要上采样
        
        Returns:
            warped_feat: [B, C, H_target, W_target]
            valid_mask: [B, H_target, W_target]
        """
        from src.loss.warp_utils import warp_image
        
        # 1. 如果需要，上采样深度到目标分辨率  暂时不需要，在featurefusion中上采样
        if target_size is not None:
            depth_1_up = F.interpolate(
                depth_1.unsqueeze(1) if depth_1.dim() == 3 else depth_1,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        else:
            depth_1_up = depth_1
            target_size = depth_1.shape[-2:]
        
        # 2. 上采样 Feature0 到目标分辨率
        feat_0_up = F.interpolate(
            feat_0,
            size=target_size,
            mode='bilinear',
            align_corners=False
        )
        
        # 3. 使用 warp_image 进行几何变换
        # warp_image 实现反向 warp：
        # 从目标深度反投影 -> 变换到源坐标系 -> 在源图像上采样
        warped_feat, valid_mask = warp_image(
            image_src=feat_0_up,
            depth_dst=depth_1_up.squeeze(1),  # [B, H, W]
            T_src_to_dst=T_0to1,
            K0=K0,
            K1=K1
        )
        
        return warped_feat, valid_mask
    
    def _single_iteration(
        self,
        decoder_idx: int,
        feat_0: torch.Tensor,
        feat_1: torch.Tensor,
        intrinsics: torch.Tensor,
        context: dict
    ) -> dict:
        """
        单次迭代预测
        
        Args:
            decoder_idx: 解码器索引
            feat_0: Feature0 [B, C, H, W]
            feat_1: Feature1 [B, C, H, W]
            intrinsics: [B, 2, 3, 3]
            context: 上下文字典
        
        Returns:
            iteration_output: {
                'rotation': [B, F, 1, 3],
                'translation': [B, F, 1, 3],
                'depth_map': [B, F, H, W],
                'depth_uncertainty': [B, F, H, W],
                'last_features_0': [B, C, H, W],
                'last_features_1': [B, C, H, W],
                'pred_01': [B, F, 4, 4],
                'pred_10': [B, F, 4, 4]
            }
        """
        # 拼接两个视图的特征
        # feat_0 和 feat_1 都是 [B, C, H, W]
        # 需要组合成 [B, 2, C, H, W]，然后 reshape 为 [B*2, C, H, W]
        B = feat_0.shape[0]
        input_feature = torch.stack([feat_0, feat_1], dim=1)
        # input_feature: [B, 2, C, H, W]
        
        # 转换为 list of features (模拟特征金字塔结构)
        # 解码器期望接收 list[Tensor]
        feat_idx = self.feat_indices[decoder_idx]
        
        # 创建特征金字塔（只填充当前层）
        pose_features = [None] * (feat_idx + 1)
        pose_features[feat_idx] = input_feature.reshape(
            B * 2, *input_feature.shape[2:]
        )
        
        # Decoder 前向
        decoder_output = self.decoders[decoder_idx](
            pose_features,
            intrinsics,
            rot_context=None
        )
        
        # 解析输出
        (rotation, translation, depth_map, depth_uncertainty,
         last_features_0, last_features_1) = decoder_output
        
        # 处理为位姿矩阵
        pred_01, pred_10 = self._process_single_prediction(
            decoder_output, context
        )
        
        return {
            'rotation': rotation,
            'translation': translation,
            'depth_map': depth_map,
            'depth_uncertainty': depth_uncertainty,
            'last_features_0': last_features_0,
            'last_features_1': last_features_1,
            'pred_01': pred_01,
            'pred_10': pred_10,
        }
        
    def _update_pred(
        self, 
        pred_01: torch.Tensor, 
        last_pred_01: torch.Tensor
    ) -> torch.Tensor:
        """
        更新位姿预测（迭代精化）
        
        位姿复合公式：
            T_new = T_delta @ T_last
            R_new = R_delta @ R_last  (矩阵乘法)
            t_new = R_delta @ t_last + t_delta
        
        参考：
            SE(3) 群的复合运算
            Multiple View Geometry (Hartley & Zisserman, 2003)
        
        Args:
            pred_01: [B, 4, 4] 当前迭代预测的增量位姿
            last_pred_01: [B, 4, 4] 上一次迭代的累积位姿
        
        Returns:
            pred_01_new: [B, 4, 4] 更新后的位姿
        """
        # 提取旋转和平移
        R_delta = pred_01[:, :3, :3]      # 当前增量旋转
        R_last = last_pred_01[:, :3, :3]  # 上次累积旋转
        t_delta = pred_01[:, :3, 3]       # 当前增量平移
        t_last = last_pred_01[:, :3, 3]   # 上次累积平移
        
        # 位姿复合（矩阵乘法）
        R_new = R_delta @ R_last           # [B, 3, 3] @ [B, 3, 3]
        t_new = (R_delta @ t_last.unsqueeze(-1)).squeeze(-1) + t_delta
        # 或者：t_new = torch.bmm(R_delta, t_last.unsqueeze(-1)).squeeze(-1) + t_delta
        
        # 构建新的 4x4 变换矩阵
        pred_01_new = torch.zeros_like(pred_01)
        pred_01_new[:, :3, :3] = R_new
        pred_01_new[:, :3, 3] = t_new
        pred_01_new[:, 3, 3] = 1.0
        
        return pred_01_new
    
    def update_results(self, all_iterations: list[dict], decoder_output: dict, decoder_idx: int, gt_depth0: torch.Tensor, K0: torch.Tensor, K1: torch.Tensor) -> dict:
        """
        更新结果
        
        Args:
            all_iterations: 所有迭代的输出
            decoder_output: 当前解码器的输出
            decoder_idx: 解码器索引
        """
        if decoder_idx == 0:
            return all_iterations.append(decoder_output)
        
        pred_01 = decoder_output['pred_01'].clone()
        pred_10 = decoder_output['pred_10'].clone()
        
        last_pred_01 = all_iterations[-1]['pred_01']
        last_pred_10 = all_iterations[-1]['pred_10']
        
        decoder_output['pred_01'] = self._update_pred(pred_01, last_pred_01.detach())
        decoder_output['pred_10'] = self._update_pred(pred_10, last_pred_10.detach())
        decoder_output['pred_01_res'] = pred_01
        decoder_output['pred_10_res'] = pred_10
        
        # Todo: 对depth_map0和last_features0进行更新
        depth_map = decoder_output['depth_map']
        depth_map0 = depth_map[:, 0:1]
        depth_map1 = depth_map[:, 1:2]
        depth_map0_wraped, _ = self._warp_feature(
            depth_map0, gt_depth0, invert_pose(last_pred_01).detach(), 
              K1, K0)
        H_t,W_t = depth_map0_wraped.shape[-2:]
        H_s,W_s = depth_map1.shape[-2:]
        if H_t != H_s or W_t != W_s:
            depth_map1_up = F.interpolate(
                depth_map1,
                size=(H_t, W_t),
                mode='bilinear',
                align_corners=False
            )
        else:
            depth_map1_up = depth_map1
        
        new_depth_map = torch.cat([depth_map0_wraped, depth_map1_up], dim=1)
        decoder_output['depth_map'] = new_depth_map
        
        # Todo: 对last_features0进行更新
        all_iterations.append(decoder_output)
        return all_iterations
    
    def forward(
        self,
        context: dict,
        features: Sequence
    ) -> tuple[Dict, Sequence]:
        """
        迭代式前向传播
        
        Args:
            context: 包含 image, intrinsics, extrinsics 等信息的字典
            features: 预提取的特征（本实现中未使用，保持接口一致）
        
        Returns:
            context: 更新后的 context，包含 _enhancer_outputs
            features: 原始 features（未修改）
        """
        # ===== 准备输入和编码 =====
        if self.cfg.input_data == "image":
            input_data = context["image"]  # [B, V, 3, H, W]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        
        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]),
                    size=input_data.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                ).view_as(input_data)
            input_data = torch.cat([input_data, norm_xy], dim=2)
        
        B, V = input_data.shape[:2]
        input_data = input_data.reshape(B * V, *input_data.shape[2:])
        
        # Encoder: 得到特征金字塔
        pose_features = self.pose_encoder(input_data)
        pose_features = self._get_pose_feature(pose_features)
        # pose_features: list of [(B*V, C_i, H_i, W_i)]
        
        # 组特征交互（可选）
        if self.group_feature_interaction is not None:
            pose_features = self._group_feature_interaction_apply(
                pose_features
            )
        
        # ===== 迭代预测 =====
        all_iterations = []
        
        for iter_idx in range(self.num_iterations):
            feat_idx = self.feat_indices[iter_idx]
            
            # 提取当前分辨率的特征
            current_feat = pose_features[feat_idx]  # [B*V, C, H, W]
            current_feat = current_feat.view(B, V, *current_feat.shape[1:])
            current_feat_0 = current_feat[:, 0]  # [B, C, H, W]
            current_feat_1 = current_feat[:, 1]  # [B, C, H, W]
            
            # 第一次迭代：直接使用原始特征
            if iter_idx == 0:
                feat_0_input = current_feat_0
                feat_1_input = current_feat_1
                K0 = context['intrinsics'][:, 0]
                K1 = context['intrinsics'][:, 1]
            else:
                # 后续迭代：融合 warped feature
                prev_output = all_iterations[-1]
                
                # 特征融合   
                if iter_idx > 0 and self.feature_fusion[iter_idx] is not None:
                    fusion_module = self.feature_fusion[iter_idx]
                    if isinstance(fusion_module, FeatureFusion):
                        # FeatureFusion: 处理不同分辨率
                        feat_0_input = fusion_module(
                            current_feat_0, prev_output['last_features_0']       # Todo:现在不考虑大于两次的迭代，是基于哪个特征做不同分辨率的融合
                        )
                        feat_1_input = fusion_module(
                            current_feat_1, prev_output['last_features_1']
                        )
                    else:
                        raise ValueError(f"Unsupported fusion strategy: {self.fusion_strategy}")
                
                # Warp Feature0 到 Feature1 空间
                target_size = current_feat_1.shape[-2:]
                warped_feat_0, warp_mask = self._warp_feature(
                    feat_0=feat_0_input,
                    depth_1=prev_output['depth_map'][:, 1].detach(),
                    # 使用 Feature1 的深度
                    T_0to1=prev_output['pred_01'].detach(),
                    K0=context['intrinsics'][:, 0],
                    K1=context['intrinsics'][:, 1],
                    target_size=target_size
                )
                
                feat_0_input = warped_feat_0
                feat_1_input = feat_1_input
                K0 = context['intrinsics'][:, 1]
                K1 = context['intrinsics'][:, 1]
            
            # 单次迭代预测
            iter_output = self._single_iteration(
                decoder_idx=iter_idx,
                feat_0=feat_0_input,
                feat_1=feat_1_input,
                intrinsics=torch.stack([K0, K1], dim=1),
                context=context
            )
            
            self.update_results(all_iterations, iter_output, iter_idx, context['gt_depth0'], K0=context['intrinsics'][:, 0], K1=context['intrinsics'][:, 1])
        
        # ===== 组装输出 =====
        # 获取 GT 位姿
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(
                context["extrinsics"]
            )
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)
        
        # 输出所有迭代（用于多级监督）
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": all_iterations[-1]['pred_01'],
            "pred_pose_1to0": all_iterations[-1]['pred_10'],
            "gt_pose_0to1": gt_pose_0to1,
            "is_multi_stage": True,
            "depth_map": all_iterations[-1]['depth_map'],
            "depth_uncertainty": all_iterations[-1]['depth_uncertainty'],
            # 所有迭代的输出（用于多级监督）
            "all_iterations": [
                {
                    'pred_01': it['pred_01'],
                    'pred_10': it['pred_10'],
                    'depth_map': it['depth_map'],
                    'depth_uncertainty': it['depth_uncertainty'],
                }
                for it in all_iterations
            ]
        }
        
        return context, features

class PoseJointEnhancerIterV2(PoseJointEnhancerIter):
    """
    迭代式姿态估计器 V2：移除 FeatureFusion，使用 V3 decoder 的先验编码
    
    核心改进：
    1. 第1次迭代：与原来一致，不传入先验
    2. >=2次迭代：
       - 直接使用 warped_feat0（无需 FeatureFusion）
       - 传入 prev_axisangle, prev_trans, prev_disp 到 V3 decoder
       - 内参使用 [K1, K1]（因为都在 view1 空间）
       - Warp 时使用 prev_output['depth_map'][:, 1]
    3. 深度监督：>=2次迭代只监督 channel 1
    
    参考：
        - V3 decoder 傅里叶编码: γ(p) = [sin(2^k πp), cos(2^k πp)]
        - 位姿复合: T_new = T_delta @ T_last
    """
    
    def _init_model(self, cfg: PoseEnhancerCfg):
        """初始化编码器和多个解码器，移除 FeatureFusion"""
        # 初始化共享编码器
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](
            **cfg.pose_encoder
        )
        
        # 获取迭代配置
        if cfg.iter_cfg is None:
            raise ValueError(
                "iter_cfg is required for PoseJointEnhancerIterV2"
            )
        
        self.num_iterations = cfg.iter_cfg.num_iterations
        self.feat_indices = cfg.iter_cfg.feat_indices
        self.fusion_strategy = cfg.iter_cfg.fusion_strategy
        self.output_all_iterations = cfg.iter_cfg.output_all_iterations
        
        # 向后兼容性处理和配置验证
        view_fused_config = cfg.pose_decoder.get("view_fused_dict")
        view_fused_list = cfg.pose_decoder.get("view_fused_dicts")
        
        if view_fused_list is None and view_fused_config is not None:
            # 旧配置：所有迭代共享同一个配置
            logger.info(
                "使用旧配置格式 view_fused_dict，"
                "所有迭代将共享相同的 view fusion 配置"
            )
        elif view_fused_list is not None:
            # 新配置：验证列表长度
            if len(view_fused_list) < self.num_iterations:
                logger.warning(
                    f"view_fused_dicts 长度 "
                    f"({len(view_fused_list)}) < "
                    f"迭代次数 ({self.num_iterations})，"
                    f"将重用最后一个配置"
                )
        else:
            raise ValueError(
                "Either view_fused_dict or view_fused_dicts "
                "must be provided in pose_decoder config"
            )
        
        # 初始化 N 个独立解码器（或共享）
        self.decoders = nn.ModuleList()
        
        # V2: 不再初始化 FeatureFusion
        # self.feature_fusion 保持为空列表以保持接口兼容
        self.feature_fusion = nn.ModuleList()
        
        for i in range(self.num_iterations):
            # 每个解码器可能使用不同分辨率的特征
            feat_idx = self.feat_indices[i]
            decoder_cfg = dict(cfg.pose_decoder)
            decoder_cfg.update(
                num_ch_enc=self.pose_encoder.num_ch_enc,
                feat_index=feat_idx,
                use_prev_encoding=False if i > 0 else False
            )
            
            # 支持每个迭代独立的 view_fused_dict
            if "view_fused_dicts" in decoder_cfg:
                # 使用列表中对应的配置
                if i < len(decoder_cfg["view_fused_dicts"]):
                    decoder_cfg["view_fused_dict"] = (
                        decoder_cfg["view_fused_dicts"][i]
                    )
                else:
                    # 超出列表长度，重用最后一个
                    decoder_cfg["view_fused_dict"] = (
                        decoder_cfg["view_fused_dicts"][-1]
                    )
                # 删除列表键，避免传入 decoder
                del decoder_cfg["view_fused_dicts"]
            
            if cfg.iter_cfg.decoder_shared and i > 1:
                # 共享解码器：重用第一个
                self.decoders.append(self.decoders[1])
            else:
                # 独立解码器（确保使用 V3）
                decoder_name = decoder_cfg["name"]
                if "v3" not in decoder_name:
                    logger.warning(
                        f"PoseJointEnhancerIterV2 建议使用 "
                        f"PoseDecoderDepthAwareV3，"
                        f"当前配置: {decoder_name}"
                    )
                self.decoders.append(
                    POSE_DECODERS[decoder_cfg["name"]](**decoder_cfg)
                )
            
            # V2: 不再初始化 FeatureFusion，添加 None 占位
            self.feature_fusion.append(None)
        
        # 其他组件（与父类相同）
        self.feat_index = cfg.pose_decoder.get("feat_index", -2)
        
        # 可选的特征融合模块
        if cfg.feat_fusion:
            feat_fusion_cfg = dict(cfg.feat_fusion)
            feat_fusion_cfg.update(num_ch_enc=self.pose_encoder.num_ch_enc)
            self.feat_fusion = FEAT_FUSION[feat_fusion_cfg["name"]](
                **feat_fusion_cfg
            )
        else:
            self.feat_fusion = None
        
        # 可选的特征注意力模块
        if cfg.feat_attn:
            feat_attn_cfg = dict(cfg.feat_attn)
            self.feat_attn = PairwiseFeatAttention(**feat_attn_cfg)
        else:
            self.feat_attn = None
        
        # 可选的组特征交互
        self.group_feature_interaction = None
        if bool(getattr(cfg, "group_feature_interaction", False)):
            channel_num = self.pose_encoder.num_ch_enc[self.feat_index]
            self.group_feature_interaction = (
                EfficientConv3DViewFusion(
                    channels=int(channel_num),
                    num_views=2,
                    cross_view_strength='medium',
                    use_intra_att=True,
                    view_branch=True,
                    view_fused=False,
                )
            )
        
        # 深度分支设为 None（使用 decoder 内部的深度预测）
        self.depth_branch = None
    
    def _process_single_prediction(
        self, decoder_output, context
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        处理 PoseDecoderDepthAwareV2 的输出：
        (rotation, translation, depth_map, depth_uncertainty)
        
        Args:
            decoder_output: decoder 的输出（4 元组）
            context: 上下文字典
            
        Returns:
            (pred_01, pred_10): 两个方向的预测位姿
        """
        
        # 解析 4 个返回值
        if isinstance(decoder_output, (tuple, list)):
            if len(decoder_output) != 7:
                raise ValueError(
                    f"Expected 6 outputs from PoseDecoderDepthAwareV2, "
                    f"got {len(decoder_output)}"
                )
            (rotation, translation, 
             depth_map, depth_uncertainty, 
             last_features_0, last_features_1, disp_map) = decoder_output
        else:
            raise ValueError(
                f"Unexpected decoder output type: {type(decoder_output)}"
            )
        
        # 存储深度图到实例变量（稍后放入 context）
        self._current_depth_map = depth_map
        self._current_depth_uncertainty = depth_uncertainty
        
        # 处理旋转 (axis-angle -> 旋转矩阵)
        axisangle = rotation  # [B, F, 1, 3]
        RT_10 = rot_from_axisangle(axisangle[:, 1:2]).contiguous()  # 只使用第2个方向的旋转
        if RT_10.dim() == 2:
            RT_10 = RT_10.unsqueeze(0)
        RT_10[:, :3, 3] = translation[:, 1, 0]
        
        RT_01 = RT_10.inverse()
        
        return RT_01, RT_10

    def _single_iteration(
        self,
        decoder_idx: int,
        feat_0: torch.Tensor,
        feat_1: torch.Tensor,
        intrinsics: torch.Tensor,
        context: dict,
        prev_axisangle: torch.Tensor | None = None,
        prev_trans: torch.Tensor | None = None,
        prev_disp: torch.Tensor | None = None
    ) -> dict:
        """
        单次迭代预测，支持传入先验（V3 decoder）
        
        Args:
            decoder_idx: 解码器索引
            feat_0: Feature0 [B, C, H, W]
            feat_1: Feature1 [B, C, H, W]
            intrinsics: [B, 2, 3, 3]
            context: 上下文字典
            prev_axisangle: 上次预测的旋转（轴角）[B, 3]
            prev_trans: 上次预测的平移 [B, 3]
            prev_disp: 上次预测的视差图 [B, 1, H, W]
        
        Returns:
            iteration_output: 包含预测结果的字典
        """
        # 拼接两个视图的特征
        B = feat_0.shape[0]
        input_feature = torch.stack([feat_0, feat_1], dim=1)
        # input_feature: [B, 2, C, H, W]
        
        # 转换为 list of features (模拟特征金字塔结构)
        feat_idx = self.feat_indices[decoder_idx]
        
        # 创建特征金字塔（只填充当前层）
        pose_features = [None] * (feat_idx + 1)
        pose_features[feat_idx] = input_feature.reshape(
            B * 2, *input_feature.shape[2:]
        )
        
        # Decoder 前向（V3 支持先验输入）
        decoder_output = self.decoders[decoder_idx](
            pose_features,
            intrinsics,
            rot_context=None,
            prev_axisangle=prev_axisangle,
            prev_trans=prev_trans,
            prev_disp=prev_disp
        )
        
        # 解析输出
        (rotation, translation, depth_map, depth_uncertainty,
         last_features_0, last_features_1, disp_map) = decoder_output
        
        # 处理为位姿矩阵
        pred_01, pred_10 = self._process_single_prediction(
            decoder_output, context
        )

        return {
            'rotation': rotation if decoder_idx == 0 else None,
            'translation': translation if decoder_idx == 0 else None,
            'depth_map': depth_map,
            'disp_map': disp_map,
            'depth_uncertainty': depth_uncertainty,
            'last_features_0': last_features_0,
            'last_features_1': last_features_1,
            'pred_01': pred_01,
            'pred_10': pred_10,
        }
    
    def update_results(
        self,
        all_iterations: list[dict],
        decoder_output: dict,
        decoder_idx: int,
        gt_depth0: torch.Tensor,
        K0: torch.Tensor,
        K1: torch.Tensor
    ) -> list[dict]:
        """
        更新结果，V2: 简化版本，移除 depth warp
        
        Args:
            all_iterations: 所有迭代的输出
            decoder_output: 当前解码器的输出
            decoder_idx: 解码器索引
            gt_depth0: GT 深度（保留接口兼容性，不使用）
            K0: view0 内参（保留接口兼容性，不使用）
            K1: view1 内参（保留接口兼容性，不使用）
        
        Returns:
            更新后的 all_iterations
        """
        if decoder_idx == 0:
            # 第1次迭代：直接添加
            all_iterations.append(decoder_output)
            return all_iterations
        
        # >=2次迭代：复合位姿
        pred_01 = decoder_output['pred_01'].clone()
        pred_10 = decoder_output['pred_10'].clone()
        
        last_pred_01 = all_iterations[-1]['pred_01']
        last_pred_10 = all_iterations[-1]['pred_10']
        
        # 位姿复合
        decoder_output['pred_01'] = self._update_pred(
            pred_01, last_pred_01.detach()
        )
        decoder_output['pred_10'] = self._update_pred(
            pred_10, last_pred_10.detach()
        )
        # 保存残差位姿
        decoder_output['pred_01_res'] = pred_01
        decoder_output['pred_10_res'] = pred_10
        
        axisangle = LossPoseRelative._matrix_to_axisangle(torch.stack([pred_01, pred_10], dim=1))
        decoder_output['rotation'] = axisangle

        decoder_output['translation'] = torch.stack([decoder_output['pred_01'][:, :3, 3], decoder_output['pred_10'][:, :3, 3]], dim=1)
        all_iterations.append(decoder_output)
        return all_iterations
    
    def forward(
        self,
        context: dict,
        features: Sequence
    ) -> tuple[Dict, Sequence]:
        """
        迭代式前向传播（V2 版本）
        
        核心改进：
        - >=2次迭代直接使用 warped_feat0，不使用 FeatureFusion
        - 传入先验到 V3 decoder
        - 内参调整为 [K1, K1]
        
        Args:
            context: 包含 image, intrinsics, extrinsics 等信息的字典
            features: 预提取的特征（本实现中未使用）
        
        Returns:
            context: 更新后的 context，包含 _enhancer_outputs
            features: 原始 features（未修改）
        """
        # ===== 准备输入和编码 =====
        if self.cfg.input_data == "image":
            input_data = context["image"]  # [B, V, 3, H, W]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        
        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]),
                    size=input_data.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                ).view_as(input_data)
            input_data = torch.cat([input_data, norm_xy], dim=2)
        
        B, V = input_data.shape[:2]
        input_data = input_data.reshape(B * V, *input_data.shape[2:])
        
        # Encoder: 得到特征金字塔
        pose_features = self.pose_encoder(input_data)
        pose_features = self._get_pose_feature(pose_features)
        # pose_features: list of [(B*V, C_i, H_i, W_i)]
        
        # 组特征交互（可选）
        if self.group_feature_interaction is not None:
            pose_features = self._group_feature_interaction_apply(
                pose_features
            )
        
        # ===== 迭代预测 =====
        all_iterations = []
        
        for iter_idx in range(self.num_iterations):
            feat_idx = self.feat_indices[iter_idx]
            
            # 提取当前分辨率的特征
            current_feat = pose_features[feat_idx]  # [B*V, C, H, W]
            current_feat = current_feat.view(
                B, V, *current_feat.shape[1:]
            )
            current_feat_0 = current_feat[:, 0]  # [B, C, H, W]
            current_feat_1 = current_feat[:, 1]  # [B, C, H, W]
            
            # 第一次迭代：直接使用原始特征
            if iter_idx == 0:
                feat_0_input = current_feat_0
                feat_1_input = current_feat_1
                K0 = context['intrinsics'][:, 0]
                K1 = context['intrinsics'][:, 1]
                prev_axisangle = None
                prev_trans = None
                prev_disp = None
            else:
                # 后续迭代：V2 改进逻辑
                prev_output = all_iterations[-1]
                
                # V2: 直接 warp，不使用 FeatureFusion
                warped_feat_0, warp_mask = self._warp_feature(
                    feat_0=current_feat_0,
                    depth_1=prev_output['depth_map'][:, 1].detach(),
                    T_0to1=prev_output['pred_01'].detach(),
                    K0=context['intrinsics'][:, 0],
                    K1=context['intrinsics'][:, 1],
                    target_size=current_feat_1.shape[-2:]
                )
                
                feat_0_input = warped_feat_0
                feat_1_input = current_feat_1
                # V2: 都在 view1 空间，内参使用 [K1, K1]
                K0 = context['intrinsics'][:, 1]
                K1 = context['intrinsics'][:, 1]
                
                # V2: 准备先验（从上次的 rotation/translation 提取）
                # rotation: [B, F, 1, rot_dim]
                prev_axisangle = prev_output['rotation']  # [B, rot_dim]
                prev_trans = prev_output['translation']  # [B, 3]
                prev_disp = prev_output.get('disp_map')  # [B, 2, H, W]
            
            # 单次迭代预测（V2: 传入先验）
            iter_output = self._single_iteration(
                decoder_idx=iter_idx,
                feat_0=feat_0_input,
                feat_1=feat_1_input,
                intrinsics=torch.stack([K0, K1], dim=1),
                context=context,
                prev_axisangle=prev_axisangle,
                prev_trans=prev_trans,
                prev_disp=prev_disp
            )
            
            # 更新结果
            self.update_results(
                all_iterations,
                iter_output,
                iter_idx,
                context.get('gt_depth0'),
                K0=context['intrinsics'][:, 0],
                K1=context['intrinsics'][:, 1]
            )
        
        # ===== 组装输出 =====
        # 获取 GT 位姿
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(
                context["extrinsics"]
            )
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)
        
        # 输出所有迭代（用于多级监督）
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": all_iterations[-1]['pred_01'],
            "pred_pose_1to0": all_iterations[-1]['pred_10'],
            "gt_pose_0to1": gt_pose_0to1,
            "is_multi_stage": True,
            "depth_map": all_iterations[-1]['depth_map'],
            "depth_uncertainty": all_iterations[-1]['depth_uncertainty'],
            # 所有迭代的输出（用于多级监督）
            "all_iterations": [
                {
                    'pred_01': it['pred_01'],
                    'pred_10': it['pred_10'],
                    'depth_map': it['depth_map'],
                    'depth_uncertainty': it['depth_uncertainty'],
                }
                for it in all_iterations
            ]
        }
        
        return context, features


class PoseJointEnhancerIterV3(PoseJointEnhancerIter):
    """
    迭代式姿态估计器 V3：简化FiLM版本
    
    核心特点：
    1. 使用 UpConvFPN 统一特征为 256 通道
    2. 粗旋转预测（-1层）→ R0, log_var0
    3. 精细旋转预测（-3层）+ FiLM(R0, log_var0) → R1, log_var1
    4. 旋转复合：R_total = R1 @ R0
    5. 平移+深度预测（-1层）+ FiLM(R_total, log_var_total)
    
    简化设计：
    - 旋转和不确定性是全局一致的低维向量（各3维）
    - 直接用MLP生成FiLM参数，无需Fourier编码
    
    参考：
        - FiLM: Feature-wise Linear Modulation
        - 旋转复合: R_total = R_fine @ R_coarse
    """
    
    def _init_model(self, cfg: PoseEnhancerCfg):
        """初始化编码器、FPN和解码器"""
        # 初始化共享编码器
        self.pose_encoder = POSE_ENCODERS[cfg.pose_encoder["name"]](
            **cfg.pose_encoder
        )
        
        # 初始化 UpConvFPN：统一输出 256 通道
        # 从编码器获取通道数配置（从深到浅）
        # 假设编码器输出 [C0, C1, C2, C3, C4]，我们需要反向使用
        num_ch_enc = self.pose_encoder.num_ch_enc
        # FPN输入：从深到浅 [C4, C3, C2, C1]
        fpn_input_channels = [
            num_ch_enc[1], 
            num_ch_enc[2], 
            num_ch_enc[3], 
            num_ch_enc[4]
        ]
        self.fpn = UpConvFPN(
            input_channels=fpn_input_channels, 
            output_channels=256
        )
        
        # 粗旋转解码器（使用 -1 层 FPN 特征）
        if cfg.pose_decoder_rotation is None:
            raise ValueError(
                "pose_decoder_rotation is required for "
                "PoseJointEnhancerIterV3"
            )
        rot_coarse_cfg = dict(cfg.pose_decoder_rotation)
        rot_coarse_cfg.update(
            num_ch_enc=[256, 256, 256, 256, 256],  # FPN统一256通道
            feat_index=-1,
            predict_rot_uncertainty=True  # 输出不确定性
        )
        self.rot_coarse_decoder = POSE_DECODERS[
            rot_coarse_cfg["name"]
        ](**rot_coarse_cfg)
        
        # 精细旋转解码器（使用 -3 层 FPN 特征 + FiLM）
        if cfg.pose_decoder_rotation_fine is None:
            raise ValueError(
                "pose_decoder_rotation_fine is required for "
                "PoseJointEnhancerIterV3"
            )
        rot_fine_cfg = dict(cfg.pose_decoder_rotation_fine)
        rot_fine_cfg.update(
            num_ch_enc=[256, 256, 256, 256, 256],
            feat_index=-3,
            predict_rot_uncertainty=True,
            use_rot_context=True  # 启用旋转上下文
        )
        self.rot_fine_decoder = POSE_DECODERS[
            rot_fine_cfg["name"]
        ](**rot_fine_cfg)
        
        # 平移+深度解码器（使用 -1 层 FPN 特征 + FiLM）
        pose_decoder_cfg = dict(cfg.pose_decoder)
        pose_decoder_cfg.update(
            num_ch_enc=[256, 256, 256, 256, 256],
            feat_index=-1,
            use_rot_film=True  # 启用FiLM调制
        )
        self.pose_decoder = POSE_DECODERS[
            pose_decoder_cfg["name"]
        ](**pose_decoder_cfg)
        
        # 其他组件（保持与父类一致）
        self.feat_index = cfg.pose_decoder.get("feat_index", -2)
        
        # 可选的特征融合模块
        if cfg.feat_fusion:
            feat_fusion_cfg = dict(cfg.feat_fusion)
            feat_fusion_cfg.update(num_ch_enc=self.pose_encoder.num_ch_enc)
            self.feat_fusion = FEAT_FUSION[feat_fusion_cfg["name"]](
                **feat_fusion_cfg
            )
        else:
            self.feat_fusion = None
        
        # 可选的特征注意力模块
        if cfg.feat_attn:
            feat_attn_cfg = dict(cfg.feat_attn)
            self.feat_attn = PairwiseFeatAttention(**feat_attn_cfg)
        else:
            self.feat_attn = None
        
        # 可选的组特征交互
        self.group_feature_interaction = None
        if bool(getattr(cfg, "group_feature_interaction", False)):
            channel_num = self.pose_encoder.num_ch_enc[self.feat_index]
            self.group_feature_interaction = (
                EfficientConv3DViewFusion(
                    channels=int(channel_num),
                    num_views=2,
                    cross_view_strength='medium',
                    use_intra_att=True,
                    view_branch=True,
                    view_fused=False,
                )
            )
        
        # 深度分支设为 None（使用 decoder 内部的深度预测）
        self.depth_branch = None
    
    def _predict_coarse_rotation(
        self,
        fpn_features: List[torch.Tensor],
        intrinsics: torch.Tensor,
        B: int,
        V: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        粗旋转预测（-1层FPN特征）
        
        Args:
            fpn_features: FPN特征列表 [fpn_4, fpn_3, fpn_2, fpn_1]
            intrinsics: [B, 2, 3, 3] 相机内参
            B: batch size
            V: 视图数（通常为2）
        
        Returns:
            R_coarse: [B, 3, 3] 粗旋转矩阵
            axisangle_coarse: [B, 3] 粗旋转轴角
            log_var_coarse: [B, 3] 粗旋转不确定性
        """
        # 使用 -1 层 FPN 特征（最高分辨率）
        feat_coarse = fpn_features[-1]  # [B*V, 256, H, W]
        feat_coarse = feat_coarse.view(B, V, *feat_coarse.shape[1:])
        
        # 准备输入：[B*V, 256, H, W]
        feat_coarse_flat = feat_coarse.reshape(
            B * V, *feat_coarse.shape[2:]
        )
        
        # 粗旋转解码
        rot_output = self.rot_coarse_decoder(
            [None, None, None, None, feat_coarse_flat],
            intrinsics,
            rot_context=None
        )
        
        # 解析输出
        if isinstance(rot_output, (tuple, list)):
            # 支持两种输出格式：
            # 1. PoseDecoderRotation: (axisangle, translation, log_var)
            # 2. PoseDecoderDepthAwareV3: (rotation, translation, depth_map, 
            #    rot_uncertainty, last_features_0, last_features_1, disp_map)
            if len(rot_output) == 3:
                # PoseDecoderRotation 格式
                axisangle, translation, log_var = rot_output
            elif len(rot_output) == 7:
                # PoseDecoderDepthAwareV3 格式
                # 注意：第4个返回值现在是 rot_uncertainty 而非 
                # depth_uncertainty
                axisangle, translation, _, rot_uncertainty, _, _, _ = (
                    rot_output
                )
                # 提取旋转不确定性
                if rot_uncertainty is not None:
                    log_var = rot_uncertainty  # [B, F, 1, 3]
                else:
                    log_var = None
            else:
                raise ValueError(
                    f"Unexpected rot_coarse_decoder output length: "
                    f"{len(rot_output)}, expected 3 or 7"
                )
        else:
            raise ValueError(
                f"Unexpected rot_coarse_decoder output: "
                f"{type(rot_output)}"
            )
        
        # axisangle: [B, F, 1, 3]，取第2个方向（1->0反向）
        axisangle_coarse = axisangle[:, 1, 0, :]  # [B, 3]
        if log_var is not None:
            log_var_coarse = log_var[:, 1, 0, :]  # [B, 3]
        else:
            log_var_coarse = torch.zeros_like(axisangle_coarse)
        
        # 转换为旋转矩阵
        R_coarse = rot_from_axisangle(
            axisangle_coarse.unsqueeze(1)
        ).squeeze(1)  # [B, 3, 3]
        
        return R_coarse, axisangle_coarse, log_var_coarse
    
    def _predict_fine_rotation(
        self,
        fpn_features: List[torch.Tensor],
        intrinsics: torch.Tensor,
        rot_context: torch.Tensor,
        R_coarse: torch.Tensor,
        B: int,
        V: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        精细旋转预测（-3层FPN特征 + FiLM调制）
        
        Args:
            fpn_features: FPN特征列表
            intrinsics: [B, 2, 3, 3] 相机内参
            rot_context: [B, 6] 旋转上下文（axis-angle[3] + log-var[3]）
            R_coarse: [B, 3, 3] 粗旋转矩阵（用于 warp features）
            B: batch size
            V: 视图数
        
        Returns:
            R_fine: [B, 3, 3] 精细旋转矩阵（残差）
            axisangle_fine: [B, 3] 精细旋转轴角
            log_var_fine: [B, 3] 精细旋转不确定性
        """
        # 使用 -3 层 FPN 特征（中等分辨率）
        feat_fine = fpn_features[-3]  # [B*V, 256, H, W]
        feat_fine = feat_fine.view(B, V, *feat_fine.shape[1:])
        
        # === Feature Warping: 使用粗旋转对齐 feature0 到 feature1 ===
        feat0 = feat_fine[:, 0]  # [B, 256, H, W]
        feat1 = feat_fine[:, 1]  # [B, 256, H, W]
        K0 = intrinsics[:, 0]  # [B, 3, 3]
        K1 = intrinsics[:, 1]  # [B, 3, 3]
        
        # Warp feat0 到 feat1 坐标系
        feat0_warped, valid_mask, _ = homo_rot_features_indoor(
            feat0, K0, K1,
            axisangle=None,
            R_gt=R_coarse[..., :3, :3],
            use_dynamic_size=False,
            margin=0
        )
        
        # 组合 warped feature0 和 feature1
        feat_fine_aligned = torch.stack(
            [feat0_warped, feat1], dim=1
        )  # [B, 2, 256, H, W]
        
        # 准备输入
        feat_fine_flat = feat_fine_aligned.reshape(
            B * V, *feat_fine_aligned.shape[2:]
        )
        
        # 精细旋转解码（带FiLM调制）
        rot_output = self.rot_fine_decoder(
            [None,  feat_fine_flat, None, None],
            torch.stack([K1, K1], dim=1),
            rot_context=rot_context
        )
        
        # 解析输出
        if isinstance(rot_output, (tuple, list)):
            # 支持两种输出格式：
            # 1. PoseDecoderRotation: (axisangle, translation, log_var)
            # 2. PoseDecoderDepthAwareV3: (rotation, translation, depth_map, 
            #    rot_uncertainty, last_features_0, last_features_1, disp_map)
            if len(rot_output) == 3:
                # PoseDecoderRotation 格式
                axisangle, translation, log_var = rot_output
            elif len(rot_output) == 7:
                # PoseDecoderDepthAwareV3 格式
                # 注意：第4个返回值现在是 rot_uncertainty 而非 
                # depth_uncertainty
                axisangle, translation, _, rot_uncertainty, _, _, _ = (
                    rot_output
                )
                # 提取旋转不确定性
                if rot_uncertainty is not None:
                    log_var = rot_uncertainty  # [B, F, 1, 3]
                else:
                    log_var = None
            else:
                raise ValueError(
                    f"Unexpected rot_fine_decoder output length: "
                    f"{len(rot_output)}, expected 3 or 7"
                )
        else:
            raise ValueError(
                f"Unexpected rot_fine_decoder output: "
                f"{type(rot_output)}"
            )
        
        # 取第2个方向
        axisangle_fine = axisangle[:, 1, 0, :]  # [B, 3]
        if log_var is not None:
            log_var_fine = log_var[:, 1, 0, :]  # [B, 3]
        else:
            log_var_fine = torch.zeros_like(axisangle_fine)
        
        # 转换为旋转矩阵
        R_fine = rot_from_axisangle(
            axisangle_fine.unsqueeze(1)
        ).squeeze(1)  # [B, 3, 3]
        
        return R_fine, axisangle_fine, log_var_fine
    
    def _predict_translation_depth(
        self,
        fpn_features: List[torch.Tensor],
        intrinsics: torch.Tensor,
        rot_context: torch.Tensor,
        R_total: torch.Tensor,
        B: int,
        V: int
    ) -> dict:
        """
        平移和深度预测（-1层FPN特征 + FiLM调制）
        
        Args:
            fpn_features: FPN特征列表
            intrinsics: [B, 2, 3, 3] 相机内参
            rot_context: [B, 6] 旋转上下文（总旋转 + 总不确定性）
            R_total: [B, 3, 3] 总旋转矩阵（用于 warp features）
            B: batch size
            V: 视图数
        
        Returns:
            包含平移、深度等信息的字典
        """
        # 使用 -1 层 FPN 特征
        feat_trans = fpn_features[-1]  # [B*V, 256, H, W]
        feat_trans = feat_trans.view(B, V, *feat_trans.shape[1:])
        
        # === Feature Warping: 使用总旋转对齐 feature0 到 feature1 ===
        feat0 = feat_trans[:, 0]  # [B, 256, H, W]
        feat1 = feat_trans[:, 1]  # [B, 256, H, W]
        K0 = intrinsics[:, 0]  # [B, 3, 3]
        K1 = intrinsics[:, 1]  # [B, 3, 3]
        
        # Warp feat0 到 feat1 坐标系
        feat0_warped, valid_mask, _ = homo_rot_features_indoor(
            feat0, K0, K1,
            axisangle=None,
            R_gt=R_total[..., :3, :3].detach(),
            use_dynamic_size=False,
            margin=0
        )
        
        # 组合 warped feature0 和 feature1
        feat_trans_aligned = torch.stack(
            [feat0_warped, feat1], dim=1
        )  # [B, 2, 256, H, W]
        
        # 准备输入
        feat_trans_flat = feat_trans_aligned.reshape(
            B * V, *feat_trans_aligned.shape[2:]
        )
        
        # 平移+深度解码（带FiLM调制）
        pose_output = self.pose_decoder(
            [None, None, None, None, feat_trans_flat],
            torch.stack([K1, K1], dim=1),
            rot_context=rot_context
        )
        
        # 解析输出
        if isinstance(pose_output, (tuple, list)):
            if len(pose_output) != 7:
                raise ValueError(
                    f"Expected 7 outputs from pose_decoder, "
                    f"got {len(pose_output)}"
                )
            (rotation, translation, depth_map, depth_uncertainty,
             last_features_0, last_features_1, disp_map) = pose_output
        else:
            raise ValueError(
                f"Unexpected pose_decoder output: {type(pose_output)}"
            )
        
        return {
            'rotation': rotation,
            'translation': translation,
            'depth_map': depth_map,
            'depth_uncertainty': depth_uncertainty,
            'last_features_0': last_features_0,
            'last_features_1': last_features_1,
            'disp_map': disp_map,
        }
    
    def _compose_rotations(
        self,
        R1: torch.Tensor,
        R0: torch.Tensor
    ) -> torch.Tensor:
        """
        旋转复合：R_total = R1 @ R0
        
        Args:
            R1: [B, 3, 3] 精细旋转
            R0: [B, 3, 3] 粗旋转
        
        Returns:
            R_total: [B, 3, 3] 复合旋转
        """
        return torch.bmm(R1, R0)
    
    def _compose_uncertainties(
        self,
        log_var1: torch.Tensor,
        log_var0: torch.Tensor
    ) -> torch.Tensor:
        """
        不确定性复合（简化：取和）
        
        在对数方差空间，独立高斯的方差相加：
        var_total = var0 + var1
        log(var_total) ≈ log(exp(log_var0) + exp(log_var1))
        
        简化实现：使用 logsumexp 技巧
        
        Args:
            log_var1: [B, 3] 精细旋转不确定性
            log_var0: [B, 3] 粗旋转不确定性
        
        Returns:
            log_var_total: [B, 3] 复合不确定性
        """
        # var_total = exp(log_var0) + exp(log_var1)
        # log_var_total = log(var_total)
        var0 = torch.exp(log_var0)
        var1 = torch.exp(log_var1)
        var_total = var0 + var1
        log_var_total = torch.log(var_total + 1e-8)
        return log_var_total
    
    def forward(
        self,
        context: dict,
        features: Sequence
    ) -> tuple[Dict, Sequence]:
        """
        V3 前向传播
        
        流程：
        1. Encoder → 特征金字塔
        2. UpConvFPN → 统一 256 通道特征
        3. 粗旋转预测（-1层）→ R0, log_var0
        4. 精细旋转预测（-3层 + FiLM(R0, log_var0)）→ R1, log_var1
        5. 旋转复合：R_total = R1 @ R0
        6. 平移+深度预测（-1层 + FiLM(R_total, log_var_total)）
        
        Args:
            context: 包含 image, intrinsics, extrinsics 等信息的字典
            features: 预提取的特征（本实现中未使用）
        
        Returns:
            context: 更新后的 context，包含 _enhancer_outputs
            features: 原始 features（未修改）
        """
        # ===== 准备输入和编码 =====
        if self.cfg.input_data == "image":
            input_data = context["image"]  # [B, V, 3, H, W]
        else:
            raise ValueError(f"Invalid input_data: {self.cfg.input_data}")
        
        if self.cfg.use_norm_xy:
            norm_xy = context["norm_xy"]
            if norm_xy.shape[-2:] != input_data.shape[-2:]:
                norm_xy = F.interpolate(
                    norm_xy.reshape(-1, *norm_xy.shape[2:]),
                    size=input_data.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                ).view_as(input_data)
            input_data = torch.cat([input_data, norm_xy], dim=2)
        
        B, V = input_data.shape[:2]
        input_data = input_data.reshape(B * V, *input_data.shape[2:])
        
        # Encoder: 得到特征金字塔
        pose_features = self.pose_encoder(input_data)
        pose_features = self._get_pose_feature(pose_features)
        # pose_features: list of [(B*V, C_i, H_i, W_i)]
        
        # 组特征交互（可选）
        if self.group_feature_interaction is not None:
            pose_features = self._group_feature_interaction_apply(
                pose_features
            )
        
        # ===== UpConvFPN: 统一特征为 256 通道 =====
        # 提取 [feat_4, feat_3, feat_2, feat_1]
        fpn_input = [
            pose_features[1],
            pose_features[2],
            pose_features[3],
            pose_features[4],
        ]
        fpn_features = self.fpn(fpn_input)
        # fpn_features: [fpn_4, fpn_3, fpn_2, fpn_1]，每个 [B*V, 256, H, W]
        
        # ===== Step 1: 粗旋转预测 =====
        K0 = context['intrinsics'][:, 0]
        K1 = context['intrinsics'][:, 1]
        intrinsics = torch.stack([K0, K1], dim=1)
        
        R_coarse, axisangle_coarse, log_var_coarse = (
            self._predict_coarse_rotation(
                fpn_features, intrinsics, B, V
            )
        )
        if R_coarse.dim() == 2:
            R_coarse = R_coarse.unsqueeze(0)
        
        # ===== Step 2: 精细旋转预测（带FiLM + Feature Warping） =====
        rot_context_coarse = torch.cat(
            [axisangle_coarse, log_var_coarse], dim=-1
        )  # [B, 6]
        
        R_fine, axisangle_fine, log_var_fine = (
            self._predict_fine_rotation(
                fpn_features, intrinsics, rot_context_coarse,
                R_coarse,  # 新增：传入粗旋转矩阵
                B, V
            )
        )
        if R_fine.dim() == 2:
            R_fine = R_fine.unsqueeze(0)
        
        # ===== Step 3: 旋转复合 =====
        R_total = self._compose_rotations(R_fine, R_coarse)
        log_var_total = self._compose_uncertainties(
            log_var_fine, log_var_coarse
        )
        
        # 将总旋转转换为轴角
        # R_total: [B, 3, 3] -> axisangle_total: [B, 3]
        axisangle_total = LossPoseRelative._so3_log(R_total)  # [B, 3]
        
        # ===== Step 4: 平移+深度预测（带FiLM + Feature Warping） =====
        rot_context_total = torch.cat(
            [axisangle_total, log_var_total], dim=-1
        )  # [B, 6]
        
        trans_depth_output = self._predict_translation_depth(
            fpn_features, intrinsics, rot_context_total,
            R_total,  # 新增：传入总旋转矩阵
            B, V
        )
        
        # ===== 组装最终输出 =====
        # 使用总旋转和预测的平移构建位姿矩阵
        translation = trans_depth_output['translation']  # [B, F, 1, 3]
        
        # 构建 4x4 位姿矩阵
        # 使用第2个方向（1->0）的平移
        RT_10 = torch.eye(4, device=R_total.device, dtype=R_total.dtype)
        RT_10 = RT_10.unsqueeze(0).repeat(B, 1, 1)
        RT_10[:, :3, :3] = R_total[..., :3, :3]
        RT_10[:, :3, 3] = translation[:, 1, 0]  # [B, 3]
        
        RT_01 = RT_10.inverse()
        
        # 获取 GT 位姿
        gt_pose_0to1 = None
        if "extrinsics" in context:
            extrinsics_aligned = align_world_to_view0(
                context["extrinsics"]
            )
            if extrinsics_aligned.shape[1] >= 2:
                gt_pose_0to1 = relative_pose_0_to_1(extrinsics_aligned)
        
        # 输出
        context["_enhancer_outputs"] = {
            "pred_pose_0to1": RT_01,
            "pred_pose_1to0": RT_10,
            "gt_pose_0to1": gt_pose_0to1,
            "is_multi_stage": False,
            "depth_map": trans_depth_output['depth_map'],
            "depth_uncertainty": trans_depth_output['depth_uncertainty'],
            # 中间结果（用于调试/可视化）
            "R_coarse": R_coarse,
            "R_fine": R_fine,
            "R_total": R_total,
            "axisangle_coarse": axisangle_coarse,
            "axisangle_fine": axisangle_fine,
            "axisangle_total": axisangle_total,
            "log_var_coarse": log_var_coarse,
            "log_var_fine": log_var_fine,
            "log_var_total": log_var_total,
        }
        
        return context, features
 
