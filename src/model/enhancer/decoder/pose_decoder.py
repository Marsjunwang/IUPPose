# Copyright Niantic 2019. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

from __future__ import absolute_import, division, print_function

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from einops import rearrange
from src.model.enhancer.utils.model import (Conv, EfficientConv3DViewFusion, 
    Conv3DViewFusion, Conv3DViewFusion_v2)
from typing import Sequence, Union
from .depth_head import LightweightDepthHead, MultiScaleDepthHead
from .warp_utils import (
    warp_frame_depth, 
    compose_transform_matrix,
    axis_angle_to_rotation_matrix,
    rotation_6d_to_matrix,
    svd_orthogonalize
)
import copy


class RotationFiLMEncoder(nn.Module):
    """
    简化的旋转FiLM编码器：直接MLP编码，无Fourier变换
    
    将旋转（axis-angle 3维）和不确定性（log-variance 3维）编码为
    FiLM调制参数（gamma, beta），用于调制特征图。
    
    Args:
        feature_channels: 特征通道数（默认256）
        hidden_dim: MLP隐藏层维度（默认128）
    
    输入:
        rot_axisangle: [B, 3] 旋转轴角表示
        rot_log_var: [B, 3] 旋转不确定性（对数方差）
    
    输出:
        gamma: [B, feature_channels] FiLM缩放参数
        beta: [B, feature_channels] FiLM偏移参数
    """
    
    def __init__(
        self, 
        feature_channels: int = 256, 
        hidden_dim: int = 128
    ):
        super().__init__()
        # 输入: 旋转(3) + 不确定性(3) = 6维
        self.film_mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_channels * 2),
        )
        
        # 初始化权重
        for m in self.film_mlp:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self, 
        rot_axisangle: torch.Tensor, 
        rot_log_var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播：生成FiLM参数
        
        Args:
            rot_axisangle: [B, 3] 旋转轴角
            rot_log_var: [B, 3] 旋转不确定性
        
        Returns:
            gamma: [B, feature_channels] 缩放参数
            beta: [B, feature_channels] 偏移参数
        """
        # 直接拼接，无Fourier编码
        combined = torch.cat([rot_axisangle, rot_log_var], dim=-1)
        film_params = self.film_mlp(combined)
        gamma, beta = film_params.chunk(2, dim=-1)
        return gamma, beta

class PoseDecoder(nn.Module):
    def __init__(self, num_ch_enc, num_input_features, 
                 num_frames_to_predict_for=None, 
                 stride=1, 
                 joint_pose=False,
                 num_view_per_frame=1,
                 **kwargs):
        super(PoseDecoder, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features
        self.joint_pose = joint_pose
        self.num_view_per_frame = num_view_per_frame

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        self.convs = OrderedDict()
        self.convs[("squeeze")] = nn.Conv2d(self.num_ch_enc[-1], 256, 1)
        self.convs[("pose", 0)] = nn.Conv2d(num_input_features * 256, 256, 3, stride, 1)
        self.convs[("pose", 1)] = nn.Conv2d(256, 256, 3, stride, 1)
        self.convs[("pose", 2)] = nn.Conv2d(256, 6 * num_frames_to_predict_for, 1)

        self.relu = nn.ReLU(inplace=False)

        self.net = nn.ModuleList(list(self.convs.values()))
        self.net.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, input_features):
        B, C, H, W = input_features[-1].shape
        if self.joint_pose:
            last_features = input_features[-1].reshape(-1, self.num_view_per_frame, C, H, W).mean(1)
        else:
            last_features = input_features[-1]

        cat_features = self.relu(self.convs["squeeze"](last_features))

        out = cat_features

        for i in range(3):
            out = self.convs[("pose", i)](out)
            if i != 2:
                out = self.relu(out)

        out = out.mean(3).mean(2)

        out = out.view(-1, self.num_frames_to_predict_for, 1, 6)
        axisangle = 0.1 * out[..., :3]
        translation = 0.1 * out[..., 3:]

        return axisangle, translation

class PoseDecoderV2(nn.Module):
    """
    Pose decoder with translation and rotation heads
    """
    def __init__(self, num_ch_enc, num_input_features, 
                 num_frames_to_predict_for=None, 
                 stride=1, 
                 joint_pose=False,
                 num_view_per_frame=1,
                 **kwargs):
        super(PoseDecoderV2, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features
        self.joint_pose = joint_pose
        self.num_view_per_frame = num_view_per_frame

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        self.convs = OrderedDict()
        self.convs[("squeeze")] = nn.Conv2d(self.num_ch_enc[-1], 256, 1)
        # Trunk keeps a fixed 256-channel pipeline; heads branch from trunk
        self.convs[("pose", 0)] = nn.Conv2d(256, 256, 3, stride, 1)
        self.convs[("pose", 1)] = nn.Conv2d(256, 256, 3, stride, 1)
        # Rotation and translation heads (1x1) over the shared trunk
        self.convs[("pose", 2)] = nn.Conv2d(256, 3 * num_frames_to_predict_for, 1)
        self.convs[("pose", 3)] = nn.Conv2d(256, 3 * num_frames_to_predict_for, 1)

        self.relu = nn.ReLU(inplace=False)

        self.net = nn.ModuleList(list(self.convs.values()))
        self.net.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, input_features):
        B, C, H, W = input_features[-1].shape
        if self.joint_pose:
            last_features = input_features[-1].reshape(-1, self.num_view_per_frame, C, H, W).mean(1)
        else:
            last_features = input_features[-1]

        cat_features = self.relu(self.convs["squeeze"](last_features))

        # Shared trunk
        trunk = self.relu(self.convs[("pose", 0)](cat_features))
        trunk = self.relu(self.convs[("pose", 1)](trunk))

        # Heads
        rot_map = self.convs[("pose", 2)](trunk)
        trans_map = self.convs[("pose", 3)](trunk)

        # Global average pool to vectors
        rot_vec = rot_map.mean(3).mean(2)
        trans_vec = trans_map.mean(3).mean(2)

        axisangle = 0.1 * rot_vec.view(-1, self.num_frames_to_predict_for, 1, 3)
        translation = 0.1 * trans_vec.view(-1, self.num_frames_to_predict_for, 1, 3)

        return axisangle, translation
     
class PoseDecoderHomo(nn.Module):
    def __init__(self, num_ch_enc, num_input_features, 
                 num_frames_to_predict_for=None, 
                 stride=1, 
                 joint_pose=False,
                 num_view_per_frame=1,
                 **kwargs):
        super(PoseDecoderHomo, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features
        self.joint_pose = joint_pose
        self.num_view_per_frame = num_view_per_frame

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        self.convs = OrderedDict()
        self.convs[("squeeze")] = nn.Conv2d(2, 128, 1)
        # two conv blocks with residual and dropout after activation
        self.convs[("pose", 0)] = nn.Conv2d(128, 128, 3, stride, 1)
        self.convs[("pose", 1)] = nn.Conv2d(128, 128, 3, stride, 1)

        self.relu = nn.ReLU(inplace=False)
        self.dropout = nn.Dropout2d(p=0.2)

        self.net = nn.ModuleList(list(self.convs.values()))
        self.net.apply(self._init_weights)
        # replace conv heads with linear heads on pooled features for numerical stability
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.trans_head = nn.Linear(128, 3)
        self.rot_head = nn.Linear(128, 3)
        self.scale_head = nn.Linear(128, 1)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, input_features):
        B, C, H, W = input_features[-1].shape
        if self.joint_pose:
            last_features = input_features[-1].reshape(-1, self.num_view_per_frame, C, H, W).mean(1)
        else:
            last_features = input_features[-1]

        cat_features = self.relu(self.convs["squeeze"](last_features))

        out = cat_features

        # residual block stack
        for i in range(2):
            residual = out
            out = self.convs[("pose", i)](out)
            out = self.relu(out)
            out = self.dropout(out)
            # match shapes (they are equal here)
            out = out + residual

        # global average pool to vector
        out = self.global_pool(out).view(out.size(0), -1)
        
        axisangle = 0.1 * self.rot_head(out).view(-1, 
            1, 1, 3)
        translation = 0.1 * self.trans_head(out).view(-1, 
            1, 1, 3)
        scale = 0.1 * self.scale_head(out).view(-1, 
            1, 1, 1)

        return axisangle, translation * scale
    
class PoseDecoderRotation(nn.Module):
    def __init__(self, num_ch_enc, num_input_features, 
                 feat_index=-1,
                 num_frames_to_predict_for=None, 
                 stride: Union[int, Sequence[int]] = 1, 
                 joint_pose=False,
                 num_view_per_frame=1,
                 positional_encoding=False,
                 abs_pos_encoding=False,
                 rot_representation: str = "axisangle",
                 view_fused_dict: dict|None = None,
                 use_rot_context: bool = False,
                 predict_rot_uncertainty: bool = False,
                 use_step_conditioning: bool = False,
                 step_embed_dim: int = 64,
                 **kwargs):
        super(PoseDecoderRotation, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features
        self.joint_pose = joint_pose
        self.num_view_per_frame = num_view_per_frame
        self.rot_representation = str(rot_representation).lower()
        self.view_fused_dict = view_fused_dict
        self.predict_rot_uncertainty = bool(predict_rot_uncertainty)
        self.use_rot_context = bool(use_rot_context)
        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        self.convs = OrderedDict()
        stride_list = self._normalize_stride(stride)
        hidden_channels = int(kwargs.get("hidden_channels", 256))
        self.hidden_channels = hidden_channels
        self.convs[("squeeze")] = nn.Conv2d(self.num_ch_enc[feat_index], hidden_channels, 3, stride_list[0], 1)
        self.convs[("pose", 0)] = nn.Conv2d(num_input_features * hidden_channels, hidden_channels, 3, stride_list[1], 1)
        self.convs[("pose", 1)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[2], 1)

        self.relu = nn.ReLU(inplace=False)

        # MLP: 池化后特征增强(参考 reloc3r)
        self.more_mlps = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=False)
        )

        # 统一预测头: 256维 -> 15/18维
        rot_dim = 9 if self.rot_representation == "9d" else 3
        out_dim = rot_dim + 3  # rotation + translation
        if self.predict_rot_uncertainty:
            out_dim += 3  # + uncertainty
        out_dim = self.num_frames_to_predict_for * out_dim
        self.fc_pose = nn.Linear(hidden_channels, out_dim)

        self.net = nn.ModuleList(list(self.convs.values()))
        self.net.apply(self._init_weights)
        
        # 初始化 MLP 和 FC 层
        def _init_mlp_layers(m):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        self.more_mlps.apply(_init_mlp_layers)
        _init_mlp_layers(self.fc_pose)
        
        intr_in_dim = 9 + (6 if self.use_rot_context else 0)
        self.intrinsics_encoder = nn.Sequential(
            nn.Linear(intr_in_dim, 64),
            nn.ReLU(inplace=False),
            nn.Linear(64, 64)
        )
        self.film_gamma = nn.Linear(128, hidden_channels)
        self.film_beta  = nn.Linear(128, hidden_channels)

        self.use_step_conditioning = bool(use_step_conditioning)
        self.step_embed_dim = int(step_embed_dim)
        if self.use_step_conditioning:
            step_proj_last = nn.Linear(128, 128)
            nn.init.zeros_(step_proj_last.weight)
            nn.init.zeros_(step_proj_last.bias)
            self.step_proj = nn.Sequential(
                nn.Linear(self.step_embed_dim, 128),
                nn.SiLU(inplace=False),
                step_proj_last,
            )

        # 空间不确定性预测器（可选）
        self.use_uncertainty_weighted_pooling = kwargs.get(
            'use_uncertainty_weighted_pooling', False
        )
        if self.use_uncertainty_weighted_pooling:
            # 轻量级 1x1 conv 预测每个空间位置的不确定性
            self.spatial_uncertainty_pred = nn.Sequential(
                nn.Conv2d(
                    hidden_channels, 
                    hidden_channels // 4,
                    kernel_size=1, 
                    bias=True
                ),
                nn.ReLU(inplace=False),
                nn.Conv2d(hidden_channels // 4, 1, kernel_size=1, bias=True)
            )
            
            # 权重转换模式
            self.uncertainty_to_weight_mode = kwargs.get(
                'uncertainty_to_weight_mode', 'inverse_sigmoid'
            )
            # 可选: 'inverse_sigmoid' (低不确定性高权重)
            #      'softmax' (归一化到和为1)
            #      'inverse_softmax' (反向 + 归一化)
        
        # View-aware fusion: 3D conv across (view, H, W) to enhance RF and mix views
        # Input to Conv3d will be shaped as [B, C, V, H, W]
        if self.view_fused_dict["type"] == "conv3d":
            self.view_fuse3d = Conv3DViewFusion(
                self.num_ch_enc[feat_index], 
                self.num_frames_to_predict_for)
        elif self.view_fused_dict["type"] == "conv3d_v2":
            self.view_fuse3d = Conv3DViewFusion_v2(
                self.num_ch_enc[feat_index], 
                self.num_frames_to_predict_for)
        elif self.view_fused_dict["type"] == "conv2d":
            self.view_fuse3d = nn.Sequential(
                nn.Conv2d(self.num_ch_enc[feat_index] * 2, 
                          self.num_ch_enc[feat_index] * 2, 
                          kernel_size=(3, 3), 
                          dilation=(2, 2),
                          padding=(2, 2), 
                          groups=self.num_ch_enc[feat_index]*2,
                          bias=True),
                nn.BatchNorm2d(self.num_ch_enc[feat_index] * 2),
                nn.SiLU(inplace=False),
                nn.Conv2d(self.num_ch_enc[feat_index] * 2, 
                          self.num_ch_enc[feat_index] * 2, 
                          kernel_size=(3, 3), 
                          dilation=(2, 2),
                          padding=(2, 2), 
                          groups=self.num_ch_enc[feat_index],
                          bias=True),
                nn.BatchNorm2d(self.num_ch_enc[feat_index] * 2),
                nn.SiLU(inplace=False),
                nn.Conv2d(self.num_ch_enc[feat_index] * 2, 
                          self.num_ch_enc[feat_index] * 2, 
                          kernel_size=(3, 3), 
                          dilation=(2, 2),
                          padding=(2, 2), 
                          groups=self.num_ch_enc[feat_index],
                          bias=True),
                nn.BatchNorm2d(self.num_ch_enc[feat_index] * 2),
                nn.SiLU(inplace=False),
                nn.Conv2d(self.num_ch_enc[feat_index] * 2, 
                          self.num_ch_enc[feat_index] * 2, 
                          kernel_size=(3, 3), 
                          dilation=(2, 2),
                          padding=(2, 2), 
                          groups=self.num_ch_enc[feat_index],
                          bias=True),
                nn.BatchNorm2d(self.num_ch_enc[feat_index] * 2),
                nn.SiLU(inplace=False),
                nn.Conv2d(self.num_ch_enc[feat_index] * 2, 
                          self.num_ch_enc[feat_index], 
                          kernel_size=1, padding=0, bias=True),
                nn.BatchNorm2d(self.num_ch_enc[feat_index]),
                nn.SiLU(inplace=False),
            )
        elif self.view_fused_dict["type"] == "conv3d_efficient":
            self.view_fuse3d = EfficientConv3DViewFusion(
                self.num_ch_enc[feat_index],
                num_views= self.num_frames_to_predict_for,
                num_blocks=view_fused_dict["num_blocks"],
                cross_view_strength=view_fused_dict["cross_view_strength"],
                bottleneck_ratio = view_fused_dict["bottleneck_ratio"], 
                use_intra_att = view_fused_dict["use_intra_att"],
                view_branch = view_fused_dict["view_branch"],
                view_fused = view_fused_dict["view_fused"],
                block_type = view_fused_dict["block_type"]
            )
        elif self.view_fused_dict["type"] == "attention":
            from src.model.enhancer.utils.model import (
                AttentionViewFusion
            )
            self.view_fuse_attn = AttentionViewFusion(
                channels=self.num_ch_enc[feat_index],
                num_blocks=view_fused_dict.get("num_blocks", 4),
                attn_ratio=view_fused_dict.get("attn_ratio", 0.5),
                num_heads=view_fused_dict.get("num_heads", None),
                shortcut=view_fused_dict.get("shortcut", True),
                use_attn_pos_enc=view_fused_dict.get(
                    "use_attn_pos_enc", False
                ),
                attn_pos_enc_mode=view_fused_dict.get(
                    "attn_pos_enc_mode", "weighted"
                ),
                use_cpe_qk=view_fused_dict.get("use_cpe_qk", False),
                use_self_attn=view_fused_dict.get("use_self_attn", False),
                use_cpe_self=view_fused_dict.get("use_cpe_self", False),
                cpe_kernel_size=view_fused_dict.get("cpe_kernel_size", 7),
                use_match_mask=view_fused_dict.get("use_match_mask", False),
                mask_mode=view_fused_dict.get("mask_mode", "min"),
                mask_scale=view_fused_dict.get("mask_scale", 2.0),
                use_sigmoid=view_fused_dict.get("use_sigmoid", True),
            )
            self.num_fusion_stages = view_fused_dict.get("num_blocks", 4)
        else:
            raise ValueError(f"Invalid view_fused: {self.view_fused}")
        # Optional lightweight self-routing adapter (mixture of tiny projections)
        self.adapter_k = int(kwargs.get("adapter_k", 0))
        self.adapter_reduction = max(1, int(kwargs.get("adapter_reduction", 4)))
        if self.adapter_k > 0:
            reduce_c = max(1, self.num_ch_enc[feat_index] // self.adapter_reduction)
            self.adapter_reduce = nn.Conv2d(self.num_ch_enc[feat_index], reduce_c, 1)
            self.adapter_experts = nn.ModuleList([
                nn.Conv2d(reduce_c, self.num_ch_enc[feat_index], 1) for _ in range(self.adapter_k)
            ])
            self.adapter_gate = nn.Linear(reduce_c, self.adapter_k)
            # Optional per-expert BatchNorm with distinct running stats
            self.adapter_use_bn = bool(kwargs.get("adapter_use_bn", False))
            if self.adapter_use_bn:
                self.adapter_bn = nn.ModuleList([
                    nn.BatchNorm2d(self.num_ch_enc[feat_index]) for _ in range(self.adapter_k)
                ])
        self.feat_index = feat_index
        self.positional_encoding = bool(positional_encoding)
        if positional_encoding:
            self.proj = Conv(self.num_ch_enc[feat_index], 
                self.num_ch_enc[feat_index], 1, act=False)
            # Dilated depthwise positional encoding to enlarge receptive field
            self.pe = nn.Sequential(
                Conv(self.num_ch_enc[feat_index], self.num_ch_enc[feat_index], 
                3, 1, g=self.num_ch_enc[feat_index], d=2, act=False),
                Conv(self.num_ch_enc[feat_index], self.num_ch_enc[feat_index], 
                3, 1, g=self.num_ch_enc[feat_index], d=3, act=False),
            )
        # Absolute pixel positional encoding (CoordConv-style -> project to C and add)
        self.abs_pos_encoding = bool(abs_pos_encoding)
        self.learnable_pos_encoding = bool(kwargs.get("learnable_pos_encoding", False))
        if self.learnable_pos_encoding:
            pos_h = int(kwargs.get("abs_pos_h", 32))
            pos_w = int(kwargs.get("abs_pos_w", 32))
            self.register_parameter("abs_pos_embed", nn.Parameter(torch.zeros(2, pos_h, pos_w)))
            nn.init.uniform_(self.abs_pos_embed, a=-0.5, b=0.5)
        if self.abs_pos_encoding or self.learnable_pos_encoding:
            self.coord_pos_proj = Conv(2, self.num_ch_enc[feat_index], 1, act=False)
        # Cache for absolute normalized grid: key=(H, W, device, dtype)
        self._abs_grid_cache: dict = {}

        # 极线+视图编码模块
        self.use_epipolar_encoding = bool(
            kwargs.get("use_epipolar_encoding", False)
        )
        if self.use_epipolar_encoding:
            from .epipolar_view_encoding import EpipolarViewEncoding

            epipolar_num_freqs = int(kwargs.get("epipolar_num_freqs", 4))
            epipolar_use_epipolar = bool(
                kwargs.get("epipolar_use_epipolar", True)
            )
            self.epipolar_view_enc = EpipolarViewEncoding(
                feature_dim=self.num_ch_enc[feat_index],
                num_freqs=epipolar_num_freqs,
                use_epipolar=epipolar_use_epipolar
            )
            self.epipolar_weight = float(kwargs.get("epipolar_weight", 0.1))
    
    # def _svd_orthogonalize(self, m: torch.Tensor) -> torch.Tensor:
    #     """
    #     将 3x3 矩阵正交化到 SO(3)。输入形状 [..., 3, 3]。
    #     """
    #     if m.dim() < 3:
    #         m = m.reshape((-1, 3, 3))
    #     u, s, vT = torch.linalg.svd(m, full_matrices=False)
    #     R = u @ vT
    #     det = torch.det(R).unsqueeze(-1).unsqueeze(-1)
    #     D = torch.ones_like(R)
    #     D[..., -1, -1] = torch.sign(det).squeeze(-1).squeeze(-1)
    #     R = u @ D @ vT
    #     return R
    def _denormalize_intrinsics(self, intrinsics, H, W):
        """
        反归一化相机内参 (创建副本避免污染输入)
        """
        assert (intrinsics[..., 0, 2]<1.0).all() and (intrinsics[..., 1, 2]<1.0).all()
        intrinsics = intrinsics.clone()
        intrinsics[..., 0, 0] *= W
        intrinsics[..., 1, 1] *= H
        intrinsics[..., 0, 2] *= W
        intrinsics[..., 1, 2] *= H
        return intrinsics
    
    def _svd_orthogonalize(self, m):
        """Convert 9D representation to SO(3) using SVD orthogonalization.

        Args:
          m: [BATCH, 3, 3] 3x3 matrices.

        Returns:
          [BATCH, 3, 3] SO(3) rotation matrices.
        """
        if m.dim() < 3:
            m = m.reshape((-1, 3, 3))
        m_transpose = torch.transpose(torch.nn.functional.normalize(m, p=2, dim=-1), dim0=-1, dim1=-2)
        u, s, v = torch.svd(m_transpose)
        det = torch.det(torch.matmul(v, u.transpose(-2, -1)))
        # Check orientation reflection.
        r = torch.matmul(
            torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
            u.transpose(-2, -1)
        )
        return r
    
    def _uncertainty_weighted_pooling(
        self, 
        features: torch.Tensor, 
        uncertainty_map: torch.Tensor
    ) -> torch.Tensor:
        """
        基于不确定性图的空间加权池化。
        
        Args:
            features: [B, C, H, W] 特征图
            uncertainty_map: [B, 1, H, W] 不确定性图（值越大越不确定）
        
        Returns:
            pooled: [B, C] 加权池化后的特征
        """
        B, C, H, W = features.shape
        
        # 将不确定性转换为权重
        if self.uncertainty_to_weight_mode == 'inverse_sigmoid':
            # 低不确定性 -> 高权重
            # uncertainty: [-inf, +inf] -> weight: (0, 1)
            weights = torch.sigmoid(-uncertainty_map)
            
        elif self.uncertainty_to_weight_mode == 'softmax':
            # Spatial softmax: 所有位置权重和为 1
            weights = F.softmax(
                uncertainty_map.view(B, 1, H * W), dim=2
            ).view(B, 1, H, W)
            
        elif self.uncertainty_to_weight_mode == 'inverse_softmax':
            # 反向不确定性 + softmax
            weights = F.softmax(
                -uncertainty_map.view(B, 1, H * W), dim=2
            ).view(B, 1, H, W)
        
        else:
            raise ValueError(
                f"Unknown mode: {self.uncertainty_to_weight_mode}"
            )
        
        # 加权平均池化
        weighted_sum = (features * weights).sum(dim=(2, 3))  # [B, C]
        weight_sum = weights.sum(dim=(2, 3))  # [B, 1]
        
        # 归一化（对于 softmax 模式，weight_sum 应该接近 1）
        pooled = weighted_sum / (weight_sum + 1e-8)
        
        return pooled
            
    def _normalize_stride(self, stride: Union[int, Sequence[int]]):
        if isinstance(stride, int):
            return [stride, stride, stride]
        if isinstance(stride, Sequence):
            vals = list(stride)
            if len(vals) == 0:
                return [1, 1, 1]
            if len(vals) == 1:
                return [vals[0], vals[0], vals[0]]
            if len(vals) == 2:
                return [vals[0], vals[1], vals[1]]
            return [vals[0], vals[1], vals[2]]
        return [1, 1, 1]
            
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _sinusoidal_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        """Sinusoidal positional embedding for scalar t in [0, 1]."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / half
        )
        args = t.view(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def _intrinsics_encoder(self, intrinsics, rot_context=None,
                            step_fraction=None):
        B = intrinsics.shape[0]
        num_views = intrinsics.shape[1]
        intr_features = intrinsics.view(-1, 9)
        if self.use_rot_context:
            if rot_context is None:
                rot_context = torch.zeros(B, 6, device=intrinsics.device, dtype=intrinsics.dtype)
            rot_context = rot_context.view(B, 6)
            rot_repeat = rot_context.unsqueeze(1).repeat(1, num_views, 1).view(-1, 6)
            intr_features = torch.cat([intr_features, rot_repeat], dim=1)
        intr_features = self.intrinsics_encoder(intr_features)
        intr_features = intr_features.view(B, 128)

        if self.use_step_conditioning and step_fraction is not None:
            if not torch.is_tensor(step_fraction):
                step_fraction = torch.tensor(
                    [step_fraction], device=intr_features.device,
                    dtype=intr_features.dtype,
                )
            if step_fraction.dim() == 0:
                step_fraction = step_fraction.unsqueeze(0)
            if step_fraction.shape[0] == 1 and B > 1:
                step_fraction = step_fraction.expand(B)
            step_emb = self._sinusoidal_embedding(
                step_fraction, self.step_embed_dim
            )
            step_features = self.step_proj(step_emb)
            intr_features = intr_features + step_features

        gamma = self.film_gamma(intr_features)
        beta  = self.film_beta(intr_features)
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)
    
    def _view_features_encoder(self, view_features, intrinsics=None):
        # view_features: [B, V, C, H, W]
        B, V, C, H, W = view_features.shape
        # Inject absolute 2D positional encoding if enabled
        if self.abs_pos_encoding or self.learnable_pos_encoding:
            if self.abs_pos_encoding:
                grid = self._get_abs_grid(
                    H, W, view_features.device, view_features.dtype)
                pos = self.coord_pos_proj(
                    grid.expand(B * V, -1, -1, -1))
                pos = pos.view(B, V, C, H, W)
                view_features = view_features + pos
            if self.learnable_pos_encoding:
                pos2 = F.interpolate(
                    self.abs_pos_embed.unsqueeze(0), size=(H, W),
                    mode="bilinear", align_corners=False
                ).squeeze(0)  # [2,H,W]
                pos = self.coord_pos_proj(
                    pos2.unsqueeze(0).expand(B * V, -1, -1, -1))
                pos = pos.view(B, V, C, H, W)
                view_features = view_features + pos
        if self.positional_encoding:
            vf = view_features.view(B * V, C, H, W)
            vf = self.proj(vf + self.pe(vf))
            view_features = vf.view(B, V, C, H, W) + view_features

        # 极线+视图编码
        if self.use_epipolar_encoding and intrinsics is not None:
            view_features = view_features.clone()
            for v in range(V):
                epi_view_enc = self.epipolar_view_enc(
                    view_features[:, v],
                    intrinsics[:, v],
                    num_views=V,
                    view_id=v
                )
                view_features[:, v] = (
                    view_features[:, v] + self.epipolar_weight * epi_view_enc
                )

        if self.view_fused_dict["type"] == "conv3d" or self.view_fused_dict["type"] == "conv3d_v2":
            fused, alpha = self.view_fuse3d(view_features)  # [B, C, H, W], [B, 1, V, 1, 1]
            return fused
        elif self.view_fused_dict["type"] == "conv2d":
            raise ValueError(f"Invalid view_fused: {self.view_fused_dict}")
        elif self.view_fused_dict["type"] == "conv3d_efficient":
            if self.view_fuse3d.view_fused:
                fused, _ = self.view_fuse3d(
                    rearrange(view_features, "b v c h w -> b c v h w"))  # [B, C, H, W], [B, 1, V, 1, 1]
            else:
                _,fused = self.view_fuse3d(
                    rearrange(view_features, "b v c h w -> b c v h w"))  # [B, C, H, W]
            return fused
        elif self.view_fused_dict["type"] == "attention":
            # 返回所有中间融合特征
            all_fused_0, _ = self.view_fuse_attn(view_features)
            return all_fused_0  # list of [B, C, H, W]
        else:
            raise ValueError(f"Invalid view_fused: {self.view_fused_dict}")
    
    def _get_abs_grid(self, h: int, w: int,
                      device: torch.device,
                      dtype: torch.dtype) -> torch.Tensor:
        """
        Return cached normalized grid in [-1,1], shape [1, 2, h, w].
        """
        key = (int(h), int(w), device, dtype)
        grid = self._abs_grid_cache.get(key, None)
        if grid is not None:
            return grid
        yy = (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h)
        yy = yy * 2.0 - 1.0
        xx = (torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w)
        xx = xx * 2.0 - 1.0
        y, x = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack([x, y], dim=0).unsqueeze(0)  # [1,2,h,w]
        # Save to cache
        self._abs_grid_cache[key] = grid
        return grid
    
    def forward_single(self, fused_feature, gamma, beta):
        """
        处理单个融合特征并预测 pose
        
        Args:
            fused_feature: [B, C, H, W] 单个融合特征
            gamma: [B, hidden_channels, 1, 1] FiLM 参数
            beta: [B, hidden_channels, 1, 1] FiLM 参数
        
        Returns:
            tuple: (rotation, translation, rot_log_var)
                - rotation: [B, F, 3, 3] (9d) 或 [B, F, 1, 3] (axisangle)
                - translation: [B, F, 1, 3]
                - rot_log_var: [B, F, 1, 3] 或 None
        """
        cat_features = self.relu(self.convs["squeeze"](fused_feature))
        out = cat_features
        out = out * gamma + beta
        
        # 两层卷积
        out = self.convs[("pose", 0)](out)
        out = self.relu(out)
        out = self.convs[("pose", 1)](out)
        out = self.relu(out)
        
        # 在高维特征（256维）上池化
        if self.use_uncertainty_weighted_pooling:
            uncertainty_map = self.spatial_uncertainty_pred(out)
            out = self._uncertainty_weighted_pooling(out, uncertainty_map)
        else:
            out = out.mean(3).mean(2)  # [B, 256]
        
        # MLP 特征增强
        out = self.more_mlps(out)  # [B, 256]
        
        # 统一预测头
        out = self.fc_pose(out)  # [B, 15] or [B, 18]
        
        # 重塑并分离各部分
        rot_dim = 9 if self.rot_representation == "9d" else 3
        out = out.view(
            -1,
            self.num_frames_to_predict_for,
            1,
            rot_dim + 3 + (3 if self.predict_rot_uncertainty else 0)
        )
        rot_vec = out[..., :rot_dim].contiguous().view(
            -1, self.num_frames_to_predict_for, rot_dim
        )
        t_vec = out[..., rot_dim:rot_dim+3]
        translation = 0.1 * t_vec
        rot_log_var = None
        if self.predict_rot_uncertainty:
            rot_log_var = out[..., rot_dim+3:rot_dim+6]
            rot_log_var = torch.clamp(rot_log_var, min=-5.0, max=3.0)
        
        # 旋转表示转换
        if self.rot_representation == "9d":
            B = rot_vec.shape[0]
            R = self._svd_orthogonalize(
                rot_vec.view(B * self.num_frames_to_predict_for, 3, 3)
            )
            R = R.view(B, self.num_frames_to_predict_for, 3, 3)
            return R, translation, rot_log_var
        else:
            axisangle = 0.1 * rot_vec.view(
                -1, self.num_frames_to_predict_for, 1, 3
            )
            return axisangle, translation, rot_log_var
    
    def forward(self, input_features, intrinsics, rot_context=None,
                step_fraction=None):
        if isinstance(input_features, list):
            input_feature = input_features[self.feat_index]
        elif isinstance(input_features, torch.Tensor):
            input_feature = input_features
        else:
            raise ValueError(
                f"Invalid input_features: {type(input_features)}"
            )
        H, W = input_feature.shape[-2:]
        # Self-routing adapter
        if getattr(self, "adapter_k", 0) > 0:
            if input_feature.dim() == 5:
                input_feature = rearrange(
                    input_feature, "b v c h w -> (b v) c h w")
                
            B = input_feature.size(0)
            z = self.adapter_reduce(input_feature)
            z = self.relu(z)
            gate_vec = F.adaptive_avg_pool2d(z, 1).view(B, -1)
            alpha = torch.softmax(self.adapter_gate(gate_vec), dim=1)
            mix = 0
            for k, expert in enumerate(self.adapter_experts):
                yk = expert(z)
                if getattr(self, "adapter_use_bn", False):
                    yk = self.adapter_bn[k](yk)
                mix = mix + yk * alpha[:, k].view(B, 1, 1, 1)
            input_feature = input_feature + mix
            
        if input_feature.dim() == 4:
            input_feature = rearrange(
                input_feature, "(b v) c h w -> b v c h w", v=2)
        
        denormalized_intrinsics = None
        if intrinsics is not None:
            denormalized_intrinsics = self._denormalize_intrinsics(intrinsics, H, W)
        fused_features = self._view_features_encoder(
            input_feature, denormalized_intrinsics
        )
        
        is_multi_stage = isinstance(fused_features, list)
        
        if is_multi_stage:
            pose_predictions = []
            gamma, beta = self._intrinsics_encoder(
                intrinsics, rot_context=rot_context,
                step_fraction=step_fraction,
            )
            
            for fused in fused_features:
                pose_pred = self.forward_single(fused, gamma, beta)
                pose_predictions.append(pose_pred)
            
            if self.training:
                return pose_predictions
            else:
                return pose_predictions[-1]
        else:
            last_features = fused_features
            gamma, beta = self._intrinsics_encoder(
                intrinsics, rot_context=rot_context,
                step_fraction=step_fraction,
            )
            return self.forward_single(last_features, gamma, beta)
        
class PoseDecoderDepthAware(nn.Module):
    """
    Depth-aware pose decoder:
    - Adds an optional inverse-depth prediction branch
    - Head modes:
        1) shared6: one head outputs 6F (rotation[3F] + translation[3F]) like PoseDecoderRotation
        2) split_rt: rotation and translation use separate heads (3F + 3F)
        3) split_txy_tz: rotation 3F, tx/ty 2F, tz 1F (default)
    - Supports list-based strides and configurable channel shrink scale
    """
    def __init__(self, num_ch_enc, num_input_features, 
                 feat_index=-1,
                 num_frames_to_predict_for=None, 
                 stride: Union[int, Sequence[int]] = 1, 
                 joint_pose=False,
                 num_view_per_frame=1,
                 positional_encoding=False,
                 abs_pos_encoding=False,
                 channel_scale: float = 1.0,
                 use_depth_branch: bool = True,
                 head_mode: str | int = "split_txy_tz",
                 rot_scale: float = 0.1,
                 trans_xy_scale: float = 0.1,
                 trans_z_scale: float = 0.1,
                 tanh_translation: bool = False,
                 view_fused_dict: dict|None = None,
                 use_rot_context: bool = False,
                 use_raw_features: bool = False,
                 predict_trans_uncertainty: bool = False,
                 use_score_head: bool = False,
                 **kwargs):
        super(PoseDecoderDepthAware, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features
        self.joint_pose = joint_pose
        self.num_view_per_frame = num_view_per_frame
        self.feat_index = feat_index
        self.positional_encoding = bool(positional_encoding)
        self.abs_pos_encoding = bool(abs_pos_encoding)
        self.use_depth_branch = bool(use_depth_branch)
        self.use_raw_features = bool(use_raw_features)
        self.predict_trans_uncertainty = bool(predict_trans_uncertainty)
        self.use_score_head = bool(use_score_head)
        # Normalize head_mode
        if isinstance(head_mode, int):
            mode_map = {1: "shared6", 2: "split_rt", 3: "split_txy_tz"}
            head_mode = mode_map.get(int(head_mode), "split_txy_tz")
        self.head_mode = str(head_mode)
        self.rot_scale = float(rot_scale)
        self.trans_xy_scale = float(trans_xy_scale)
        self.trans_z_scale = float(trans_z_scale)
        self.tanh_translation = bool(tanh_translation)
        self.view_fused_dict = view_fused_dict
        self.use_rot_context = bool(use_rot_context)
        # Cache for absolute normalized grid: key=(H, W, device, dtype)
        self._abs_grid_cache: dict = {}

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        stride_list = self._normalize_stride(stride)
        # Align hidden width handling with PoseDecoderRotation:
        # allow explicit hidden_channels override, otherwise derive from channel_scale
        hidden_channels = int(kwargs.get("hidden_channels", 0))
        if hidden_channels <= 0:
            hidden_channels = max(16, int(round(256 * float(channel_scale))))

        self.convs = OrderedDict()
        # Squeeze to hidden width
        self.convs[("squeeze")] = nn.Conv2d(self.num_ch_enc[feat_index], hidden_channels, 3, stride_list[0], 1)
        # Pose trunk(s)
        # Default shared trunk
        self.convs[("pose", 0)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[1], 1)
        self.convs[("pose", 1)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[2], 1)
        # For split_txy_tz, build separate trunks: rotation, txy, tz
        if self.head_mode == "split_txy_tz":
            self.convs[("pose_rot", 0)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[1], 1)
            self.convs[("pose_rot", 1)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[2], 1)
            self.convs[("pose_txy", 0)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[1], 1)
            self.convs[("pose_txy", 1)] = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[2], 1)
            self.convs[("pose_tz", 0)]  = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[1], 1)
            self.convs[("pose_tz", 1)]  = nn.Conv2d(hidden_channels, hidden_channels, 3, stride_list[2], 1)
        # Depth trunk in a separate feature space (decoupled from pose)
        if self.use_depth_branch:
            self.convs[("depth_squeeze")] = nn.Conv2d(self.num_ch_enc[feat_index], hidden_channels, 3, 1, 1)
            self.convs[("depth", 0)] = nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1)
            self.convs[("depth", 1)] = nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1)
        # Heads
        if self.head_mode == "shared6":
            self.convs[("pose_head")] = nn.Conv2d(hidden_channels, 6 * num_frames_to_predict_for, 1)
        elif self.head_mode == "split_rt":
            self.convs[("rot_head")]   = nn.Conv2d(hidden_channels, 3 * num_frames_to_predict_for, 1)
            self.convs[("trans_head")] = nn.Conv2d(hidden_channels, 3 * num_frames_to_predict_for, 1)
        else:  # split_txy_tz (default)
            self.convs[("rot_head")]   = nn.Conv2d(hidden_channels, 3 * num_frames_to_predict_for, 1)
            self.convs[("txy_head")]   = nn.Conv2d(hidden_channels, 2 * num_frames_to_predict_for, 1)
            self.convs[("tz_head")]    = nn.Conv2d(hidden_channels, 1 * num_frames_to_predict_for, 1)
        if self.use_depth_branch:
            self.convs[("depth_head")] = nn.Conv2d(hidden_channels, 1 * num_frames_to_predict_for, 1)
        if self.use_score_head:
            self.convs[("score_squeeze")] = nn.Sequential(nn.Conv2d(
                self.num_ch_enc[feat_index], hidden_channels, 3, 1, 1),
                nn.BatchNorm2d(hidden_channels))
            self.convs[("score", 0)] = nn.Sequential(nn.Conv2d(
                hidden_channels, hidden_channels, 3, stride_list[0], 1),
                nn.BatchNorm2d(hidden_channels))
            self.convs[("score", 1)] = nn.Conv2d(
                hidden_channels, hidden_channels, 3, stride_list[1], 1)
            self.convs[("score", 2)] = nn.Conv2d(
                hidden_channels, hidden_channels, 3, stride_list[2], 1)
            self.convs[("score_head")] = nn.Conv2d(
                hidden_channels, 1 , 1)

        self.relu = nn.ReLU(inplace=False)

        self.net = nn.ModuleList(list(self.convs.values()))
        self.net.apply(self._init_weights)
        
        # Film-style intrinsics modulation to hidden width
        intr_in_dim = 9 + (6 if self.use_rot_context else 0)
        self.intrinsics_encoder = nn.Sequential(
            nn.Linear(intr_in_dim, 64),
            nn.ReLU(inplace=False),
            nn.Linear(64, 64)
        )
        # Concatenate two 64-d -> 128-d equivalent as PoseDecoderRotation did via separate linears
        # Here we keep same interface: output hidden_channels directly
        self.film_gamma = nn.Linear(128, hidden_channels)
        self.film_beta  = nn.Linear(128, hidden_channels)
        
        if self.view_fused_dict["type"] == "conv3d":
            self.view_fuse3d = Conv3DViewFusion(
                self.num_ch_enc[feat_index], 
                self.num_frames_to_predict_for)
        elif self.view_fused_dict["type"] == "conv3d_v2":
            self.view_fuse3d = Conv3DViewFusion_v2(
                self.num_ch_enc[feat_index], 
                self.num_frames_to_predict_for)
        elif self.view_fused_dict["type"] == "conv2d":
            raise ValueError(f"Invalid view_fused: {self.view_fused_dict['type']}")
        elif self.view_fused_dict["type"] == "conv3d_efficient":
            self.view_fuse3d = EfficientConv3DViewFusion(
                self.num_ch_enc[feat_index],
                num_views= self.num_frames_to_predict_for if not self.use_raw_features else 3,
                cross_view_strength=view_fused_dict["cross_view_strength"],
                use_intra_att=view_fused_dict["use_intra_att"],
                view_branch=view_fused_dict["view_branch"],
                view_fused=view_fused_dict["view_fused"],
                num_blocks=view_fused_dict["num_blocks"],
                bottleneck_ratio=view_fused_dict["bottleneck_ratio"],
                block_type=view_fused_dict["block_type"]
            )
        else:
            raise ValueError(f"Invalid view_fused: {self.view_fused_dict['type']}")
        # Optional lightweight self-routing adapter (mixture of tiny projections)
        self.adapter_k = int(kwargs.get("adapter_k", 0))
        self.adapter_reduction = max(1, int(kwargs.get("adapter_reduction", 4)))
        if self.adapter_k > 0:
            reduce_c = max(1, self.num_ch_enc[feat_index] // self.adapter_reduction)
            self.adapter_reduce = nn.Conv2d(self.num_ch_enc[feat_index], reduce_c, 1)
            self.adapter_experts = nn.ModuleList([
                nn.Conv2d(reduce_c, self.num_ch_enc[feat_index], 1) for _ in range(self.adapter_k)
            ])
            # Align with PoseDecoderRotation: gate on reduced channels
            self.adapter_gate = nn.Linear(reduce_c, self.adapter_k)
            # Optional per-expert BatchNorm with distinct running stats
            self.adapter_use_bn = bool(kwargs.get("adapter_use_bn", False))
            if self.adapter_use_bn:
                self.adapter_bn = nn.ModuleList([
                    nn.BatchNorm2d(hidden_channels) for _ in range(self.adapter_k)
                ])
        if self.positional_encoding:
            self.proj = Conv(self.num_ch_enc[feat_index], 
                self.num_ch_enc[feat_index], 1, act=False)
            self.pe = nn.Sequential(
                Conv(self.num_ch_enc[feat_index], self.num_ch_enc[feat_index], 
                3, 1, g=self.num_ch_enc[feat_index], d=2, act=False),
                Conv(self.num_ch_enc[feat_index], self.num_ch_enc[feat_index], 
                3, 1, g=self.num_ch_enc[feat_index], d=3, act=False),
            )
        self.learnable_pos_encoding = bool(kwargs.get("learnable_pos_encoding", False))
        if self.learnable_pos_encoding:
            pos_h = int(kwargs.get("abs_pos_h", 32))
            pos_w = int(kwargs.get("abs_pos_w", 32))
            self.register_parameter("abs_pos_embed", nn.Parameter(torch.zeros(2, pos_h, pos_w)))
            nn.init.uniform_(self.abs_pos_embed, a=-0.5, b=0.5)
        if self.abs_pos_encoding or self.learnable_pos_encoding:
            self.coord_pos_proj = Conv(2, self.num_ch_enc[feat_index], 1, act=False)

        # 极线+视图编码模块
        self.use_epipolar_encoding = bool(
            kwargs.get("use_epipolar_encoding", False)
        )
        if self.use_epipolar_encoding:
            from .epipolar_view_encoding import EpipolarViewEncoding

            epipolar_num_freqs = int(kwargs.get("epipolar_num_freqs", 4))
            epipolar_use_epipolar = bool(
                kwargs.get("epipolar_use_epipolar", True)
            )
            self.epipolar_view_enc = EpipolarViewEncoding(
                feature_dim=self.num_ch_enc[feat_index],
                num_freqs=epipolar_num_freqs,
                use_epipolar=epipolar_use_epipolar
            )
            self.epipolar_weight = float(kwargs.get("epipolar_weight", 0.1))
            
    def _normalize_stride(self, stride: Union[int, Sequence[int]]):
        if isinstance(stride, int):
            return [stride, stride, stride]
        if isinstance(stride, Sequence):
            vals = list(stride)
            if len(vals) == 0:
                return [1, 1, 1]
            if len(vals) == 1:
                return [vals[0], vals[0], vals[0]]
            if len(vals) == 2:
                return [vals[0], vals[1], vals[1]]
            return [vals[0], vals[1], vals[2]]
        return [1, 1, 1]
            
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _intrinsics_encoder(self, intrinsics, rot_context=None):
        B = intrinsics.shape[0]
        num_views = intrinsics.shape[1]
        intr_features = intrinsics.view(-1, 9)
        if self.use_rot_context:
            if rot_context is None:
                rot_context = torch.zeros(B, 6, device=intrinsics.device, dtype=intrinsics.dtype)
            rot_context = rot_context.view(B, 6)
            rot_repeat = rot_context.unsqueeze(1).repeat(1, num_views, 1).view(-1, 6)
            intr_features = torch.cat([intr_features, rot_repeat], dim=1)
        intr_features = self.intrinsics_encoder(intr_features)
        intr_features = intr_features.view(B, -1)
        gamma = self.film_gamma(intr_features)
        beta  = self.film_beta(intr_features)
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)
    
    def _view_features_encoder(self, view_features, intrinsics=None):
        # view_features: [B, V, C, H, W]
        B, V, C, H, W = view_features.shape
        # Inject absolute 2D positional encoding if enabled
        if self.abs_pos_encoding or self.learnable_pos_encoding:
            if self.abs_pos_encoding:
                grid = self._get_abs_grid(
                    H, W, view_features.device, view_features.dtype)
                pos = self.coord_pos_proj(
                    grid.expand(B * V, -1, -1, -1))
                pos = pos.view(B, V, C, H, W)
                view_features = view_features + pos
            if self.learnable_pos_encoding:
                pos2 = F.interpolate(
                    self.abs_pos_embed.unsqueeze(0), size=(H, W),
                    mode="bilinear", align_corners=False
                ).squeeze(0)  # [2,H,W]
                pos = self.coord_pos_proj(
                    pos2.unsqueeze(0).expand(B * V, -1, -1, -1))
                pos = pos.view(B, V, C, H, W)
                view_features = view_features + pos
        if self.positional_encoding:
            vf = view_features.view(B * V, C, H, W)
            vf = self.proj(vf + self.pe(vf))
            view_features = vf.view(B, V, C, H, W) + view_features

        # 极线+视图编码
        if self.use_epipolar_encoding and intrinsics is not None:
            view_features = view_features.clone()
            denorm_intrinsics = self._denormalize_intrinsics(
                intrinsics, H, W
            )
            for v in range(V):
                epi_view_enc = self.epipolar_view_enc(
                    view_features[:, v],
                    denorm_intrinsics[:, v],
                    num_views=V,
                    view_id=v
                )
                view_features[:, v] = (
                    view_features[:, v] + self.epipolar_weight * epi_view_enc
                )

        if self.view_fused_dict["type"] == "conv3d" or self.view_fused_dict["type"] == "conv3d_v2":
            fused, alpha = self.view_fuse3d(view_features)
        elif self.view_fused_dict["type"] == "conv2d":
            view_features = rearrange(view_features, "b v c h w -> b c v h w")
            view_features = rearrange(view_features, "b c v h w -> b (c v) h w")
            fused = self.view_fuse3d(view_features)
        elif self.view_fused_dict["type"] == "conv3d_efficient":
            if self.view_fuse3d.view_fused:
                fused, _ = self.view_fuse3d(
                    rearrange(view_features, "b v c h w -> b c v h w"))  # [B, C, H, W], [B, 1, V, 1, 1]
            else:
                _,fused = self.view_fuse3d(
                    rearrange(view_features, "b v c h w -> b c v h w"))  # [B, C, H, W]
        else:
            raise ValueError(f"Invalid view_fused: {self.view_fused_dict['type']}")
        return fused
    
    def _get_abs_grid(self, h: int, w: int,
                      device: torch.device,
                      dtype: torch.dtype) -> torch.Tensor:
        """
        Return cached normalized grid in [-1,1], shape [1, 2, h, w].
        """
        key = (int(h), int(w), device, dtype)
        grid = self._abs_grid_cache.get(key, None)
        if grid is not None:
            return grid
        yy = (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h)
        yy = yy * 2.0 - 1.0
        xx = (torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w)
        xx = xx * 2.0 - 1.0
        y, x = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack([x, y], dim=0).unsqueeze(0)  # [1,2,h,w]
        self._abs_grid_cache[key] = grid
        return grid

    def _denormalize_intrinsics(self, intrinsics, H, W):
        """
        反归一化相机内参 (创建副本避免污染输入)
        """
        assert (
            (intrinsics[..., 0, 2] < 1.0).all() 
            and (intrinsics[..., 1, 2] < 1.0).all()
        )
        intrinsics = intrinsics.clone()
        intrinsics[..., 0, 0] *= W
        intrinsics[..., 1, 1] *= H
        intrinsics[..., 0, 2] *= W
        intrinsics[..., 1, 2] *= H
        return intrinsics
    
    def forward(self, input_features, intrinsics, valid_masks=None, rot_context=None):
        if isinstance(input_features, list):
            input_feature = input_features[self.feat_index]
        elif isinstance(input_features, torch.Tensor):
            input_feature = input_features
        else:
            raise ValueError(f"Invalid input_features: {type(input_features)}")
     
        # if valid_masks is not None:
        #     input_feature = input_feature * valid_masks[self.feat_index].unsqueeze(2).detach()
        # Self-routing adapter before intrinsics FiLM
        # Self-routing adapter: project to multiple subspaces and fuse via learned gates
        if getattr(self, "adapter_k", 0) > 0:
            if input_feature.dim() == 5:
                input_feature = rearrange(
                    input_feature, "b v c h w -> (b v) c h w")
                
            B = input_feature.size(0)
            # Align with PoseDecoderRotation: compute gate on reduced feature z
            z = self.adapter_reduce(input_feature)
            z = self.relu(z)
            gate_vec = F.adaptive_avg_pool2d(z, 1).view(B, -1)  # [B, reduce_c]
            alpha = torch.softmax(self.adapter_gate(gate_vec), dim=1)         # [B, K]
            mix = 0
            for k, expert in enumerate(self.adapter_experts):
                yk = expert(z)
                if getattr(self, "adapter_use_bn", False):
                    yk = self.adapter_bn[k](yk)
                mix = mix + yk * alpha[:, k].view(B, 1, 1, 1)
            input_feature = input_feature + mix
        
        feat_num = 2
        if self.use_raw_features:
            feat_num = 3
        if input_feature.dim() == 4:
            input_feature = rearrange(
                input_feature, "(b v) c h w -> b v c h w", v=feat_num)
        
        last_features = self._view_features_encoder(
            input_feature, intrinsics
        )
        
        # Depth trunk (separate feature space)
        if self.use_depth_branch:
            depth_out = self.relu(self.convs[("depth_squeeze")](last_features))
            depth_out = self.relu(self.convs[("depth", 0)](depth_out))
            depth_out = self.relu(self.convs[("depth", 1)](depth_out))
            depth_map = self.convs[("depth_head")](depth_out)       # [B, 1F, H, W]
            inv_depth_map = F.softplus(depth_map) + 1e-6
            last_features = self._view_features_encoder(
                input_feature / inv_depth_map.unsqueeze(2).detach(),
                intrinsics
            )
        else:
            inv_depth_map = None

        gamma, beta = self._intrinsics_encoder(intrinsics, rot_context=rot_context)
        # Score trunk (separate feature space)
        if self.use_score_head:
            score_out = self.relu(self.convs[("score_squeeze")](last_features))
            score_out = score_out * gamma + beta
            score_out = self.relu(self.convs[("score", 0)](score_out))
            score_out = self.relu(self.convs[("score", 1)](score_out))
            score_out = self.relu(self.convs[("score", 2)](score_out))
            score_map = torch.sigmoid(self.convs[("score_head")](score_out))
        else:
            score_map = None

        pose_out = self.relu(self.convs["squeeze"](last_features))
        pose_out = pose_out * gamma + beta
        
        # Pose trunk(s)
        if self.head_mode == "split_txy_tz":
            rot_out = self.relu(self.convs[("pose_rot", 0)](pose_out))
            rot_out = self.relu(self.convs[("pose_rot", 1)](rot_out))
            txy_out = self.relu(self.convs[("pose_txy", 0)](pose_out))
            txy_out = self.relu(self.convs[("pose_txy", 1)](txy_out))
            tz_out  = self.relu(self.convs[("pose_tz", 0)](pose_out))
            tz_out  = self.relu(self.convs[("pose_tz", 1)](tz_out))
        else:
            pose_out = self.relu(self.convs[("pose", 0)](pose_out))
            pose_out = self.relu(self.convs[("pose", 1)](pose_out))

        # Heads
        if self.head_mode == "shared6":
            pose_map = self.convs[("pose_head")](pose_out)          # [B, 6F, H, W]
            if self.use_score_head:
                w = score_map / (
                    score_map.sum(dim=[2, 3], keepdim=True) + 1e-8)
                pose_vec = (pose_map * w.detach()).sum(dim=[2, 3])
            else:
                pose_vec = pose_map.mean(3).mean(2)                 # [B, 6F]
            rot_vec = pose_vec[:, : 3 * self.num_frames_to_predict_for]
            trans_vec = pose_vec[:, 3 * self.num_frames_to_predict_for :]
            axisangle = self.rot_scale * rot_vec.view(-1, self.num_frames_to_predict_for, 1, 3)
            trans_raw = trans_vec.view(-1, self.num_frames_to_predict_for, 1, 3)
            trans = torch.tanh(trans_raw) if self.tanh_translation else trans_raw
            # scale XY and Z separately
            trans_xy = self.trans_xy_scale * trans[..., :2]
            trans_z  = self.trans_z_scale  * trans[..., 2:3]
            translation = torch.cat([trans_xy, trans_z], dim=-1)
        elif self.head_mode == "split_rt":
            rot_map  = self.convs[("rot_head")](pose_out)           # [B, 3F, H, W]
            tran_map = self.convs[("trans_head")](pose_out)         # [B, 3F, H, W]
            if self.use_score_head:
                w = score_map / (
                    score_map.sum(dim=[2, 3], keepdim=True) + 1e-8)
                w3 = w.unsqueeze(2).expand(
                    -1, self.num_frames_to_predict_for, 3,
                    w.size(2), w.size(3)
                ).reshape(
                    w.size(0), 3 * self.num_frames_to_predict_for,
                    w.size(2), w.size(3))
                rot_vec = (rot_map * w3).sum(dim=[2, 3])
                tran_vec = (tran_map * w3).sum(dim=[2, 3])
            else:
                rot_vec = rot_map.mean(3).mean(2)                   # [B, 3F]
                tran_vec = tran_map.mean(3).mean(2)                # [B, 3F]
            axisangle = self.rot_scale * rot_vec.view(-1, self.num_frames_to_predict_for, 1, 3)
            trans_raw = tran_vec.view(-1, self.num_frames_to_predict_for, 1, 3)
            trans = torch.tanh(trans_raw) if self.tanh_translation else trans_raw
            trans_xy = self.trans_xy_scale * trans[..., :2]
            trans_z  = self.trans_z_scale  * trans[..., 2:3]
            translation = torch.cat([trans_xy, trans_z], dim=-1)
        else:
            # split_txy_tz with three distinct feature trunks
            rot_map = self.convs[("rot_head")](rot_out)             # [B, 3F, H, W]
            txy_map = self.convs[("txy_head")](txy_out)             # [B, 2F, H, W]
            tz_map  = self.convs[("tz_head")](tz_out)               # [B, 1F, H, W]
            if self.use_score_head:
                w = score_map / (
                    score_map.sum(dim=[2, 3], keepdim=True) + 1e-8)
                w3 = w.unsqueeze(2).expand(
                    -1, self.num_frames_to_predict_for, 3,
                    w.size(2), w.size(3)
                ).reshape(
                    w.size(0), 3 * self.num_frames_to_predict_for,
                    w.size(2), w.size(3))
                w2 = w.unsqueeze(2).expand(
                    -1, self.num_frames_to_predict_for, 2,
                    w.size(2), w.size(3)
                ).reshape(
                    w.size(0), 2 * self.num_frames_to_predict_for,
                    w.size(2), w.size(3))
                rot_vec = (rot_map * w3).sum(dim=[2, 3])
                txy_vec = (txy_map * w2).sum(dim=[2, 3])
                tz_vec = (tz_map * w).sum(dim=[2, 3])
            else:
                rot_vec = rot_map.mean(3).mean(2)                   # [B, 3F]
                txy_vec = txy_map.mean(3).mean(2)                  # [B, 2F]
                tz_vec = tz_map.mean(3).mean(2)                     # [B, 1F]
            axisangle = self.rot_scale * rot_vec.view(-1, self.num_frames_to_predict_for, 1, 3)
            txy_raw = txy_vec.view(-1, self.num_frames_to_predict_for, 1, 2)
            tz_raw  = tz_vec.view(-1, self.num_frames_to_predict_for, 1, 1)
            txy = torch.tanh(txy_raw) if self.tanh_translation else txy_raw
            tz  = torch.tanh(tz_raw)  if self.tanh_translation else tz_raw
            txy = self.trans_xy_scale * txy
            translation = torch.cat([txy, self.trans_z_scale * tz], dim=-1)


        return axisangle, translation, inv_depth_map, score_map


class ResConvBlock(nn.Module):
    """
    1x1 convolution residual block with Group Normalization
    
    结构: Conv → GroupNorm → ReLU
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        num_groups: GN 的 group 数量（默认 32）
    """
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int,
        num_groups: int = 32
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Skip connection
        self.head_skip = (
            nn.Identity() 
            if self.in_channels == self.out_channels 
            else nn.Conv2d(
                self.in_channels, self.out_channels, 1, 1, 0
            )
        )
        
        # 残差路径：Conv → GN → ReLU
        self.res_conv1 = nn.Conv2d(
            self.in_channels, self.out_channels, 1, 1, 0
        )
        self.gn1 = nn.GroupNorm(num_groups, self.out_channels)
        
        self.res_conv2 = nn.Conv2d(
            self.out_channels, self.out_channels, 1, 1, 0
        )
        self.gn2 = nn.GroupNorm(num_groups, self.out_channels)
        
        self.res_conv3 = nn.Conv2d(
            self.out_channels, self.out_channels, 1, 1, 0
        )
        self.gn3 = nn.GroupNorm(num_groups, self.out_channels)

    def forward(self, res):
        # Conv → GN → ReLU 结构
        x = F.relu(self.gn1(self.res_conv1(res)))
        x = F.relu(self.gn2(self.res_conv2(x)))
        x = F.relu(self.gn3(self.res_conv3(x)))
        res = self.head_skip(res) + x
        return res


class PreviousPoseDepthEncoding(nn.Module):
    """
    对上一次预测的 R、T、Depth 进行傅里叶编码，支持多视角和多种融合
    
    理论基础：
        傅里叶特征编码：
        γ(p) = [sin(2^0πp), cos(2^0πp), ..., sin(2^Lπp), cos(2^Lπp)]
        
    参考文献：
        - NeRF (ECCV 2020): Fourier features for high frequency functions
        - Positional Encoding in Transformer (NIPS 2017)
        - EpipolarViewEncoding: 极线方向的傅里叶编码
    
    Args:
        hidden_channels: 特征通道数
        num_freqs: 傅里叶频率数（推荐 4-6）
        encode_pose: 是否编码位姿 (axis-angle + translation)
        encode_depth: 是否编码深度
        fusion_mode: 融合方式 ("adaptive_add" 或 "conv1x1")
        num_depth_frames: 深度输入的帧数（默认 2）
    
    输入输出规范：
        - 位姿输入: [B, V, 6] (多视角)
        - 位姿输出: [B, V, hidden_channels]
        - 深度输入: [B, F, H, W] (多帧)
        - 深度输出: [B, hidden_channels, H, W]
        - 融合输出: [B, V, C, H, W] (多视角) 或 [B, C, H, W] (单视角)
    """
    
    def __init__(
        self, 
        hidden_channels: int,
        num_freqs: int = 4,
        encode_pose: bool = False,
        encode_depth: bool = True,
        fusion_mode: str = "adaptive_add",
        num_depth_frames: int = 2
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.encode_pose = encode_pose
        self.encode_depth = encode_depth
        self.fusion_mode = fusion_mode
        self.hidden_channels = hidden_channels
        self.num_depth_frames = num_depth_frames
        
        # 注册频率为 buffer（不参与训练）
        freqs = 2.0 ** torch.arange(num_freqs) * torch.pi
        self.register_buffer('freqs', freqs)
        
        # 傅里叶编码投影
        if encode_pose:
            # 位姿: 6D (axisangle 3 + trans 3) → Fourier 48D 
            # → hidden_channels
            self.pose_proj = nn.Sequential(
                nn.Linear(6 * 2 * num_freqs, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(inplace=False),
                nn.Linear(hidden_channels, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(inplace=False)
            )
            nn.init.xavier_uniform_(self.pose_proj[0].weight)
            nn.init.constant_(self.pose_proj[0].bias, 0.0)
        
        if encode_depth:
            # 深度: [B, F, H, W] → [B, F*2*num_freqs, H, W] → 
            # [B, hidden_channels, H, W]
            self.depth_proj = nn.Sequential(
                nn.Conv2d(
                    2 * num_freqs, 
                    hidden_channels, 
                    kernel_size=1
                ),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=False),
                nn.Conv2d(hidden_channels, hidden_channels, 1),
                nn.BatchNorm2d(hidden_channels)
            )
            nn.init.xavier_uniform_(self.depth_proj[0].weight)
            nn.init.xavier_uniform_(self.depth_proj[3].weight)
            nn.init.constant_(self.depth_proj[1].bias, 0.0)
            nn.init.constant_(self.depth_proj[4].bias, 0.0)
        
        # 融合模块
        if fusion_mode == "adaptive_add":
            # 方案 A：自适应加权相加
            num_sources = 1  # base
            if encode_pose:
                num_sources += 1
            if encode_depth:
                num_sources += 1
            init_weights = torch.zeros(num_sources)
            init_weights[0] = 0.8  # base 占主导
            if num_sources > 1:
                remaining = 0.2 / (num_sources - 1)
                init_weights[1:] = remaining
            self.fusion_weights = nn.Parameter(init_weights)
        elif fusion_mode == "conv1x1":
            # 方案 B：1x1 卷积融合
            num_sources = 1  # base
            if encode_pose:
                num_sources += 1
            if encode_depth:
                num_sources += 1
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(
                    hidden_channels * num_sources, 
                    hidden_channels * num_sources, 
                    3,
                    1,
                    1
                ),
                nn.BatchNorm2d(hidden_channels * num_sources),
                nn.ReLU(inplace=False),
                nn.Conv2d(hidden_channels * num_sources, hidden_channels, 1),
                nn.BatchNorm2d(hidden_channels)
            )
            nn.init.xavier_uniform_(self.fusion_conv[0].weight)
            nn.init.xavier_uniform_(self.fusion_conv[3].weight)
            
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
    
    def _fourier_encode_vector(
        self, x: torch.Tensor
    ) -> torch.Tensor:
        """
        对多视角向量进行傅里叶编码
        
        Args:
            x: [B, V, D] 输入向量
            
        Returns:
            encoded: [B, V, D * 2 * num_freqs] 傅里叶编码
        """
        x_expanded = x.unsqueeze(-1)  # [B * V, D, 1]
        freqs_expanded = self.freqs.view(1, 1, -1)  # [1, 1, L]
        x_freq = x_expanded * freqs_expanded  # [B, V, D, L]
        
        encoded = torch.cat([
            torch.sin(x_freq),
            torch.cos(x_freq)
        ], dim=-1)  # [B, V, D, 2*L]
        
        return encoded.flatten(1)  # [B, V, D*2*L]
    
    def _fourier_encode_spatial(
        self, x: torch.Tensor
    ) -> torch.Tensor:
        """
        对空间特征图进行傅里叶编码，支持多帧深度输入
        
        Args:
            x: [B, C, H, W] 空间特征 或 [B, F, H, W] 多帧深度
            
        Returns:
            encoded: [B, C*2*num_freqs, H, W] 或 
                     [B, F*2*num_freqs, H, W] 傅里叶编码
        """
        if x.dim() == 4:
            B, C, H, W = x.shape
            # 将每个通道/帧视为独立的1D信号在空间上进行编码
            x_flat = x.view(B, C, -1)  # [B, C, H*W]
            
            x_expanded = x_flat.unsqueeze(2)  # [B, C, 1, H*W]
            freqs_expanded = self.freqs.view(1, 1, -1, 1)  # [1, 1, L, 1]
            x_freq = x_expanded * freqs_expanded  # [B, C, L, H*W]
            
            encoded = torch.cat([
                torch.sin(x_freq),
                torch.cos(x_freq)
            ], dim=2)  # [B, C, 2*L, H*W]
            
            return encoded.view(B * C, -1, H, W)
        else:
            raise ValueError(
                f"Expected 4D input, got {x.dim()}D with shape {x.shape}"
            )
    
    def forward(
        self, 
        prev_axisangle: torch.Tensor | None,
        prev_trans: torch.Tensor | None,
        prev_depth: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        前向传播：编码上一次预测
        
        Args:
            prev_axisangle: [B, V, 3] 上次预测的轴角（多视角）
            prev_trans: [B, V, 3] 上次预测的平移（多视角）
            prev_depth: [B, F, H, W] 上次预测的深度（多帧）
            
        Returns:
            pose_encoding: [B, V, hidden_channels] 位姿编码
            depth_encoding: [B, hidden_channels, H, W] 深度编码
        """
        pose_enc = None
        depth_enc = None
        
        if (self.encode_pose and prev_axisangle is not None and 
            prev_trans is not None):
            # 拼接: [B, V, 6]
            B, V = prev_axisangle.shape[:2]
            pose_vec = torch.cat([prev_axisangle, prev_trans], dim=-1).view(B * V, -1)
            # 傅里叶编码: [B, V, 6] → [B, V, 48]
            pose_fourier = self._fourier_encode_vector(pose_vec)
            # 投影: [B, V, 48] → [B, V, hidden_channels]
            B_times_V, feat_dim = pose_fourier.shape[0], pose_fourier.shape[-1]
            pose_fourier_flat = pose_fourier.view(B * V, feat_dim)
            pose_enc_flat = self.pose_proj(pose_fourier_flat)
            pose_enc = pose_enc_flat.view(B, V, -1)
        
        if self.encode_depth and prev_depth is not None:
            # 傅里叶编码: [B, F, H, W] → [B, F*2*num_freqs, H, W]
            depth_fourier = self._fourier_encode_spatial(prev_depth)
            B_2, C, H, W = depth_fourier.shape
            B = B_2 // 2
            # 投影: [B, F*2*L, H, W] → [B, hidden_channels, H, W]
            depth_enc = self.depth_proj(depth_fourier)
            depth_enc = depth_enc.view(B, 2, -1, H, W)
        
        return pose_enc, depth_enc
    
    def fuse_features(
        self,
        base_features: torch.Tensor,
        pose_enc: torch.Tensor | None,
        depth_enc: torch.Tensor | None
    ) -> torch.Tensor:
        """
        融合基础特征和编码，支持多视角
        
        Args:
            base_features: [B, C, H, W] 基础特征
            pose_enc: [B, V, C] 多视角位姿编码
            depth_enc: [B, C, H, W] 深度编码
        
        Returns:
            fused: [B, V, C, H, W] 或 [B, C, H, W] 融合后的特征
        """
        B, C, H, W = base_features.shape
        
        # 判断是否有多视角位姿编码
        if pose_enc is not None and pose_enc.dim() == 3:
            # 多视角模式: pose_enc 是 [B, V, C]
            V = pose_enc.shape[1]
            
            # 为每个视角分别融合
            fused_list = []
            for v in range(V):
                features_to_fuse = [base_features]
                
                # 广播当前视角的位姿编码
                pose_enc_v = pose_enc[:, v, :].view(B, -1, 1, 1).expand(
                    -1, -1, H, W
                )
                features_to_fuse.append(pose_enc_v)
                
                # 处理深度编码分辨率
                if depth_enc is not None:
                    if depth_enc.shape[-2:] != (H, W):
                        depth_enc_resized = F.interpolate(
                            depth_enc, size=(H, W),
                            mode='bilinear', align_corners=False
                        )
                    else:
                        depth_enc_resized = depth_enc
                    features_to_fuse.append(depth_enc_resized)
                
                # 融合
                if self.fusion_mode == "adaptive_add":
                    # 自适应加权相加
                    w = torch.sigmoid(self.fusion_weights)
                    w = w / (w.sum() + 1e-8)
                    
                    fused_v = w[0] * features_to_fuse[0]
                    for i in range(1, len(features_to_fuse)):
                        fused_v = fused_v + w[i] * features_to_fuse[i]
                        
                elif self.fusion_mode == "conv1x1":
                    # 1x1 卷积融合
                    concat_features = torch.cat(features_to_fuse, dim=1)
                    fused_v = self.fusion_conv(concat_features)
                
                fused_list.append(fused_v)
            
            # 堆叠为 [B, V, C, H, W]
            return torch.stack(fused_list, dim=1)
        
        else:
            # 单视角模式或无位姿编码: 原有逻辑
            features_to_fuse = [base_features]
            
            # 广播位姿编码
            if pose_enc is not None:
                if pose_enc.dim() == 2:
                    # [B, C] 格式
                    pose_enc_spatial = pose_enc.view(B, -1, 1, 1).expand(
                        -1, -1, H, W
                    )
                elif pose_enc.dim() == 3:
                    # [B, 1, C] 格式，取第一个视角
                    pose_enc_spatial = pose_enc[:, 0, :].view(
                        B, -1, 1, 1
                    ).expand(-1, -1, H, W)
                else:
                    raise ValueError(
                        f"Unexpected pose_enc shape: {pose_enc.shape}"
                    )
                features_to_fuse.append(pose_enc_spatial)
            
            # 处理深度编码分辨率
            if depth_enc is not None:
                if depth_enc.shape[-2:] != (H, W):
                    depth_enc = F.interpolate(
                        depth_enc, size=(H, W),
                        mode='bilinear', align_corners=False
                    )
                features_to_fuse.append(depth_enc)
            
            # 融合
            if self.fusion_mode == "adaptive_add":
                # 自适应加权相加
                w = torch.sigmoid(self.fusion_weights)
                w = w / (w.sum() + 1e-8)
                
                fused = w[0] * features_to_fuse[0]
                for i in range(1, len(features_to_fuse)):
                    fused = fused + w[i] * features_to_fuse[i]
                    
            elif self.fusion_mode == "conv1x1":
                # 1x1 卷积融合
                concat_features = torch.cat(features_to_fuse, dim=1)
                fused = self.fusion_conv(concat_features)
            
            return fused
    
    def get_fusion_weights(self) -> dict:
        """获取融合权重用于监控"""
        if self.fusion_mode == "adaptive_add":
            w = torch.sigmoid(self.fusion_weights)
            w = w / (w.sum() + 1e-8)
            w_dict = {'w_base': w[0].item()}
            idx = 1
            if self.encode_pose:
                w_dict['w_pose'] = w[idx].item()
                idx += 1
            if self.encode_depth:
                w_dict['w_depth'] = w[idx].item()
            return w_dict
        else:
            return {'mode': 'conv1x1'}


class PoseDecoderDepthAwareV2(nn.Module):
    """
    增强版深度感知姿态解码器:
    - 固定使用 split_rt 头模式 (rot_head + trans_head)
    - 融入 Reloc3r 的先进设计: ResConv blocks + MLP refinement
    - 支持两种视图融合: conv3d_efficient 和 attention
    - 保留深度预测分支用于特征增强
    - 支持多种旋转表示: axisangle(3D) / 6D / 9D
    """
    def __init__(
        self, 
        num_ch_enc, 
        num_input_features, 
        feat_index=-1,
        num_frames_to_predict_for=None, 
        stride: Union[int, Sequence[int]] = 1, 
        joint_pose=False,
        num_view_per_frame=1,
        positional_encoding=False,
        abs_pos_encoding=False,
        channel_scale: float = 1.0,
        use_depth_branch: bool = True,
        num_resconv_block: int = 2,
        rot_representation: str = "axisangle",
        use_bn_in_resconv: bool = False,  # 小batch size不适合BN
        view_fused_dict: dict | None = None,
        use_rot_context: bool = False,
        use_raw_features: bool = False,
        **kwargs
    ):
        super(PoseDecoderDepthAwareV2, self).__init__()

        self.num_ch_enc = num_ch_enc
        self.num_input_features = num_input_features
        self.joint_pose = joint_pose
        self.num_view_per_frame = num_view_per_frame
        self.feat_index = feat_index
        self.positional_encoding = bool(positional_encoding)
        self.abs_pos_encoding = bool(abs_pos_encoding)
        self.use_depth_branch = bool(use_depth_branch)
        self.use_raw_features = bool(use_raw_features)
        self.num_resconv_block = int(num_resconv_block)
        self.rot_representation = str(rot_representation).lower()
        self.use_bn_in_resconv = bool(use_bn_in_resconv)
        self.view_fused_dict = view_fused_dict or {"type": "conv3d_efficient"}
        self.use_rot_context = bool(use_rot_context)
        
        # 确定旋转维度
        if self.rot_representation == "axisangle":
            self.rot_dim = 3
        elif self.rot_representation == "6d":
            self.rot_dim = 6
        elif self.rot_representation == "9d":
            self.rot_dim = 9
        else:
            raise ValueError(
                f"Unknown rot_representation: {self.rot_representation}"
            )
        
        # Cache for absolute normalized grid
        self._abs_grid_cache: dict = {}

        if num_frames_to_predict_for is None:
            num_frames_to_predict_for = num_input_features - 1
        self.num_frames_to_predict_for = num_frames_to_predict_for

        stride_list = self._normalize_stride(stride)
        
        # 隐藏通道数
        hidden_channels = int(kwargs.get("hidden_channels", 0))
        if hidden_channels <= 0:
            hidden_channels = max(16, int(round(256 * float(channel_scale))))

        self.convs = OrderedDict()
        # Pose trunk
        self.convs[("squeeze")] = nn.Conv2d(
            self.num_ch_enc[feat_index], hidden_channels, 3, stride_list[0], 1
        )
        # self.convs[("pose", 0)] = nn.Conv2d(
        #     hidden_channels, hidden_channels, 3, stride_list[1], 1
        # )
        # self.convs[("pose", 1)] = nn.Conv2d(
        #     hidden_channels, hidden_channels, 3, stride_list[2], 1
        # )
        self.res_conv = nn.ModuleList([copy.deepcopy(ResConvBlock(hidden_channels, hidden_channels)) 
            for _ in range(self.num_resconv_block)])
        # 全局池化和 MLP refinement
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.more_mlps = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=False)
        )
        
        # 输出头 (FC layers)
        self.fc_rot = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.Linear(hidden_channels, self.rot_dim)
        )
        self.fc_trans = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.Linear(hidden_channels, 3)
        )
        
        # 深度分支 - 使用增强的轻量级深度头
        if self.use_depth_branch:
            depth_min = float(kwargs.get("depth_min", 0.1))
            depth_max = float(kwargs.get("depth_max", 200.0))
            predict_depth_uncertainty = bool(
                kwargs.get("predict_depth_uncertainty", True)
            )
            use_multiscale_depth = bool(
                kwargs.get("use_multiscale_depth", False)
            )
            
            # 特征预处理
            self.convs[("depth_squeeze")] = nn.Conv2d(
                self.num_ch_enc[feat_index], hidden_channels, 3, 1, 1
            )
            
            # 选择深度头类型
            if use_multiscale_depth:
                self.depth_head = MultiScaleDepthHead(
                    in_channels=hidden_channels,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    num_scales=2,
                    predict_uncertainty=predict_depth_uncertainty
                )
            else:
                self.depth_head = LightweightDepthHead(
                    in_channels=hidden_channels,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    predict_uncertainty=predict_depth_uncertainty
                )
            
            # 初始化深度头权重
            self.depth_head.apply(self._init_weights)

        self.relu = nn.ReLU(inplace=False)

        self.net = nn.ModuleList(list(self.convs.values()))
        self.net.apply(self._init_weights)
        
        # # Film-style intrinsics modulation
        # intr_in_dim = 9 + (6 if self.use_rot_context else 0)
        # self.intrinsics_encoder = nn.Sequential(
        #     nn.Linear(intr_in_dim, 64),
        #     nn.ReLU(inplace=False),
        #     nn.Linear(64, 64)
        # )
        # self.film_gamma = nn.Linear(128, hidden_channels)
        # self.film_beta = nn.Linear(128, hidden_channels)
        
        # 视图融合模块
        if self.view_fused_dict["type"] == "conv3d_efficient":
            self.view_fuse3d = EfficientConv3DViewFusion(
                self.num_ch_enc[feat_index],
                num_views=(
                    self.num_frames_to_predict_for 
                    if not self.use_raw_features else 3
                ),
                cross_view_strength=view_fused_dict.get(
                    "cross_view_strength", "medium"
                ),
                use_intra_att=view_fused_dict.get("use_intra_att", True),
                view_branch=view_fused_dict.get("view_branch", True),
                view_fused=False,  # 必须返回两个特征
                num_blocks=view_fused_dict.get("num_blocks", 4),
                bottleneck_ratio=view_fused_dict.get("bottleneck_ratio", 4),
                block_type=view_fused_dict.get(
                    "block_type", "enhanced_bottleneck"
                )
            )
        elif self.view_fused_dict["type"] == "attention":
            from src.model.enhancer.utils.model import AttentionViewFusion
            self.view_fuse_attn = AttentionViewFusion(
                channels=self.num_ch_enc[feat_index],
                num_blocks=view_fused_dict.get("num_blocks", 4),
                attn_ratio=view_fused_dict.get("attn_ratio", 0.5),
                num_heads=view_fused_dict.get("num_heads", None),
                shortcut=view_fused_dict.get("shortcut", True),
                use_attn_pos_enc=view_fused_dict.get(
                    "use_attn_pos_enc", False
                ),
                attn_pos_enc_mode=view_fused_dict.get(
                    "attn_pos_enc_mode", "weighted"
                ),
                use_cpe_qk=view_fused_dict.get("use_cpe_qk", False),
                use_self_attn=view_fused_dict.get("use_self_attn", False),
                use_cpe_self=view_fused_dict.get("use_cpe_self", False),
                cpe_kernel_size=view_fused_dict.get("cpe_kernel_size", 7),
                use_match_mask=view_fused_dict.get("use_match_mask", False),
                mask_mode=view_fused_dict.get("mask_mode", "min"),
                mask_scale=view_fused_dict.get("mask_scale", 2.0),
                use_sigmoid=view_fused_dict.get("use_sigmoid", True),
            )
        elif self.view_fused_dict["type"] == "unified":
            from src.model.enhancer.utils.view_fusion import UnifiedViewFusion
            self.view_fuse_unified = UnifiedViewFusion(
                channels=self.num_ch_enc[feat_index],
                **view_fused_dict
            )
            self.view_fuse_unified.apply(self._init_weights)
        else:
            raise ValueError(
                f"Unsupported view_fused type: {self.view_fused_dict['type']}"
            )
        
        # Optional adapter
        self.adapter_k = int(kwargs.get("adapter_k", 0))
        self.adapter_reduction = max(1, int(kwargs.get("adapter_reduction", 4)))
        if self.adapter_k > 0:
            reduce_c = max(1, self.num_ch_enc[feat_index] // self.adapter_reduction)
            self.adapter_reduce = nn.Conv2d(
                self.num_ch_enc[feat_index], reduce_c, 1
            )
            self.adapter_experts = nn.ModuleList([
                nn.Conv2d(reduce_c, self.num_ch_enc[feat_index], 1) 
                for _ in range(self.adapter_k)
            ])
            self.adapter_gate = nn.Linear(reduce_c, self.adapter_k)
            self.adapter_use_bn = bool(kwargs.get("adapter_use_bn", False))
            if self.adapter_use_bn:
                self.adapter_bn = nn.ModuleList([
                    nn.BatchNorm2d(hidden_channels) 
                    for _ in range(self.adapter_k)
                ])
        
        # Positional encoding
        if self.positional_encoding:
            self.proj = Conv(
                self.num_ch_enc[feat_index], 
                self.num_ch_enc[feat_index], 
                1, 
                act=False
            )
            self.pe = nn.Sequential(
                Conv(
                    self.num_ch_enc[feat_index], 
                    self.num_ch_enc[feat_index], 
                    3, 1, g=self.num_ch_enc[feat_index], d=2, act=False
                ),
                Conv(
                    self.num_ch_enc[feat_index], 
                    self.num_ch_enc[feat_index], 
                    3, 1, g=self.num_ch_enc[feat_index], d=3, act=False
                ),
            )
        
        self.learnable_pos_encoding = bool(
            kwargs.get("learnable_pos_encoding", False)
        )
        if self.learnable_pos_encoding:
            pos_h = int(kwargs.get("abs_pos_h", 32))
            pos_w = int(kwargs.get("abs_pos_w", 32))
            self.register_parameter(
                "abs_pos_embed", 
                nn.Parameter(torch.zeros(2, pos_h, pos_w))
            )
            nn.init.uniform_(self.abs_pos_embed, a=-0.5, b=0.5)
        
        if self.abs_pos_encoding or self.learnable_pos_encoding:
            self.coord_pos_proj = Conv(
                2, self.num_ch_enc[feat_index], 1, act=False
            )
        
        # 极线+视图编码模块
        self.use_epipolar_encoding = bool(
            kwargs.get("use_epipolar_encoding", False)
        )
        if self.use_epipolar_encoding:
            from .epipolar_view_encoding import EpipolarViewEncoding
            
            epipolar_num_freqs = int(kwargs.get("epipolar_num_freqs", 4))
            epipolar_use_epipolar = bool(
                kwargs.get("epipolar_use_epipolar", True)
            )

            
            self.epipolar_view_enc = EpipolarViewEncoding(
                feature_dim=self.num_ch_enc[feat_index],
                num_freqs=epipolar_num_freqs,
                use_epipolar=epipolar_use_epipolar)
            self.epipolar_weight = float(kwargs.get("epipolar_weight", 0.1))
            
    def _normalize_stride(self, stride: Union[int, Sequence[int]]):
        """规范化 stride 参数为 3 元素列表"""
        if isinstance(stride, int):
            return [stride, stride, stride]
        if isinstance(stride, Sequence):
            vals = list(stride)
            if len(vals) == 0:
                return [1, 1, 1]
            if len(vals) == 1:
                return [vals[0], vals[0], vals[0]]
            if len(vals) == 2:
                return [vals[0], vals[1], vals[1]]
            return [vals[0], vals[1], vals[2]]
        return [1, 1, 1]
            
    def _init_weights(self, m):
        """初始化网络权重"""
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(
                m.weight, mode='fan_out', nonlinearity='relu'
            )
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(
                m.weight, mode='fan_out', nonlinearity='relu'
            )
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _intrinsics_encoder(self, intrinsics, rot_context=None):
        """编码相机内参并生成 FiLM 调制参数"""
        B = intrinsics.shape[0]
        num_views = intrinsics.shape[1]
        intr_features = intrinsics.view(-1, 9)
        
        if self.use_rot_context:
            if rot_context is None:
                rot_context = torch.zeros(
                    B, 6, device=intrinsics.device, dtype=intrinsics.dtype
                )
            rot_context = rot_context.view(B, 6)
            rot_repeat = rot_context.unsqueeze(1).repeat(
                1, num_views, 1
            ).view(-1, 6)
            intr_features = torch.cat([intr_features, rot_repeat], dim=1)
        
        intr_features = self.intrinsics_encoder(intr_features)
        intr_features = intr_features.view(B, -1)
        gamma = self.film_gamma(intr_features)
        beta = self.film_beta(intr_features)
        return gamma.unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)
    
    def _view_features_encoder(self, view_features, intrinsics=None):
        """
        视图特征编码和融合（增强版）
        view_features: [B, V, C, H, W]
        intrinsics: [B, V, 3, 3] 相机内参（可选）
        """
        B, V, C, H, W = view_features.shape
        
        # 注入绝对位置编码
        if self.abs_pos_encoding or self.learnable_pos_encoding:
            if self.abs_pos_encoding:
                grid = self._get_abs_grid(
                    H, W, view_features.device, view_features.dtype
                )
                pos = self.coord_pos_proj(grid.expand(B * V, -1, -1, -1))
                pos = pos.view(B, V, C, H, W)
                view_features = view_features + pos
            if self.learnable_pos_encoding:
                pos2 = F.interpolate(
                    self.abs_pos_embed.unsqueeze(0), 
                    size=(H, W),
                    mode="bilinear", 
                    align_corners=False
                ).squeeze(0)
                pos = self.coord_pos_proj(
                    pos2.unsqueeze(0).expand(B * V, -1, -1, -1)
                )
                pos = pos.view(B, V, C, H, W)
                view_features = view_features + pos
        
        if self.positional_encoding:
            vf = view_features.view(B * V, C, H, W)
            vf = self.proj(vf + self.pe(vf))
            view_features = vf.view(B, V, C, H, W) + view_features
        
        # ===== 新增：极线+视图编码 =====
        if self.use_epipolar_encoding and intrinsics is not None:
            # 克隆避免 in-place 操作破坏梯度计算图
            view_features = view_features.clone()
            # 为每个视图生成编码
            for v in range(V):
                epi_view_enc = self.epipolar_view_enc(
                    view_features[:, v],  # [B, C, H, W]
                    intrinsics[:, v],     # [B, 3, 3]
                    num_views=V,
                    view_id=v
                )
                # 加权融合（现在可以安全地 in-place 修改克隆体）
                view_features[:, v] = (
                    view_features[:, v] + self.epipolar_weight * epi_view_enc
                )
        
        # 视图融合
        if self.view_fused_dict["type"] == "conv3d_efficient":
            last_feature_0, last_feature_1 = self.view_fuse3d(
                rearrange(view_features, "b v c h w -> b c v h w")
            )
            return last_feature_0, last_feature_1
        elif self.view_fused_dict["type"] == "attention":
            # attention 返回 list，取最后一个
            all_fused_0, all_fused_1 = self.view_fuse_attn(view_features)
            return all_fused_0[-1], all_fused_1[-1]
        elif self.view_fused_dict["type"] == "unified":
            last_feature_0, last_feature_1 = self.view_fuse_unified(view_features[:, 0], view_features[:, 1])
            return last_feature_0, last_feature_1
        else:
            raise ValueError(
                f"Invalid view_fused: {self.view_fused_dict['type']}"
            )
    
    def _get_abs_grid(
        self, 
        h: int, 
        w: int,
        device: torch.device,
        dtype: torch.dtype
    ) -> torch.Tensor:
        """
        返回缓存的归一化网格 [-1,1], shape [1, 2, h, w]
        """
        key = (int(h), int(w), device, dtype)
        grid = self._abs_grid_cache.get(key, None)
        if grid is not None:
            return grid
        yy = (torch.arange(h, device=device, dtype=dtype) + 0.5) / float(h)
        yy = yy * 2.0 - 1.0
        xx = (torch.arange(w, device=device, dtype=dtype) + 0.5) / float(w)
        xx = xx * 2.0 - 1.0
        y, x = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack([x, y], dim=0).unsqueeze(0)
        self._abs_grid_cache[key] = grid
        return grid
    
    def _denormalize_intrinsics(self, intrinsics, H, W):
        """
        反归一化相机内参 (创建副本避免污染输入)
        """
        assert (intrinsics[..., 0, 2]<1.0).all() and (intrinsics[..., 1, 2]<1.0).all()
        intrinsics = intrinsics.clone()
        intrinsics[..., 0, 0] *= W
        intrinsics[..., 1, 1] *= H
        intrinsics[..., 0, 2] *= W
        intrinsics[..., 1, 2] *= H
        return intrinsics
    
    def forward(self, input_features, intrinsics, valid_masks=None, rot_context=None):
        """
        Forward pass
        
        Args:
            input_features: list 或 tensor, 编码器特征
            intrinsics: [B, V, 3, 3] 相机内参
            valid_masks: 可选，特征掩码
            rot_context: 可选，旋转上下文
        
        Returns:
            rotation: [B, F, 1, rot_dim] 旋转 (3/6/9D)
            translation: [B, F, 1, 3] 平移
            inv_depth_map: [B, F, H, W] 逆深度图或 None
        """
        if isinstance(input_features, list):
            input_feature = input_features[self.feat_index]
        elif isinstance(input_features, torch.Tensor):
            input_feature = input_features
        else:
            raise ValueError(
                f"Invalid input_features: {type(input_features)}"
            )
        H, W = input_feature.shape[-2:]
     
        # Self-routing adapter (可选)
        if getattr(self, "adapter_k", 0) > 0:
            if input_feature.dim() == 5:
                input_feature = rearrange(
                    input_feature, "b v c h w -> (b v) c h w"
                )
                
            B = input_feature.size(0)
            z = self.adapter_reduce(input_feature)
            z = self.relu(z)
            gate_vec = F.adaptive_avg_pool2d(z, 1).view(B, -1)
            alpha = torch.softmax(self.adapter_gate(gate_vec), dim=1)
            mix = 0
            for k, expert in enumerate(self.adapter_experts):
                yk = expert(z)
                if getattr(self, "adapter_use_bn", False):
                    yk = self.adapter_bn[k](yk)
                mix = mix + yk * alpha[:, k].view(B, 1, 1, 1)
            input_feature = input_feature + mix
        
        feat_num = 2
        if self.use_raw_features:
            feat_num = 3
        if input_feature.dim() == 4:
            input_feature = rearrange(
                input_feature, "(b v) c h w -> b v c h w", v=feat_num
            )
        if intrinsics is not None:
            intrinsics = self._denormalize_intrinsics(intrinsics, H, W)
        # 视图融合
        last_features_0, last_features_1 = self._view_features_encoder(
            input_feature, intrinsics
        )
        last_features = torch.cat([last_features_0, last_features_1], dim=0)
        
        # 深度分支 - 使用增强的深度头
        depth_map = None
        depth_uncertainty = None
        if self.use_depth_branch:
            depth_features = self.relu(
                self.convs[("depth_squeeze")](last_features)
            )
            # 使用新的深度头预测深度、不确定性和逆深度
            depth_map, depth_uncertainty, _ = self.depth_head(depth_features)
            depth_map = depth_map.view(
                self.num_frames_to_predict_for, -1, H, W
            ).permute(1, 0, 2, 3)
            depth_uncertainty = depth_uncertainty.view(
                self.num_frames_to_predict_for, -1, H, W
            ).permute(1, 0, 2, 3)


        pose_out = self.convs["squeeze"](last_features)
        # gamma, beta = self._intrinsics_encoder(intrinsics, rot_context=rot_context)
        # pose_out = pose_out * gamma + beta
        
        # # 第一个卷积后激活
        # pose_out = self.relu(self.convs[("pose", 0)](pose_out))
        # pose_out = self.relu(self.convs[("pose", 1)](pose_out))
        for res_block in self.res_conv:
            pose_out = res_block(pose_out)
        
        # 全局池化和 MLP refinement（MLP 内部有激活）
        feat = self.avgpool(pose_out).flatten(1)
        feat = self.more_mlps(feat)
        
        # 输出头
        rot_vec = self.fc_rot(feat)
        trans_vec = self.fc_trans(feat)
        
        rotation = rot_vec.view(self.num_frames_to_predict_for, 
                                -1, 1, self.rot_dim).permute(1, 0, 2, 3)
        translation = trans_vec.view(self.num_frames_to_predict_for, 
                                    -1, 1, 3).permute(1, 0, 2, 3)
        # return rotation, translation, None
        
        # 返回深度图和不确定性
        return rotation, translation, depth_map, depth_uncertainty, last_features_0, last_features_1


class PoseDecoderDepthAwareV3(PoseDecoderDepthAwareV2):
    """
    迭代姿态解码器：融合前置预测信息
    
    基于 PoseDecoderDepthAwareV2，新增功能：
    - 集成 PreviousPoseDepthEncoding 模块对上次预测进行傅里叶编码
    - 在视图融合后注入位姿和深度的编码特征
    - 支持迭代优化姿态和深度估计
    
    理论基础：
        迭代细化通过傅里叶编码保留高频信息，类似于：
        - NeRF 的位置编码提升高频细节
        - 迭代优化方法（如 Newton-Raphson）
        
    Args:
        use_prev_encoding: 是否启用前置编码
        prev_num_freqs: 傅里叶频率数（推荐 4-6）
        prev_fusion_mode: 融合方式 ("adaptive_add" 或 "conv1x1")
        其他参数继承自 PoseDecoderDepthAwareV2
    """
    
    def __init__(
        self,
        num_ch_enc,
        num_input_features,
        feat_index=-1,
        num_frames_to_predict_for=None,
        stride: Union[int, Sequence[int]] = 1,
        joint_pose=False,
        num_view_per_frame=1,
        positional_encoding=False,
        abs_pos_encoding=False,
        channel_scale: float = 1.0,
        use_depth_branch: bool = True,
        num_resconv_block: int = 2,
        rot_representation: str = "axisangle",
        use_bn_in_resconv: bool = False,
        view_fused_dict: dict | None = None,
        use_rot_context: bool = False,
        use_raw_features: bool = False,
        use_prev_encoding: bool = True,
        prev_num_freqs: int = 4,
        prev_fusion_mode: str = "adaptive_add",
        use_rot_film: bool = False,
        film_hidden_dim: int = 128,
        predict_rot_uncertainty: bool = True,
        **kwargs
    ):
        """
        初始化 V3 解码器
        
        Args:
            use_rot_film: 是否使用旋转FiLM调制
            film_hidden_dim: FiLM编码器隐藏层维度
            predict_rot_uncertainty: 是否预测旋转不确定性（log-var 3维）
            其他参数继承自 PoseDecoderDepthAwareV2
        """
        # 调用父类初始化
        super().__init__(
            num_ch_enc=num_ch_enc,
            num_input_features=num_input_features,
            feat_index=feat_index,
            num_frames_to_predict_for=num_frames_to_predict_for,
            stride=stride,
            joint_pose=joint_pose,
            num_view_per_frame=num_view_per_frame,
            positional_encoding=positional_encoding,
            abs_pos_encoding=abs_pos_encoding,
            channel_scale=channel_scale,
            use_depth_branch=use_depth_branch,
            num_resconv_block=num_resconv_block,
            rot_representation=rot_representation,
            use_bn_in_resconv=use_bn_in_resconv,
            view_fused_dict=view_fused_dict,
            use_rot_context=use_rot_context,
            use_raw_features=use_raw_features,
            **kwargs
        )
        
        self.use_prev_encoding = use_prev_encoding
        self.use_rot_film = use_rot_film
        self.predict_rot_uncertainty = predict_rot_uncertainty
        
        # 重新定义 fc_rot 头以支持不确定性输出
        if self.predict_rot_uncertainty:
            hidden_channels = int(kwargs.get("hidden_channels", 0))
            if hidden_channels <= 0:
                hidden_channels = max(
                    16, int(round(256 * float(channel_scale)))
                )
            
            self.fc_rot = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.Linear(hidden_channels, self.rot_dim + 3)
            )
        
        # 初始化前置预测编码模块
        if self.use_prev_encoding:
            # 使用编码器特征通道数（而非 hidden_channels）
            # 因为 _view_features_encoder 返回的特征维度是编码器维度
            encoder_channels = self.num_ch_enc[feat_index]
            
            self.prev_encoding = PreviousPoseDepthEncoding(
                hidden_channels=encoder_channels,
                num_freqs=prev_num_freqs,
                encode_pose=False,
                encode_depth=True,
                fusion_mode=prev_fusion_mode
            )
        
        # 初始化旋转FiLM编码器
        if self.use_rot_film:
            hidden_channels = int(kwargs.get("hidden_channels", 0))
            if hidden_channels <= 0:
                hidden_channels = max(
                    16, int(round(256 * float(channel_scale)))
                )
            
            self.rot_film_encoder = RotationFiLMEncoder(
                feature_channels=hidden_channels,
                hidden_dim=film_hidden_dim
            )
    
    def forward(
        self,
        input_features,
        intrinsics,
        valid_masks=None,
        rot_context=None,
        prev_axisangle: torch.Tensor | None = None,
        prev_trans: torch.Tensor | None = None,
        prev_disp: torch.Tensor | None = None
    ):
        """
        前向传播：支持融入前置预测和FiLM调制
        
        Args:
            input_features: 编码器特征
            intrinsics: [B, V, 3, 3] 相机内参
            valid_masks: 可选特征掩码
            rot_context: [B, 6] 旋转上下文 (axis-angle[3] + log-var[3])，
                用于FiLM调制
            prev_axisangle: [B, 3] 上次预测的轴角（可选）
            prev_trans: [B, 3] 上次预测的平移（可选）
            prev_disp: [B, 1, H, W] 上次预测的逆深度（可选）
        
        Returns:
            rotation: [B, F, 1, rot_dim] 旋转
            translation: [B, F, 1, 3] 平移
            depth_map: [B, F, H, W] 深度图
            rot_uncertainty: [B, F, 1, 3] 旋转不确定性（log-var）
            last_features_0: [B, C, H, W] 视图0特征
            last_features_1: [B, C, H, W] 视图1特征
            disp_map: [B, F, H, W] 逆深度图（用于下次迭代）
        """
        # 提取和预处理特征
        if isinstance(input_features, list):
            input_feature = input_features[self.feat_index]
        elif isinstance(input_features, torch.Tensor):
            input_feature = input_features
        else:
            raise ValueError(
                f"Invalid input_features: {type(input_features)}"
            )
        H, W = input_feature.shape[-2:]
        
        # Self-routing adapter (可选)
        if getattr(self, "adapter_k", 0) > 0:
            if input_feature.dim() == 5:
                input_feature = rearrange(
                    input_feature, "b v c h w -> (b v) c h w"
                )
            
            B = input_feature.size(0)
            z = self.adapter_reduce(input_feature)
            z = self.relu(z)
            gate_vec = F.adaptive_avg_pool2d(z, 1).view(B, -1)
            alpha = torch.softmax(self.adapter_gate(gate_vec), dim=1)
            mix = 0
            for k, expert in enumerate(self.adapter_experts):
                yk = expert(z)
                if getattr(self, "adapter_use_bn", False):
                    yk = self.adapter_bn[k](yk)
                mix = mix + yk * alpha[:, k].view(B, 1, 1, 1)
            input_feature = input_feature + mix
        
        feat_num = 2
        if self.use_raw_features:
            feat_num = 3
        if input_feature.dim() == 4:
            input_feature = rearrange(
                input_feature, "(b v) c h w -> b v c h w", v=feat_num
            )
        if intrinsics is not None:
            intrinsics = self._denormalize_intrinsics(intrinsics, H, W)
        
        # 视图融合
        last_features_0, last_features_1 = self._view_features_encoder(
            input_feature, intrinsics
        )
        
        # V3 新增：融入前置预测编码
        if (self.use_prev_encoding and 
            (prev_axisangle is not None or prev_disp is not None)):
            pose_enc, depth_enc = self.prev_encoding(
                prev_axisangle, prev_trans, prev_disp
            )
            last_features_0 = self.prev_encoding.fuse_features(
                last_features_0, 
                pose_enc[:,0] if pose_enc is not None else None, 
                depth_enc[:,0] if depth_enc is not None else None
            )
            last_features_1 = self.prev_encoding.fuse_features(
                last_features_1, pose_enc[:,1] if pose_enc is not None else None, 
                depth_enc[:,1] if depth_enc is not None else None
            )
        
        if self.use_rot_film and rot_context is not None:
            # rot_context 应为 [B, 6]，前3维是轴角，后3维是log-variance
            rot_axisangle = rot_context[:, :3]
            rot_log_var = rot_context[:, 3:6]
            gamma, beta = self.rot_film_encoder(rot_axisangle, rot_log_var)
            
            # 调制特征: x' = x * (1 + gamma) + beta
            # gamma 和 beta 的形状为 [B, C]，需要扩展为 [B, C, 1, 1]
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
            last_features_0 = last_features_0 * (1 + gamma) + beta
            last_features_1 = last_features_1 * (1 + gamma) + beta
        last_features = torch.cat([last_features_0, last_features_1], dim=0)
        
        # 深度分支
        depth_map = None
        depth_uncertainty = None
        disp_map = None
        if self.use_depth_branch:
            depth_features = self.relu(
                self.convs[("depth_squeeze")](last_features)
            )
            depth_map, depth_uncertainty, disp_map = self.depth_head(
                depth_features
            )
            depth_map = depth_map.view(
                self.num_frames_to_predict_for, -1, H, W
            ).permute(1, 0, 2, 3)
            depth_uncertainty = depth_uncertainty.view(
                self.num_frames_to_predict_for, -1, H, W
            ).permute(1, 0, 2, 3)
            disp_map = disp_map.view(
                self.num_frames_to_predict_for, -1, H, W
            ).permute(1, 0, 2, 3)
        
        # 位姿分支
        pose_out = self.convs["squeeze"](last_features)
        
        for res_block in self.res_conv:
            pose_out = res_block(pose_out)
        
        # 全局池化和 MLP refinement
        feat = self.avgpool(pose_out).flatten(1)
        feat = self.more_mlps(feat)
        
        # 输出头
        rot_feat = self.fc_rot(feat)
        trans_vec = self.fc_trans(feat)
        
        # 分离旋转和旋转不确定性
        if self.predict_rot_uncertainty:
            rot_vec = rot_feat[..., :self.rot_dim]
            rot_log_var = rot_feat[..., self.rot_dim:]
            # Clamp log-variance 到合理范围
            rot_log_var = torch.clamp(rot_log_var, min=-5.0, max=3.0)
        else:
            rot_vec = rot_feat
            rot_log_var = None
        
        # 重塑
        rotation = rot_vec.view(
            self.num_frames_to_predict_for, -1, 1, self.rot_dim
        ).permute(1, 0, 2, 3)
        
        translation = trans_vec.view(
            self.num_frames_to_predict_for, -1, 1, 3
        ).permute(1, 0, 2, 3)
        
        if rot_log_var is not None:
            rot_uncertainty = rot_log_var.view(
                self.num_frames_to_predict_for, -1, 1, 3
            ).permute(1, 0, 2, 3)
        else:
            rot_uncertainty = None
        
        # 返回：用 rot_uncertainty 替换 depth_uncertainty
        return (
            rotation, translation, depth_map, rot_uncertainty,
            last_features_0, last_features_1, disp_map
        )
