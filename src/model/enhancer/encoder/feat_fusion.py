import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Sequence
import numpy as np


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution.

    将标准卷积分解为 Depthwise Conv + Pointwise Conv，
    大幅减少参数量和计算量。
    参数量: C_in × k^2 + C_in × C_out (vs. C_in × C_out × k^2)
    """

    def __init__(
        self,
        in_channels: int | np.integer,
        out_channels: int | np.integer,
        kernel_size: int | np.integer = 3,
        use_bn: bool = True,
        act: str = "relu"
    ):
        super().__init__()
        padding = kernel_size // 2

        # Depthwise: 每个输入通道独立卷积
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=not use_bn
        )

        # Pointwise: 1x1 卷积融合通道
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=not use_bn
        )

        # Batch normalization
        if use_bn:
            self.bn = nn.BatchNorm2d(out_channels)
        else:
            self.bn = None

        # Activation
        if act == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif act == "silu":
            self.activation = nn.SiLU(inplace=True)
        else:
            self.activation = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        if self.bn is not None:
            x = self.bn(x)
        x = self.activation(x)
        return x


class PyramidUpsampleFusion(nn.Module):
    """
    Fuse multi-scale encoder features in a bottom-up manner via upsampling.

    For each level i (from coarse to fine), we upsample the fused feature of
    level i+1 and concatenate with the encoder feature at level i, then apply a
    3x3 conv (with BN+ReLU) to reduce back to the original channel size of
    level i. This preserves per-level channel sizes, so downstream decoders
    expecting specific channels remain compatible.
    """

    def __init__(self, 
                 name: str = "pyramid_upsample",
                 num_ch_enc: np.ndarray | None = None,
                 use_bn: bool = True,
                 act: str = "relu",
                 levels: List[int] | None = None,
                 input_strides: int | List[int] | None = None,
                 downsample_mode: str = "bilinear",
                 use_depthwise: bool = True,
                 adaptive_weights: bool = True,
                 residual_alpha: float = 0.5):
        """
        优化的金字塔上采样融合模块.

        Args:
            name: 模块名称
            num_ch_enc: 各层编码器通道数
            use_bn: 是否使用 batch normalization
            act: 激活函数类型 ("relu" 或 "silu")
            levels: 选择融合的层级索引
            input_strides: 输入特征的步长
            downsample_mode: 下采样模式
            use_depthwise: 是否使用 depthwise separable conv
            adaptive_weights: 是否使用自适应融合权重
            residual_alpha: 残差连接强度 (0-1)
        """
        super().__init__()
        if num_ch_enc is None:
            raise ValueError(
                "num_ch_enc must be provided for PyramidUpsampleFusion"
            )
        self.num_ch_enc_all = list(num_ch_enc)
        self.downsample_mode = downsample_mode
        self.use_depthwise = use_depthwise
        self.adaptive_weights = adaptive_weights
        self.residual_alpha = float(residual_alpha)

        # Choose which feature levels to fuse (indices into the input feature list)
        n_levels = len(self.num_ch_enc_all)
        if levels is None:
            self.level_indices = list(range(n_levels))
        else:
            self.level_indices = sorted(set(int(i) for i in levels))
            if len(self.level_indices) == 0:
                raise ValueError("levels must contain at least one index")
            if min(self.level_indices) < 0 or max(self.level_indices) >= n_levels:
                raise ValueError(f"levels must be within [0, {n_levels - 1}]")

        # Prepare per-level channels for selected indices
        self.num_ch_enc = [self.num_ch_enc_all[i] for i in self.level_indices]

        # Configure optional input pre-stride (downsample) per selected level
        # Map absolute level index -> stride
        self.input_strides_map = {i: 1 for i in range(n_levels)}
        if input_strides is not None:
            if isinstance(input_strides, int):
                for i in self.level_indices:
                    self.input_strides_map[i] = max(1, input_strides)
            elif isinstance(input_strides, (list, tuple)):
                if len(input_strides) not in (len(self.level_indices), n_levels):
                    raise ValueError(
                        "input_strides must have length equal to selected levels or all levels")
                if len(input_strides) == len(self.level_indices):
                    for i, s in zip(self.level_indices, input_strides):
                        self.input_strides_map[i] = max(1, int(s))
                else:  # provided for all levels
                    for i, s in enumerate(input_strides):
                        self.input_strides_map[i] = max(1, int(s))
            else:
                raise TypeError("input_strides must be int or list/tuple of ints")

        # Convs that merge [C_i (lateral) || up(C_{i+1})] -> C_i
        self.merge_convs = nn.ModuleList()
        # 自适应权重模式下需要通道对齐层
        if self.adaptive_weights:
            self.channel_align = nn.ModuleList()
        # Build convs for adjacent pairs within the selected level path
        # Pairs are (i_k, i_{k+1}) in self.level_indices
        for k in range(len(self.level_indices) - 1):
            i = self.level_indices[k]
            j = self.level_indices[k + 1]
            c_lateral = self.num_ch_enc_all[i]
            c_up = self.num_ch_enc_all[j]
            c_out = c_lateral

            if self.adaptive_weights:
                # 自适应权重: 先对齐通道数，再加权融合
                if c_lateral != c_up:
                    # 用 1x1 conv 对齐 upsampled 通道数到 lateral
                    self.channel_align.append(
                        nn.Conv2d(c_up, c_lateral, kernel_size=1)
                    )
                else:
                    self.channel_align.append(nn.Identity())
                c_in = c_lateral
            else:
                # 传统concat模式: 输入通道数为两层通道数之和
                c_in = c_lateral + c_up

            if self.use_depthwise:
                # 使用轻量级 depthwise separable conv
                self.merge_convs.append(
                    DepthwiseSeparableConv(
                        c_in, c_out,
                        kernel_size=3,
                        use_bn=use_bn,
                        act=act
                    )
                )
            else:
                # 使用标准 3x3 conv (向后兼容)
                layers: List[nn.Module] = [
                    nn.Conv2d(
                        c_in, c_out,
                        kernel_size=3,
                        padding=1,
                        bias=not use_bn
                    )
                ]
                if use_bn:
                    layers.append(nn.BatchNorm2d(c_out))
                if act == "relu":
                    layers.append(nn.ReLU(inplace=True))
                else:
                    layers.append(nn.SiLU(inplace=True))
                self.merge_convs.append(nn.Sequential(*layers))

        # 自适应融合权重: 为每层学习 [w_lateral, w_upsampled]
        if self.adaptive_weights:
            self.fusion_weights = nn.ParameterList([
                nn.Parameter(torch.ones(2))
                for _ in range(len(self.level_indices) - 1)
            ])
        else:
            self.fusion_weights = None

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        # features: [C1, C2, ..., Cn] with decreasing resolution
        if len(features) != len(self.num_ch_enc_all):
            raise ValueError(f"Expected {len(self.num_ch_enc_all)} features, got {len(features)}")

        # Optionally pre-downsample inputs per level
        def _downsample(feat: torch.Tensor, stride: int) -> torch.Tensor:
            if stride == 1:
                return feat
            if self.downsample_mode == "avgpool":
                return F.avg_pool2d(feat, kernel_size=stride, stride=stride, ceil_mode=False)
            # default: interpolate
            h, w = feat.shape[-2:]
            new_h = max(1, h // stride)
            new_w = max(1, w // stride)
            return F.interpolate(feat, size=(new_h, new_w), mode="bilinear", align_corners=False)

        features_proc: list[torch.Tensor] = []
        for i, f in enumerate(features):
            s = self.input_strides_map.get(i, 1)
            features_proc.append(_downsample(f, s))

        # If only one level selected, just pass-through with optional stride
        if len(self.level_indices) == 1:
            out = list(features_proc)
            return out

        # Bottom-up fusion along the selected path
        fused_map: dict[int, torch.Tensor] = {}
        # start from the coarsest selected level
        last_idx = self.level_indices[-1]
        fused_map[last_idx] = features_proc[last_idx]

        # iterate from coarse->fine pairs to compute fine outputs
        for k in range(len(self.level_indices) - 2, -1, -1):
            i = self.level_indices[k]
            j = self.level_indices[k + 1]
            lateral_feat = features_proc[i]
            upsampled_feat = F.interpolate(
                fused_map[j],
                size=lateral_feat.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            if self.adaptive_weights:
                # 对齐通道数
                upsampled_feat = self.channel_align[k](upsampled_feat)
                # 自适应权重融合: w_lat * lateral + w_up * upsampled
                w = torch.sigmoid(self.fusion_weights[k])
                w = w / (w.sum() + 1e-8)  # 归一化为和为1
                weighted = (
                    w[0] * lateral_feat +
                    w[1] * upsampled_feat
                )
                fused = self.merge_convs[k](weighted)
            else:
                # 传统 concat 融合
                concat = torch.cat([lateral_feat, upsampled_feat], dim=1)
                fused = self.merge_convs[k](concat)

            # 增强残差连接: 保留原始 lateral 特征
            if self.residual_alpha > 0:
                fused = fused + self.residual_alpha * lateral_feat

            fused_map[i] = fused

        # Assemble outputs preserving original list length; pass-through unselected
        out: list[torch.Tensor] = list(features_proc)
        for idx in self.level_indices:
            out[idx] = fused_map.get(idx, features_proc[idx])
        return out


FEAT_FUSION = {
    "pyramid_upsample": PyramidUpsampleFusion,
}



class ViewFusion(nn.Module):
    """
    Fuse features across views at each selected level while preserving per-view outputs.
    - mode = "conv3d": apply Conv3d over [C, V, H, W] (treat view as depth) and return fused [B*V, C, H, W]
    - mode = "cross_attn": per-pixel Multi-Head Self-Attention across view tokens (length = V)
    """
    def __init__(
        self,
        name: str = "view_fusion",
        num_ch_enc: np.ndarray | None = None,
        *,
        mode: str = "conv3d",
        num_views: int = 2,
        levels: List[int] | None = None,
        attn_heads: int = 4,
        attn_dropout: float = 0.0,
        conv3d_blocks: int = 1,
    ):
        super().__init__()
        if num_ch_enc is None:
            raise ValueError("num_ch_enc must be provided for ViewFusion")
        self.num_ch_enc_all = list(num_ch_enc)
        self.mode = str(mode).lower()
        if self.mode not in ("conv3d", "cross_attn"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.num_views = int(num_views)
        if self.num_views <= 0:
            raise ValueError("num_views must be positive")
        # Select levels
        n_levels = len(self.num_ch_enc_all)
        if levels is None:
            self.level_indices = list(range(n_levels))
        else:
            self.level_indices = sorted(set(int(i) for i in levels))
            if len(self.level_indices) == 0:
                raise ValueError("levels must contain at least one index")
            if min(self.level_indices) < 0 or max(self.level_indices) >= n_levels:
                raise ValueError(f"levels must be within [0, {n_levels - 1}]")
        # Build per-level fusers
        if self.mode == "conv3d":
            self.fusers = nn.ModuleDict()
            for i in self.level_indices:
                c = int(self.num_ch_enc_all[i])
                k_v = 3 if self.num_views >= 3 else self.num_views  # keep valid kernel along view
                pad_v = 1 if k_v == 3 else 0
                layers: List[nn.Module] = []
                in_c = c
                for _ in range(max(1, int(conv3d_blocks))):
                    layers.append(nn.Conv3d(in_c, c, kernel_size=(k_v, 3, 3), padding=(pad_v, 1, 1), bias=True))
                    layers.append(nn.ReLU(inplace=True))
                    in_c = c
                self.fusers[str(i)] = nn.Sequential(*layers)
        else:
            # cross_attn
            self.attn = nn.ModuleDict()
            self.ffn = nn.ModuleDict()  # optional 1x1 conv as feed-forward
            for i in self.level_indices:
                c = int(self.num_ch_enc_all[i])
                # choose heads as a divisor of c, capped by attn_heads
                heads = 1
                for h in range(min(attn_heads, c), 0, -1):
                    if c % h == 0:
                        heads = h
                        break
                self.attn[str(i)] = nn.MultiheadAttention(embed_dim=c, num_heads=heads, dropout=attn_dropout, batch_first=True)
                self.ffn[str(i)] = nn.Conv2d(c, c, kernel_size=1, bias=True)

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if not isinstance(features, (list, tuple)):
            raise TypeError("features must be a list/tuple of tensors")
        out: list[torch.Tensor] = list(features)
        for i in self.level_indices:
            x = features[i]
            if x.dim() != 4:
                raise ValueError(f"Expected feature at level {i} to be 4D (B*V,C,H,W), got {tuple(x.shape)}")
            bv, c, h, w = x.shape
            if bv % self.num_views != 0:
                raise ValueError(f"Feature batch ({bv}) is not divisible by num_views ({self.num_views}) at level {i}")
            b = bv // self.num_views
            x_v = x.view(b, self.num_views, c, h, w)
            if self.mode == "conv3d":
                # [B,C,V,H,W] -> conv3d -> [B,C,V,H,W]
                x3 = x_v.permute(0, 2, 1, 3, 4).contiguous()
                y3 = self.fusers[str(i)](x3)
                y = y3.permute(0, 2, 1, 3, 4).contiguous().view(bv, c, h, w)
            else:
                # cross attention over views per-pixel
                # [B,V,C,H,W] -> [B,H,W,V,C] -> [B*H*W, V, C]
                x_hwvc = x_v.permute(0, 3, 4, 1, 2).contiguous().view(b * h * w, self.num_views, c)
                attn_mod = self.attn[str(i)]
                y_hwvc, _ = attn_mod(x_hwvc, x_hwvc, x_hwvc, need_weights=False)
                # residual + simple ffn (1x1 conv per view)
                y_hwvc = y_hwvc + x_hwvc
                y_bvhc = y_hwvc.view(b, h, w, self.num_views, c).permute(0, 3, 4, 1, 2).contiguous()  # [B,V,C,H,W]
                # Apply 1x1 conv per-view
                y_ffn = self.ffn[str(i)](y_bvhc.reshape(b * self.num_views, c, h, w))
                y = y_ffn.view(bv, c, h, w)
            out[i] = y
        return out


FEAT_FUSION.update({
    "view_fusion": ViewFusion,
})

