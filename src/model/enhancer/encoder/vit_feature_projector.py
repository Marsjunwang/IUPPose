"""
ViT 特征投影模块
将 ViT encoder 的序列特征投影并融合到 CNN 特征金字塔

主要功能：
- 将 ViT 序列特征 reshape 为空间特征图
- 多尺度投影到不同 CNN 层（layer3, layer4）
- 通过 concat 方式融合 ViT 和 CNN 特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VitFeatureProjector(nn.Module):
    """
    ViT 特征投影器
    
    将 ViT 的全局特征投影到多个 CNN 特征层级，通过 concat 融合
    """
    
    def __init__(
        self,
        vit_embed_dim: int = 1024,
        target_channels: list[int] = None,
        patch_size: int = 16,
        target_strides: list[int] = None,
        fusion_layers: list[int] = None,
        image_size_ratio: float = 2.0,
    ):
        """
        Args:
            vit_embed_dim: ViT 特征维度
            target_channels: 目标通道数列表，如 [256, 512]
            patch_size: ViT patch size
            target_strides: 目标 stride 列表，如 [16, 32]
            fusion_layers: 要融合的层索引，如 [3, 4]
            image_size_ratio: ResNet 输入相对 ViT 输入的尺寸比例
        """
        super(VitFeatureProjector, self).__init__()
        
        if target_channels is None:
            target_channels = [256, 512]
        if target_strides is None:
            target_strides = [16, 32]
        if fusion_layers is None:
            fusion_layers = [3, 4]
        
        assert len(target_channels) == len(target_strides)
        assert len(target_channels) == len(fusion_layers)
        
        self.vit_embed_dim = vit_embed_dim
        self.target_channels = target_channels
        self.patch_size = patch_size
        self.target_strides = target_strides
        self.fusion_layers = fusion_layers
        self.image_size_ratio = image_size_ratio
        
        # 为每个目标层创建投影模块
        self.projectors = nn.ModuleDict()
        for i, (ch, stride, layer_idx) in enumerate(
            zip(target_channels, target_strides, fusion_layers)
        ):
            self.projectors[str(layer_idx)] = self._make_projector(
                vit_embed_dim, ch, patch_size, stride, image_size_ratio
            )
    
    def _make_projector(
        self, 
        in_channels: int, 
        out_channels: int, 
        patch_size: int, 
        target_stride: int,
        image_size_ratio: float = 2.0
    ) -> nn.Module:
        """
        创建投影模块
        
        计算公式：
        scale_factor = (ResNet特征图尺寸) / (ViT特征图尺寸)
                     = (ResNet输入 / target_stride) / (ViT输入 / patch_size)
                     = image_size_ratio * (patch_size / target_stride)
        
        Args:
            in_channels: 输入通道数（ViT embed dim）
            out_channels: 输出通道数（目标 CNN 层通道数）
            patch_size: ViT patch size
            target_stride: 目标特征图的 stride
            image_size_ratio: ResNet 输入相对 ViT 输入的尺寸比例
        
        Returns:
            投影模块（Sequential）
        """
        # 计算尺度因子
        scale_factor = image_size_ratio * patch_size / target_stride
        
        layers = []
        
        # 1. 通道调整：1x1 卷积
        layers.append(
            nn.Conv2d(
                in_channels, 
                out_channels, 
                kernel_size=1, 
                bias=False
            )
        )
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # 2. 空间调整
        if scale_factor > 1.0:
            # 上采样：使用双线性插值
            upsample_factor = int(round(scale_factor))
            layers.append(
                nn.Upsample(
                    scale_factor=upsample_factor,
                    mode='bilinear',
                    align_corners=False
                )
            )
        elif scale_factor < 1.0:
            # 下采样：使用平均池化
            downsample_factor = int(round(1.0 / scale_factor))
            layers.append(
                nn.AvgPool2d(
                    kernel_size=downsample_factor,
                    stride=downsample_factor
                )
            )
        # else: scale_factor == 1.0，无需调整
        
        # 3. 额外的卷积层增强特征
        layers.append(
            nn.Conv2d(
                out_channels, 
                out_channels, 
                kernel_size=3, 
                padding=1, 
                bias=False
            )
        )
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        return nn.Sequential(*layers)
    
    def reshape_vit_features(
        self, 
        vit_features: torch.Tensor, 
        true_shapes: torch.Tensor
    ) -> torch.Tensor:
        """
        将 ViT 序列特征 reshape 为空间特征图
        
        Args:
            vit_features: [B, N, C] ViT 特征
            true_shapes: [B, 2] 真实图像尺寸 (H, W)
        
        Returns:
            spatial_features: [B, C, H_feat, W_feat] 空间特征
        """
        B, N, C = vit_features.shape
        
        # 计算特征图尺寸
        # 假设 true_shapes 是原始图像尺寸
        H_img = true_shapes[0, 0].item()
        W_img = true_shapes[0, 1].item()
        H_feat = H_img // self.patch_size
        W_feat = W_img // self.patch_size
        
        # Reshape: [B, N, C] -> [B, C, H_feat, W_feat]
        spatial_features = vit_features.permute(0, 2, 1).reshape(
            B, C, H_feat, W_feat
        )
        
        return spatial_features
    
    def fuse_features(
        self,
        cnn_features: list[torch.Tensor],
        vit_features: torch.Tensor,
        true_shapes: torch.Tensor
    ) -> list[torch.Tensor]:
        """
        融合 CNN 特征和 ViT 特征
        
        Args:
            cnn_features: CNN 特征金字塔列表
            vit_features: [B, N, C] ViT 特征
            true_shapes: [B, 2] 真实图像尺寸
        
        Returns:
            fused_features: 融合后的特征列表
        """
        # Reshape ViT 特征为空间特征
        vit_spatial = self.reshape_vit_features(
            vit_features, true_shapes
        )
        
        # 复制 CNN 特征列表（避免修改原列表）
        fused_features = list(cnn_features)
        
        # 对每个融合层进行处理
        for layer_idx in self.fusion_layers:
            # 获取对应的投影器
            projector = self.projectors[str(layer_idx)]
            
            # 投影 ViT 特征
            vit_projected = projector(vit_spatial)
            
            # 获取 CNN 特征
            cnn_feat = cnn_features[layer_idx]
            
            # 处理维度：如果 cnn_feat 是 4D [B*V, C, H, W]
            # 需要和 vit_projected 对齐
            if vit_projected.shape[-2:] != cnn_feat.shape[-2:]:
                # 插值对齐空间尺寸
                vit_projected = F.interpolate(
                    vit_projected,
                    size=cnn_feat.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
            
            # Concat 融合
            fused_feat = torch.cat([cnn_feat, vit_projected], dim=1)
            fused_features[layer_idx] = fused_feat
        
        return fused_features

