"""
统一View Fusion模块

支持通过字典列表配置自由组合各种view fusion blocks:
- 注意力机制: cross (MutualCrossPSABlock), self (PSABlock)
- 3D卷积块: enhanced_bottleneck, robust_geometric_block

用法:
    fusion = UnifiedViewFusion(
        channels=256,
        block_configs=[
            {'type': 'cross', 'num_heads': 8},
            {'type': 'enhanced_bottleneck'},
            {'type': 'self', 'use_cpe': True},
        ],
        global_defaults={'attn_ratio': 0.5}
    )
    y_a, y_b = fusion(x_a, x_b)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple
import torch
from torch import nn

from src.model.enhancer.encoder.attn.C2PSA import (
    MutualCrossPSABlock,
    PSABlock
)
from src.model.enhancer.utils.model import (
    EnhancedBottleNeck,
    RobustGeometricBlock
)


# ============================================================================
# 基础设施: 抽象类和类型默认参数
# ============================================================================

class ViewFusionBlock(nn.Module, ABC):
    """所有view fusion blocks的基类
    
    统一接口：输入和输出都是 (x_a, x_b) tuple格式
    """
    
    @abstractmethod
    def forward(
        self, x_a: torch.Tensor, x_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x_a: [B, C, H, W] 第一个view
            x_b: [B, C, H, W] 第二个view
        
        Returns:
            y_a: [B, C, H, W] 增强后的第一个view
            y_b: [B, C, H, W] 增强后的第二个view
        """
        pass


# 类型默认参数字典
TYPE_DEFAULTS = {
    'cross': {
        'num_heads': 8,
        'attn_ratio': 0.5,
        'shortcut': True,
        'use_attn_pos_enc': False,
        'attn_pos_enc_mode': 'weighted',
        'use_cpe_qk': False,
        'cpe_kernel_size': 7,
        'use_match_mask': False,
        'mask_mode': 'min',
        'mask_scale': 4.0,
        'use_sigmoid': True,
    },
    'self': {
        'num_heads': 8,
        'attn_ratio': 0.5,
        'shortcut': True,
        'use_cpe': False,
        'cpe_kernel_size': 7,
    },
    'enhanced_bottleneck': {
        'bottleneck_ratio': 4,
        'cross_view_strength': 'medium',
        'view_branch': True,
        'spatial_dilation': 1,
        'norm_type': 'groupnorm',
    },
    'robust_geometric_block': {
        'bottleneck_ratio': 4,
        'cross_view_strength': 'medium',
        'view_branch': True,
        'spatial_dilation': 1,
        'norm_type': 'groupnorm',
    }
}


# ============================================================================
# Wrapper层: 统一不同block的接口
# ============================================================================

class MutualCrossWrapper(ViewFusionBlock):
    """MutualCrossPSABlock的包装器
    
    MutualCrossPSABlock已经是双向输出,直接包装即可
    """
    
    def __init__(self, channels: int, **kwargs):
        super().__init__()
        # 过滤掉不需要的参数
        valid_params = {
            k: v for k, v in kwargs.items()
            if k in ['num_heads', 'attn_ratio', 'shortcut',
                     'use_attn_pos_enc', 'attn_pos_enc_mode',
                     'use_cpe_qk', 'cpe_kernel_size',
                     'use_match_mask', 'mask_mode', 
                     'mask_scale', 'use_sigmoid', 'block_idx']
        }
        # 移除block_idx（不需要传入MutualCrossPSABlock）
        valid_params.pop('block_idx', None)
        
        self.block = MutualCrossPSABlock(c=channels, **valid_params)
    
    def forward(
        self, x_a: torch.Tensor, x_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.block(x_a, x_b)


class SelfWrapper(ViewFusionBlock):
    """PSABlock的包装器
    
    对两个view分别独立应用self-attention
    """
    
    def __init__(self, channels: int, **kwargs):
        super().__init__()
        # 过滤参数
        valid_params = {
            k: v for k, v in kwargs.items()
            if k in ['num_heads', 'attn_ratio', 'shortcut',
                     'use_cpe', 'cpe_kernel_size', 'block_idx']
        }
        valid_params.pop('block_idx', None)
        
        # 两个独立的PSABlock（可以共享参数）
        self.block_a = PSABlock(c=channels, **valid_params)
        self.block_b = PSABlock(c=channels, **valid_params)
    
    def forward(
        self, x_a: torch.Tensor, x_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_a = self.block_a(x_a)
        y_b = self.block_b(x_b)
        return y_a, y_b


class Conv3DWrapper(ViewFusionBlock):
    """3D卷积块的包装器
    
    处理格式转换: (x_a, x_b) -> [B,C,V,H,W] -> block -> (y_a, y_b)
    """
    
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block
    
    def forward(
        self, x_a: torch.Tensor, x_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Stack: (x_a, x_b) -> [B,C,2,H,W]
        x_stacked = torch.stack([x_a, x_b], dim=2)
        
        # 3D Conv处理
        y_stacked = self.block(x_stacked)
        
        # Split: [B,C,2,H,W] -> (y_a, y_b)
        y_a = y_stacked[:, :, 0, :, :]
        y_b = y_stacked[:, :, 1, :, :]
        
        return y_a, y_b


# ============================================================================
# 参数解析
# ============================================================================

def resolve_block_params(
    block_config: dict,
    block_idx: int,
    global_defaults: dict,
    type_defaults: dict
) -> dict:
    """
    解析单个block的完整参数
    
    参数优先级：block_config > global_defaults > type_defaults
    
    Args:
        block_config: Block特定配置字典
        block_idx: Block在序列中的索引
        global_defaults: 全局默认参数
        type_defaults: 类型默认参数字典
    
    Returns:
        完整的参数字典
    """
    block_type = block_config['type']
    
    # 1. 从类型默认开始
    params = type_defaults.get(block_type, {}).copy()
    
    # 2. 覆盖全局默认（只覆盖类型默认中存在的参数）
    for key, value in global_defaults.items():
        if key in params:
            params[key] = value
    
    # 3. 覆盖block特定配置
    params.update({k: v for k, v in block_config.items() if k != 'type'})
    
    # 4. 特殊处理：block_idx依赖的参数
    params['block_idx'] = block_idx
    
    return params


# ============================================================================
# Block工厂
# ============================================================================

def create_block(
    block_type: str,
    channels: int,
    num_views: int,
    params: dict
) -> ViewFusionBlock:
    """
    根据类型和参数创建block（返回已封装的wrapper）
    
    Args:
        block_type: Block类型字符串
        channels: 特征通道数
        num_views: 视图数量（固定为2）
        params: 解析后的完整参数字典
    
    Returns:
        封装好的ViewFusionBlock实例
    """
    if block_type == 'cross':
        return MutualCrossWrapper(channels, **params)
    
    elif block_type == 'self':
        return SelfWrapper(channels, **params)
    
    elif block_type == 'enhanced_bottleneck':
        mid_channels = channels // params['bottleneck_ratio']
        # 过滤参数
        valid_params = {
            k: v for k, v in params.items()
            if k in ['block_idx', 'cross_view_strength', 
                     'view_branch', 'spatial_dilation', 'norm_type']
        }
        block = EnhancedBottleNeck(
            channels=channels,
            mid_channels=mid_channels,
            num_views=num_views,
            **valid_params
        )
        return Conv3DWrapper(block)
    
    elif block_type == 'robust_geometric_block':
        mid_channels = channels // params['bottleneck_ratio']
        # 过滤参数
        valid_params = {
            k: v for k, v in params.items()
            if k in ['block_idx', 'cross_view_strength', 
                     'view_branch', 'spatial_dilation', 'norm_type']
        }
        block = RobustGeometricBlock(
            channels=channels,
            mid_channels=mid_channels,
            num_views=num_views,
            **valid_params
        )
        return Conv3DWrapper(block)
    
    else:
        raise ValueError(f"Unknown block type: {block_type}")


# ============================================================================
# 统一View Fusion主模块
# ============================================================================

class UnifiedViewFusion(nn.Module):
    """
    统一的View Fusion模块
    
    通过字典列表配置自由组合各种view fusion blocks。
    
    支持的block类型:
    - 'cross': MutualCrossPSABlock (对称互注意力)
    - 'self': PSABlock (自注意力，双路独立)
    - 'enhanced_bottleneck': EnhancedBottleNeck (增强瓶颈3D卷积)
    - 'robust_geometric_block': RobustGeometricBlock (鲁棒几何3D卷积)
    
    Args:
        channels: 特征通道数
        block_configs: Block配置列表，每个元素是包含'type'键的字典
        num_views: 视图数量（默认2，当前仅支持2）
        global_defaults: 全局默认参数字典
    
    Example:
        >>> fusion = UnifiedViewFusion(
        ...     channels=256,
        ...     block_configs=[
        ...         {'type': 'cross', 'num_heads': 8},
        ...         {'type': 'enhanced_bottleneck'},
        ...         {'type': 'self', 'use_cpe': True},
        ...     ],
        ...     global_defaults={'attn_ratio': 0.5}
        ... )
        >>> x_a = torch.randn(2, 256, 32, 32)
        >>> x_b = torch.randn(2, 256, 32, 32)
        >>> y_a, y_b = fusion(x_a, x_b)
    """
    
    def __init__(
        self,
        channels: int,
        block_configs: List[dict],
        num_views: int = 2,
        global_defaults: dict | None = None,
        **kwargs
    ):
        super().__init__()
        self.channels = channels
        self.num_views = num_views
        
        if num_views != 2:
            raise ValueError(
                f"Currently only support num_views=2, got {num_views}"
            )
        
        # 设置全局默认参数
        self.global_defaults = global_defaults or {}
        
        # 构建blocks
        self.blocks = nn.ModuleList()
        for idx, block_config in enumerate(block_configs):
            if 'type' not in block_config:
                raise ValueError(
                    f"Block config at index {idx} missing 'type' key"
                )
            
            # 解析参数
            params = resolve_block_params(
                block_config,
                idx,
                self.global_defaults,
                TYPE_DEFAULTS
            )
            
            # 创建block
            block = create_block(
                block_config['type'],
                channels,
                num_views,
                params
            )
            self.blocks.append(block)
    
    def forward(
        self, x_a: torch.Tensor, x_b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x_a: [B, C, H, W] 第一个view的特征
            x_b: [B, C, H, W] 第二个view的特征
        
        Returns:
            y_a: [B, C, H, W] 融合后的第一个view特征
            y_b: [B, C, H, W] 融合后的第二个view特征
        """
        for block in self.blocks:
            x_a, x_b = block(x_a, x_b)
        return x_a, x_b

