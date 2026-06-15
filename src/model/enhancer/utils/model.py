import torch
import torch.nn as nn
from typing import Tuple
import torch.nn.functional as F
from einops import rearrange

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p
    
def MLP(channels: list, do_bn=True, do_leaky=False, last_layer=True):
    """ Multi-layer perceptron """
    n = len(channels)
    layers = []
    for i in range(1, n):
        layers.append(
            nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n-1 if last_layer else n):
            if do_bn:
                layers.append(nn.BatchNorm1d(channels[i]))
            if do_leaky:
                layers.append(nn.LeakyReLU())
            else:
                layers.append(nn.ReLU())
    return nn.Sequential(*layers)

class ConfidenceMLP(nn.Module):
    def __init__(self, feature_dim, in_dim, out_dim=1):
        super().__init__()
        self.feature_dim = feature_dim
        self.layers_f = MLP([feature_dim * 2, feature_dim * 2, feature_dim], last_layer=False)
        self.layers_c = MLP([in_dim, feature_dim, feature_dim], last_layer=False)
        self.layers = MLP([feature_dim, out_dim])
        
        nn.init.constant_(self.layers[-1].bias, 0.0)

    def forward(self, desc):
        inputs = torch.cat(desc[:-1], dim=-2)
        out_f = self.layers_f(inputs)
        out_c = self.layers_c(desc[-1])
        return torch.sigmoid(self.layers(out_f + out_c))
    
class ECA(nn.Module):
    def __init__(self, k_size: int = 3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gap(x)              # [N,C,1,1]
        y = y.squeeze(-1).transpose(1, 2)  # [N,1,C]
        y = self.conv1d(y)
        y = self.sigmoid(y)
        y = y.transpose(1, 2).unsqueeze(-1)  # [N,C,1,1]
        return x * y

class ECAFusionReduce(nn.Module):
    def __init__(self, channels: int, k_size: int = 5):
        super().__init__()
        self.eca = ECA(k_size=k_size)
        self.reduce = nn.Conv2d(2 * channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x1, x2], dim=1)
        x = self.eca(x)
        x = self.reduce(x)
        return self.bn(x)

class Conv(nn.Module):
    """
    Standard convolution module with batch normalization and activation.

    Attributes:
        conv (nn.Conv2d): Convolutional layer.
        bn (nn.BatchNorm2d): Batch normalization layer.
        act (nn.Module): Activation function layer.
        default_act (nn.Module): Default activation function (SiLU).
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """
        Initialize Conv layer with given parameters.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
            d (int): Dilation.
            act (bool | nn.Module): Activation function.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """
        Apply convolution, batch normalization and activation to input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """
        Apply convolution and activation without batch normalization.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return self.act(self.conv(x))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initialize the SPPF layer with given input/output channels and kernel size.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.

        Notes:
            This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Apply sequential pooling operations to input and return concatenated feature maps."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))
    
# class EnhancedBottleNeck(nn.Module):
#     """单个增强瓶颈块：Parallel view branch + V-safe + 自定义 forward"""
    
#     def __init__(self, channels: int, mid_channels: int, num_views: int, 
#                  block_idx: int, cross_view_strength: str, view_branch: bool,
#                  spatial_dilation: int):
#         super().__init__()
#         C, mid_C = channels, mid_channels
#         V = num_views
#         mix_start = {'low': 3, 'medium': 1, 'strong': 0}
#         kernel_v = 3 if block_idx >= mix_start[cross_view_strength] else 1
#         pad_v = kernel_v // 2
#         dil_v = 1
        
#         vb_kernel = 3 if block_idx >= mix_start[cross_view_strength] else 1
#         vb_pad = vb_kernel // 2
        
#         self.reduce = nn.Sequential(
#             nn.Conv3d(C, mid_C, 1, bias=False),
#             nn.BatchNorm3d(mid_C),
#             nn.SiLU(inplace=False)
#         )
        
#         spatial_padding = spatial_dilation 
#         self.main_dw = nn.Sequential(
#             nn.Conv3d(mid_C, mid_C, kernel_size=(kernel_v, 3, 3),
#                       padding=(pad_v, spatial_padding, spatial_padding),
#                       dilation=(dil_v, spatial_dilation, spatial_dilation),
#                       groups=mid_C, bias=False),
#             nn.BatchNorm3d(mid_C),
#             nn.SiLU(inplace=False)
#         )
        
#         # Parallel view branch (from reduce, cross-V only)
#         self.view_branch = view_branch and V >= 2
#         branch_out_ch = mid_C // 4
#         if self.view_branch:
#             self.view_dw = nn.Sequential(
#                 nn.Conv3d(mid_C, branch_out_ch, kernel_size=(vb_kernel, 1, 1),
#                           padding=(vb_pad, 0, 0), groups=branch_out_ch, bias=False),
#                 nn.BatchNorm3d(branch_out_ch),
#                 nn.SiLU(inplace=False)
#             )
        
#         # Expand: dynamic ch
#         expand_in_ch = mid_C + branch_out_ch if self.view_branch else mid_C
#         self.expand = nn.Sequential(
#             nn.Conv3d(expand_in_ch, C, 1, bias=True),
#             nn.BatchNorm3d(C)
#         )
    
#     def forward(self, x):
#         x_red = self.reduce(x)
#         main = self.main_dw(x_red)
        
#         if self.view_branch:
#             viewb = self.view_dw(x_red)  # parallel from reduce!
#             x = torch.cat([main, viewb], dim=1)  # [B, mid_C + mid//4, V, H, W]
#         else:
#             x = main
        
#         x = self.expand(x)
#         return x

class EnhancedBottleNeck(nn.Module):
    """单个增强瓶颈块：Parallel view branch + V-safe + 自定义 forward"""
    
    def __init__(self, channels: int, mid_channels: int, num_views: int, 
                 block_idx: int, cross_view_strength: str, view_branch: bool,
                 spatial_dilation: int, norm_type='groupnorm'):
        super().__init__()
        C, mid_C = channels, mid_channels
        V = num_views
        mix_start = {'low': 3, 'medium': 1, 'strong': 0}
        kernel_v = 3 if block_idx >= mix_start[cross_view_strength] else 1
        pad_v = kernel_v // 2
        dil_v = 1
        
        vb_kernel = 3 if block_idx >= mix_start[cross_view_strength] else 1
        vb_pad = vb_kernel // 2
        
        self.reduce = nn.Sequential(
            nn.Conv3d(C, mid_C, 1, bias=False),
            get_norm(mid_C, norm_type),
            nn.SiLU(inplace=True)
        )
        
        spatial_padding = spatial_dilation 
        self.main_dw = nn.Sequential(
            nn.Conv3d(mid_C, mid_C, kernel_size=(kernel_v, 3, 3),
                      padding=(pad_v, spatial_padding, spatial_padding),
                      dilation=(dil_v, spatial_dilation, spatial_dilation),
                      groups=mid_C, bias=False),
            get_norm(mid_C, norm_type),
            nn.SiLU(inplace=True)
        )
        
        # Parallel view branch (from reduce, cross-V only)
        self.view_branch = view_branch and V >= 2
        branch_out_ch = mid_C // 4
        if self.view_branch:
            self.view_dw = nn.Sequential(
                nn.Conv3d(mid_C, branch_out_ch, kernel_size=(vb_kernel, 1, 1),
                          padding=(vb_pad, 0, 0), groups=branch_out_ch, bias=False),
                get_norm(branch_out_ch, norm_type),
                nn.SiLU(inplace=True)
            )
        
        # Expand: dynamic ch
        expand_in_ch = mid_C + branch_out_ch if self.view_branch else mid_C
        self.expand = nn.Sequential(
            nn.Conv3d(expand_in_ch, C, 1, bias=True),
            get_norm(C, norm_type),
        )
    
    def forward(self, x):
        identity = x
        x_red = self.reduce(x)
        main = self.main_dw(x_red)
        
        if self.view_branch:
            viewb = self.view_dw(x_red)  # parallel from reduce!
            out = torch.cat([main, viewb], dim=1)  # [B, mid_C + mid//4, V, H, W]
        else:
            out = main

        out = self.expand(out)
        out = out + identity
        return out


class RobustGeometricBlock(nn.Module):
    """
    修改后的几何感知块：
    1. 移除 Depthwise (groups=1)，恢复通道间密集交互。
    2. 移除 Dilation，防止回归抖动。
    3. 保持残差结构和视图融合逻辑。
    """
    
    def __init__(self, channels: int, mid_channels: int, num_views: int, 
                 block_idx: int, cross_view_strength: str, view_branch: bool,
                 spatial_dilation: int, norm_type='groupnorm'): # 即使传入 dilation 也不使用
        super().__init__()
        C, mid_C = channels, mid_channels
        V = num_views
        
        groups = 1
        
        # 动态调整时间(View)维度的 Kernel
        mix_start = {'low': 3, 'medium': 1, 'strong': 0}
        kernel_v = 3 if block_idx >= mix_start[cross_view_strength] else 1
        pad_v = kernel_v // 2
        
        # 1. Reduce (如果 ratio=1，这一层主要是为了增加非线性)
        self.reduce = nn.Sequential(
            nn.Conv3d(C, 
                      mid_C, (3, 1, 1), 
                      padding=(1, 0, 0), 
                      groups=groups,
                      bias=False),
            get_norm(mid_C, norm_type),
            nn.SiLU(inplace=True) # 可以用 inplace 省显存
        )
        
        # 2. Main 3D Conv (核心修改：groups=1, dilation=1)
        self.main_conv = nn.Sequential(
            nn.Conv3d(mid_C, mid_C, kernel_size=(kernel_v, 3, 3),
                      padding=(pad_v, 1, 1), # 固定 padding=1
                      dilation=(1, 1, 1),    # 强制 dilation=1
                      groups=groups,         # 关键修改：Dense Conv
                      bias=False),
            get_norm(mid_C, norm_type),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid_C, mid_C, (1, 1, 1), bias=False),
            get_norm(mid_C, norm_type),
            nn.SiLU(inplace=True)
        )

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d((1, 1, 1)),  # 全局池化
            nn.Conv3d(mid_C, mid_C // 16, (1, 1, 1), bias=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid_C // 16, mid_C, (1, 1, 1), bias=True),
            nn.Sigmoid()
        )
        
        # 3. View Branch (可选)
        self.view_branch = view_branch and V >= 2
        branch_out_ch = mid_C // 4
        if self.view_branch:
            self.view_fusion = nn.Sequential(
                nn.Conv3d(mid_C, branch_out_ch, (kernel_v, 1, 1),
                          padding=(pad_v, 0, 0), groups=groups, bias=False),
                get_norm(branch_out_ch, norm_type),
                nn.SiLU(inplace=True)
            )

            # 视图级注意力
            self.view_att = nn.Sequential(
                nn.AdaptiveAvgPool3d((num_views, 1, 1)),  # [B, C, V, 1, 1]
                nn.Flatten(start_dim=1),  # [B, C*V]
                nn.Linear(branch_out_ch * num_views, num_views),
                nn.Softmax(dim=1)
            )
        
        # 4. Expand
        expand_in_ch = mid_C + branch_out_ch if self.view_branch else mid_C
        self.expand = nn.Sequential(
            nn.Conv3d(expand_in_ch, C, (3, 1, 1), padding=(1, 0, 0), bias=True),
            get_norm(C, norm_type),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        
        B, C, V, H, W = x.shape
        identity = x
        
        x = self.reduce(x)
        
        # 主干处理
        main = self.main_conv(x)
        
        # SE注意力（通道门控）
        se_weight = self.se(main)
        main = main * se_weight
        
        if self.view_branch:
            # 视图融合
            view_feat = self.view_fusion(x)  # [B, branch_out_ch, V, H, W]
            
            # 视图级注意力
            view_att_logits = self.view_att(view_feat)  # [B, V]
            view_weight = view_att_logits.view(B, 1, V, 1, 1)
            view_feat = view_feat * view_weight
            
            x = torch.cat([main, view_feat], dim=1)
        else:
            x = main
        
        out = self.expand(x)
        out = out + identity
        
        return out

    
# class EfficientConv3DViewFusion(nn.Module):
#     """完整优化版：高效 3D 视图融合模块（性能优先，跨视图增强）
    
#     设计：
#     - 渐进跨视图：kernel_v=1→3，dil_v=1→2
#     - 瓶颈 dw 3D + 可选视图分支 (parallel cross-V dw)
#     - 块内/全残差 + refine (3x3x3 dw-ish)
#     - 加强 att：3D squeeze + MLP + Sigmoid
#     - FLOPs ~1.0-1.5G (C=256,V=3,H=W=32)，性能优于原 conv3d
    
#     用法：
#         fuse = EfficientConv3DViewFusion(channels=256, num_views=3)
#         fused, alpha = fuse(x)  # x: [B, C, V, H, W]
#     """
    
#     def __init__(
#         self, 
#         channels: int, 
#         num_blocks: int = 4, 
#         bottleneck_ratio: int = 4, 
#         num_views: int = 2,
#         cross_view_strength: str = 'medium',  # 'low'/'medium'/'strong'
#         use_intra_att: bool = True,
#         view_branch: bool = True,
#         view_fused: bool = True,
#         block_type: str = 'enhanced_bottleneck', # 'enhanced_bottleneck' or 'robust_geometric_block'
#     ):
#         super().__init__()
#         self.channels = channels
#         self.mid_channels = channels // bottleneck_ratio
#         self.num_views = num_views
#         self.cross_view_strength = cross_view_strength
#         self.use_intra_att = use_intra_att
#         self.view_branch = view_branch
#         self.view_fused = view_fused
#         # 构建块
#         self.blocks = nn.ModuleList()
#         for i in range(num_blocks):
#             spatial_dilation = 1 if i < num_blocks - 1 else 2 # 最后一个块空间膨胀率加倍
#             if block_type == 'enhanced_bottleneck':
#                 block = EnhancedBottleNeck(
#                     channels=self.channels,
#                     mid_channels=self.mid_channels,
#                     num_views=self.num_views,
#                     block_idx=i,
#                     cross_view_strength=self.cross_view_strength,
#                     view_branch=self.view_branch,
#                     spatial_dilation=spatial_dilation
#                 )
#             elif block_type == 'robust_geometric_block':
#                 block = RobustGeometricBlock(
#                     channels=self.channels,
#                     mid_channels=self.mid_channels,
#                     num_views=self.num_views,
#                     block_idx=i,
#                     cross_view_strength=self.cross_view_strength,
#                     view_branch=self.view_branch,
#                     spatial_dilation=spatial_dilation
#                 )
#             else:
#                 raise ValueError(f"Invalid block_type: {block_type}")
#             self.blocks.append(block)
        
#         # Refine: 最终强跨视图融合,降低空间膨胀率
#         self.refine = nn.Sequential(
#             nn.Conv3d(channels, channels, kernel_size=(3, 3, 3),
#                       padding=(1, 1, 1), dilation=(1, 1, 1),
#                       groups=channels // 64, bias=True),  # dw-ish 高效
#             nn.BatchNorm3d(channels),
#             nn.ReLU(inplace=False),
#             nn.Conv3d(channels, channels, kernel_size=1, bias=True),
#             nn.BatchNorm3d(channels),
#             # nn.ReLU(inplace=False),
#         )
        
#         # 加强视图 att
#         if self.view_fused:
#             self.view_attention = nn.Sequential(
#                 nn.Conv3d(channels, channels // 8, kernel_size=1, bias=False),
#                 nn.BatchNorm3d(channels // 8),
#                 nn.ReLU(inplace=False),
#                 nn.AdaptiveAvgPool3d((num_views, 1, 1)),  # V-global squeeze
#                 nn.Flatten(start_dim=1),  # [B, C//8, V] → [B, C//8 * V]
#                 nn.Linear(channels // 8 * num_views, num_views),
#                 # nn.Sigmoid(), # 不要用 sigmoid，因为 alpha 会趋向于 0 或 1
#             )
#             # self.view_attention = nn.Sequential(
#             #     nn.AdaptiveAvgPool3d((num_views, 1, 1)),  # V-global squeeze
#             #     nn.Flatten(start_dim=2),  
#             #     nn.Conv1d(channels, 1, kernel_size=1, bias=False),
#             #     # nn.Sigmoid(), # 不要用 sigmoid，因为 alpha 会趋向于 0 或 1
#             # )
#         else:
#             self.view_attention = None
            
#         # 共享 intra att (per-block 门控，参数共享省算)
#         if self.use_intra_att:
#             self.intra_att = nn.Sequential(
#                 # 不要再用 AdaptiveAvgPool3d，因为 forward 中已经做过了
#                 nn.Flatten(start_dim=1),  # [B, C*V]
#                 nn.Linear(self.channels * num_views, self.channels // 4),
#                 nn.ReLU(inplace=False),
#                 nn.Linear(self.channels // 4, self.channels),
#                 nn.Sigmoid(),
#             )
        
#         self._init_weights()
    
#     def _init_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv3d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)
#             elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d)):
#                 nn.init.constant_(m.weight, 1)
#                 nn.init.constant_(m.bias, 0)
#             elif isinstance(m, nn.Linear):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)
    
#     def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor|None]:
#         B, C, V, H, W = x.shape
        
#         # # 主残差
#         # identity = x
        
#         # # 多块处理 + 块残差 + intra att
#         # for block in self.blocks:
#         #     x_block_res = x
#         #     x = block(x)
            
#         #     # Intra att (动态 V/通道权重)
#         #     if self.use_intra_att and self.intra_att is not None:
#         #         # Squeeze to [B, mid_C, V]
#         #         pooled = F.adaptive_avg_pool3d(x, (V, 1, 1)).flatten(2)  # [B, C_out, V]
#         #         att_w = self.intra_att(pooled).view(B, C, 1, 1, 1)  # [B, C_out, 1, 1, 1]
#         #         x = x * att_w  # gate (V-aware)
            
#         #     x = x + x_block_res  # 块残差
#         #     x = F.silu(x, inplace=False)
        
#         # # Refine + 主残差
#         # x = self.refine(x)
#         # x = x + identity
        
        
#         # 无残差连接  
#         # 多块处理 + 块残差 + intra att
#         for block in self.blocks:
#             x = block(x)
            
#             # Intra att (动态 V/通道权重)
#             if self.use_intra_att and self.intra_att is not None:
#                 # Squeeze to [B, mid_C, V]
#                 pooled = F.adaptive_avg_pool3d(x, (V, 1, 1)).flatten(2)  # [B, C_out, V]
#                 att_w = self.intra_att(pooled).view(B, C, 1, 1, 1)  # [B, C_out, 1, 1, 1]
#                 x = x * att_w  # gate (V-aware)
#             x = F.silu(x, inplace=False)
        
#         # Refine + 主残差
#         x = self.refine(x)
        
#         if self.view_fused:
#         # 最终 att 融合
#             logits = self.view_attention(x)  # [B, V]
#             alpha = logits.softmax(dim=1).view(B, 1, V, 1, 1)  # [B, 1, V, 1, 1]
#             fused = (alpha * x).sum(dim=2)  # [B, C, H, W]
#         else:
#             fused = x
#             alpha = None
#         return fused, alpha

class EfficientConv3DViewFusion(nn.Module):
    """完整优化版：高效 3D 视图融合模块（性能优先，跨视图增强）
    
    设计：
    - 渐进跨视图：kernel_v=1→3，dil_v=1→2
    - 瓶颈 dw 3D + 可选视图分支 (parallel cross-V dw)
    - 块内/全残差 + refine (3x3x3 dw-ish)
    - 加强 att：3D squeeze + MLP + Sigmoid
    - FLOPs ~1.0-1.5G (C=256,V=3,H=W=32)，性能优于原 conv3d
    
    用法：
        fuse = EfficientConv3DViewFusion(channels=256, num_views=3)
        fused, alpha = fuse(x)  # x: [B, C, V, H, W]
    """
    
    def __init__(
        self, 
        channels: int, 
        num_blocks: int = 4, 
        bottleneck_ratio: int = 4, 
        num_views: int = 2,
        cross_view_strength: str = 'medium',  # 'low'/'medium'/'strong'
        use_intra_att: bool = True,
        view_branch: bool = True,
        view_fused: bool = True,
        block_type: str = 'enhanced_bottleneck', # 'enhanced_bottleneck' or 'robust_geometric_block'
        norm_type: str = 'groupnorm',
    ):
        super().__init__()
        self.channels = channels
        self.mid_channels = channels // bottleneck_ratio
        self.num_views = num_views
        self.cross_view_strength = cross_view_strength
        self.use_intra_att = use_intra_att
        self.view_branch = view_branch
        self.view_fused = view_fused
        # 构建块
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            spatial_dilation = 1 if i < num_blocks - 1 else 2 # 最后一个块空间膨胀率加倍
            if block_type == 'enhanced_bottleneck':
                block = EnhancedBottleNeck(
                    channels=self.channels,
                    mid_channels=self.mid_channels,
                    num_views=self.num_views,
                    block_idx=i,
                    cross_view_strength=self.cross_view_strength,
                    view_branch=self.view_branch,
                    spatial_dilation=spatial_dilation,
                    norm_type=norm_type
                )
            elif block_type == 'robust_geometric_block':
                block = RobustGeometricBlock(
                    channels=self.channels,
                    mid_channels=self.mid_channels,
                    num_views=self.num_views,
                    block_idx=i,
                    cross_view_strength=self.cross_view_strength,
                    view_branch=self.view_branch,
                    spatial_dilation=spatial_dilation,
                    norm_type=norm_type
                )
            else:
                raise ValueError(f"Invalid block_type: {block_type}")
            self.blocks.append(block)
        
        # Refine: 最终强跨视图融合,降低空间膨胀率
        self.refine = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(3, 3, 3),
                      padding=(1, 1, 1), dilation=(1, 1, 1),
                      groups=channels // 64, bias=True),  # dw-ish 高效
            get_norm(channels, norm_type),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=1, bias=True),
            get_norm(channels, norm_type)
        )
        
        # 加强视图 att
        if self.view_fused:
            self.view_attention = nn.Sequential(
                nn.Conv3d(channels, channels // 8, kernel_size=1, bias=False),
                get_norm(channels // 8, norm_type),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d((num_views, 1, 1)),  # V-global squeeze
                nn.Flatten(start_dim=1),  # [B, C//8, V] → [B, C//8 * V]
                nn.Linear(channels // 8 * num_views, num_views),
            )
        else:
            self.view_attention = None
            
        # 共享 intra att (per-block 门控，参数共享省算)
        if self.use_intra_att:
            self.intra_att = nn.Sequential(
                nn.Flatten(start_dim=1),  # [B, C*V]
                nn.Linear(self.channels * num_views, self.channels // 4),
                nn.ReLU(inplace=True),
                nn.Linear(self.channels // 4, self.channels),
                nn.Sigmoid(),
            )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm3d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor|None]:
        B, C, V, H, W = x.shape
        
        # 主残差
        identity = x
        
        # 多块处理 + 块残差 + intra att
        for block in self.blocks:
            x = block(x)
            
            # Intra att (动态 V/通道权重)
            if self.use_intra_att and self.intra_att is not None:
                # Squeeze to [B, mid_C, V]
                pooled = F.adaptive_avg_pool3d(x, (V, 1, 1)).flatten(2)  # [B, C_out, V]
                att_w = self.intra_att(pooled).view(B, C, 1, 1, 1)  # [B, C_out, 1, 1, 1]
                x = x * att_w  # gate (V-aware)
                
        # Refine + 主残差
        x = self.refine(x)
        x = x + identity
        
        if self.view_fused:
            # 最终 att 融合
            logits = self.view_attention(x)  # [B, V]
            alpha = logits.softmax(dim=1).view(B, 1, V, 1, 1)  # [B, 1, V, 1, 1]
            fused = (alpha * x).sum(dim=2)  # [B, C, H, W]
            return fused, alpha
        else:
            last_feature_0 = x[:, :, 0, :, :]
            last_feature_1 = x[:, :, 1, :, :]
            return last_feature_0, last_feature_1


class Conv3DViewFusion(nn.Module):
    def __init__(self, channels: int, num_views: int):
        super().__init__()
        self.view_fuse3d = nn.Sequential(
                nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=True),
                nn.ReLU(inplace=False),
                nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=True),
                nn.ReLU(inplace=False),
            )
        self.view_att_fc = nn.Linear(channels, 1)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor|None]:
        B, V, C, H, W = x.shape
        # 3D conv to mix views and enlarge spatial RF
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, V, H, W]
        x = self.view_fuse3d(x)  # [B, C, V, H, W]

        # Compute attention weights over views from original per-view features
        # pooled = F.adaptive_avg_pool2d(x.reshape(B * V, C, H, W), 1).view(B, V, C)  # [B, V, C]
        pooled = F.adaptive_avg_pool3d(x, (V, 1, 1)).flatten(2).permute(0, 2, 1).contiguous()  # [B, C_out, V]
        scores = self.view_att_fc(pooled).squeeze(-1)  # [B, V]
        alpha = torch.softmax(scores, dim=1).view(B, 1, V, 1, 1)  # [B, 1, V, 1, 1]

        # Weighted sum over views
        # x_v = x.permute(0, 2, 1, 3, 4)  # [B, V, C, H, W]
        fused = (alpha * x).sum(dim=2)  # [B, C, H, W]
        return fused, alpha

class VectorizedPerViewBN2d(nn.Module):
    def __init__(self, num_channels: int, num_views: int = 2):
        super().__init__()
        self.num_views = num_views
        self.bn = nn.BatchNorm2d(num_channels)
    
    def forward(self, x):
        B, C, Vv, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, V, C, H, W]
        x_view = x.view(B * Vv, C, H, W)
        out_view = self.bn(x_view)
        return out_view.view(B, Vv, C, H, W).permute(0, 2, 1, 3, 4).contiguous()

class LayerNorm3d(nn.Module):
    def __init__(self, num_channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1, 1))
        self.eps = eps
    
    def forward(self, x):
        # x: [B, C, V, H, W]
        # 在C, V, H, W维度归一化（每个样本独立）
        mean = x.mean(dim=[1, 2, 3, 4], keepdim=True)
        var = x.var(dim=[1, 2, 3, 4], keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return x_norm * self.weight + self.bias
    
def get_norm(ch, norm_type='groupnorm'):
    """
    获取归一化层
    
    Args:
        ch: 通道数
        norm_type: 归一化类型
            - 'groupnorm': GroupNorm (默认，32组或ch组)
            - 'batchnorm': BatchNorm3d (适合大batch训练)
            - 'layernorm': LayerNorm3d (适合小batch)
            - 'none': 无归一化
    
    Returns:
        归一化层模块
    """
    if norm_type == 'groupnorm':
        return nn.GroupNorm(num_groups=min(32, ch), num_channels=ch)
    elif norm_type == 'batchnorm':
        return nn.BatchNorm3d(ch, momentum=0.1, eps=1e-5)
    elif norm_type == 'layernorm':
        return LayerNorm3d(ch)
    else:  # 'none'
        return nn.Identity()
        
class Conv3DViewFusion_v2(nn.Module):
    def __init__(self, channels: int, num_views: int):
        super().__init__()
        groups = 2
        self.view_fuse3d = nn.Sequential(
                nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=True, groups=groups),
                nn.ReLU(inplace=False),
                nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=True, groups=groups),
                nn.ReLU(inplace=False),
            )
        self.view_att_fc = nn.Linear(channels, 1)
        
        #  # 1.添加一个refine带 btachnorm3d
        # self.refine = nn.Sequential(
        #     nn.Conv3d(channels, channels, kernel_size=(3, 3, 3),
        #               padding=(1, 1, 1), dilation=(1, 1, 1),
        #               groups=channels // 64, bias=True),  # dw-ish 高效
        #     nn.BatchNorm3d(channels),
        #     nn.ReLU(inplace=False),
        #     nn.Conv3d(channels, channels, kernel_size=1, bias=True),
        #     nn.BatchNorm3d(channels),
        #     nn.ReLU(inplace=False),
        # )
        
        # # 2.添加一个vectorized per view bn2d
        # self.refine = nn.Sequential(
        #     nn.Conv3d(channels, channels, kernel_size=(3, 3, 3),
        #               padding=(1, 1, 1), dilation=(1, 1, 1),
        #               groups=channels // 64, bias=True),  # dw-ish 高效
        #     # VectorizedPerViewBN2d(channels),
        #     nn.ReLU(inplace=False),
        #     nn.Conv3d(channels, channels, kernel_size=1, bias=True),
        #     # VectorizedPerViewBN2d(channels),
        #     nn.ReLU(inplace=False),
        # )
        
        # 3.添加group norm
        self.refine = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(3, 3, 3),
                      padding=(1, 1, 1), dilation=(1, 1, 1),
                      groups=channels // 64, bias=True),  # dw-ish 高效
            get_norm(channels, 'groupnorm'),
            nn.ReLU(inplace=False),
            nn.Conv3d(channels, channels, kernel_size=1, bias=True),
            get_norm(channels, 'groupnorm'),
            nn.ReLU(inplace=False),
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor|None]:
        B, V, C, H, W = x.shape
        # 3D conv to mix views and enlarge spatial RF
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, V, H, W]
        x = self.view_fuse3d(x)  # [B, C, V, H, W]
        
        # 1.refine
        x = self.refine(x)

        # Compute attention weights over views from original per-view features
        # pooled = F.adaptive_avg_pool2d(x.reshape(B * V, C, H, W), 1).view(B, V, C)  # [B, V, C]
        pooled = F.adaptive_avg_pool3d(x, (V, 1, 1)).flatten(2).permute(0, 2, 1).contiguous()  # [B, C_out, V]
        scores = self.view_att_fc(pooled).squeeze(-1)  # [B, V]
        alpha = torch.softmax(scores, dim=1).view(B, 1, V, 1, 1)  # [B, 1, V, 1, 1]

        # Weighted sum over views
        # x_v = x.permute(0, 2, 1, 3, 4)  # [B, V, C, H, W]
        fused = (alpha * x).sum(dim=2)  # [B, C, H, W]
        return fused, alpha
    
# # === 使用示例 & 集成到 PoseDecoderRotation ===
# if __name__ == "__main__":
#     # 测试
#     B, C, Vv, H, W = 2, 512, 2, 19, 25
#     x = torch.randn(B, C, Vv, H, W)
    
#     model = EfficientConv3DViewFusion(channels=C, num_views=Vv, cross_view_strength='medium')
#     fused, alpha = model(x)
#     print(f"Input: {x.shape} -> Fused: {fused.shape}, Alpha: {alpha.shape}")
#     print(f"Alpha sum: {alpha.sum(dim=1).mean():.4f} ~1.0 OK")
    
    # FLOPs 示例 (需 fvcore 或 thop)
    # from thop import profile
    # flops, params = profile(model, inputs=(x,))
    # print(f"FLOPs: {flops/1e9:.2f}G")

# 集成片段 (PoseDecoderRotation __init__):
# if self.view_fused == "conv3d_efficient_v2":
#     self.view_fuse3d = EfficientConv3DViewFusion(
#         self.num_ch_enc[feat_index], 
#         num_views=self.num_view_per_frame
#     )
#     self.view_att_fc = None  # 已内置

# forward (_view_features_encoder):
# fused, _ = self.view_fuse3d(x)  # 忽略 alpha 或用于监控


class AttentionViewFusion(nn.Module):
    """
    基于 HybridAttentionBlock 的视图融合模块，支持多级特征输出。
    
    对两个视图执行 pairwise bidirectional cross-attention，每个 block 
    输出融合特征用于密集监督。
    
    Args:
        channels: 特征通道数
        num_blocks: HybridAttentionBlock 数量
        attn_ratio: 注意力 key 维度比例
        num_heads: 注意力头数量，None 则自动推断
        shortcut: 是否使用残差连接
        use_attn_pos_enc: 是否使用注意力位置编码
        attn_pos_enc_mode: 注意力位置编码模式
        use_cpe_qk: 是否在 cross attention 的 q/k 上使用 CPE
        use_self_attn: 是否在 cross attention 后使用 self attention
        use_cpe_self: 是否在 self attention 中使用 CPE
        cpe_kernel_size: CPE 卷积核大小
        fusion_mode: 融合方式 ('mean' 或 'concat')
    
    Input:
        x: [B, 2, C, H, W] 两视图特征
        
    Output:
        list of [B, C, H, W]，长度为 num_blocks
    """
    
    def __init__(
        self,
        channels: int,
        num_blocks: int = 4,
        attn_ratio: float = 0.5,
        num_heads: int | None = None,
        shortcut: bool = True,
        use_attn_pos_enc: bool = False,
        attn_pos_enc_mode: str = 'weighted',
        use_cpe_qk: bool = False,
        use_self_attn: bool = False,
        use_cpe_self: bool = False,
        cpe_kernel_size: int = 7,
        use_match_mask: bool = False,
        mask_mode: str = 'min',
        mask_scale: float = 2.0,
        use_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        
        # 延迟导入以避免循环依赖
        from src.model.enhancer.encoder.feat_attn import (
            HybridAttentionBlock
        )
        
        self.channels = channels
        self.num_blocks = num_blocks
        
        if num_heads is None:
            num_heads = max(1, channels // 64)
        
        # 多个 HybridAttentionBlock 用于渐进式特征融合
        self.blocks = nn.ModuleList([
            HybridAttentionBlock(
                channels=channels,
                attn_ratio=attn_ratio,
                num_heads=num_heads,
                shortcut=shortcut,
                use_attn_pos_enc=use_attn_pos_enc,
                attn_pos_enc_mode=attn_pos_enc_mode,
                use_cpe_qk=use_cpe_qk,
                use_self_attn=use_self_attn,
                use_cpe_self=use_cpe_self,
                cpe_kernel_size=cpe_kernel_size,
                use_match_mask=use_match_mask,
                mask_mode=mask_mode,
                mask_scale=mask_scale,
                use_sigmoid=use_sigmoid,
            )
            for _ in range(num_blocks)
        ])
    
    def forward(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        对两视图执行渐进式 attention 融合。
        
        训练时：串行处理（避免 BatchNorm 跨视图计算统计量）
        推理时：batch 合并加速（BN 使用固定统计量，无影响）
        
        Args:
            x: [B, 2, C, H, W]，两视图特征
            
        Returns:
            (list[B,C,H,W], list[B,C,H,W])
            - 训练时: 长度为 num_blocks（所有层）
            - 推理时: 长度为 1（仅最后层）
        """
        if x.dim() != 5:
            raise ValueError(
                f"Expected 5D tensor [B, V, C, H, W], got {x.shape}"
            )
        
        B, V, C, H, W = x.shape
        if V != 2:
            raise ValueError(
                f"Expected 2 views, got {V}. "
                f"AttentionViewFusion only supports pairwise fusion."
            )
        
        view0 = x[:, 0]  # [B, C, H, W]
        view1 = x[:, 1]  # [B, C, H, W]
        
        if self.training:
            # 训练模式：串行处理以避免 BatchNorm 混合统计量
            fused_features_0 = []
            fused_features_1 = []
            
            for block in self.blocks:
                # 串行处理双向交叉注意力
                out0 = block(view0, view1)
                out1 = block(view1, view0)
                
                fused_features_0.append(out0)
                fused_features_1.append(out1)
                view0 = out0
                view1 = out1
            
            return fused_features_0, fused_features_1
        
        else:
            # 推理模式：batch 合并加速（BN 使用固定统计量）
            # 将前向次数从 2*num_blocks 减少到 num_blocks，加速约 2 倍
            fused_features_0 = []
            fused_features_1 = []
            
            for block in self.blocks:
                # 合并到 batch 维度: [2B, C, H, W]
                views = torch.cat([view0, view1], dim=0)
                views_ctx = torch.cat([view1, view0], dim=0)
                
                # 一次前向同时处理双向交叉注意力
                views_out = block(views, views_ctx)
                
                # 分离输出并更新
                view0 = views_out[:B]
                view1 = views_out[B:]
            
            # 推理时只返回最后一层
            return [view0], [view1]
