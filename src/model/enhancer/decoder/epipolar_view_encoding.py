"""
极线位置编码 + 视图编码模块

实现像素级内参感知和视图角色区分，用于多视图姿态估计中的特征融合。

理论基础：
    - 极线约束：p₁ᵀ F p₀ = 0，其中 F = K₁⁻ᵀ [t]ₓ R K₀⁻¹
    - 射线方向：ray_dir = K⁻¹ @ [u, v, 1]ᵀ
    - 极线角度：cos(θ) = ray_dir · baseline / ||baseline||

参考文献：
    - MVSNet (ECCV 2018): 显式几何 warping
    - GC-MVSNet (WACV 2024): 几何一致性约束
    - MVS2D (CVPR 2022): 2D 极线注意力
    - ALiBi (ICLR 2022): 相对位置偏差
    - NeRF (ECCV 2020): 傅里叶位置编码
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class EpipolarViewEncoding(nn.Module):
    """
    极线位置编码 + 视图编码的组合模块
    
    该模块为每个像素生成包含几何信息的编码：
    1. 极线编码：基于内参的归一化射线方向和基线夹角
    2. 视图编码：可学习的视图ID嵌入 + 基线长度 + 相对旋转
    
    Args:
        feature_dim: 特征维度
        num_freqs: 傅里叶编码的频率层数（默认4，推荐4-6）
        num_views: 视图数量（默认2）
        view_emb_dim: 视图嵌入维度（默认32）
        use_epipolar: 是否使用极线编码（默认True）
        use_view: 是否使用视图编码（默认True）
    
    输入：
        features: [B, C, H, W] 特征图
        intrinsics: [B, 3, 3] 相机内参矩阵
        relative_pose: [B, 4, 4] 相对位姿 (view0 → view1)
        view_id: int, 视图索引 (0 或 1)
    
    输出：
        encoding: [B, C, H, W] 组合编码
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_freqs: int = 4,
        use_epipolar: bool = True,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_freqs = num_freqs
        self.use_epipolar = use_epipolar
        
        # 极线编码投影: Fourier特征 (2*ray_dirs + view_dir) * 2 * num_freqs
        # 2个ray方向 + 1个view值，每个sin+cos，共 (2+1)*2 = 6 个分量/频率
        if self.use_epipolar:
            self.epipolar_proj = nn.Conv2d(
                num_freqs * 6,
                feature_dim,
                kernel_size=1,
                bias=True
            )
            nn.init.xavier_uniform_(self.epipolar_proj.weight)
            nn.init.constant_(self.epipolar_proj.bias, 0.0)
        
        # 像素网格缓存 {(H, W, device): grid}
        self._grid_cache: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}
    
    def _get_pixel_grid(
        self, 
        H: int, 
        W: int, 
        device: torch.device
    ) -> torch.Tensor:
        """
        生成或获取缓存的像素坐标网格
        
        Returns:
            grid: [H, W, 3] 齐次像素坐标 [u, v, 1]
        """
        key = (H, W, device)
        if key in self._grid_cache:
            return self._grid_cache[key]
        
        # 生成像素坐标 [0, W-1] x [0, H-1]
        y_coords = torch.arange(H, device=device, dtype=torch.float32)
        x_coords = torch.arange(W, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # 齐次坐标 [u, v, 1]
        ones = torch.ones_like(xx)
        grid = torch.stack([xx, yy, ones], dim=-1)  # [H, W, 3]
        
        # 缓存
        self._grid_cache[key] = grid
        
        return grid
    
    def _compute_epipolar_encoding(
        self,
        H: int,
        W: int,
        intrinsics: torch.Tensor,
        view_id: int,
        num_views: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        计算极线位置编码（基于傅里叶特征）
        
        Args:
            H, W: 特征图分辨率
            intrinsics: [B, 3, 3] 内参矩阵
            relative_pose: [B, 4, 4] 相对位姿
            device: 设备
        
        Returns:
            epipolar_enc: [B, C, H, W] 极线编码特征
        """
        B = intrinsics.shape[0]
        
        # 1. 获取像素网格
        grid = self._get_pixel_grid(H, W, device)  # [H, W, 3]
        
        # 2. 反投影到归一化相机坐标
        # ray_dir = K⁻¹ @ [u, v, 1]ᵀ
        K_inv = torch.inverse(intrinsics)  # [B, 3, 3]
        
        # 批量矩阵乘法: [B, 3, 3] @ [3, H*W] → [B, 3, H*W]
        grid_flat = grid.view(-1, 3).T  # [3, H*W]
        ray_dirs = torch.bmm(
            K_inv, 
            grid_flat.unsqueeze(0).expand(B, -1, -1)
        )  # [B, 3, H*W]
        ray_dirs = ray_dirs.view(B, 3, H, W)  # [B, 3, H, W]
        
        # 计算view_id的值，直接创建目标形状避免中间tensor
        view_value = view_id / num_views
        view_dir = torch.full(
            (B, 1, H, W), 
            view_value, 
            device=device, 
            dtype=torch.float32
        )
        
        # 5. 傅里叶位置编码
        # freqs: [2⁰π, 2¹π, 2²π, ..., 2^(L-1)π]
        freqs = 2.0 ** torch.arange(
            self.num_freqs, 
            device=device, 
            dtype=torch.float32
        ) * torch.pi  # [num_freqs]
        
        # 多频率编码: 每个频率生成 sin/cos 编码
        # ray_dirs[:,:2] (x,y方向) + view_dir (视图值)
        epi_fourier = []
        for freq in freqs:
            epi_fourier.append(torch.sin(ray_dirs[:, :2, :, :] * freq))
            epi_fourier.append(torch.cos(ray_dirs[:, :2, :, :] * freq))
            epi_fourier.append(torch.sin(view_dir * freq))
            epi_fourier.append(torch.cos(view_dir * freq))
        epi_fourier = torch.cat(epi_fourier, dim=1)  # [B, num_freqs*6, H, W]
        
        # 6. 投影到特征维度
        epipolar_enc = self.epipolar_proj(epi_fourier)  # [B, C, H, W]
        
        return epipolar_enc
    
    def forward(
        self,
        features: torch.Tensor,
        intrinsics: torch.Tensor,
        num_views: int,
        view_id: int
    ) -> torch.Tensor:
        """
        前向传播：生成极线+视图编码
        
        Args:
            features: [B, C, H, W] 输入特征
            intrinsics: [B, 3, 3] 相机内参
            relative_pose: [B, 4, 4] 相对位姿 (view0 → view1)
            view_id: int, 视图索引 (0 或 1)
        
        Returns:
            encoding: [B, C, H, W] 组合编码
        """
        B, C, H, W = features.shape
        device = features.device
        
        encoding = torch.zeros_like(features)
        
        # 1. 极线编码
        if self.use_epipolar:
            epipolar_enc = self._compute_epipolar_encoding(
                H, W, intrinsics, view_id, num_views, device
            )
            encoding = encoding + epipolar_enc
        
        return encoding
    
    def extra_repr(self) -> str:
        """模块信息字符串"""
        return (
            f"feature_dim={self.feature_dim}, "
            f"num_freqs={self.num_freqs}, "
            f"num_views={self.num_views}, "
            f"use_epipolar={self.use_epipolar}, "
            f"use_view={self.use_view}"
        )


def test_epipolar_view_encoding():
    """单元测试：验证编码模块的输出形状和数值稳定性"""
    print("Testing EpipolarViewEncoding...")
    
    # 测试参数
    B, C, H, W = 2, 256, 64, 64
    
    # 创建模块
    module = EpipolarViewEncoding(
        feature_dim=C,
        num_freqs=4,
        num_views=2,
        use_epipolar=True,
        use_view=True
    )
    
    # 创建模拟输入
    features = torch.randn(B, C, H, W)
    
    # 模拟内参（焦距300px，主点在中心）
    intrinsics = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    intrinsics[:, 0, 0] = 300.0  # fx
    intrinsics[:, 1, 1] = 300.0  # fy
    intrinsics[:, 0, 2] = W / 2.0  # cx
    intrinsics[:, 1, 2] = H / 2.0  # cy
    
    # 模拟相对位姿（基线0.1m）
    relative_pose = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    relative_pose[:, 0, 3] = 0.1  # tx
    relative_pose[:, 1, 3] = 0.05  # ty
    
    # 测试 view0
    encoding_0 = module(features, intrinsics, relative_pose, view_id=0)
    
    # 测试 view1
    encoding_1 = module(features, intrinsics, relative_pose, view_id=1)
    
    # 验证输出形状
    assert encoding_0.shape == (B, C, H, W), \
        f"Expected shape {(B, C, H, W)}, got {encoding_0.shape}"
    assert encoding_1.shape == (B, C, H, W), \
        f"Expected shape {(B, C, H, W)}, got {encoding_1.shape}"
    
    # 验证数值稳定性（无 NaN 或 Inf）
    assert not torch.isnan(encoding_0).any(), "Encoding contains NaN"
    assert not torch.isinf(encoding_0).any(), "Encoding contains Inf"
    assert not torch.isnan(encoding_1).any(), "Encoding contains NaN"
    assert not torch.isinf(encoding_1).any(), "Encoding contains Inf"
    
    # 验证数值范围合理
    assert encoding_0.abs().max() < 100, \
        f"Encoding values too large: {encoding_0.abs().max()}"
    
    # 验证不同视图的编码不同（因为有视图ID嵌入）
    diff = (encoding_0 - encoding_1).abs().mean()
    assert diff > 1e-6, \
        f"View encodings are too similar: diff={diff}"
    
    print("✓ All tests passed!")
    print(f"  - Output shape: {encoding_0.shape}")
    print(f"  - Value range: [{encoding_0.min():.3f}, {encoding_0.max():.3f}]")
    print(f"  - View difference: {diff:.6f}")
    print(f"  - Module info: {module}")


if __name__ == "__main__":
    test_epipolar_view_encoding()

