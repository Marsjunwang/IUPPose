"""
深度-姿态几何投影工具函数

用于实现尺度一致性损失中的几何约束

使用反向 Warp 实现 (Backward Warping)
---------------------------------------
反向 warp 从目标像素反向查询源图像，避免正向 warp 的孔洞问题。

参考实现：
- Monodepth2 (ICCV 2019): inverse_warp
- SC-SfMLearner (NeurIPS 2019): 几何一致性约束
- 本项目 warp_frame_depth: 标准反向 warp 实现

正向 vs 反向 Warp:
- 正向：遍历源像素，投影到目标（可能有孔洞/重叠）
- 反向：遍历目标像素，反向采样源（保证完整覆盖）
"""
import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple


def invert_pose(T: Tensor) -> Tensor:
    """
    计算相对位姿的逆变换
    
    对于4x4齐次变换矩阵 T = [R t; 0 1]
    其逆为 T^-1 = [R^T -R^T*t; 0 1]
    
    公式推导：
        设 T = [R t]，则 T^-1 * T = I
             [0 1]
        即 [R^T -R^T*t] * [R t] = [I 0]
           [0   1     ]   [0 1]   [0 1]
    
    Args:
        T: [B, 4, 4] 变换矩阵
    
    Returns:
        T_inv: [B, 4, 4] 逆变换矩阵
    """
    B = T.shape[0]
    device = T.device
    dtype = T.dtype
    
    # 提取旋转和平移
    R = T[:, :3, :3]  # [B, 3, 3]
    t = T[:, :3, 3:4]  # [B, 3, 1]
    
    # 计算逆旋转
    R_inv = R.transpose(-2, -1)  # [B, 3, 3]
    
    # 计算逆平移
    t_inv = -torch.bmm(R_inv, t)  # [B, 3, 1]
    
    # 组合成逆变换矩阵
    T_inv = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(
        B, 1, 1
    )
    T_inv[:, :3, :3] = R_inv
    T_inv[:, :3, 3:4] = t_inv
    
    return T_inv

def denormalize_intrinsics(K: Tensor, H: int, W: int) -> Tensor:
    """
    将归一化内参转换为原始内参
    
    Args:
        K: [B, 3, 3] 归一化内参
    """
    assert (K[..., 0, 2] < 1.0).all() and (K[..., 1, 2] < 1.0).all(), "K must be normalized intrinsics"
    return K * torch.tensor([[W, 0, W], [0, H, H], [0, 0, 1]], device=K.device, dtype=K.dtype)

def warp_depth(
    depth_src: Tensor,
    depth_dst: Tensor,
    T_src_to_dst: Tensor,
    K0: Tensor,
    K1: Tensor,
    eps: float = 1e-7,
) -> Tuple[Tensor, Tensor]:
    """
    反向 Warp：从目标深度反向采样源深度
    
    几何原理（反向 Warp）：
        给定目标深度 D_dst 和相对位姿 T，反向采样源深度 D_src
        
        1. 目标视图像素 p_dst 反投影到 3D 点 P_dst:
           P_dst = D_dst * K^-1 @ [u, v, 1]^T
        
        2. 变换到源坐标系（使用逆变换）:
           P_src = T_src_to_dst^-1 @ P_dst
        
        3. 投影到源图像平面:
           p_src = K @ P_src
        
        4. 在源深度图上双线性插值采样:
           D_sampled = sample(D_src, p_src)
    
    为什么使用反向 Warp:
        - 避免正向 warp 的孔洞和重叠问题
        - 保证目标视图每个像素都有对应的采样值
        - 提供更稳定的梯度用于几何约束
    
    参考：
        - Monodepth2 (ICCV 2019): inverse_warp
        - SC-SfMLearner (NeurIPS 2019): 几何一致性约束
    
    Args:
        depth_src: [B, H, W] 或 [B, 1, H, W] 源深度图（待采样）
        depth_dst: [B, H, W] 或 [B, 1, H, W] 目标深度图（用于反投影）
        T_src_to_dst: [B, 4, 4] 从源到目标的变换矩阵
        K: [B, 3, 3] 相机内参矩阵（假设源和目标相同）
        eps: 数值稳定性参数
    
    Returns:
        depth_warped: [B, H, W] 在目标视图采样的源深度
        valid_mask: [B, H, W] 有效像素掩码
    """
    # 处理输入维度
    if depth_src.dim() == 4:
        depth_src = depth_src.squeeze(1)  # [B, H, W]
    if depth_dst.dim() == 4:
        depth_dst = depth_dst.squeeze(1)  # [B, H, W]
    
    B, H, W = depth_dst.shape
    device = depth_dst.device
    dtype = depth_dst.dtype
    
    K0 = denormalize_intrinsics(K0, H, W)
    K1 = denormalize_intrinsics(K1, H, W)
    
    # 1. 生成目标像素坐标网格
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing='ij'
    )
    ones = torch.ones_like(x_coords)
    pixel_coords = torch.stack([x_coords, y_coords, ones], dim=0)
    pixel_coords = pixel_coords.unsqueeze(0).repeat(B, 1, 1, 1)
    
    # 2. 反投影到 3D（目标坐标系）
    K_inv = torch.inverse(K1)  # [B, 3, 3]
    cam_coords_dst = torch.bmm(
        K_inv,
        pixel_coords.view(B, 3, -1)
    )
    cam_coords_dst = cam_coords_dst * depth_dst.view(B, 1, -1)
    
    # 添加齐次坐标
    ones = torch.ones(B, 1, H * W, device=device, dtype=dtype)
    cam_coords_dst_hom = torch.cat([cam_coords_dst, ones], dim=1)
    
    # 3. 变换到源坐标系（使用逆变换）
    T_dst_to_src = invert_pose(T_src_to_dst)
    cam_coords_src = torch.bmm(
        T_dst_to_src, cam_coords_dst_hom
    )
    
    # 4. 投影到源图像平面
    pixel_coords_src = torch.bmm(
        K0, cam_coords_src[:, :3, :]
    )
    
    # 透视除法
    Z_src = cam_coords_src[:, 2, :]  # [B, H*W]
    pixel_coords_src = pixel_coords_src[:, :2, :] / (
        Z_src.unsqueeze(1) + eps
    )
    
    # 5. 归一化到 [-1, 1] 用于 grid_sample
    pixel_coords_src = pixel_coords_src.view(B, 2, H, W)
    grid = torch.zeros(B, H, W, 2, device=device, dtype=dtype)
    grid[..., 0] = 2.0 * pixel_coords_src[:, 0] / (W - 1) - 1.0
    grid[..., 1] = 2.0 * pixel_coords_src[:, 1] / (H - 1) - 1.0
    
    # 6. 在源深度图上双线性插值采样
    depth_src_map = depth_src.unsqueeze(1)  # [B, 1, H, W]
    depth_warped = F.grid_sample(
        depth_src_map,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    ).squeeze(1)  # [B, H, W]
    
    # 7. 计算有效掩码
    valid_mask = (
        (grid[..., 0] >= -1.0) & (grid[..., 0] <= 1.0) &
        (grid[..., 1] >= -1.0) & (grid[..., 1] <= 1.0) &
        (Z_src.view(B, H, W) > 0) &
        (depth_dst > 0)
    ).float()
    
    return depth_warped, valid_mask


def warp_image(
    image_src: Tensor,
    depth_dst: Tensor,
    T_src_to_dst: Tensor,
    K0: Tensor,
    K1: Tensor,
    eps: float = 1e-7,
) -> Tuple[Tensor, Tensor]:
    """
    反向 Warp：从目标深度反向采样源图像
    
    用于光度重投影损失计算
    
    几何原理（反向 Warp）：
        与 warp_depth 相同的几何流程，但采样的是图像而非深度
        
        1. 目标视图像素 p_dst 反投影到 3D 点 P_dst
        2. 变换到源坐标系（使用逆变换）
        3. 投影到源图像平面
        4. 在源图像上双线性插值采样
    
    为什么使用反向 Warp:
        - 保证目标视图每个像素都能采样到源图像
        - 避免孔洞和遮挡问题
        - 与深度监督在同一目标视图空间
    
    参考：
        Monodepth2: "Digging Into Self-Supervised Monocular Depth 
        Estimation" (ICCV 2019)
        论文: https://arxiv.org/abs/1806.01260
    
    Args:
        image_src: [B, C, H, W] 源图像（待采样）
        depth_dst: [B, H, W] 或 [B, 1, H, W] 目标深度图（用于反投影）
        T_src_to_dst: [B, 4, 4] 从源到目标的变换矩阵
        K: [B, 3, 3] 相机内参矩阵
        eps: 数值稳定性参数
    
    Returns:
        image_warped: [B, C, H, W] 在目标视图采样的源图像
        valid_mask: [B, H, W] 有效像素掩码
    """
    if depth_dst.dim() == 4:
        depth_dst = depth_dst.squeeze(1)
    
    B, C, H_src, W_src = image_src.shape
    H_dst, W_dst = depth_dst.shape[-2:]
    device = image_src.device
    dtype = image_src.dtype
    
    # K0 对应源图像尺寸，K1 对应目标图像尺寸
    K0 = denormalize_intrinsics(K0, H_src, W_src)
    K1 = denormalize_intrinsics(K1, H_dst, W_dst)
    # 1. 生成目标像素坐标网格
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H_dst, device=device, dtype=dtype),
        torch.arange(W_dst, device=device, dtype=dtype),
        indexing='ij'
    )
    ones = torch.ones_like(x_coords)
    pixel_coords = torch.stack([x_coords, y_coords, ones], dim=0)
    pixel_coords = pixel_coords.unsqueeze(0).repeat(B, 1, 1, 1)
    
    # 2. 反投影到 3D（目标坐标系）
    K_inv = torch.inverse(K1)
    cam_coords_dst = torch.bmm(
        K_inv,
        pixel_coords.view(B, 3, -1)
    )
    cam_coords_dst = cam_coords_dst * depth_dst.view(B, 1, -1)
    
    # 添加齐次坐标
    ones = torch.ones(B, 1, H_dst * W_dst, device=device, dtype=dtype)
    cam_coords_dst_hom = torch.cat([cam_coords_dst, ones], dim=1)
    
    # 3. 变换到源坐标系（使用逆变换）
    T_dst_to_src = invert_pose(T_src_to_dst)
    cam_coords_src = torch.bmm(
        T_dst_to_src, cam_coords_dst_hom
    )
    
    # 4. 投影到源图像平面
    pixel_coords_src = torch.bmm(
        K0, cam_coords_src[:, :3, :]
    )
    
    # 透视除法
    Z_src = cam_coords_src[:, 2, :]
    pixel_coords_src = pixel_coords_src[:, :2, :] / (
        Z_src.unsqueeze(1) + eps
    )
    
    # 5. 归一化到 [-1, 1]（基于源图像分辨率）
    pixel_coords_src = pixel_coords_src.view(B, 2, H_dst, W_dst)
    grid = torch.zeros(B, H_dst, W_dst, 2, device=device, dtype=dtype)
    grid[..., 0] = 2.0 * pixel_coords_src[:, 0] / (W_src - 1) - 1.0
    grid[..., 1] = 2.0 * pixel_coords_src[:, 1] / (H_src - 1) - 1.0
    
    # 6. 在源图像上双线性插值采样
    image_warped = F.grid_sample(
        image_src,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    )
    
    # 7. 计算有效掩码
    valid_mask = (
        (grid[..., 0] >= -1.0) & (grid[..., 0] <= 1.0) &
        (grid[..., 1] >= -1.0) & (grid[..., 1] <= 1.0) &
        (Z_src.view(B, H_dst, W_dst) > 0) &
        (depth_dst > 0)
    ).float()
    
    return image_warped, valid_mask


def compute_ssim(
    img1: Tensor,
    img2: Tensor,
    window_size: int = 11,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> Tensor:
    """
    计算结构相似性指数 (SSIM)
    
    SSIM衡量两幅图像的结构相似性，考虑亮度、对比度和结构
    
    公式：
        SSIM(x,y) = [l(x,y)]^α * [c(x,y)]^β * [s(x,y)]^γ
        
        其中：
        - l(x,y) = (2*μ_x*μ_y + C1) / (μ_x^2 + μ_y^2 + C1)
        - c(x,y) = (2*σ_x*σ_y + C2) / (σ_x^2 + σ_y^2 + C2)
        - s(x,y) = (σ_xy + C2/2) / (σ_x*σ_y + C2/2)
        
        通常取 α=β=γ=1 得到简化形式
    
    参考：
        Wang et al. "Image Quality Assessment: From Error Visibility to 
        Structural Similarity" (IEEE TIP 2004)
        论文: https://ieeexplore.ieee.org/document/1284395
    
    Args:
        img1: [B, C, H, W] 第一幅图像
        img2: [B, C, H, W] 第二幅图像
        window_size: 高斯窗口大小，默认11
        C1: 亮度稳定常数，默认(0.01)^2
        C2: 对比度稳定常数，默认(0.03)^2
    
    Returns:
        ssim_map: [B, C, H, W] SSIM图
    """
    C = img1.shape[1]
    
    # 创建高斯窗口
    sigma = 1.5
    gauss = torch.arange(
        window_size,
        device=img1.device,
        dtype=img1.dtype
    )
    gauss = torch.exp(
        -((gauss - window_size // 2) ** 2) / (2 * sigma ** 2)
    )
    gauss = gauss / gauss.sum()
    
    # 2D高斯核
    kernel_1d = gauss.unsqueeze(1)
    kernel_2d = kernel_1d @ kernel_1d.t()
    kernel = kernel_2d.unsqueeze(0).unsqueeze(0)
    kernel = kernel.repeat(C, 1, 1, 1)
    
    # 计算局部均值
    mu1 = F.conv2d(
        img1, kernel, padding=window_size // 2, groups=C
    )
    mu2 = F.conv2d(
        img2, kernel, padding=window_size // 2, groups=C
    )
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    # 计算局部方差和协方差
    sigma1_sq = F.conv2d(
        img1 ** 2, kernel, padding=window_size // 2, groups=C
    ) - mu1_sq
    sigma2_sq = F.conv2d(
        img2 ** 2, kernel, padding=window_size // 2, groups=C
    ) - mu2_sq
    sigma12 = F.conv2d(
        img1 * img2, kernel, padding=window_size // 2, groups=C
    ) - mu1_mu2
    
    # SSIM公式
    ssim_map = (
        ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) /
        ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    )
    
    return ssim_map

