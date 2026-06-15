"""
视图 Warp 工具函数
用于多视图几何约束和光度一致性计算
"""
import torch
import torch.nn.functional as F


def warp_frame_depth(
    image_src,
    depth_dst, 
    T_dst_src,
    K_src,
    K_dst
):
    """
    使用深度和姿态将源视图 warp 到目标视图
    
    基于多视图几何原理:
    p_dst = K_dst @ T_dst_src @ depth_dst * K_src^(-1) @ p_src
    
    Args:
        image_src: [B, C, H, W] 源图像或特征图
        depth_dst: [B, 1, H, W] 目标视图的深度图
        T_dst_src: [B, 4, 4] 从源坐标系到目标坐标系的变换矩阵
        K_src: [B, 3, 3] 源视图的相机内参矩阵
        K_dst: [B, 3, 3] 目标视图的相机内参矩阵
    
    Returns:
        warped: [B, C, H, W] warp 后的图像或特征图
        valid_mask: [B, 1, H, W] 有效像素掩码 (1=有效, 0=无效)
    
    流程:
        1. 生成目标像素网格
        2. 反投影到 3D (目标坐标系)
        3. 变换到源坐标系
        4. 投影到源图像平面
        5. 双线性插值采样
        6. 计算有效掩码
    """
    B, _, H, W = depth_dst.shape
    device = depth_dst.device
    dtype = depth_dst.dtype
    
    # 1. 生成目标像素网格 [0, W-1] x [0, H-1]
    y_coords, x_coords = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing='ij'
    )
    ones = torch.ones_like(x_coords)
    # [3, H, W]: [x, y, 1]
    pixel_coords = torch.stack([x_coords, y_coords, ones], dim=0)
    # [B, 3, H, W]
    pixel_coords = pixel_coords.unsqueeze(0).repeat(B, 1, 1, 1)
    
    # 2. 反投影到 3D (目标坐标系)
    # K_inv @ [x, y, 1]^T
    K_dst_inv = torch.inverse(K_dst)  # [B, 3, 3]
    # [B, 3, 3] @ [B, 3, H*W] -> [B, 3, H*W]
    cam_coords = torch.bmm(
        K_dst_inv, 
        pixel_coords.view(B, 3, -1)
    )
    # 乘以深度: [B, 3, H*W] * [B, 1, H*W]
    cam_coords = cam_coords * depth_dst.view(B, 1, -1)
    
    # 添加齐次坐标: [B, 4, H*W]
    ones = torch.ones(B, 1, H * W, device=device, dtype=dtype)
    cam_coords_hom = torch.cat([cam_coords, ones], dim=1)
    
    # 3. 变换到源坐标系
    # T_src_dst @ [X, Y, Z, 1]^T
    T_src_dst = torch.inverse(T_dst_src)  # [B, 4, 4]
    # [B, 4, 4] @ [B, 4, H*W] -> [B, 4, H*W]
    cam_coords_src = torch.bmm(T_src_dst, cam_coords_hom)
    
    # 4. 投影到源图像平面
    # K_src @ [X, Y, Z]^T
    # [B, 3, 3] @ [B, 3, H*W] -> [B, 3, H*W]
    pixel_coords_src = torch.bmm(K_src, cam_coords_src[:, :3, :])
    
    # 透视除法: [x/z, y/z]
    # [B, 2, H*W]
    pixel_coords_src = pixel_coords_src[:, :2, :] / (
        pixel_coords_src[:, 2:3, :] + 1e-7
    )
    
    # 5. 归一化到 [-1, 1] 用于 grid_sample
    pixel_coords_src = pixel_coords_src.view(B, 2, H, W)
    # grid_sample 需要 [B, H, W, 2] 格式，其中最后维度是 (x, y)
    grid = torch.zeros(B, H, W, 2, device=device, dtype=dtype)
    grid[..., 0] = 2.0 * pixel_coords_src[:, 0] / (W - 1) - 1.0  # x
    grid[..., 1] = 2.0 * pixel_coords_src[:, 1] / (H - 1) - 1.0  # y
    
    # 6. 双线性插值采样
    warped = F.grid_sample(
        image_src,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=True
    )
    
    # 7. 计算有效掩码
    # 像素必须在源图像范围内
    valid_mask = (
        (grid[..., 0] >= -1.0) & (grid[..., 0] <= 1.0) &
        (grid[..., 1] >= -1.0) & (grid[..., 1] <= 1.0)
    ).float().unsqueeze(1)  # [B, 1, H, W]
    
    # 深度必须为正
    valid_depth = (depth_dst > 0).float()
    valid_mask = valid_mask * valid_depth
    
    return warped, valid_mask


def compose_transform_matrix(rotation, translation):
    """
    组合旋转和平移为 4x4 变换矩阵
    
    Args:
        rotation: [B, 3, 3] 旋转矩阵 或 [B, F, 1, 3] axisangle
        translation: [B, 3] 或 [B, F, 1, 3] 平移向量
    
    Returns:
        T: [B, 4, 4] 变换矩阵
    """
    B = rotation.shape[0]
    device = rotation.device
    
    # 处理不同的输入格式
    if rotation.dim() == 4:  # [B, F, 1, 3] axisangle
        rotation = rotation.squeeze(2).squeeze(1)  # [B, 3]
        rotation = axis_angle_to_rotation_matrix(rotation)  # [B, 3, 3]
    elif rotation.dim() == 3 and rotation.shape[-1] == 3:  # [B, F, 3]
        rotation = rotation.squeeze(1)  # [B, 3]
        if rotation.shape[-1] == 3 and rotation.shape[-2] != 3:
            rotation = axis_angle_to_rotation_matrix(rotation)
    
    if translation.dim() == 4:  # [B, F, 1, 3]
        translation = translation.squeeze(2).squeeze(1)  # [B, 3]
    elif translation.dim() == 3:  # [B, F, 3]
        translation = translation.squeeze(1)  # [B, 3]
    
    # 构建 4x4 矩阵
    T = torch.eye(4, device=device, dtype=rotation.dtype).unsqueeze(0).repeat(B, 1, 1)
    T[:, :3, :3] = rotation
    T[:, :3, 3] = translation
    
    return T


def axis_angle_to_rotation_matrix(axis_angle):
    """
    将轴角表示转换为旋转矩阵
    
    使用 Rodrigues 公式:
    R = I + sin(θ) * K + (1 - cos(θ)) * K^2
    其中 K 是轴向量的反对称矩阵
    
    Args:
        axis_angle: [B, 3] 轴角表示
    
    Returns:
        R: [B, 3, 3] 旋转矩阵
    """
    B = axis_angle.shape[0]
    device = axis_angle.device
    dtype = axis_angle.dtype
    
    # 计算角度
    angle = torch.norm(axis_angle, dim=1, keepdim=True)  # [B, 1]
    
    # 归一化轴向量
    axis = axis_angle / (angle + 1e-7)  # [B, 3]
    
    # 计算三角函数
    cos_angle = torch.cos(angle)  # [B, 1]
    sin_angle = torch.sin(angle)  # [B, 1]
    
    # 构建反对称矩阵 K
    zeros = torch.zeros(B, device=device, dtype=dtype)
    K = torch.stack([
        torch.stack([zeros, -axis[:, 2], axis[:, 1]], dim=1),
        torch.stack([axis[:, 2], zeros, -axis[:, 0]], dim=1),
        torch.stack([-axis[:, 1], axis[:, 0], zeros], dim=1)
    ], dim=1)  # [B, 3, 3]
    
    # Rodrigues 公式
    I = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
    R = I + sin_angle.unsqueeze(-1) * K + (
        (1 - cos_angle).unsqueeze(-1) * torch.bmm(K, K)
    )
    
    return R


def rotation_6d_to_matrix(d6):
    """
    将 6D 旋转表示转换为旋转矩阵
    
    使用 Gram-Schmidt 正交化
    参考: Zhou et al. "On the Continuity of Rotation Representations 
          in Neural Networks" CVPR 2019
    
    Args:
        d6: [B, 6] 或 [B, F, 1, 6] 6D 旋转表示
    
    Returns:
        R: [B, 3, 3] 旋转矩阵
    """
    if d6.dim() == 4:  # [B, F, 1, 6]
        d6 = d6.squeeze(2).squeeze(1)  # [B, 6]
    elif d6.dim() == 3:  # [B, F, 6]
        d6 = d6.squeeze(1)
    
    a1, a2 = d6[..., :3], d6[..., 3:]
    
    # Gram-Schmidt 正交化
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    
    return torch.stack((b1, b2, b3), dim=-2)


def svd_orthogonalize(m):
    """
    将 3x3 矩阵正交化到 SO(3)
    
    使用 SVD 分解确保矩阵是有效的旋转矩阵
    
    Args:
        m: [B, 3, 3] 或 [B, F, 1, 9] 矩阵
    
    Returns:
        R: [B, 3, 3] 正交化的旋转矩阵
    """
    if m.dim() == 4:  # [B, F, 1, 9]
        m = m.squeeze(2).squeeze(1).view(-1, 3, 3)  # [B, 3, 3]
    elif m.dim() < 3:
        m = m.reshape((-1, 3, 3))
    
    # 归一化并转置
    m_transpose = F.normalize(m, p=2, dim=-1).transpose(-1, -2)
    
    # SVD 分解
    u, s, v = torch.svd(m_transpose)
    
    # 计算行列式
    det = torch.det(torch.bmm(v, u.transpose(-2, -1)))
    
    # 确保行列式为 +1 (右手坐标系)
    r = torch.bmm(
        torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
        u.transpose(-2, -1)
    )
    
    return r

