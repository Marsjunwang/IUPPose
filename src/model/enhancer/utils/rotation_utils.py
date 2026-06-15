"""
旋转分量提取工具

提供从不同旋转表示中提取深度轴旋转分量的函数。
"""
import torch
import torch.nn.functional as F


def extract_yaw_from_axisangle(
    axisangle: torch.Tensor
) -> torch.Tensor:
    """
    从轴角向量提取深度轴旋转分量（z轴）
    
    在相机坐标系中，z轴是深度方向。绕z轴旋转使图像在平面内旋转，
    不会产生透视变形，适合作为第一阶段的粗旋转估计。
    
    Args:
        axisangle: 轴角向量，shape为[B, F, 1, 3]或[B, 3]
    
    Returns:
        depth_only: 与输入相同shape，但只保留z轴分量，即[0, 0, θ]
    """
    # 创建mask：只保留z轴分量（深度轴）
    mask = torch.tensor(
        [0.0, 0.0, 1.0],
        device=axisangle.device,
        dtype=axisangle.dtype
    )
    
    # 广播到正确维度
    while mask.dim() < axisangle.dim():
        mask = mask.unsqueeze(0)
    
    return axisangle * mask


def extract_yaw_from_rotation_matrix(
    R: torch.Tensor
) -> torch.Tensor:
    """
    从旋转矩阵提取深度轴旋转分量的轴角表示
    
    使用公式: angle = atan2(R[1,0], R[0,0])
    对于Rz(γ)旋转矩阵，R[1,0]=sin(γ), R[0,0]=cos(γ)
    
    绕z轴旋转（深度轴）的优势：
    - 图像只在平面内旋转，不改变像素的深度
    - warp时不会产生out-of-bounds问题
    - 适合室内场景的相机运动（主要是平移+平面旋转）
    
    参考: 旋转矩阵到欧拉角的分解公式
    https://en.wikipedia.org/wiki/Euler_angles
    
    Args:
        R: 旋转矩阵，shape为[B, 3, 3]
    
    Returns:
        depth_axisangle: 只包含深度轴旋转的轴角向量，
                         shape为[B, 3]，格式为[0, 0, θ]
    """
    # 从旋转矩阵提取绕z轴的角度
    # Rz矩阵: R[1,0]=sin(angle), R[0,0]=cos(angle)
    angle = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    
    # 构造轴角向量 [0, 0, angle]
    depth_axisangle = torch.zeros(
        R.shape[0], 3,
        device=R.device,
        dtype=R.dtype
    )
    depth_axisangle[:, 2] = angle
    
    return depth_axisangle


def extract_yaw_rotation_matrix(
    R: torch.Tensor
) -> torch.Tensor:
    """
    从旋转矩阵分解出只包含深度轴旋转分量的旋转矩阵
    
    使用公式:
        angle = atan2(R[1,0], R[0,0])
        R_z = [[cos(angle), -sin(angle), 0],
               [sin(angle),  cos(angle), 0],
               [    0,            0,      1]]
    
    这是绕z轴旋转的标准旋转矩阵形式（Rz）。
    
    绕深度轴旋转的特点：
    - 保持深度不变（z坐标不变）
    - 图像平面内的旋转，适合warp操作
    - 不会引入透视变形
    
    参考: Euler角分解和旋转矩阵构造
    https://en.wikipedia.org/wiki/Euler_angles
    
    Args:
        R: 旋转矩阵，shape为[B, 3, 3]
    
    Returns:
        R_z: 只包含深度轴旋转的矩阵，shape为[B, 3, 3]
    """
    # 从旋转矩阵提取绕z轴的角度
    # Rz矩阵: R[1,0]=sin(angle), R[0,0]=cos(angle)
    angle = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    
    # 计算cos和sin
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    
    # 构造绕z轴旋转的矩阵
    B = R.shape[0]
    R_z = torch.zeros(
        B, 3, 3,
        device=R.device,
        dtype=R.dtype
    )
    
    # 填充旋转矩阵元素（Rz形式）
    # 第一行: [cos(angle), -sin(angle), 0]
    R_z[:, 0, 0] = cos_angle
    R_z[:, 0, 1] = -sin_angle
    
    # 第二行: [sin(angle), cos(angle), 0]
    R_z[:, 1, 0] = sin_angle
    R_z[:, 1, 1] = cos_angle
    
    # 第三行: [0, 0, 1]
    R_z[:, 2, 2] = 1.0
    
    return R_z
