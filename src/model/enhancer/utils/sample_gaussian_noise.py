import torch

def sample_so3_gaussian_noise(
    batch_size: int = 1024,
    sigma_deg: float = 3.0,      # ← 你想要的“3度”就填这里
    device: str = 'cpu'
) -> torch.Tensor:
    """
    生成 batch 个服从高斯分布的旋转噪声 ΔR（即 R_noise）。
    核心原理：在 so(3) 李代数上采样 ω ~ N(0, σ² I)，再指数映射到 SO(3)。
    
    参数说明：
        sigma_deg : 李代数噪声标准差（单位：度）
                    默认 3.0 → 约 68% 样本角度 < 6°，最常用设置
        返回: ΔR [B, 3, 3]，满足 d_geo(I, ΔR) 近似高斯
    
    使用示例：
        R_gt      = ...                  # [B, 3, 3] 真实旋转
        R_noise   = sample_so3_gaussian_noise(B, sigma_deg=3.0)
        R_noisy   = R_gt @ R_noise       # 左乘扰动（推荐）
        # 或者 R_noisy = R_noise @ R_gt  # 右乘扰动
    """
    sigma_rad = torch.deg2rad(torch.tensor(sigma_deg, device=device))
    
    # 1. so(3) 李代数高斯采样（这就是“高斯噪声”的本质）
    omega = torch.randn(batch_size, 3, device=device) * sigma_rad   # [B, 3]
    
    # 2. Rodrigues 公式：exp([omega]×)
    theta = torch.norm(omega, dim=-1, keepdim=True)                 # [B, 1]
    axis  = omega / (theta + 1e-8)
    
    # skew-symmetric matrix
    K = torch.zeros(batch_size, 3, 3, device=device)
    K[:, 0, 1] = -axis[:, 2]
    K[:, 0, 2] =  axis[:, 1]
    K[:, 1, 0] =  axis[:, 2]
    K[:, 1, 2] = -axis[:, 0]
    K[:, 2, 0] = -axis[:, 1]
    K[:, 2, 1] =  axis[:, 0]
    
    eye = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)
    sin_theta = torch.sin(theta).unsqueeze(-1)
    cos_theta = torch.cos(theta).unsqueeze(-1)
    
    delta_R = (
        eye +
        sin_theta * K +
        (1 - cos_theta) * (K @ K)
    )
    
    # 小角度保护
    small = theta.squeeze(-1) < 1e-6
    delta_R[small] = eye[small]
    
    return delta_R

import math

def log_var_for_noise(
    noise_type: str = "gaussian",      # "gaussian" 或 "uniform"
    sigma_deg: float = 3.0,            # 高斯噪声的标准差
    max_angle_deg: float = 5.0,        # 均匀噪声的最大角度
    omega: torch.Tensor = None,        # 实例模式：实际采样的轴角向量 [B, 3]
    batch_size: int = 1,
    oracle_mode: str = "fixed",        # "fixed" 或 "instance"
    device: str = "cpu"
) -> torch.Tensor:
    """
    计算旋转噪声的 oracle log variance
    
    Args:
        noise_type: 噪声类型
            - "gaussian": so(3) 李代数高斯噪声
            - "uniform": 测地线距离均匀分布噪声
        sigma_deg: 高斯噪声的标准差（度）
        max_angle_deg: 均匀噪声的最大角度（度）
        omega: 实际采样的轴角向量 [B, 3]（仅 instance 模式需要）
        batch_size: 批次大小（仅 fixed 模式需要）
        oracle_mode: 
            - "fixed": 使用理论方差（所有样本相同）
            - "instance": 使用每个样本的实际值
        device: 设备
    
    Returns:
        log_var_oracle: [B, 3] 对数方差
    """
    
    if oracle_mode == "fixed":
        # 固定模式：使用理论方差
        if noise_type == "gaussian":
            # 高斯噪声：ω ~ N(0, σ² I)
            # 每个分量的方差：Var[ω_i] = σ²
            sigma_rad = math.radians(sigma_deg)
            var_theory = sigma_rad ** 2
            
        elif noise_type == "uniform":
            # 均匀噪声：θ ~ U[0, θ_max], axis ~ Sphere(1)
            # ω = θ · axis
            # Var[ω_i] = E[θ²] · E[n_i²] = (θ_max²/3) · (1/3) = θ_max²/9
            max_angle_rad = math.radians(max_angle_deg)
            var_theory = (max_angle_rad ** 2) / 9.0
            
        else:
            raise ValueError(f"Unknown noise_type: {noise_type}")
        
        log_var_oracle = torch.full(
            (batch_size, 3), 
            math.log(var_theory), 
            device=device
        )
        
    elif oracle_mode == "instance":
        # 实例模式：使用实际采样值
        if omega is None:
            raise ValueError("omega must be provided for instance mode")
        
        # 直接使用每个样本的 ω² 作为方差估计
        var_instance = omega.pow(2).clamp(min=1e-6)
        log_var_oracle = torch.log(var_instance)
        
    else:
        raise ValueError(f"Unknown oracle_mode: {oracle_mode}")
    
    return log_var_oracle