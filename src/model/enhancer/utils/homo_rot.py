import torch
import numpy as np
import cv2
import os
from .transformation_pose import rot_from_axisangle
from einops import rearrange

def denorm_intrinsics_for_feature(K_norm: torch.Tensor, Hf: int, Wf: int) -> torch.Tensor:
    K = K_norm.clone()
    K[..., 0, 0] *= Wf  # fx
    K[..., 1, 1] *= Hf  # fy
    K[..., 0, 2] *= Wf  # cx
    K[..., 1, 2] *= Hf  # cy
    return K


def compute_union_bbox(H, dst_h, dst_w, margin=10):
    """
    计算原始位置和 warped 位置的联合包络框
    
    包络框同时包含:
    1. img1（目标图像）在 img1 坐标系的位置 [0, dst_h-1] × [0, dst_w-1]
    2. img0 经单应变换 H 后在 img1 坐标系的四角点位置
    
    数学公式:
        corners_orig = img1 在 img1 坐标系的角点 
                     = [[0,0], [w-1,0], [0,h-1], [w-1,h-1]]
        corners_warped = img0 经 H 变换后的角点 = H @ corners_img0
        bbox = union(corners_orig, corners_warped) + margin
    
    注意: 假设 img0 和 img1 尺寸相同
    
    Args:
        H: torch.Tensor[B, 3, 3] 单应矩阵 img0->img1
        dst_h: int 目标图像（img1）高度
        dst_w: int 目标图像（img1）宽度
        margin: int 边界余量，避免截断
    
    Returns:
        new_h: int 新画布高度（batch内统一）
        new_w: int 新画布宽度（batch内统一）
        offset_x: torch.Tensor[B] x方向偏移量
        offset_y: torch.Tensor[B] y方向偏移量
    """
    device = H.device
    dtype = H.dtype
    B = H.shape[0]
    
    # 构造原始四角点 [4, 3] in homogeneous coords
    corners_orig = torch.tensor([
        [0.0, 0.0, 1.0],
        [dst_w - 1, 0.0, 1.0],
        [0.0, dst_h - 1, 1.0],
        [dst_w - 1, dst_h - 1, 1.0]
    ], device=device, dtype=dtype)  # [4, 3]
    
    # 扩展到 batch: [B, 4, 3]
    corners_orig = corners_orig.unsqueeze(0).expand(B, -1, -1)
    
    # 应用单应变换: [B, 3, 3] @ [B, 4, 3]^T -> [B, 3, 4]
    corners_warped = torch.bmm(H, corners_orig.transpose(1, 2))
    # [B, 3, 4] -> [B, 4, 3]
    corners_warped = corners_warped.transpose(1, 2)
    
    # 归一化齐次坐标，注意处理负的z值
    z = corners_warped[..., 2:3]
    # 过滤掉接近零或负值的点（这些点在相机背后或无穷远处）
    # z 必须为正值：负值表示点在相机背后，物理上不可见
    valid_mask = z > 1e-6  # 只接受正值且不接近零
    z_safe = torch.where(valid_mask, z, torch.ones_like(z))
    corners_warped_norm = corners_warped / z_safe  # [B, 4, 3]
    
    # 过滤无效点（z接近0或为负）
    # 对于无效点，使用原始角点的值
    corners_warped_final = torch.where(
        valid_mask.expand_as(corners_warped_norm),
        corners_warped_norm,
        corners_orig  # 无效点用原始点代替
    )
    
    # 分别计算 img1 和 warped img0 的边界
    img1_min_x = (0.0 - margin) * torch.ones(
        B, device=device, dtype=dtype
    )
    img1_max_x = (dst_w - 1 + margin) * torch.ones(
        B, device=device, dtype=dtype
    )
    img1_min_y = (0.0 - margin) * torch.ones(
        B, device=device, dtype=dtype
    )
    img1_max_y = (dst_h - 1 + margin) * torch.ones(
        B, device=device, dtype=dtype
    )
    
    img0w_min_x = corners_warped_final[..., 0].min(dim=1)[0] - margin
    img0w_max_x = corners_warped_final[..., 0].max(dim=1)[0] + margin
    img0w_min_y = corners_warped_final[..., 1].min(dim=1)[0] - margin
    img0w_max_y = corners_warped_final[..., 1].max(dim=1)[0] + margin
    
    # 计算联合边界（理想情况）
    ideal_min_x = torch.min(img1_min_x, img0w_min_x)
    ideal_max_x = torch.max(img1_max_x, img0w_max_x)
    ideal_min_y = torch.min(img1_min_y, img0w_min_y)
    ideal_max_y = torch.max(img1_max_y, img0w_max_y)
    
    # 计算理想尺寸
    ideal_w = (ideal_max_x - ideal_min_x).ceil()
    ideal_h = (ideal_max_y - ideal_min_y).ceil()
    
    # 添加安全限制：防止过大的尺寸
    max_w_allowed = dst_w * 2
    max_h_allowed = dst_h * 2
    
    # 智能 clamp：优先保证 img1 完整
    final_min_x = ideal_min_x.clone()
    final_max_x = ideal_max_x.clone()
    final_min_y = ideal_min_y.clone()
    final_max_y = ideal_max_y.clone()
    
    # 处理宽度超限
    needs_clamp_w = ideal_w > max_w_allowed
    if needs_clamp_w.any():
        for i in range(B):
            if needs_clamp_w[i]:
                # 确保 img1 完整：[img1_min_x, img1_max_x]
                img1_w = (img1_max_x[i] - img1_min_x[i]).ceil()
                
                if img1_w > max_w_allowed:
                    # img1 本身超限（极少见），只保留 img1
                    final_min_x[i] = img1_min_x[i]
                    final_max_x[i] = img1_min_x[i] + max_w_allowed
                else:
                    # 优先保证 img1 完整，剩余空间分配给 img0w
                    # 策略：以 img1 为中心，尽可能包含 img0w
                    final_min_x[i] = img1_min_x[i]
                    final_max_x[i] = img1_min_x[i] + max_w_allowed
                    
                    # 如果可以向左扩展以包含更多 img0w，则调整
                    if img0w_min_x[i] < final_min_x[i]:
                        shift = min(
                            final_min_x[i] - img0w_min_x[i],
                            max_w_allowed - img1_w
                        )
                        final_min_x[i] = final_min_x[i] - shift
                        final_max_x[i] = final_max_x[i] - shift
    
    # 处理高度超限
    needs_clamp_h = ideal_h > max_h_allowed
    if needs_clamp_h.any():
        for i in range(B):
            if needs_clamp_h[i]:
                # 确保 img1 完整：[img1_min_y, img1_max_y]
                img1_h = (img1_max_y[i] - img1_min_y[i]).ceil()
                
                if img1_h > max_h_allowed:
                    # img1 本身超限（极少见），只保留 img1
                    final_min_y[i] = img1_min_y[i]
                    final_max_y[i] = img1_min_y[i] + max_h_allowed
                else:
                    # 优先保证 img1 完整，剩余空间分配给 img0w
                    final_min_y[i] = img1_min_y[i]
                    final_max_y[i] = img1_min_y[i] + max_h_allowed
                    
                    # 如果可以向上扩展以包含更多 img0w，则调整
                    if img0w_min_y[i] < final_min_y[i]:
                        shift = min(
                            final_min_y[i] - img0w_min_y[i],
                            max_h_allowed - img1_h
                        )
                        final_min_y[i] = final_min_y[i] - shift
                        final_max_y[i] = final_max_y[i] - shift
    
    # 计算每个 batch 的新尺寸
    new_w_per_batch = (final_max_x - final_min_x).ceil()
    new_h_per_batch = (final_max_y - final_min_y).ceil()
    
    # 统一 batch 内尺寸（取最大值）
    new_w = int(new_w_per_batch.max().item())
    new_h = int(new_h_per_batch.max().item())
    
    # 偏移量（负的最小值，与最终边界一致）
    offset_x = -final_min_x  # [B]
    offset_y = -final_min_y  # [B]
    
    return new_h, new_w, offset_x, offset_y


def pad_features_to_match(features1, metadata):
    """
    将 features1 padding 到与动态 warped features 相同尺寸
    
    坐标变换逻辑：
    - H 是从 img0 坐标系 → img1 坐标系的单应矩阵
    - compute_union_bbox 计算包含 img1 和 warped img0 的联合包络框
    - offset 将联合包络的最小点移到新画布原点
    - img1 在 img1 坐标系的 [0,0] → 新画布的 [offset_x, offset_y]
    - img0 通过 H_adj = T @ H 自动平移到正确位置
    
    Args:
        features1: torch.Tensor[B, C, H, W] img1 特征
        metadata: dict 包含:
            - 'offset_x', 'offset_y': 每样本偏移 [B]
            - 'max_offset_x', 'max_offset_y': batch内最大偏移（优先使用）
            - 'new_h', 'new_w': 新画布尺寸
    
    Returns:
        padded: torch.Tensor[B, C, new_h, new_w] padding后特征
        mask: torch.Tensor[B, 1, new_h, new_w] 有效区域掩码
    
    注意:
        优先使用 metadata 中的 max_offset（如果存在），确保与
        homo_rot_features_indoor 中的内参调整完全一致。
    """
    import torch.nn.functional as F
    
    B, C, H, W = features1.shape
    device = features1.device
    dtype = features1.dtype
    
    # 提取元数据
    new_h = metadata['new_h']  # int
    new_w = metadata['new_w']  # int
    offset_x = metadata['offset_x']  # torch.Tensor[B]
    offset_y = metadata['offset_y']  # torch.Tensor[B]
    
    # 优先使用 metadata 中存储的 max_offset（如果有）
    # 这确保与 homo_rot_features_indoor 中的内参调整完全一致
    max_offset_x = metadata.get('max_offset_x', None)
    max_offset_y = metadata.get('max_offset_y', None)
    
    if max_offset_x is None:
        # 回退到计算 batch 内最大 offset
        max_offset_x = int(offset_x.max().item())
    else:
        max_offset_x = int(max_offset_x.item())
    
    if max_offset_y is None:
        max_offset_y = int(offset_y.max().item())
    else:
        max_offset_y = int(max_offset_y.item())
    
    # img1 在 img1 坐标系的 [0,0] → 新画布的 [max_offset_x, 
    # max_offset_y]
    pad_left = max_offset_x
    pad_top = max_offset_y
    pad_right = new_w - W - max_offset_x
    pad_bottom = new_h - H - max_offset_y
    
    # 安全检查：确保 padding 值非负
    # 如果 padding 值无效（通常是因为画布尺寸被限制导致的），
    # 回退到原始行为：img1 从 (0, 0) 开始
    if (pad_left < 0 or pad_right < 0 or 
        pad_top < 0 or pad_bottom < 0):
        # 回退到原始行为：img1 从画布原点开始
        pad_left = 0
        pad_top = 0
        pad_right = new_w - W
        pad_bottom = new_h - H
        
        # 再次检查（如果仍然无效则说明画布尺寸本身有问题）
        if pad_right < 0 or pad_bottom < 0:
            raise ValueError(
                f"新画布尺寸 ({new_h}, {new_w}) 小于 features1 尺寸 "
                f"({H}, {W})，无法进行 padding"
            )
    
    # F.pad 的顺序是 (left, right, top, bottom)
    padded = F.pad(features1, 
                   (pad_left, pad_right, pad_top, pad_bottom), 
                   mode='constant', value=0.0)
    
    # 生成有效区域 mask
    mask = torch.zeros(B, 1, new_h, new_w, 
                       device=device, dtype=dtype)
    mask[:, :, pad_top:pad_top+H, pad_left:pad_left+W] = 1.0
    
    return padded, mask


def rotation_matrix_to_euler_xyz(R):
    """
    从旋转矩阵提取欧拉角（XYZ 顺序）
    
    Args:
        R: (3, 3) 旋转矩阵
    
    Returns:
        alpha: 绕 X 轴旋转角度（弧度）
        beta: 绕 Y 轴旋转角度（弧度）
        gamma: 绕 Z 轴旋转角度（弧度）
    
    公式：
        R = Rz(γ) · Ry(β) · Rx(α)
        展开后：R[2,0] = -sin(β), R[2,1] = sin(α)cos(β), 
                R[2,2] = cos(α)cos(β)
        提取：beta = arcsin(-R[2,0])
              alpha = atan2(R[2,1], R[2,2])
              gamma = atan2(R[1,0], R[0,0])
    
    参考：
        https://www.geometrictools.com/Documentation/EulerAngles.pdf
    """
    # beta = arcsin(-R[2,0])
    beta = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    
    # 检查万向锁
    if np.abs(np.cos(beta)) > 1e-6:
        # 常规情况
        alpha = np.arctan2(R[2, 1], R[2, 2])
        gamma = np.arctan2(R[1, 0], R[0, 0])
    else:
        # 万向锁：beta = ±90°
        # 当 beta = ±90° 时，只能确定 alpha ± gamma 的组合
        # 约定 gamma = 0，求 alpha
        alpha = np.arctan2(-R[0, 1], R[1, 1])
        gamma = 0.0
    
    return alpha, beta, gamma


def euler_to_rotation_matrix(alpha, beta, gamma):
    """
    从欧拉角构建旋转矩阵（XYZ 顺序）
    
    Args:
        alpha: 绕 X 轴旋转角度（弧度）
        beta: 绕 Y 轴旋转角度（弧度）
        gamma: 绕 Z 轴旋转角度（弧度）
    
    Returns:
        R: (3, 3) 旋转矩阵，R = Rz · Ry · Rx
    
    公式：
        Rx(α) = [[1,      0,       0    ],
                 [0, cos(α), -sin(α)],
                 [0, sin(α),  cos(α)]]
        
        Ry(β) = [[ cos(β), 0, sin(β)],
                 [    0,    1,    0   ],
                 [-sin(β), 0, cos(β)]]
        
        Rz(γ) = [[cos(γ), -sin(γ), 0],
                 [sin(γ),  cos(γ), 0],
                 [   0,       0,     1]]
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    
    # Rx
    Rx = np.array([[1,  0,   0],
                   [0, ca, -sa],
                   [0, sa,  ca]])
    
    # Ry
    Ry = np.array([[ cb, 0, sb],
                   [  0, 1,  0],
                   [-sb, 0, cb]])
    
    # Rz
    Rz = np.array([[cg, -sg, 0],
                   [sg,  cg, 0],
                   [ 0,   0, 1]])
    
    # R = Rz · Ry · Rx
    R = Rz @ Ry @ Rx
    return R


def _visualize_euler_decomposition(
    img0, img1, K0, K1, R, alpha, save_path
):
    """
    可视化欧拉角分解的单应变换
    
    分别显示绕 X、Y、Z 轴旋转的效果，以及 X+Z 组合效果
    
    Args:
        img0: numpy (H, W, 3), [0, 1]
        img1: numpy (H, W, 3), [0, 1]
        K0: numpy (3, 3), 像素内参
        K1: numpy (3, 3), 像素内参
        R: numpy (3, 3), 旋转矩阵
        alpha: float, 叠加透明度
        save_path: str, 保存路径
    """
    # 提取欧拉角
    angle_x, angle_y, angle_z = rotation_matrix_to_euler_xyz(R)
    
    print(f"\n欧拉角分解 (XYZ 顺序):")
    print(f"  Pitch (X轴): {np.rad2deg(angle_x):6.2f}°")
    print(f"  Yaw   (Y轴): {np.rad2deg(angle_y):6.2f}°")
    print(f"  Roll  (Z轴): {np.rad2deg(angle_z):6.2f}°")
    
    h, w = img1.shape[:2]
    
    # 构建单轴旋转矩阵
    Rx = euler_to_rotation_matrix(angle_x, 0, 0)
    Ry = euler_to_rotation_matrix(0, angle_y, 0)
    Rz = euler_to_rotation_matrix(0, 0, angle_z)
    Rxz = euler_to_rotation_matrix(angle_x, 0, angle_z)  # X+Z 组合
    
    # 计算单应矩阵
    Hx = K1 @ Rx @ np.linalg.inv(K0)
    Hy = K1 @ Ry @ np.linalg.inv(K0)
    Hz = K1 @ Rz @ np.linalg.inv(K0)
    Hxz = K1 @ Rxz @ np.linalg.inv(K0)  # X+Z 组合
    
    # Warp 图像
    warped_x = cv2.warpPerspective(
        img0, Hx.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR
    )
    warped_y = cv2.warpPerspective(
        img0, Hy.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR
    )
    warped_z = cv2.warpPerspective(
        img0, Hz.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR
    )
    warped_xz = cv2.warpPerspective(
        img0, Hxz.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR
    )
    
    # 叠加可视化
    overlay_x = np.clip(
        alpha * warped_x + (1.0 - alpha) * img1, 0.0, 1.0
    )
    overlay_y = np.clip(
        alpha * warped_y + (1.0 - alpha) * img1, 0.0, 1.0
    )
    overlay_z = np.clip(
        alpha * warped_z + (1.0 - alpha) * img1, 0.0, 1.0
    )
    overlay_xz = np.clip(
        alpha * warped_xz + (1.0 - alpha) * img1, 0.0, 1.0
    )
    
    # 添加文字标注
    def add_text(img, text):
        img_labeled = (img * 255.0).astype(np.uint8).copy()
        cv2.putText(
            img_labeled, text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        return img_labeled.astype(np.float32) / 255.0
    
    # 创建 4x4 网格布局
    # 行1: X轴（Pitch）
    row1 = np.concatenate([
        add_text(img1, "Target"),
        add_text(warped_x, f"Rx ({np.rad2deg(angle_x):.1f}deg)"),
        add_text(overlay_x, "Overlay X"),
        add_text(img0, "Source")
    ], axis=1)
    
    # 行2: Y轴（Yaw）
    row2 = np.concatenate([
        add_text(img1, "Target"),
        add_text(warped_y, f"Ry ({np.rad2deg(angle_y):.1f}deg)"),
        add_text(overlay_y, "Overlay Y"),
        add_text(img0, "Source")
    ], axis=1)
    
    # 行3: Z轴（Roll）
    row3 = np.concatenate([
        add_text(img1, "Target"),
        add_text(warped_z, f"Rz ({np.rad2deg(angle_z):.1f}deg)"),
        add_text(overlay_z, "Overlay Z"),
        add_text(img0, "Source")
    ], axis=1)
    
    # 行4: X+Z 组合（排除 Y 轴）
    row4 = np.concatenate([
        add_text(img1, "Target"),
        add_text(warped_xz, "Rz*Rx (no Yaw)"),
        add_text(overlay_xz, "Overlay X+Z"),
        add_text(img0, "Source")
    ], axis=1)
    
    # 垂直拼接
    grid = np.concatenate([row1, row2, row3, row4], axis=0)
    
    # 保存
    root, ext = os.path.splitext(save_path)
    euler_path = f"{root}_euler_decomp{ext}"
    cv2.imwrite(euler_path, (grid * 255.0).astype(np.uint8))
    print(f"  已保存欧拉角分解可视化: {euler_path}")
    
    # 可选：保存单独文件
    cv2.imwrite(
        f"{root}_euler_x{ext}",
        (overlay_x * 255.0).astype(np.uint8)
    )
    cv2.imwrite(
        f"{root}_euler_y{ext}",
        (overlay_y * 255.0).astype(np.uint8)
    )
    cv2.imwrite(
        f"{root}_euler_z{ext}",
        (overlay_z * 255.0).astype(np.uint8)
    )
    cv2.imwrite(
        f"{root}_euler_xz{ext}",  # X+Z 组合
        (overlay_xz * 255.0).astype(np.uint8)
    )


def homo_rot(image0,
             image1,
             K0,
             K1,
             T_0to1,
             return_all=False,
             save_path=None,
             alpha=0.5,
             flow12=None,
             flow21=None,
             visualize_euler_decomp=False):
        """
        可视化纯旋转单应变换
        
        Args:
            image0: torch.Tensor[C,H,W] 或 numpy.ndarray[H,W,3/1]
            image1: torch.Tensor[C,H,W] 或 numpy.ndarray[H,W,3/1]
            K0: torch.Tensor[3,3] 或 numpy.ndarray[3,3]   归一化内参
            K1: torch.Tensor[3,3] 或 numpy.ndarray[3,3]   归一化内参
            T_0to1: torch.Tensor[4,4] 或 numpy.ndarray[4,4]   相对位姿
            return_all: 是否返回所有中间结果
            save_path: 保存路径
            alpha: 叠加透明度
            flow12: 可选光流
            flow21: 可选光流
            visualize_euler_decomp: 是否可视化欧拉角分解
                                   (X/Y/Z 轴 + X+Z 组合)
        """
        def to_numpy_image(img):
            if torch.is_tensor(img):
                img_np = img.detach().cpu().numpy()
                if img_np.ndim == 3:  # C,H,W -> H,W,C
                    img_np = np.transpose(img_np, (1, 2, 0))
            else:
                img_np = img
            # 统一为 float32, [0,1]
            if img_np.dtype != np.float32:
                img_np = img_np.astype(np.float32)
            if img_np.max() > 1.5:  # 认为是 [0,255]
                img_np = img_np / 255.0
            return img_np

        def to_numpy_matrix(m):
            if torch.is_tensor(m):
                return m.detach().cpu().numpy()
            return m

        img0 = to_numpy_image(image0)
        img1 = to_numpy_image(image1)

        # 保证三通道便于可视化
        if img0.ndim == 2:
            img0 = np.repeat(img0[..., None], 3, axis=2)
        if img1.ndim == 2:
            img1 = np.repeat(img1[..., None], 3, axis=2)

        H0, W0 = img0.shape[:2]
        H1, W1 = img1.shape[:2]
        K0_np = to_numpy_matrix(K0)
        K1_np = to_numpy_matrix(K1)
        # 归一化内参到像素内参
        K0_np = K0_np * np.array([[W0, 0, W0], [0, H0, H0], [0, 0, 1]])
        K1_np = K1_np * np.array([[W1, 0, W1], [0, H1, H1], [0, 0, 1]])
        T_np = to_numpy_matrix(T_0to1)

        R = T_np[:3, :3]
        # 纯旋转单应矩阵: H = K1 * R * K0^{-1}
        H = K1_np @ R @ np.linalg.inv(K0_np)

        h, w = img1.shape[0], img1.shape[1]
        warped0 = cv2.warpPerspective(img0, H.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR)

        # 叠加可视化
        overlay = np.clip(alpha * warped0 + (1.0 - alpha) * img1, 0.0, 1.0)

        # 拼贴: 原图0, 目标图1, 扭正后的0, overlay
        try:
            tile = np.concatenate([img0, img1, warped0, overlay], axis=1)
        except Exception:
            # 如尺寸不一致则只拼接 img1 与 warped0
            tile = np.concatenate([img1, warped0, overlay], axis=1)

        if save_path is not None:
            cv2.imwrite(save_path, (tile * 255.0).astype(np.uint8))
        
        # 欧拉角分解可视化（可选）
        if visualize_euler_decomp and save_path is not None:
            _visualize_euler_decomposition(
                img0, img1, K0_np, K1_np, R, alpha, save_path
            )

        # 基于光流的可视化（可选）
        # 工具函数：转换与缩放 flow 到目标分辨率
        def flow_to_hw2_numpy(flow):
            if flow is None:
                return None
            if torch.is_tensor(flow):
                f = flow.detach().cpu().numpy()
            else:
                f = flow
            # 兼容 [2,H,W] / [H,W,2]
            if f.ndim == 3 and f.shape[0] == 2:
                f = np.transpose(f, (1, 2, 0))
            f = f.astype(np.float32)
            return f

        def resize_flow_to(flow_hw2, th, tw):
            hf, wf = flow_hw2.shape[:2]
            if hf == th and wf == tw:
                return flow_hw2
            sx = float(tw) / float(max(1, wf))
            sy = float(th) / float(max(1, hf))
            dx = cv2.resize(flow_hw2[..., 0], (tw, th), interpolation=cv2.INTER_LINEAR)
            dy = cv2.resize(flow_hw2[..., 1], (tw, th), interpolation=cv2.INTER_LINEAR)
            dx = dx * sx
            dy = dy * sy
            return np.stack([dx, dy], axis=-1)

        def warp_by_backflow(src_img, flow_tgt2src_hw2):
            th, tw = flow_tgt2src_hw2.shape[:2]
            grid_x = np.tile(np.arange(tw, dtype=np.float32), (th, 1))
            grid_y = np.tile(np.arange(th, dtype=np.float32).reshape(-1, 1),
                             (1, tw))
            map_x = (grid_x + flow_tgt2src_hw2[..., 0]).astype(np.float32)
            map_y = (grid_y + flow_tgt2src_hw2[..., 1]).astype(np.float32)
            warped = cv2.remap(src_img, map_x, map_y,
                               interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0.0, 0.0, 0.0))
            return warped

        # 使用 flow21 将 img0 warp 到 img1 分辨率
        if flow21 is not None and save_path is not None:
            f21 = flow_to_hw2_numpy(flow21)
            if f21 is not None:
                f21 = resize_flow_to(f21, H1, W1)
                warped0_f21 = warp_by_backflow(warped0, f21)
                overlay_f21 = np.clip(alpha * warped0_f21 + (1.0 - alpha) * img1,
                                      0.0, 1.0)
                try:
                    tile21 = np.concatenate([img1, warped0_f21, overlay_f21],
                                            axis=1)
                except Exception:
                    tile21 = overlay_f21
                root, ext = os.path.splitext(save_path)
                save21 = f"{root}_flow21{ext}"
                cv2.imwrite(save21, (tile21 * 255.0).astype(np.uint8))

        # 使用 flow12 将 img1 warp 到 img0 分辨率
        if flow12 is not None and save_path is not None:
            f12 = flow_to_hw2_numpy(flow12)
            if f12 is not None:
                # 目标是 warped0 的坐标系，其分辨率与 img1 相同
                f12 = resize_flow_to(f12, H1, W1)
                warped1_f12 = warp_by_backflow(img1, f12)
                overlay_f12 = np.clip(alpha * warped1_f12 + (1.0 - alpha) * warped0,
                                      0.0, 1.0)
                try:
                    tile12 = np.concatenate([warped0, warped1_f12, overlay_f12],
                                            axis=1)
                except Exception:
                    tile12 = overlay_f12
                root, ext = os.path.splitext(save_path)
                save12 = f"{root}_flow12{ext}"
                cv2.imwrite(save12, (tile12 * 255.0).astype(np.uint8))

        if return_all:
            return warped0, overlay, H
        return warped0

def homo_rot_features(features0, K0, K1, axisangle, R_gt=None):
    """
    Args:
        features0: torch.Tensor[B, C, H, W]
        features1: torch.Tensor[B, C, H, W]
        K0: torch.Tensor[B, 3, 3]
        K1: torch.Tensor[B, 3, 3]
        T_0to1: torch.Tensor[B, 4, 4]
    """
    from .wrap_persepective_torch import warp_perspective_torch
    
    if R_gt is not None:
        R = R_gt
    else:
        R = rot_from_axisangle(axisangle)[..., :3, :3]
    h, w = features0.shape[2], features0.shape[3]
    K0_px = denorm_intrinsics_for_feature(K0, h, w)
    K1_px = denorm_intrinsics_for_feature(K1, h, w)
    H = K1_px @ R @ K0_px.inverse()
    wraped, valid = warp_perspective_torch(features0, H, (h, w))    
    return wraped, valid

def homo_rot_features_indoor(
    features0, K0, K1, axisangle, R_gt=None, 
    use_dynamic_size=False, margin=0
):
    """
    室内场景单应变换，支持动态尺寸
    
    当 use_dynamic_size=True 时，计算包含原始和warped位置的
    包络框，在扩大画布上生成warped特征。
    
    数学原理:
        H = K1 @ R @ K0^{-1}  (旋转单应矩阵)
        
    Args:
        features0: [B, C, H, W] 源特征
        K0, K1: [B, 3, 3] 归一化内参
        axisangle: [B, 3] 轴角（如果R_gt为None）
        R_gt: [B, 3, 3] 旋转矩阵（可选，优先使用）
        use_dynamic_size: bool 是否启用动态尺寸
        margin: int 边界余量
    
    Returns:
        若 use_dynamic_size=True:
            warped: [B,C,new_h,new_w] 变换后特征
            valid: [B,1,new_h,new_w] 有效掩码
            metadata: dict 包含:
                - 'new_h', 'new_w': 新画布尺寸（batch内统一）
                - 'offset_x', 'offset_y': 每样本的实际偏移 [B]
                - 'max_offset_x', 'max_offset_y': batch内最大偏移
                  (用于内参调整和padding，确保一致性)
                - 'orig_h', 'orig_w': 原始尺寸
                - 'K1_adjusted_norm': K1在新画布的归一化内参 [B,3,3]
                  使用max_offset调整，与padding位置一致
                  
            性能优化说明：
                只返回实际使用的 K1_adjusted_norm，删除了未使用的:
                K0_adjusted_norm, K1_adjusted(像素), K0_adjusted(像素),
                K1_orig, K0_orig
                这将内参计算开销从 4×clone+8×除法 降低到 1×clone+4×除法
        否则:
            warped: [B,C,H,W]
            valid: [B,1,H,W]
    
    注意:
        为保持batch内一致性，内参调整和padding都使用max_offset。
        这确保光心位置与实际图像位置完全匹配。
    """
    from .wrap_persepective_torch import (
        warp_perspective_torch_dynamic,
        warp_perspective_torch
    )
    
    # 计算旋转矩阵
    if R_gt is not None:
        R = R_gt
    else:
        R = rot_from_axisangle(axisangle)[..., :3, :3]
    
    h, w = features0.shape[2], features0.shape[3]
    K0_px = denorm_intrinsics_for_feature(K0, h, w)
    K1_px = denorm_intrinsics_for_feature(K1, h, w)
    
    # 计算单应矩阵
    H = K1_px @ R @ K0_px.inverse()
    
    # 根据 use_dynamic_size 选择变换方式
    if use_dynamic_size:
        warped, valid, metadata = warp_perspective_torch_dynamic(
            features0, H, margin=margin
        )
        
        # 调整内参以匹配新画布坐标系
        # 关键理解：warped_img0 和 img1_padded 在新画布中共享 K1 的几何
        # 光心需要平移：cx' = cx + offset_x, cy' = cy + offset_y
        B = K0_px.shape[0]
        offset_x = metadata['offset_x']  # [B] 每样本的实际 offset
        offset_y = metadata['offset_y']  # [B]
        
        # ===== 关键修复：使用 max_offset 保持一致性 =====
        # 与 pad_features_to_match 保持相同的逻辑
        # Batch 内所有样本必须使用统一的 offset，确保内参与 padding 位置匹配
        max_offset_x = offset_x.max()  # scalar tensor
        max_offset_y = offset_y.max()  # scalar tensor
        
        # 存储统一的 offset 用于验证和调试
        metadata['max_offset_x'] = max_offset_x
        metadata['max_offset_y'] = max_offset_y
        
        # 性能优化：只计算实际使用的 K1_adjusted_norm
        # 代码分析显示 K0_adjusted_norm, K1_adjusted(像素), K0_adjusted(像素)
        # K1_orig, K0_orig 均未被使用，删除以提升性能
        new_h = metadata.get('new_h', h)
        new_w = metadata.get('new_w', w)
        
        # 直接计算归一化内参（1次clone + 4次除法）
        K1_adjusted_norm = K1_px.clone()
        K1_adjusted_norm[:, 0, 2] = (K1_px[:, 0, 2] + max_offset_x) / new_w
        K1_adjusted_norm[:, 1, 2] = (K1_px[:, 1, 2] + max_offset_y) / new_h
        K1_adjusted_norm[:, 0, 0] = K1_px[:, 0, 0] / new_w  # fx
        K1_adjusted_norm[:, 1, 1] = K1_px[:, 1, 1] / new_h  # fy
        
        # 只存储实际使用的内参
        metadata['K1_adjusted_norm'] = K1_adjusted_norm  # [B, 3, 3] 归一化
        
        return warped, valid, metadata
    else:
        # 保持原有行为
        warped, valid = warp_perspective_torch(features0, H, (h, w))
        return warped, valid, None