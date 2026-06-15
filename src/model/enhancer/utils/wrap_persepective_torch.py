import torch
import torch.nn.functional as F
import numpy as np
import cv2
from src.utils.numerical_ops import inverse_with_fp32_fallback
from .homo_rot import compute_union_bbox

def warp_perspective_torch(
    image: torch.Tensor,           # [B,C,Hs,Ws] 或 [C,Hs,Ws]
    H: torch.Tensor,               # [B,3,3] 或 [3,3]，表示 src->dst
    out_size: tuple[int, int],     # (Ht, Wt)
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 规范 batch 维
    if image.dim() == 3:
        image = image.unsqueeze(0)   # -> [1,C,Hs,Ws]
    if H.dim() == 2:
        H = H.unsqueeze(0)           # -> [1,3,3]
    B, C, Hs, Ws = image.shape
    Ht, Wt = out_size
    device = image.device
    dtype = image.dtype

    # 构建目标网格 (像素坐标)
    ys, xs = torch.meshgrid(
        torch.arange(Ht, device=device, dtype=dtype),
        torch.arange(Wt, device=device, dtype=dtype),
        indexing="ij"
    )
    ones = torch.ones_like(xs)
    x_dst = torch.stack([xs, ys, ones], dim=-1)              # [Ht,Wt,3]
    x_dst = x_dst.view(1, Ht*Wt, 3).repeat(B, 1, 1)          # [B,Ht*Wt,3]

    # H 表示 src->dst，因此用 H^{-1} 将 dst→src
    # Use FP32-fallback inverse for FP16/BF16 support
    H_inv = inverse_with_fp32_fallback(H)
    x_src = x_dst @ H_inv.transpose(1, 2)  # [B,Ht*Wt,3]
    x_src = x_src / (x_src[..., 2:3].clamp_min(1e-8))  # 归一化齐次

    x = x_src[..., 0].view(B, Ht, Wt)
    y = x_src[..., 1].view(B, Ht, Wt)
    
    # 安全处理：clip极值，避免Inf导致NaN
    # FP16最大值约65504，保守clip到±10000
    max_val = 10000.0 if dtype == torch.float16 else 1e6
    x = torch.clamp(x, -max_val, max_val)
    y = torch.clamp(y, -max_val, max_val)

    # 像素坐标 → grid_sample 归一化坐标
    if align_corners:
        x_norm = (2.0 * x / (Ws - 1)) - 1.0
        y_norm = (2.0 * y / (Hs - 1)) - 1.0
    else:
        x_norm = (2.0 * (x + 0.5) / Ws) - 1.0
        y_norm = (2.0 * (y + 0.5) / Hs) - 1.0
    
    # 再次clip归一化坐标，确保在合理范围
    # grid_sample允许超出[-1,1]，但极值会导致NaN
    x_norm = torch.clamp(x_norm, -100.0, 100.0)
    y_norm = torch.clamp(y_norm, -100.0, 100.0)
    
    # 替换任何残留的Inf/NaN为0（边界外）
    x_norm = torch.where(torch.isfinite(x_norm), x_norm, torch.zeros_like(x_norm))
    y_norm = torch.where(torch.isfinite(y_norm), y_norm, torch.zeros_like(y_norm))

    grid = torch.stack([x_norm, y_norm], dim=-1)              # [B,Ht,Wt,2]

    # 采样（对 image 与 grid 都可反传）
    # grid_sample on CUDA doesn't support BF16, use FP32 fallback
    image_orig_dtype = image.dtype
    grid_orig_dtype = grid.dtype
    
    if image.dtype == torch.bfloat16:
        image = image.float()
    if grid.dtype == torch.bfloat16:
        grid = grid.float()
    
    warped = F.grid_sample(
        image, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners
    )
    
    # Convert back to original dtype
    if image_orig_dtype == torch.bfloat16:
        warped = warped.to(image_orig_dtype)

    # 有效区域掩码（不参与梯度，仅用于损失权重）
    valid = (
        (x >= 0) & (x <= (Ws - 1)) &
        (y >= 0) & (y <= (Hs - 1))
    ).unsqueeze(1).to(image.dtype)                            # [B,1,Ht,Wt]

    return warped, valid


def warp_perspective_torch_dynamic(
    image: torch.Tensor,
    H: torch.Tensor,
    margin: int = 10,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    动态尺寸透视变换
    
    计算包含原始位置和warped位置的包络框，在扩大画布上执行warp。
    包络框同时包含:
    1. 原始特征位置 [0, H-1] × [0, W-1]
    2. 经单应变换后的位置
    
    数学原理:
        H_adjusted = T @ H, 其中 T 是平移矩阵
        T = [[1, 0, offset_x], [0, 1, offset_y], [0, 0, 1]]
    
    Args:
        image: [B,C,Hs,Ws] 输入特征/图像
        H: [B,3,3] 单应矩阵 src->dst
        margin: 边界余量
        mode: 插值模式
        padding_mode: 边界填充模式
        align_corners: grid_sample对齐参数
    
    Returns:
        warped: [B,C,new_h,new_w] 变换后特征（动态尺寸）
        valid: [B,1,new_h,new_w] 有效区域掩码
        metadata: dict 包含 'new_h', 'new_w', 'offset_x', 
                  'offset_y', 'orig_h', 'orig_w'
    """
    
    # 规范 batch 维
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if H.dim() == 2:
        H = H.unsqueeze(0)
    
    B, C, Hs, Ws = image.shape
    device = image.device
    dtype = image.dtype
    
    # 计算联合包络框
    # 注意: compute_union_bbox 假设 img0 和 img1 尺寸相同
    # Hs, Ws 既是源图像尺寸，也是目标图像尺寸
    new_h, new_w, offset_x, offset_y = compute_union_bbox(
        H, Hs, Ws, margin
    )
    
    # 构造平移矩阵 T: [B, 3, 3]
    T = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(
        B, -1, -1
    ).clone()
    T[:, 0, 2] = offset_x
    T[:, 1, 2] = offset_y
    
    # 调整后的单应矩阵: H_adj = T @ H
    H_adj = torch.bmm(T, H)
    
    # 在新尺寸画布上执行 warp
    warped, valid = warp_perspective_torch(
        image, H_adj, (new_h, new_w), 
        mode=mode, 
        padding_mode=padding_mode,
        align_corners=align_corners
    )
    
    # 构造元数据
    metadata = {
        'new_h': new_h,
        'new_w': new_w,
        'offset_x': offset_x,
        'offset_y': offset_y,
        'orig_h': Hs,
        'orig_w': Ws,
    }
    
    return warped, valid, metadata


def _make_checkerboard(h: int, w: int, num_cells: int = 8) -> np.ndarray:
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    cell_h = max(1, h // num_cells)
    cell_w = max(1, w // num_cells)
    board = (((ys // cell_h) + (xs // cell_w)) % 2).astype(np.float32)
    rgb = np.stack([board, 1.0 - board, 0.5 * np.ones_like(board)], axis=-1)
    return rgb  # [H,W,3] in [0,1]

def _make_homography_rotate_around_center(h: int, w: int, theta_deg: float, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    T_neg = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_pos = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    T_xy = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float32)
    H = T_xy @ T_pos @ R @ T_neg
    return H

def _to_torch_image(img_np: np.ndarray) -> torch.Tensor:
    img = torch.from_numpy(img_np.copy()).permute(2, 0, 1).contiguous().float()
    return img[None]  # [1,3,H,W]

def _save_image(path: str, img_t: torch.Tensor) -> None:
    img = img_t.detach().cpu().clamp(0, 1)
    if img.dim() == 4:
        img = img[0]
    img = img.permute(1, 2, 0).numpy()  # HWC
    cv2.imwrite(path, (img * 255.0).astype(np.uint8)[..., ::-1])

if __name__ == "__main__":
    torch.set_grad_enabled(True)
    Ht, Wt = 360, 480
    img_np = _make_checkerboard(Ht, Wt, num_cells=12)
    image = _to_torch_image(img_np).requires_grad_(True)

    # 构造一个可控的单应矩阵（绕中心旋转+平移）
    H_np = _make_homography_rotate_around_center(Ht, Wt, theta_deg=8.0, tx=5.0, ty=-3.0)
    H_t = torch.from_numpy(H_np).unsqueeze(0).float()

    # 1) 我们的可微warp
    warped_torch, valid = warp_perspective_torch(image, H_t, (Ht, Wt), align_corners=True)

    # 2) OpenCV warp（用于数值对比）
    warped_cv = cv2.warpPerspective(img_np, H_np.astype(np.float64), (Wt, Ht), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped_cv_t = _to_torch_image(warped_cv if warped_cv.ndim == 3 else warped_cv)

    # 误差评估（仅在有效区域内）
    with torch.no_grad():
        diff = (warped_torch - warped_cv_t).abs() * valid
        mae = diff.sum() / valid.sum().clamp_min(1.0)
        print(f"warp compare | MAE (valid region): {float(mae):.6f}")

    # 简单梯度检查：对 warped 的均值做反传，检查 image/H 的梯度存在性
    loss = warped_torch.mean()
    loss.backward()
    print("grad present | image.grad:", image.grad is not None, "H.grad:", (H_t.grad is not None))

    # 保存可视化
    _save_image("/ws/warp_src.png", image)
    _save_image("/ws/warp_torch.png", warped_torch)
    _save_image("/ws/warp_cv.png", warped_cv_t)
    _save_image("/ws/warp_valid.png", valid.repeat(1, 3, 1, 1))
    print("Saved to /ws/warp_*.png")