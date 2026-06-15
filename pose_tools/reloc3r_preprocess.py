"""
Reloc3r 图像预处理模块

提供与 Reloc3r ScanNet1500 评测完全对齐的图像预处理功能。
可在其他项目中独立复用。

参考：
- third_party/reloc3r/reloc3r/datasets/scannet1500.py
- third_party/reloc3r/reloc3r/datasets/base/base_stereo_view_dataset.py
"""

import sys
import os
from pathlib import Path

# 添加 reloc3r 路径到 sys.path
RELOC3R_PATH = Path(__file__).parent.parent / 'third_party' / 'reloc3r'
if str(RELOC3R_PATH) not in sys.path:
    sys.path.insert(0, str(RELOC3R_PATH))

import cv2
import numpy as np
import torch
import PIL.Image
from torchvision import transforms

# 导入 reloc3r 的裁剪工具
from reloc3r.datasets.utils.cropping import (
    camera_matrix_of_crop,
    bbox_from_intrinsics_in_out,
    crop_image,
    rescale_image
)


def load_scannet_intrinsics(intrinsics_path: str) -> np.ndarray:
    """
    加载 ScanNet 格式的内参文件
    
    参数：
        intrinsics_path: 内参文件路径
    
    返回：
        np.ndarray: (3, 3) 相机内参矩阵
    """
    intrinsics = np.loadtxt(intrinsics_path).astype(np.float32)
    # 提取 3x3 部分（如果是 3x4 或 4x4 矩阵）
    return intrinsics[:3, :3]


def crop_resize_with_intrinsics(
    image: PIL.Image.Image,
    intrinsics: np.ndarray,
    target_resolution: tuple,
    seed: int = 777
) -> tuple:
    """
    使用 Reloc3r 的裁剪和缩放逻辑处理图像
    
    步骤：
    1. 中心裁剪（基于相机主点）
    2. Lanczos 缩放到 >= 目标分辨率
    3. 精确裁剪到目标分辨率
    
    参数：
        image: PIL Image
        intrinsics: (3, 3) 相机内参矩阵
        target_resolution: (width, height) 目标分辨率
        seed: 随机种子（用于可重复性）
    
    返回：
        tuple: (cropped_image, updated_intrinsics)
    """
    rng = np.random.default_rng(seed=seed)
    
    # 1. 中心裁剪（基于相机主点）
    W, H = image.size
    cx, cy = intrinsics[:2, 2].round().astype(int)
    min_margin_x = min(cx, W - cx)
    min_margin_y = min(cy, H - cy)
    
    assert min_margin_x > W / 5, f'相机主点太靠边: cx={cx}, W={W}'
    assert min_margin_y > H / 5, f'相机主点太靠边: cy={cy}, H={H}'
    
    # 创建以主点为中心的矩形
    l, t = cx - min_margin_x, cy - min_margin_y
    r, b = cx + min_margin_x, cy + min_margin_y
    crop_bbox = (l, t, r, b)
    
    image, intrinsics = crop_image(image, intrinsics, crop_bbox)
    
    # 2. 调整分辨率方向（横向/竖向）
    W, H = image.size
    assert target_resolution[0] >= target_resolution[1]
    resolution = target_resolution
    
    if H > 1.1 * W:
        # 图像是竖向的
        resolution = resolution[::-1]
    elif 0.9 < H / W < 1.1 and resolution[0] != resolution[1]:
        # 图像是正方形，随机选择方向
        if rng.integers(2):
            resolution = resolution[::-1]
    
    # 3. Lanczos 缩放到 >= 目标分辨率
    target_resolution_np = np.array(resolution)
    image, intrinsics = rescale_image(
        image, intrinsics, target_resolution_np
    )
    
    # 4. 精确裁剪到目标分辨率（居中）
    intrinsics2 = camera_matrix_of_crop(
        intrinsics, image.size, resolution, offset_factor=0.5
    )
    crop_bbox = bbox_from_intrinsics_in_out(
        intrinsics, intrinsics2, resolution
    )
    image, intrinsics2 = crop_image(image, intrinsics, crop_bbox)
    
    return image, intrinsics2


def transpose_to_landscape(
    img: torch.Tensor,
    intrinsics: np.ndarray,
    true_shape: np.ndarray
) -> tuple:
    """
    将竖向图像转为横向（如果需要）
    
    参数：
        img: (3, H, W) 图像张量
        intrinsics: (3, 3) 内参矩阵
        true_shape: (H, W) 真实尺寸
    
    返回：
        tuple: (img, intrinsics, true_shape)
    """
    height, width = true_shape
    
    if width < height:
        # 竖向转横向
        assert img.shape == (3, height, width)
        img = img.swapaxes(1, 2)
        
        # 更新内参矩阵
        K = intrinsics.copy()
        K[0, 0], K[1, 1] = K[1, 1], K[0, 0]  # 交换 fx, fy
        K[0, 2], K[1, 2] = K[1, 2], K[0, 2]  # 交换 cx, cy
        intrinsics = K
        
        # 更新 true_shape
        true_shape = np.array([width, height], dtype=np.int32)
    
    return img, intrinsics, true_shape


def preprocess_image_for_reloc3r(
    image_path: str,
    intrinsics_path: str,
    target_resolution: tuple = (512, 384),
    resize_first: tuple = (640, 480),
    device: str = 'cpu',
    seed: int = 777
) -> dict:
    """
    按照 Reloc3r ScanNet1500 评测流程预处理图像
    
    完整流程：
    1. 加载图像并 resize 到 640x480
    2. 加载相机内参
    3. 中心裁剪 + Lanczos 缩放 + 精确裁剪
    4. 归一化到 [-1, 1]
    5. 转为横向格式
    6. 添加批次维度
    
    参数：
        image_path: 图像路径
        intrinsics_path: 相机内参文件路径 (3x3 或 3x4 矩阵)
        target_resolution: 目标分辨率 (width, height)
        resize_first: 预处理前先 resize 到此尺寸
        device: 'cpu' 或 'cuda'
        seed: 随机种子（确保可重复性）
    
    返回：
        dict: {
            'img': torch.Tensor (1, 3, H, W), 值域 [-1, 1]
            'true_shape': torch.Tensor (1, 2), [H, W]
            'camera_intrinsics': np.ndarray (3, 3)
            'original_size': tuple (W, H)
        }
    """
    # 1. 加载图像 (OpenCV BGR 格式)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法加载图像: {image_path}")
    
    # 记录原始尺寸
    original_size = (image.shape[1], image.shape[0])  # (W, H)
    
    # BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 2. 统一 resize 到 640x480（与 ScanNet1500 对齐）
    image = cv2.resize(image, resize_first)
    
    # 3. 加载相机内参
    intrinsics = load_scannet_intrinsics(intrinsics_path)
    
    # 4. 转换为 PIL Image
    image_pil = PIL.Image.fromarray(image)
    
    # 5. 裁剪和缩放对齐
    image_pil, intrinsics = crop_resize_with_intrinsics(
        image_pil, intrinsics, target_resolution, seed=seed
    )
    
    # 记录处理后的真实尺寸
    width, height = image_pil.size
    true_shape = np.int32([height, width])
    
    # 6. 图像归一化
    # ImgNorm: ToTensor + Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    # 结果: [0, 255] -> [0, 1] -> [-1, 1]
    img_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    img = img_transform(image_pil)
    
    # 7. 转为横向格式
    img, intrinsics, true_shape = transpose_to_landscape(
        img, intrinsics, true_shape
    )
    
    # 8. 添加批次维度并转到设备
    img = img.unsqueeze(0).to(device)  # (1, 3, H, W)
    true_shape_tensor = torch.from_numpy(
        np.array([true_shape], dtype=np.int32)
    ).to(device)  # (1, 2)
    
    return {
        'img': img,
        'true_shape': true_shape_tensor,
        'camera_intrinsics': intrinsics,
        'original_size': original_size
    }


def preprocess_image_batch_for_reloc3r(
    image_paths: list,
    intrinsics_paths: list,
    target_resolution: tuple = (512, 384),
    resize_first: tuple = (640, 480),
    device: str = 'cpu',
    seed: int = 777
) -> list:
    """
    批量预处理图像
    
    参数：
        image_paths: 图像路径列表
        intrinsics_paths: 内参文件路径列表
        target_resolution: 目标分辨率 (width, height)
        resize_first: 预处理前先 resize 到此尺寸
        device: 'cpu' 或 'cuda'
        seed: 随机种子
    
    返回：
        list: 预处理结果列表
    """
    assert len(image_paths) == len(intrinsics_paths)
    
    results = []
    for img_path, intr_path in zip(image_paths, intrinsics_paths):
        result = preprocess_image_for_reloc3r(
            img_path, intr_path, target_resolution,
            resize_first, device, seed
        )
        results.append(result)
    
    return results

