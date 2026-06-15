"""
ScanNet1500 PyTorch Dataset wrapper for PoseNet evaluation.

基于 scannet1500.py 的数据读取逻辑，封装为 PyTorch Dataset。
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import cv2
from PIL import Image
from torchvision import transforms


def get_relative_transform(pose0, pose1):
    """计算相对位姿 T_0to1"""
    R0 = pose0[..., :3, :3]
    t0 = pose0[..., :3, [3]]
    R1 = pose1[..., :3, :3]
    t1 = pose1[..., :3, [3]]
    
    R_0to1 = R1.transpose(-1, -2) @ R0
    t_0to1 = R1.transpose(-1, -2) @ (t0 - t1)
    T_0to1 = np.concatenate([R_0to1, t_0to1], axis=-1)
    
    return T_0to1


def compute_overlap_score(T_0to1):
    """
    基于相对位姿估计 overlap (快速启发式方法)
    
    基本思想：旋转角度越小、平移距离越小，overlap 越大
    
    Args:
        T_0to1: 相对位姿 [4, 4] 或 [3, 4]
    
    Returns:
        overlap: overlap 估计值 [0, 1]
        rot_deg: 旋转角度 (degrees)
        trans_norm: 平移距离 (meters)
    
    公式：
        旋转角度: θ = arccos((trace(R) - 1) / 2)
        参考 LoFTR, SuperGlue 等工作的 overlap 定义
    """
    if T_0to1.shape[0] == 3:
        R = T_0to1[:3, :3]
        t = T_0to1[:3, 3]
    else:
        R = T_0to1[:3, :3]
        t = T_0to1[:3, 3]
    
    # 计算旋转角度 (degrees)
    trace_R = np.trace(R)
    # 数值稳定性：clamp to valid range
    trace_R = np.clip(trace_R, -1.0, 3.0)
    rot_rad = np.arccos((trace_R - 1.0) / 2.0)
    rot_deg = np.rad2deg(rot_rad)
    
    # 计算平移距离
    trans_norm = np.linalg.norm(t)
    
    # Overlap 估计 (启发式规则)
    # 经验值：旋转 < 30°, 平移 < 0.5m → 高 overlap
    #        旋转 > 60°, 平移 > 1.5m → 低 overlap
    overlap_rot = np.exp(-rot_deg / 30.0)  # 旋转越大，overlap 越小
    overlap_trans = np.exp(-trans_norm / 0.5)  # 平移越大，overlap 越小
    
    # 几何平均
    overlap = np.sqrt(overlap_rot * overlap_trans)
    
    return float(overlap), float(rot_deg), float(trans_norm)


def compute_overlap_with_depth(
    depth0_path,
    depth1_path,
    K0_color,
    K1_color,
    T_0to1,
    scene_root=None,
    downsample_factor=4,
    check_depth_consistency=True,
    sample_ratio=1.0
):
    """
    基于深度图计算精确的 overlap (像素级重叠率)
    
    方法：将 view0 的像素通过深度反投影到3D，变换到 view1 坐标系，
         再投影回 view1 像素坐标，计算双向可见像素重叠率
    
    Args:
        depth0_path: view0 深度图路径
        depth1_path: view1 深度图路径
        K0_color, K1_color: 彩色相机内参矩阵 [3, 3] (用于回退)
        T_0to1: 相对位姿 [4, 4]
        scene_root: 场景根目录（用于查找深度内参）
        downsample_factor: 下采样因子（降低分辨率加速计算）
                          1=原始分辨率, 2=1/2分辨率, 4=1/4分辨率
        check_depth_consistency: 是否检查深度一致性（防止遮挡）
                                False 会更快但可能不够精确
        sample_ratio: 像素采样比例 [0, 1]，1.0表示使用所有像素
                     < 1.0 时会随机采样以加速
    
    Returns:
        overlap: 精确的重叠率 [0, 1]
        valid_ratio0: view0 中投影到 view1 可见的像素比例
        valid_ratio1: view1 中投影到 view0 可见的像素比例
    
    性能优化建议:
        - 快速模式: downsample_factor=4, check_depth_consistency=False
        - 平衡模式: downsample_factor=2, check_depth_consistency=True
        - 精确模式: downsample_factor=1, check_depth_consistency=True
    
    公式：
        P_3d = K^-1 @ [u, v, 1]^T * depth
        P_3d' = R @ P_3d + t
        [u', v', 1]^T = K' @ P_3d' / z'
        
    参考：
        - LoFTR "LoFTR: Detector-Free Local Feature Matching" (CVPR 2021)
        - MiDaS "Towards Robust Monocular Depth Estimation" (TPAMI 2021)
    
    注意：
        ScanNet 的深度图(640x480)和彩色图(1296x968)有不同的内参！
        需要使用 intrinsic_depth.txt，而不是 intrinsic_color.txt
    """
    # 读取深度图
    if not Path(depth0_path).exists() or not Path(depth1_path).exists():
        return None, None, None
    
    try:
        # ScanNet 深度单位是 mm，转换为 m
        depth0 = cv2.imread(
            str(depth0_path), cv2.IMREAD_UNCHANGED
        ).astype(np.float32) / 1000.0
        depth1 = cv2.imread(
            str(depth1_path), cv2.IMREAD_UNCHANGED
        ).astype(np.float32) / 1000.0
    except Exception:
        return None, None, None
    
    h_depth, w_depth = depth0.shape
    
    # 加载深度相机内参
    # ScanNet: 深度图是640x480，需要使用 intrinsic_depth.txt
    if scene_root is not None:
        depth_intrinsic_path = scene_root / 'intrinsic' / 'intrinsic_depth.txt'
        if depth_intrinsic_path.exists():
            K0 = np.loadtxt(depth_intrinsic_path).astype(np.float32)[:3, :3]
            K1 = K0.copy()
        else:
            # 回退：从彩色内参缩放
            # 彩色：1296x968, 深度：640x480
            scale_w = w_depth / 1296.0
            scale_h = h_depth / 968.0
            K0 = K0_color.copy()
            K1 = K1_color.copy()
            K0[0, :] *= scale_w  # fx, cx
            K0[1, :] *= scale_h  # fy, cy
            K1[0, :] *= scale_w
            K1[1, :] *= scale_h
    else:
        # 无场景根目录，使用缩放回退
        scale_w = w_depth / 1296.0
        scale_h = h_depth / 968.0
        K0 = K0_color.copy()
        K1 = K1_color.copy()
        K0[0, :] *= scale_w
        K0[1, :] *= scale_h
        K1[0, :] *= scale_w
        K1[1, :] *= scale_h
    
    # 降采样加速
    if downsample_factor > 1:
        h_orig, w_orig = depth0.shape
        h_new = h_orig // downsample_factor
        w_new = w_orig // downsample_factor
        
        # 使用最近邻下采样深度图（避免深度插值误差）
        depth0 = cv2.resize(
            depth0, (w_new, h_new), interpolation=cv2.INTER_NEAREST
        )
        depth1 = cv2.resize(
            depth1, (w_new, h_new), interpolation=cv2.INTER_NEAREST
        )
        
        # 调整内参
        scale = 1.0 / downsample_factor
        K0 = K0.copy()
        K1 = K1.copy()
        K0[:2, :] *= scale
        K1[:2, :] *= scale
    
    H, W = depth0.shape
    
    # 有效深度掩码
    valid0 = (depth0 > 0) & (depth0 < 10.0) & np.isfinite(depth0)
    valid1 = (depth1 > 0) & (depth1 < 10.0) & np.isfinite(depth1)
    
    if valid0.sum() < 100 or valid1.sum() < 100:
        return None, None, None
    
    # === 方向 1: view0 -> view1 ===
    # 构建像素坐标网格
    if sample_ratio < 1.0:
        # 稀疏采样加速
        num_pixels = H * W
        num_samples = int(num_pixels * sample_ratio)
        sample_indices = np.random.choice(
            num_pixels, num_samples, replace=False
        )
        y_flat = sample_indices // W
        x_flat = sample_indices % W
        y, x = y_flat, x_flat
    else:
        # 全像素
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        y, x = y.ravel(), x.ravel()
    
    # 反投影到 3D (camera0 坐标系)
    fx0, fy0, cx0, cy0 = K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]
    depth0_samples = depth0[y, x]
    X0 = (x - cx0) * depth0_samples / fx0
    Y0 = (y - cy0) * depth0_samples / fy0
    Z0 = depth0_samples
    
    # 变换到 camera1 坐标系
    R = T_0to1[:3, :3]
    t = T_0to1[:3, 3]
    pts3d_0 = np.stack([X0, Y0, Z0], axis=-1)  # [N, 3]
    pts3d_1 = (R @ pts3d_0.T).T + t  # [N, 3]
    
    X1, Y1, Z1 = pts3d_1[:, 0], pts3d_1[:, 1], pts3d_1[:, 2]
    
    # 投影到 view1 像素坐标
    fx1, fy1, cx1, cy1 = K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]
    u1 = fx1 * X1 / (Z1 + 1e-6) + cx1
    v1 = fy1 * Y1 / (Z1 + 1e-6) + cy1
    
    # 检查是否在 view1 视野内
    valid0_samples = valid0[y, x]
    in_view1 = (
        (u1 >= 0) & (u1 < W) &
        (v1 >= 0) & (v1 < H) &
        (Z1 > 0.1) &  # 深度要为正
        valid0_samples
    )
    
    if check_depth_consistency:
        # 深度一致性检查（较慢但更精确）
        u1_safe = np.where(np.isfinite(u1), u1, 0)
        v1_safe = np.where(np.isfinite(v1), v1, 0)
        u1_int = np.clip(np.round(u1_safe).astype(np.int32), 0, W - 1)
        v1_int = np.clip(np.round(v1_safe).astype(np.int32), 0, H - 1)
        depth1_at_proj = depth1[v1_int, u1_int]
        
        depth_consistent = np.abs(Z1 - depth1_at_proj) < (
            0.1 * np.abs(Z1) + 0.05
        )
        in_view1 = in_view1 & depth_consistent
    
    valid_ratio_0to1 = in_view1.sum() / (valid0.sum() + 1e-6)
    
    # === 方向 2: view1 -> view0 (反向验证) ===
    T_1to0 = np.linalg.inv(T_0to1)
    R_inv = T_1to0[:3, :3]
    t_inv = T_1to0[:3, 3]
    
    if sample_ratio < 1.0:
        # 使用相同的采样
        depth1_samples = depth1[y, x]
    else:
        y1, x1 = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        y1, x1 = y1.ravel(), x1.ravel()
        depth1_samples = depth1[y1, x1]
    
    X1_full = (x - cx1) * depth1_samples / fx1
    Y1_full = (y - cy1) * depth1_samples / fy1
    Z1_full = depth1_samples
    
    pts3d_1_full = np.stack([X1_full, Y1_full, Z1_full], axis=-1)
    pts3d_0_from_1 = (R_inv @ pts3d_1_full.T).T + t_inv
    
    X0_proj = pts3d_0_from_1[:, 0]
    Y0_proj = pts3d_0_from_1[:, 1]
    Z0_proj = pts3d_0_from_1[:, 2]
    
    u0 = fx0 * X0_proj / (Z0_proj + 1e-6) + cx0
    v0 = fy0 * Y0_proj / (Z0_proj + 1e-6) + cy0
    
    valid1_samples = valid1[y, x] if sample_ratio < 1.0 else valid1[y1, x1]
    in_view0 = (
        (u0 >= 0) & (u0 < W) &
        (v0 >= 0) & (v0 < H) &
        (Z0_proj > 0.1) &
        valid1_samples
    )
    
    if check_depth_consistency:
        u0_safe = np.where(np.isfinite(u0), u0, 0)
        v0_safe = np.where(np.isfinite(v0), v0, 0)
        u0_int = np.clip(np.round(u0_safe).astype(np.int32), 0, W - 1)
        v0_int = np.clip(np.round(v0_safe).astype(np.int32), 0, H - 1)
        depth0_at_proj = depth0[v0_int, u0_int]
        depth_consistent = np.abs(Z0_proj - depth0_at_proj) < (
            0.1 * np.abs(Z0_proj) + 0.05
        )
        in_view0 = in_view0 & depth_consistent
    
    valid_ratio_1to0 = in_view0.sum() / (valid1.sum() + 1e-6)
    
    # 最终 overlap：双向平均
    overlap = (valid_ratio_0to1 + valid_ratio_1to0) / 2.0
    
    return (
        float(overlap),
        float(valid_ratio_0to1),
        float(valid_ratio_1to0)
    )


class ScanNet1500Dataset(Dataset):
    """
    ScanNet1500 dataset for PoseNet evaluation.
    
    Args:
        scannet_path: ScanNet1500 数据根目录
        gt_path: test.npz 文件路径 (包含图像对信息)
        use_depth_for_overlap: 是否使用深度图计算精确 overlap
                               (默认 False，使用快速启发式方法)
        depth_downsample: 深度计算的下采样因子 (1/2/4/8)
                         越大越快，4 是推荐的平衡值
        depth_check_consistency: 是否检查深度一致性（防止遮挡）
                                False 会更快但可能不够精确
        wide_angle_scale: 广角感受野扩大倍数（默认 1.5）
        apply_wide_angle_to_img1: 是否对 img1 应用广角变换
                                 用于测试模型对相机参数变化的鲁棒性
        vit_target_resolution: ViT 图像目标分辨率 (W, H)
                              默认 (400, 304)
    """
    def __init__(
        self,
        scannet_path: str,
        gt_path: str | None = None,
        use_depth_for_overlap: bool = False,
        depth_downsample: int = 4,
        depth_check_consistency: bool = True,
        wide_angle_scale: float = 1.5,
        apply_wide_angle_to_img1: bool = True,
        vit_target_resolution: tuple = (400, 304),
    ):
        self.scannet_path = Path(scannet_path)
        self.use_depth_for_overlap = use_depth_for_overlap
        self.depth_downsample = depth_downsample
        self.depth_check_consistency = depth_check_consistency
        self.wide_angle_scale = wide_angle_scale
        self.apply_wide_angle_to_img1 = apply_wide_angle_to_img1
        self.vit_target_resolution = vit_target_resolution
        
        if gt_path is None:
            gt_path = self.scannet_path / "test.npz"
        else:
            gt_path = Path(gt_path)
        
        if not self.scannet_path.exists():
            raise FileNotFoundError(
                f"ScanNet path not found: {self.scannet_path}"
            )
        if not gt_path.exists():
            raise FileNotFoundError(f"GT file not found: {gt_path}")
        
        self.pairs = self._load_pairs(gt_path)
    
    def _load_pairs(self, gt_path: Path):
        """加载图像对信息"""
        pairs = []
        gt_poses = np.load(gt_path)
        names = gt_poses['name']
        
        for i in range(len(names)):
            scene_id = names[i, 0]
            scene_idx = names[i, 1]
            scene = f'scene{scene_id:04d}_{scene_idx:02d}'
            
            image0 = str(int(names[i, 2]))
            image1 = str(int(names[i, 3]))
            
            # 路径处理：支持多种目录结构
            # 1. OpenDataLab: $ROOT/scannet_test_1500/scene/
            # 2. 标准: $ROOT/scannet_test_1500/scannet_test_1500/scene/
            # 3. 简化: $ROOT/scene/
            scene_candidates = [
                self.scannet_path / scene,
                self.scannet_path / 'scannet_test_1500' / scene,
                self.scannet_path / 'scannet_test_1500' / 'scannet_test_1500' / scene,
            ]
            
            scene_root = None
            for candidate in scene_candidates:
                if candidate.exists():
                    scene_root = candidate
                    break
            
            if scene_root is None:
                continue
            
            K_path = scene_root / 'intrinsic' / 'intrinsic_depth.txt'
            if not K_path.exists():
                continue
            
            K0 = np.loadtxt(K_path)
            K1 = K0.copy()
            
            pose_0 = np.loadtxt(scene_root / 'pose' / f'{image0}.txt')
            pose_1 = np.loadtxt(scene_root / 'pose' / f'{image1}.txt')
            T_0to1 = get_relative_transform(pose_0, pose_1)
            
            # 构建 4x4 矩阵
            T_0to1_4x4 = np.eye(4, dtype=np.float32)
            T_0to1_4x4[:3, :] = T_0to1
            T_1to0_4x4 = np.linalg.inv(T_0to1_4x4)
            
            # 计算 overlap
            if self.use_depth_for_overlap:
                # 使用深度图计算精确 overlap
                depth0_path = scene_root / 'depth' / f'{image0}.png'
                depth1_path = scene_root / 'depth' / f'{image1}.png'
                
                overlap_depth, ratio_0to1, ratio_1to0 = (
                    compute_overlap_with_depth(
                        depth0_path, depth1_path, K0, K1, T_0to1_4x4,
                        scene_root=scene_root,
                        downsample_factor=self.depth_downsample,
                        check_depth_consistency=self.depth_check_consistency
                    )
                )
                
                # 同时计算基于位姿的估计（用于对比）
                overlap_pose, rot_deg, trans_norm = compute_overlap_score(
                    T_0to1_4x4
                )
                
                # 如果深度计算失败，回退到位姿估计
                if overlap_depth is not None:
                    overlap = overlap_depth
                    overlap_method = 'depth'
                else:
                    overlap = overlap_pose
                    overlap_method = 'pose'
                    ratio_0to1 = None
                    ratio_1to0 = None
            else:
                # 快速位姿估计
                overlap, rot_deg, trans_norm = compute_overlap_score(
                    T_0to1_4x4
                )
                overlap_method = 'pose'
                ratio_0to1 = None
                ratio_1to0 = None
            
            pair_data = {
                'image0': str(
                    scene_root / 'color' / f'{image0}.jpg'
                ),
                'image1': str(
                    scene_root / 'color' / f'{image1}.jpg'
                ),
                'K0': K0.astype(np.float32),
                'K1': K1.astype(np.float32),
                'T_0to1': T_0to1_4x4,
                'T_1to0': T_1to0_4x4,
                'scene': scene,
                'pair_name': f'{scene}_{image0}_{image1}',
                'overlap': overlap,
                'rotation_deg': rot_deg,
                'translation_m': trans_norm,
                'overlap_method': overlap_method,
            }
            
            # 添加深度相关信息（如果有）
            if ratio_0to1 is not None:
                pair_data['overlap_0to1'] = ratio_0to1
                pair_data['overlap_1to0'] = ratio_1to0
            
            pairs.append(pair_data)
        
        return pairs
    
    def __len__(self):
        return len(self.pairs)
    
    def get_overlap_statistics(self):
        """
        获取数据集的 overlap 统计信息
        
        Returns:
            dict: 包含 overlap、旋转、平移的统计数据
        """
        if not self.pairs:
            return {}
        
        overlaps = np.array([p['overlap'] for p in self.pairs])
        rotations = np.array([p['rotation_deg'] for p in self.pairs])
        translations = np.array([p['translation_m'] for p in self.pairs])
        
        stats = {
            'num_pairs': len(self.pairs),
            'overlap': {
                'min': float(overlaps.min()),
                'max': float(overlaps.max()),
                'mean': float(overlaps.mean()),
                'median': float(np.median(overlaps)),
                'std': float(overlaps.std()),
            },
            'rotation_deg': {
                'min': float(rotations.min()),
                'max': float(rotations.max()),
                'mean': float(rotations.mean()),
                'median': float(np.median(rotations)),
                'std': float(rotations.std()),
            },
            'translation_m': {
                'min': float(translations.min()),
                'max': float(translations.max()),
                'mean': float(translations.mean()),
                'median': float(np.median(translations)),
                'std': float(translations.std()),
            },
            'overlap_bins': {}
        }
        
        # 统计不同 overlap 阈值下的样本数
        for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            count = int((overlaps >= threshold).sum())
            percentage = count / len(overlaps) * 100
            stats['overlap_bins'][f'>={threshold:.1f}'] = {
                'count': count,
                'percentage': percentage
            }
        
        return stats
    
    def print_overlap_statistics(self):
        """打印 overlap 统计信息到控制台"""
        stats = self.get_overlap_statistics()
        
        print("\n" + "=" * 70)
        print("ScanNet1500 Dataset Overlap Statistics")
        print("=" * 70)
        print(f"Total image pairs: {stats['num_pairs']}")
        print()
        
        print("Overlap Score:")
        print(f"  Min:    {stats['overlap']['min']:.4f}")
        print(f"  Max:    {stats['overlap']['max']:.4f}")
        print(f"  Mean:   {stats['overlap']['mean']:.4f}")
        print(f"  Median: {stats['overlap']['median']:.4f}")
        print(f"  Std:    {stats['overlap']['std']:.4f}")
        print()
        
        print("Rotation Angle (degrees):")
        print(f"  Min:    {stats['rotation_deg']['min']:.2f}")
        print(f"  Max:    {stats['rotation_deg']['max']:.2f}")
        print(f"  Mean:   {stats['rotation_deg']['mean']:.2f}")
        print(f"  Median: {stats['rotation_deg']['median']:.2f}")
        print(f"  Std:    {stats['rotation_deg']['std']:.2f}")
        print()
        
        print("Translation Distance (meters):")
        print(f"  Min:    {stats['translation_m']['min']:.4f}")
        print(f"  Max:    {stats['translation_m']['max']:.4f}")
        print(f"  Mean:   {stats['translation_m']['mean']:.4f}")
        print(f"  Median: {stats['translation_m']['median']:.4f}")
        print(f"  Std:    {stats['translation_m']['std']:.4f}")
        print()
        
        print("Overlap Distribution:")
        for threshold, data in stats['overlap_bins'].items():
            print(f"  {threshold}: {data['count']:4d} pairs "
                  f"({data['percentage']:5.1f}%)")
        print("=" * 70 + "\n")
    
    def filter_by_overlap(self, min_overlap=0.0, max_overlap=1.0):
        """
        根据 overlap 阈值过滤数据集
        
        Args:
            min_overlap: 最小 overlap
            max_overlap: 最大 overlap
        
        Returns:
            filtered_dataset: 新的过滤后的 dataset 实例
        """
        filtered_pairs = [
            p for p in self.pairs
            if min_overlap <= p['overlap'] <= max_overlap
        ]
        
        # 创建新实例
        new_dataset = ScanNet1500Dataset.__new__(ScanNet1500Dataset)
        new_dataset.scannet_path = self.scannet_path
        new_dataset.pairs = filtered_pairs
        
        return new_dataset
    
    def _apply_wide_angle_transform(
        self,
        img: torch.Tensor,
        K: np.ndarray,
        scale: float = 1.5
    ) -> tuple[torch.Tensor, np.ndarray]:
        """
        模拟广角相机：图像缩小后填充黑边
        
        Args:
            img: 输入图像 (C, H, W)
            K: 内参矩阵 (3, 3) 或 (4, 4)
            scale: 感受野扩大倍数
        
        Returns:
            变换后的图像和调整后的内参
            
        实现：
        - 将图像缩小到 1/scale
        - 居中放置，周围填充黑色
        - 调整内参的焦距（fx, fy 除以 scale）
        - 主点保持不变（因为图像居中）
        """
        C, H, W = img.shape
        
        # 缩小图像
        new_h = int(H / scale)
        new_w = int(W / scale)
        img_small = F.interpolate(
            img.unsqueeze(0),
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)
        
        # 创建黑色背景并居中放置
        img_wide = torch.zeros_like(img)
        top = (H - new_h) // 2
        left = (W - new_w) // 2
        img_wide[:, top:top+new_h, left:left+new_w] = img_small
        
        # 调整内参
        K_wide = K.copy()
        K_wide[0, 0] = K[0, 0] / scale  # fx
        K_wide[1, 1] = K[1, 1] / scale  # fy
        K_wide[0, 2] = K[0, 2]  # cx 保持不变（图像居中）
        K_wide[1, 2] = K[1, 2]  # cy 保持不变
        
        return img_wide, K_wide
    
    def _preprocess_vit_image(self, img_path, K):
        """
        为 ViT 预处理单张图像
        
        步骤：
        1. 加载图像
        2. Resize 到 vit_target_resolution
        3. 调整内参矩阵（按比例缩放）
        4. 归一化到 [-1, 1]
        
        Args:
            img_path: 图像路径
            K: (3, 3) numpy 相机内参矩阵
        
        Returns:
            img: (3, H, W) torch.Tensor, 值域 [-1, 1]
            K_vit: (3, 3) numpy 调整后的内参矩阵
            true_shape: (2,) numpy [H, W]
        
        公式：
            ScanNet 原始内参对应 640x480
            fx' = fx * (w_new / 640)
            fy' = fy * (h_new / 480)
        """
        # 加载图像 (BGR -> RGB)
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"无法加载图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize 到目标分辨率
        w_target, h_target = self.vit_target_resolution
        image_resized = cv2.resize(image, (w_target, h_target))
        
        # 调整内参矩阵（基于 ScanNet 标准分辨率 640x480）
        scale_w = w_target / 640.0
        scale_h = h_target / 480.0
        K_vit = K.copy()
        K_vit[0, 0] *= scale_w  # fx
        K_vit[1, 1] *= scale_h  # fy
        K_vit[0, 2] *= scale_w  # cx
        K_vit[1, 2] *= scale_h  # cy
        
        # 转为 PIL 并归一化到 [-1, 1]
        image_pil = Image.fromarray(image_resized)
        img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        img = img_transform(image_pil)
        
        # 记录真实尺寸
        true_shape = np.array([h_target, w_target], dtype=np.int32)
        
        return img, K_vit, true_shape
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        # 读取图像 (BGR -> RGB, HWC -> CHW, normalize to [0,1])
        img0 = cv2.imread(pair['image0'])
        img1 = cv2.imread(pair['image1'])
        
        if img0 is None or img1 is None:
            raise FileNotFoundError(
                f"Image not found: {pair['image0']} or {pair['image1']}"
            )
        
        # img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
        # img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        
        # Convert to torch tensors
        img0 = torch.from_numpy(img0).permute(2, 0, 1).float() / 255.0
        img1 = torch.from_numpy(img1).permute(2, 0, 1).float() / 255.0
        
        # 获取内参（确保是副本，避免修改原始数据）
        K0 = pair['K0'][:3, :3].copy()
        K1 = pair['K1'][:3, :3].copy()
        
        # 应用广角变换（如果启用）
        if self.apply_wide_angle_to_img1:
            img1, K1 = self._apply_wide_angle_transform(
                img1, K1, self.wide_angle_scale
            )
        
        # ViT 预处理
        img0_vit, K0_vit, shape0_vit = self._preprocess_vit_image(
            pair['image0'], pair['K0'][:3, :3]
        )
        img1_vit, K1_vit, shape1_vit = self._preprocess_vit_image(
            pair['image1'], pair['K1'][:3, :3]
        )
        
        # Load depth GT if available
        depth0, depth1 = self._load_depth_maps(pair)
        
        return {
            'image0': img0,
            'image1': img1,
            'K0': torch.from_numpy(K0),
            'K1': torch.from_numpy(K1),
            'T_0to1': torch.from_numpy(pair['T_0to1']),
            'T_1to0': torch.from_numpy(pair['T_1to0']),
            'pair_name': pair['pair_name'],
            # ViT 数据
            'image0_vit': img0_vit,
            'image1_vit': img1_vit,
            'K0_vit': torch.from_numpy(K0_vit).float(),
            'K1_vit': torch.from_numpy(K1_vit).float(),
            'true_shape0_vit': torch.from_numpy(shape0_vit),
            'true_shape1_vit': torch.from_numpy(shape1_vit),
            # Depth GT
            'depth0': depth0,
            'depth1': depth1,
        }
    
    def _load_depth_maps(self, pair):
        """
        加载 ScanNet 深度图
        
        Args:
            pair: 包含图像路径信息的字典
        
        Returns:
            depth0: view0 深度图 torch.Tensor [H, W]
            depth1: view1 深度图 torch.Tensor [H, W]
        """
        # 从图像路径推导深度路径
        # e.g., '.../color/12345.jpg' -> '.../depth/12345.png'
        depth0_path = pair['image0'].replace('/color/', '/depth/')
        depth0_path = depth0_path.replace('.jpg', '.png')
        depth1_path = pair['image1'].replace('/color/', '/depth/')
        depth1_path = depth1_path.replace('.jpg', '.png')
        
        try:
            # ScanNet 深度单位是 mm，转换为 m
            depth0 = cv2.imread(
                depth0_path, cv2.IMREAD_UNCHANGED
            ).astype(np.float32) / 1000.0
            depth0 = torch.from_numpy(depth0)
        except Exception:
            depth0 = torch.tensor([])
        
        try:
            depth1 = cv2.imread(
                depth1_path, cv2.IMREAD_UNCHANGED
            ).astype(np.float32) / 1000.0
            depth1 = torch.from_numpy(depth1)
        except Exception:
            depth1 = torch.tensor([])
        
        return depth0, depth1

