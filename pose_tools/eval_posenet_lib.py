import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import homo_rot for debugging data quality
from src.model.enhancer.utils.homo_rot import (
    homo_rot, homo_rot_features_indoor, pad_features_to_match
)


def acos_clamped(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.acos(x.clamp(min=-1.0 + eps, max=1.0 - eps))


def error_auc(errors, thresholds=(5, 10, 20)):
    import numpy as np

    errors = [0] + sorted([float(e) for e in errors])
    recall = list(np.linspace(0, 1, len(errors)))
    aucs = {}
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[: last_index] + [recall[last_index - 1] if last_index > 0 else 0.0]
        x = errors[: last_index] + [thr]
        aucs[f"auc@{thr}"] = float(np.trapz(y, x) / thr)
    return aucs


def pose_metrics_from_se3(pred_01: torch.Tensor, gt_01: torch.Tensor):
    assert pred_01.shape == gt_01.shape and pred_01.shape[-2:] == (4, 4)
    R_pred = pred_01[..., :3, :3]
    t_pred = pred_01[..., :3, 3]
    R_gt = gt_01[..., :3, :3]
    t_gt = gt_01[..., :3, 3]

    R_rel = R_pred.transpose(-2, -1) @ R_gt
    t_rel = torch.einsum("...ij,...j->...i", R_pred.transpose(-2, -1), (t_gt - t_pred))
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    angle = acos_clamped((trace - 1.0) * 0.5)  # radians
    trans_norm = t_rel.norm(dim=-1)
    rot_deg_mean = (angle.mean() * 180.0 / torch.pi)
    trans_l2_mean = trans_norm.mean()
    return rot_deg_mean, trans_l2_mean


def pose_err_components_deg(pred_01: torch.Tensor, gt_01: torch.Tensor):
    assert pred_01.shape == gt_01.shape and pred_01.shape[-2:] == (4, 4)
    R_pred = pred_01[..., :3, :3]
    t_pred = pred_01[..., :3, 3]
    R_gt = gt_01[..., :3, :3]
    t_gt = gt_01[..., :3, 3]

    # Rotation geodesic error
    R_rel = R_pred.transpose(-2, -1) @ R_gt
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    angle_rad = acos_clamped((trace - 1.0) * 0.5)
    R_err_deg = angle_rad * 180.0 / torch.pi

    # Translation direction angle error
    t_norm = (t_pred.norm(dim=-1) * t_gt.norm(dim=-1)).clamp_min(1e-8)
    cos_t = (t_pred * t_gt).sum(dim=-1) / t_norm
    t_err_deg = acos_clamped(cos_t) * 180.0 / torch.pi
    t_err_deg = torch.minimum(t_err_deg, 180.0 - t_err_deg)

    return t_err_deg, R_err_deg


def _visualize_depth_warp_for_debug(
    img0: torch.Tensor,
    img1: torch.Tensor,
    depth0_gt: torch.Tensor,
    depth1_gt: torch.Tensor,
    T_0to1: torch.Tensor,
    T_1to0: torch.Tensor,
    K0_normalized: torch.Tensor,
    K1_normalized: torch.Tensor,
    output_dir: Path,
    data_dict: dict,
    scale_factor: float,
    debug_count: int,
) -> None:
    """
    可视化深度warp结果以验证归一化效果
    
    Args:
        img0, img1: 图像 [B, C, H, W]
        depth0_gt, depth1_gt: 深度图 [B, H, W]
        T_0to1, T_1to0: 位姿矩阵 [B, 4, 4]
        K0_normalized, K1_normalized: 归一化内参 [B, 3, 3] (在[0,1]坐标系)
        output_dir: 输出目录
        data_dict: 数据字典（包含scene_id, pair_id等）
        scale_factor: 场景归一化尺度因子
        debug_count: 当前调试样本编号
    """
    from modules.dataset.megadepth.megadepth import MegaDepthDataset
    
    # 反归一化内参（从 [0,1] 恢复到像素坐标）
    K0_pixel = K0_normalized.clone()
    K1_pixel = K1_normalized.clone()
    _, _, h_img, w_img = img0.shape
    K0_pixel[:, 0, 0] *= w_img
    K0_pixel[:, 1, 1] *= h_img
    K0_pixel[:, 0, 2] *= w_img
    K0_pixel[:, 1, 2] *= h_img
    K1_pixel[:, 0, 0] *= w_img
    K1_pixel[:, 1, 1] *= h_img
    K1_pixel[:, 0, 2] *= w_img
    K1_pixel[:, 1, 2] *= h_img
    
    save_path = output_dir / f"debug_warp_sample_{debug_count}.png"
    
    # 获取场景和图像对信息
    scene_id = data_dict.get(
        "scene_id", [f"unknown_{debug_count}"]
    )[0]
    pair_id = data_dict.get("pair_id", [debug_count])[0]
    
    print(
        f"\n[DEBUG] 可视化样本 {debug_count}: "
        f"scene={scene_id}, pair={pair_id}"
    )
    print(
        f"  深度范围: "
        f"d0=[{depth0_gt[0].min():.2f}, "
        f"{depth0_gt[0].max():.2f}], "
        f"d1=[{depth1_gt[0].min():.2f}, "
        f"{depth1_gt[0].max():.2f}]"
    )
    print(
        f"  深度中位数: "
        f"d0={torch.quantile(depth0_gt[0][depth0_gt[0]>0], 0.5):.2f}, "
        f"d1={torch.quantile(depth1_gt[0][depth1_gt[0]>0], 0.5):.2f}"
    )
    
    try:
        MegaDepthDataset.visualize_warped_image_and_depth_for_debug(
            image0=img0[0],  # [C, H, W]
            image1=img1[0],
            depth0=depth0_gt[0],  # [H, W]
            depth1=depth1_gt[0],
            T_0to1=T_0to1[0],  # [4, 4]
            T_1to0=T_1to0[0],
            K0=K0_pixel[0],  # [3, 3]
            K1=K1_pixel[0],
            save_path=str(save_path),
            scene_id=str(scene_id),
            pair_id=int(pair_id),
            scale_factor=scale_factor
        )
        print(f"  已保存到: {save_path}")
    except Exception as e:
        print(f"  可视化失败: {e}")
        import traceback
        traceback.print_exc()


def _compute_and_collect_depth_metrics(
    depth_map: torch.Tensor,
    depth0_gt: torch.Tensor,
    depth1_gt: torch.Tensor,
    device: torch.device,
    m_rel_ae_list: list,
    thresh_inliers_list: list,
    abs_rel_list: list,
):
    """
    计算并收集深度指标
    
    Args:
        depth_map: 预测深度图 [B, 2, H, W]
        depth0_gt: view0 GT深度 [B, H, W] or [H, W]
        depth1_gt: view1 GT深度 [B, H, W] or [H, W]
        device: 计算设备
        m_rel_ae_list: 收集 m_rel_ae 的列表
        thresh_inliers_list: 收集 thresh_inliers 的列表
        abs_rel_list: 收集 abs_rel 的列表
    """
    import sys
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "pose_tools"))
    from eval_utils.depth_metrics import (
        m_rel_ae, thresh_inliers, abs_rel
    )
    import numpy as np
    
    # Ensure depth_map has shape [B, C, H, W]
    if depth_map.dim() == 3:
        depth_map = depth_map.unsqueeze(1)  # [B, H, W] -> [B, 1, H, W]
    
    B, C, H_pred, W_pred = depth_map.shape
    
    # Ensure GT depth has batch dimension
    if depth0_gt.dim() == 2:
        depth0_gt = depth0_gt.unsqueeze(0)  # [H, W] -> [1, H, W]
    if depth1_gt.dim() == 2:
        depth1_gt = depth1_gt.unsqueeze(0)
    
    # Upsample prediction to GT size
    H_gt, W_gt = depth0_gt.shape[-2:]
    if H_pred != H_gt or W_pred != W_gt:
        depth_map_up = F.interpolate(
            depth_map,
            size=(H_gt, W_gt),
            mode="bilinear",
            align_corners=False,
        )
    else:
        depth_map_up = depth_map
    
    # Move to CPU and convert to numpy
    depth_map_np = depth_map_up.cpu().numpy()
    depth0_gt_np = depth0_gt.cpu().numpy()
    depth1_gt_np = depth1_gt.cpu().numpy()
    
    # Process each sample in batch
    for b in range(B):
        # View 0
        if C >= 1:
            pred0 = depth_map_np[b, 0]  # [H, W]
            gt0 = depth0_gt_np[b]  # [H, W]
            
            # Create mask for valid depth
            mask0 = (gt0 > 0.1) & np.isfinite(gt0)
            
            if mask0.sum() > 100:  # At least 100 valid pixels
                # Reshape to [H, W, 1] for metric functions
                pred0_3d = pred0[..., np.newaxis]
                gt0_3d = gt0[..., np.newaxis]
                
                m_rel = m_rel_ae(gt0_3d, pred0_3d, mask=mask0)
                thresh_inl = thresh_inliers(
                    gt0_3d, pred0_3d, thresh=1.03, mask=mask0
                )
                abs_r = abs_rel(gt0, pred0, mask=mask0)
                
                if not np.isnan(m_rel):
                    m_rel_ae_list.append(m_rel)
                if not np.isnan(thresh_inl):
                    thresh_inliers_list.append(thresh_inl)
                if not np.isnan(abs_r):
                    abs_rel_list.append(abs_r)
        
        # View 1
        if C >= 2:
            pred1 = depth_map_np[b, 1]
            gt1 = depth1_gt_np[b]
            
            mask1 = (gt1 > 0.1) & np.isfinite(gt1)
            
            if mask1.sum() > 100:
                pred1_3d = pred1[..., np.newaxis]
                gt1_3d = gt1[..., np.newaxis]
                
                m_rel = m_rel_ae(gt1_3d, pred1_3d, mask=mask1)
                thresh_inl = thresh_inliers(
                    gt1_3d, pred1_3d, thresh=1.03, mask=mask1
                )
                abs_r = abs_rel(gt1, pred1, mask=mask1)
                
                if not np.isnan(m_rel):
                    m_rel_ae_list.append(m_rel)
                if not np.isnan(thresh_inl):
                    thresh_inliers_list.append(thresh_inl)
                if not np.isnan(abs_r):
                    abs_rel_list.append(abs_r)


def _build_megadepth1500_loader(
    batch_size: int = 1,
    num_workers: int = 4,
    load_depth: bool = False,
) -> DataLoader:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.append(
        str(repo_root / "third_party" / "accelerated_features")
    )
    from modules.eval.megadepth1500 import MegaDepth1500  # type: ignore

    dataset_dir = os.environ.get(
        "MEGADEPTH_DIR", "/mnt/data/jun.wang03/megadepth"
    )
    # MegaDepth_v1 root for depth maps
    val_npz_root = str(Path(dataset_dir) / "megadepth_indices/scene_info_val_1500")
    json_file = (
        repo_root / "third_party" / "accelerated_features" /
        "assets" / "megadepth_1500.json"
    )
    dataset = MegaDepth1500(
        json_file=str(json_file),
        root_dir=str(Path(dataset_dir) / "megadepth_test_1500"),
        load_depth=load_depth,
        val_npz_root=val_npz_root if load_depth else None,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )
    return loader


def _build_scannet1500_loader(
    batch_size: int = 1,
    num_workers: int = 4,
    wide_angle_scale: float = 1.5,
    apply_wide_angle: bool = False,
) -> DataLoader:
    """
    构建 ScanNet1500 数据加载器
    
    支持目录结构:
    1. $SCANNET1500_DIR/test.npz + scannet_test_1500/scene/
    2. $SCANNET1500_DIR/scannet_test_1500/test.npz + scene/
    
    Args:
        batch_size: batch 大小
        num_workers: 数据加载线程数
        wide_angle_scale: 广角感受野扩大倍数
        apply_wide_angle: 是否对 img1 应用广角变换
    """
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.append(
        str(repo_root / "third_party" / "accelerated_features")
    )
    from modules.eval.scannet1500_dataset import (  # type: ignore
        ScanNet1500Dataset
    )

    # 尝试多种方式获取 ScanNet1500 路径
    scannet_dir = os.environ.get("SCANNET1500_DIR", None)
    
    # if scannet_dir is None:
    #     # 优先尝试 LoFTR assets 目录（包含 test.npz 等元数据）
    #     loftr_path = (
    #         Path(__file__).parent.parent / 
    #         "third_party" / "LoFTR-master" / "assets" / "scannet_test_1500"
    #     )
    #     if loftr_path.exists() and (loftr_path / "test.npz").exists():
    #         scannet_dir = str(loftr_path)
    
    if scannet_dir is None:
        # 尝试从 SCANNET_ROOT 推导
        scannet_root = os.environ.get("SCANNET_ROOT", None)
        if scannet_root and Path(scannet_root).exists():
            test_1500_path = Path(scannet_root)
            if test_1500_path.exists():
                scannet_dir = str(test_1500_path)
    
    # 回退到默认路径
    if scannet_dir is None:
        scannet_dir = "/mnt/data/jun.wang03/scannet/scannet_test_1500"
    
    dataset = ScanNet1500Dataset(
        scannet_path=scannet_dir,
        wide_angle_scale=wide_angle_scale,
        apply_wide_angle_to_img1=apply_wide_angle,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )
    return loader


def _compute_warp_coverage(
    K0_norm: torch.Tensor,
    K1_norm: torch.Tensor,
    R_gt: torch.Tensor,
    feat_h: int,
    feat_w: int,
    device: torch.device,
) -> torch.Tensor:
    """
    计算warp coverage ratio - 特征图经GT旋转warp后的有效像素占比
    
    公式:
        H = K1 @ R @ K0^{-1}   (旋转单应矩阵)
        warped, valid_mask = homo_rot_features_indoor(dummy_feat, ...)
        coverage_ratio = valid_mask.mean(dim=[1,2,3])
    
    Args:
        K0_norm: [B, 3, 3] 归一化内参 (view0)
        K1_norm: [B, 3, 3] 归一化内参 (view1)
        R_gt: [B, 3, 3] GT旋转矩阵
        feat_h: 特征图高度
        feat_w: 特征图宽度
        device: 计算设备
    
    Returns:
        coverage_ratio: [B] 每个样本的coverage ratio (0~1)
    
    参考:
        Plan: warp_coverage_binned_eval_1db10103.plan.md
        
        使用单通道dummy特征避免加载实际encoder,
        use_dynamic_size=False保持固定尺寸输出
    """
    B = K0_norm.shape[0]
    
    # 创建dummy特征 [B, 1, feat_h, feat_w] 全1
    dummy_feat = torch.ones(
        B, 1, feat_h, feat_w, device=device, dtype=K0_norm.dtype
    )
    
    # 零轴角（因为直接使用R_gt）
    aa0 = torch.zeros(B, 3, device=device, dtype=K0_norm.dtype)
    
    # 调用homo_rot_features_indoor, use_dynamic_size=False保持固定尺寸
    _, valid_warped, _ = homo_rot_features_indoor(
        dummy_feat,
        K0_norm,
        K1_norm,
        aa0,
        R_gt=R_gt,
        use_dynamic_size=False,
    )
    
    # valid_warped: [B, 1, feat_h, feat_w] 二值mask
    # coverage_ratio: 有效像素占比
    coverage_ratio = valid_warped.mean(dim=[1, 2, 3])  # [B]
    
    return coverage_ratio


def evaluate_posenet_on_megadepth1500(
    enhancer: torch.nn.Module,
    device: torch.device,
    output_dir: Path | str,
    num_workers: int = 4,
    batch_size: int = 1,
    img_resize: tuple[int, int] = (608, 800),
    autocast_context=None,  # Optional autocast context for mixed precision
    eval_depth: bool = True,  # Whether to evaluate depth metrics
    feat_stride: int = 32,  # Feature map stride for coverage computation
) -> Dict[str, Any]:
    """
    Evaluate a PoseNet-style enhancer on MegaDepth1500.

    - enhancer: an initialized model; may be DDP-wrapped
    - device: device to run evaluation on
    - output_dir: directory to write JSON summary
    - autocast_context: optional autocast context for FP16/BF16 inference
    - eval_depth: whether to evaluate depth metrics (requires depth GT)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = _build_megadepth1500_loader(
        batch_size=batch_size,
        num_workers=num_workers,
        load_depth=eval_depth,
    )

    enhancer_module = enhancer.module if hasattr(enhancer, "module") else enhancer
    was_training = enhancer_module.training
    enhancer_module.eval()
    enhancer_module.to(device)

    rot_list = []
    trans_list = []
    t_err_list = []
    R_err_list = []
    err_max_list = []
    coverage_ratio_list = []
    
    # Depth metrics lists
    m_rel_ae_list = []
    thresh_inliers_list = []
    abs_rel_list = []

    # Use provided autocast context or create a dummy one
    if autocast_context is None:
        from contextlib import nullcontext
        autocast_context = nullcontext()

    # Import normalize_scene_by_depth_median from MegaDepth dataset
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(
        0, 
        str(repo_root / "third_party" / "accelerated_features")
    )
    from modules.dataset.megadepth.megadepth import (
        normalize_scene_by_depth_median
    )

    with torch.inference_mode(), autocast_context:
        for d in tqdm(loader, desc="Evaluating PoseNet on MegaDepth1500"):
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            T_1to0 = d["T_1to0"].to(device)
            if "scale0" in d and "scale1" in d:
                s0 = d["scale0"].to(device)
                s1 = d["scale1"].to(device)
                sx0, sy0 = (1.0 / s0[:, 0]), (1.0 / s0[:, 1])
                sx1, sy1 = (1.0 / s1[:, 0]), (1.0 / s1[:, 1])
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * sx0
                K0[:, 1, 1] = K0[:, 1, 1] * sy0
                K0[:, 0, 2] = K0[:, 0, 2] * sx0
                K0[:, 1, 2] = K0[:, 1, 2] * sy0
                K1[:, 0, 0] = K1[:, 0, 0] * sx1
                K1[:, 1, 1] = K1[:, 1, 1] * sy1
                K1[:, 0, 2] = K1[:, 0, 2] * sx1
                K1[:, 1, 2] = K1[:, 1, 2] * sy1
            
            if img_resize is not None:
                _, _, h0_old, w0_old = img0.shape
                _, _, h1_old, w1_old = img1.shape
                img0 = F.interpolate(
                    img0, size=img_resize, mode="bilinear",
                    align_corners=False
                )
                img1 = F.interpolate(
                    img1, size=img_resize, mode="bilinear",
                    align_corners=False
                )
                # scales (orig/new)
                s0x = (w0_old / float(img_resize[1]))
                s0y = (h0_old / float(img_resize[0]))
                s1x = (w1_old / float(img_resize[1]))
                s1y = (h1_old / float(img_resize[0]))
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * (1.0 / s0x)
                K0[:, 1, 1] = K0[:, 1, 1] * (1.0 / s0y)
                K0[:, 0, 2] = K0[:, 0, 2] * (1.0 / s0x)
                K0[:, 1, 2] = K0[:, 1, 2] * (1.0 / s0y)
                K1[:, 0, 0] = K1[:, 0, 0] * (1.0 / s1x)
                K1[:, 1, 1] = K1[:, 1, 1] * (1.0 / s1y)
                K1[:, 0, 2] = K1[:, 0, 2] * (1.0 / s1x)
                K1[:, 1, 2] = K1[:, 1, 2] * (1.0 / s1y)
            
            # Sync resize depth maps to match image size after img_resize
            if eval_depth and "depth0" in d and "depth1" in d:
                depth0_gt = d["depth0"].to(device)
                depth1_gt = d["depth1"].to(device)
                
                if depth0_gt.numel() > 0:
                    # Ensure depth0_gt has correct dimensions
                    if depth0_gt.dim() == 2:
                        depth0_gt = depth0_gt.unsqueeze(0)  # [H, W] -> 
                                                            # [1, H, W]
                    _, _, h0, w0 = img0.shape
                    # Resize to match img0 size
                    depth0_gt = F.interpolate(
                        depth0_gt.unsqueeze(1),  # [B, H, W] -> 
                                                 # [B, 1, H, W]
                        size=(h0, w0),
                        mode="bilinear"
                    ).squeeze(1)  # [B, 1, H, W] -> [B, H, W]
                
                if depth1_gt.numel() > 0:
                    # Ensure depth1_gt has correct dimensions
                    if depth1_gt.dim() == 2:
                        depth1_gt = depth1_gt.unsqueeze(0)  # [H, W] -> 
                                                            # [1, H, W]
                    _, _, h1, w1 = img1.shape
                    # Resize to match img1 size
                    depth1_gt = F.interpolate(
                        depth1_gt.unsqueeze(1),  # [B, H, W] -> 
                                                 # [B, 1, H, W]
                        size=(h1, w1),
                        mode="bilinear"
                    ).squeeze(1)  # [B, 1, H, W] -> [B, H, W]
                
                # Apply scene normalization (same as training)
                if depth0_gt.numel() > 0 and depth1_gt.numel() > 0:
                    # Process batch (for batch_size > 1)
                    B = depth0_gt.shape[0]
                    for b in range(B):
                        d0 = depth0_gt[b]  # [H, W]
                        d1 = depth1_gt[b]  # [H, W]
                        t_0to1 = T_0to1[b]  # [4, 4]
                        t_1to0 = T_1to0[b]  # [4, 4]
                        (
                            d0_norm, 
                            d1_norm, 
                            t_0to1_norm, 
                            t_1to0_norm,
                            scale_factor
                        ) = normalize_scene_by_depth_median(
                            d0,
                            d1,
                            t_0to1,
                            t_1to0,
                            target_median=100.0,  # 与训练时保持一致
                            min_scale=0.001,      # 与训练时保持一致
                            max_scale=10.0,     # 与训练时保持一致
                        )
                        
                        # Update depth and pose for this sample
                        depth0_gt[b] = d0_norm
                        depth1_gt[b] = d1_norm
                        T_0to1[b] = t_0to1_norm
                        T_1to0[b] = t_1to0_norm
                
                # Update data dict with normalized depth
                d["depth0"] = depth0_gt
                d["depth1"] = depth1_gt
            
            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)

            images = torch.stack([img0, img1], dim=1)
            
            # normalize intrinsics
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] = K0[:, 0, 0] / float(Wt)
            K0[:, 1, 1] = K0[:, 1, 1] / float(Ht)
            K0[:, 0, 2] = K0[:, 0, 2] / float(Wt)
            K0[:, 1, 2] = K0[:, 1, 2] / float(Ht)
            K1[:, 0, 0] = K1[:, 0, 0] / float(Wt)
            K1[:, 1, 1] = K1[:, 1, 1] / float(Ht)
            K1[:, 0, 2] = K1[:, 0, 2] / float(Wt)
            K1[:, 1, 2] = K1[:, 1, 2] / float(Ht)
            intrinsics = torch.stack([K0, K1], dim=1)
            B, V, C, H, W = images.shape
            near = torch.full(
                (B, V), 0.01, device=device, dtype=images.dtype
            )
            far = torch.full(
                (B, V), 1000.0, device=device, dtype=images.dtype
            )
            
            # Compute warp coverage ratio before model forward
            feat_h = Ht // feat_stride
            feat_w = Wt // feat_stride
            R_gt_rot = T_0to1[:, :3, :3]
            coverage = _compute_warp_coverage(
                K0, K1, R_gt_rot, feat_h, feat_w, device
            )
            coverage_ratio_list.append(float(coverage[0].item()))

            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1, 
                "gt_pose_1to0": T_1to0,

                "gt_depth0": d["depth0"] if "depth0" in d else None,
                "gt_depth1": d["depth1"] if "depth1" in d else None,
            }
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()(
                    {"context": context})["context"]
            ctx, _ = enhancer_module(context, ())
            eo = ctx.get("_enhancer_outputs", {}) if isinstance(
                ctx, dict
            ) else {}
            
            if False:
                    debug_sample_limit = int(
                        os.environ.get("DEBUG_SAMPLE_LIMIT", "5")
                    )
                    if hasattr(
                        evaluate_posenet_on_megadepth1500, "_debug_count"
                    ):
                        debug_count = (
                            evaluate_posenet_on_megadepth1500._debug_count
                        )
                    else:
                        debug_count = 0
                    
                    if debug_count < debug_sample_limit:
                        _visualize_depth_warp_for_debug(
                            img0=img0,
                            img1=img1,
                            depth0_gt=depth0_gt,
                            depth1_gt=depth1_gt,
                            T_0to1=T_0to1,
                            T_1to0=T_1to0,
                            K0_normalized=K0,
                            K1_normalized=K1,
                            output_dir=Path(output_dir),
                            data_dict=d,
                            scale_factor=scale_factor,
                            debug_count=debug_count,
                        )
                        evaluate_posenet_on_megadepth1500._debug_count = (
                            debug_count + 1
                        )
            pred_01 = eo.get("pred_pose_0to1", None)
            if pred_01 is None:
                continue

            rot_deg, trans_l2 = pose_metrics_from_se3(pred_01, T_0to1)
            rot_list.append(float(rot_deg.item()))
            trans_list.append(float(trans_l2.item()))

            t_err_deg, R_err_deg = pose_err_components_deg(pred_01, T_0to1)
            t_val = float(t_err_deg.mean().item())
            R_val = float(R_err_deg.mean().item())
            t_err_list.append(t_val)
            R_err_list.append(R_val)
            err_max_list.append(max(t_val, R_val))
            
            # Evaluate depth metrics if requested
            if eval_depth and "depth0" in d and "depth1" in d:
                depth_map = eo.get("depth_map", None)
                if depth_map is not None:
                    depth0_gt = d["depth0"]
                    depth1_gt = d["depth1"]
                    
                    # Skip if GT depth is empty
                    if (depth0_gt.numel() > 0 and depth1_gt.numel() > 0):
                        _compute_and_collect_depth_metrics(
                            depth_map,
                            depth0_gt,
                            depth1_gt,
                            device,
                            m_rel_ae_list,
                            thresh_inliers_list,
                            abs_rel_list,
                        )

    summary = {
        "num_samples": len(rot_list),
        "rot_deg_mean": (
            float(sum(rot_list) / max(len(rot_list), 1))
            if rot_list else None
        ),
        "trans_l2_mean": (
            float(sum(trans_list) / max(len(trans_list), 1))
            if trans_list else None
        ),
        "trans_deg_mean": (
            float(sum(t_err_list) / max(len(t_err_list), 1))
            if t_err_list else None
        ),
        "rot_auc": error_auc(rot_list) if rot_list else {},
        "maa_auc": error_auc(err_max_list) if err_max_list else {},
        "macc": {},
    }
    if err_max_list:
        import numpy as _np
        e = _np.array(err_max_list)
        for thr in (5, 10, 20):
            summary["macc"][f"mAcc@{thr}"] = float(
                (e <= thr).sum() / len(e)
            )
    
    # Add depth metrics to summary
    if eval_depth and m_rel_ae_list:
        import numpy as _np
        summary["depth_metrics"] = {
            "m_rel_ae_mean": float(_np.mean(m_rel_ae_list)),
            "m_rel_ae_median": float(_np.median(m_rel_ae_list)),
            "thresh_inliers_mean": float(_np.mean(thresh_inliers_list)),
            "thresh_inliers_median": float(_np.median(thresh_inliers_list)),
            "abs_rel_mean": float(_np.mean(abs_rel_list)),
            "abs_rel_median": float(_np.median(abs_rel_list)),
            "num_valid_samples": len(m_rel_ae_list),
        }
    
    # Add coverage ratio statistics and bucketed analysis
    if coverage_ratio_list:
        import numpy as _np
        coverage_arr = _np.array(coverage_ratio_list)
        
        # Coverage statistics
        summary["coverage_ratio_stats"] = {
            "mean": float(_np.mean(coverage_arr)),
            "median": float(_np.median(coverage_arr)),
            "min": float(_np.min(coverage_arr)),
            "max": float(_np.max(coverage_arr)),
        }
        
        # Bucketed analysis by coverage ratio
        # 定义coverage区间: [0.0, 0.3), [0.3, 0.5), [0.5, 0.7), 
        # [0.7, 0.9), [0.9, 1.01]
        coverage_bins = [0.0, 0.1, 1.01]
        summary["coverage_binned"] = {}
        
        err_max_arr = _np.array(err_max_list)
        
        for i in range(len(coverage_bins) - 1):
            bin_min = coverage_bins[i]
            bin_max = coverage_bins[i + 1]
            bin_name = f"[{bin_min:.1f}, {bin_max:.1f})"
            
            # 找到在此区间的样本
            mask = (coverage_arr >= bin_min) & (coverage_arr < bin_max)
            bin_err = err_max_arr[mask]
            
            if len(bin_err) > 0:
                # 计算mAcc@5/10/20
                bin_macc = {}
                for thr in (5, 10, 20):
                    bin_macc[f"mAcc@{thr}"] = float(
                        (bin_err <= thr).sum() / len(bin_err)
                    )
                
                # 计算maa_auc
                bin_auc = error_auc(bin_err.tolist())
                
                summary["coverage_binned"][bin_name] = {
                    "count": int(len(bin_err)),
                    **bin_macc,
                    "maa_auc": bin_auc,
                }
            else:
                summary["coverage_binned"][bin_name] = {
                    "count": 0,
                    "mAcc@5": None,
                    "mAcc@10": None,
                    "mAcc@20": None,
                    "maa_auc": {},
                }

    out_path = Path(output_dir) / "posenet_eval_megadepth.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    if was_training:
        enhancer_module.train()

    return summary


def evaluate_posenet_on_scannet1500(
    enhancer: torch.nn.Module,
    device: torch.device,
    output_dir: Path | str,
    num_workers: int = 4,
    batch_size: int = 1,
    img_resize: tuple[int, int] | None = (480, 640),
    autocast_context=None,
    wide_angle_scale: float = 1.5,
    apply_wide_angle: bool = False,
    eval_depth: bool = True,  # Whether to evaluate depth metrics
) -> Dict[str, Any]:
    """
    Evaluate PoseNet on ScanNet1500 test set.
    
    复用 MegaDepth 评测逻辑，只替换 dataset loader。
    
    Args:
        enhancer: PoseNet 模型
        device: 评测设备
        output_dir: 结果输出目录
        num_workers: DataLoader 线程数
        batch_size: batch 大小
        img_resize: 图像 resize 尺寸 (H, W)，None 表示不 resize
        autocast_context: 混合精度上下文
        wide_angle_scale: 广角感受野扩大倍数
        apply_wide_angle: 是否对 img1 应用广角变换（鲁棒性测试）
        eval_depth: 是否评测深度指标
    
    Returns:
        评测结果字典
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = _build_scannet1500_loader(
        batch_size=batch_size,
        num_workers=num_workers,
        wide_angle_scale=wide_angle_scale,
        apply_wide_angle=apply_wide_angle,
    )

    enhancer_module = (
        enhancer.module if hasattr(enhancer, "module") else enhancer
    )
    was_training = enhancer_module.training
    enhancer_module.eval()
    enhancer_module.to(device)

    rot_list = []
    trans_list = []
    t_err_list = []
    R_err_list = []
    err_max_list = []
    
    # Depth metrics lists
    m_rel_ae_list = []
    thresh_inliers_list = []
    abs_rel_list = []

    if autocast_context is None:
        from contextlib import nullcontext
        autocast_context = nullcontext()

    with torch.inference_mode(), autocast_context:
        for d in tqdm(
            loader, desc="Evaluating PoseNet on ScanNet1500"
        ):
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            T_1to0 = d["T_1to0"].to(device)

            # ScanNet 图像可能需要 resize
            if img_resize is not None:
                _, _, h0_old, w0_old = img0.shape
                _, _, h1_old, w1_old = img1.shape
                img0 = F.interpolate(
                    img0, size=img_resize, mode="bilinear",
                    align_corners=False
                )
                img1 = F.interpolate(
                    img1, size=img_resize, mode="bilinear",
                    align_corners=False
                )
                # 调整内参: K' = K * (new/old)
                s0x = float(img_resize[1]) / float(640)
                s0y = float(img_resize[0]) / float(480)
                s1x = float(img_resize[1]) / float(640)
                s1y = float(img_resize[0]) / float(480)
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * s0x
                K0[:, 1, 1] = K0[:, 1, 1] * s0y
                K0[:, 0, 2] = K0[:, 0, 2] * s0x
                K0[:, 1, 2] = K0[:, 1, 2] * s0y
                K1[:, 0, 0] = K1[:, 0, 0] * s1x
                K1[:, 1, 1] = K1[:, 1, 1] * s1y
                K1[:, 0, 2] = K1[:, 0, 2] * s1x
                K1[:, 1, 2] = K1[:, 1, 2] * s1y

            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)

            images = torch.stack([img0, img1], dim=1)

            # 归一化内参到 [0,1] 坐标系
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] = K0[:, 0, 0] / float(Wt)
            K0[:, 1, 1] = K0[:, 1, 1] / float(Ht)
            K0[:, 0, 2] = K0[:, 0, 2] / float(Wt)
            K0[:, 1, 2] = K0[:, 1, 2] / float(Ht)
            K1[:, 0, 0] = K1[:, 0, 0] / float(Wt)
            K1[:, 1, 1] = K1[:, 1, 1] / float(Ht)
            K1[:, 0, 2] = K1[:, 0, 2] / float(Wt)
            K1[:, 1, 2] = K1[:, 1, 2] / float(Ht)
            intrinsics = torch.stack([K0, K1], dim=1)
            
            # 准备 ViT 数据（如果存在）
            images_vit = None
            intrinsics_vit = None
            if "image0_vit" in d and "image1_vit" in d:
                img0_vit = d["image0_vit"].to(device)
                img1_vit = d["image1_vit"].to(device)
                K0_vit = d["K0_vit"].to(device)
                K1_vit = d["K1_vit"].to(device)
                
                # Pad to common size (如果需要)
                _, _, h0_vit, w0_vit = img0_vit.shape
                _, _, h1_vit, w1_vit = img1_vit.shape
                Ht_vit = max(h0_vit, h1_vit)
                Wt_vit = max(w0_vit, w1_vit)
                if h0_vit != Ht_vit or w0_vit != Wt_vit:
                    img0_vit = F.pad(
                        img0_vit, (0, Wt_vit - w0_vit, 0, Ht_vit - h0_vit)
                    )
                if h1_vit != Ht_vit or w1_vit != Wt_vit:
                    img1_vit = F.pad(
                        img1_vit, (0, Wt_vit - w1_vit, 0, Ht_vit - h1_vit)
                    )
                
                images_vit = torch.stack([img0_vit, img1_vit], dim=1)
                intrinsics_vit = torch.stack([K0_vit, K1_vit], dim=1)
            
            B, V, C, H, W = images.shape
            near = torch.full(
                (B, V), 0.01, device=device, dtype=images.dtype
            )
            far = torch.full(
                (B, V), 1000.0, device=device, dtype=images.dtype
            )

            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1,
                "gt_pose_1to0": T_1to0,
                "image_vit": images_vit,
                "intrinsics_vit": intrinsics_vit,
            }
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()(
                    {"context": context}
                )["context"]
            
            ctx, _ = enhancer_module(context, ())
            
            eo = ctx.get("_enhancer_outputs", {}) if isinstance(
                ctx, dict
            ) else {}
            pred_01 = eo.get("pred_pose_0to1", None)
            if pred_01 is None:
                continue

            rot_deg, trans_l2 = pose_metrics_from_se3(pred_01, T_0to1)
            rot_list.append(float(rot_deg.item()))
            trans_list.append(float(trans_l2.item()))

            t_err_deg, R_err_deg = pose_err_components_deg(
                pred_01, T_0to1
            )
            t_val = float(t_err_deg.mean().item())
            R_val = float(R_err_deg.mean().item())
            t_err_list.append(t_val)
            R_err_list.append(R_val)
            err_max_list.append(max(t_val, R_val))
            
            # Evaluate depth metrics if requested
            if eval_depth and "depth0" in d and "depth1" in d:
                depth_map = eo.get("depth_map", None)
                if depth_map is not None:
                    depth0_gt = d["depth0"]
                    depth1_gt = d["depth1"]
                    
                    # Skip if GT depth is empty
                    if (depth0_gt.numel() > 0 and depth1_gt.numel() > 0):
                        _compute_and_collect_depth_metrics(
                            depth_map,
                            depth0_gt,
                            depth1_gt,
                            device,
                            m_rel_ae_list,
                            thresh_inliers_list,
                            abs_rel_list,
                        )
            # if R_val > 10:
            #     # Debug: visualize homography rotation alignment
            #     homo_rot(
            #         context["image"][0, 0],
            #         context["image"][0, 1],
            #         context["intrinsics"][0, 0],
            #         context["intrinsics"][0, 1],
            #         T_0to1[0],
            #         save_path=(
            #             "/mnt/data/jun.wang03/IUPPose/"
            #             "eval_homo_rot.png"
            #         ),
            #         alpha=0.5,
            #     )
            #     homo_rot(
            #         context["image"][0, 0],
            #         context["image"][0, 1],
            #         context["intrinsics"][0, 0],
            #         context["intrinsics"][0, 1],
            #         pred_01[0],
            #         save_path=(
            #             "/mnt/data/jun.wang03/IUPPose/"
            #             "eval_homo_rot_pred.png"
            #         ),
            #         alpha=0.5,
            #     )
                # exit()

    summary = {
        "num_samples": len(rot_list),
        "rot_deg_mean": (
            float(sum(rot_list) / max(len(rot_list), 1))
            if rot_list else None
        ),
        "trans_l2_mean": (
            float(sum(trans_list) / max(len(trans_list), 1))
            if trans_list else None
        ),
        "trans_deg_mean": (
            float(sum(t_err_list) / max(len(t_err_list), 1))
            if t_err_list else None
        ),
        "rot_auc": error_auc(rot_list) if rot_list else {},
        "maa_auc": error_auc(err_max_list) if err_max_list else {},
        "macc": {},
    }
    if err_max_list:
        import numpy as _np
        e = _np.array(err_max_list)
        for thr in (5, 10, 20):
            summary["macc"][f"mAcc@{thr}"] = float(
                (e <= thr).sum() / len(e)
            )
    
    # Add depth metrics to summary
    if eval_depth and m_rel_ae_list:
        import numpy as _np
        summary["depth_metrics"] = {
            "m_rel_ae_mean": float(_np.mean(m_rel_ae_list)),
            "m_rel_ae_median": float(_np.median(m_rel_ae_list)),
            "thresh_inliers_mean": float(_np.mean(thresh_inliers_list)),
            "thresh_inliers_median": float(_np.median(thresh_inliers_list)),
            "abs_rel_mean": float(_np.mean(abs_rel_list)),
            "abs_rel_median": float(_np.median(abs_rel_list)),
            "num_valid_samples": len(m_rel_ae_list),
        }

    out_path = Path(output_dir) / "posenet_eval_scannet1500.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    if was_training:
        enhancer_module.train()

    return summary


def _build_scannet_val_loader(
    batch_size: int = 1,
    num_workers: int = 4,
    img_resize: tuple[int, int] | None = (800, 608),
    max_samples: int | None = None,
    max_pairs: int | None = 1000,
) -> DataLoader:
    """
    构建 ScanNet 验证集 DataLoader
    
    使用 scannet_indices/scene_data/val/*.npz
    
    Args:
        max_samples: 限制场景数量
        max_pairs: 限制图像对数量（从所有场景中均匀采样）
    """
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.append(
        str(repo_root / "third_party" / "accelerated_features")
    )
    from modules.dataset.scannet.scannet import ScanNetDataset
    from torch.utils.data import ConcatDataset, Subset

    scannet_root = os.environ.get(
        "SCANNET_ROOT",
        "/mnt/data/jun.wang03/IUPPose/OpenDataLab___ScanNet_v2"
    )
    scannet_root_path = Path(scannet_root)
    
    # 验证集 npz 文件
    val_npz_dir = (
        scannet_root_path / "scannet_indices" / "scene_data" / "val"
    )
    intrinsic_path = (
        scannet_root_path / "scannet_indices" / "intrinsics.npz"
    )
    data_root = scannet_root_path / "raw" / "scans"
    
    if not val_npz_dir.exists():
        raise FileNotFoundError(f"Val dir not found: {val_npz_dir}")
    
    val_npz_paths = sorted(val_npz_dir.glob("*.npz"))
    if not val_npz_paths:
        raise FileNotFoundError(
            f"No val npz files in {val_npz_dir}"
        )
    
    # 限制场景数量（快速验证）
    if max_samples is not None:
        val_npz_paths = val_npz_paths[:max_samples]
    
    datasets = []
    for npz_path in tqdm(
        val_npz_paths, desc="Loading ScanNet val scenes"
    ):
        dataset = ScanNetDataset(
            root_dir=str(data_root),
            npz_path=str(npz_path),
            intrinsic_path=str(intrinsic_path),
            mode="val",
            min_overlap_score=0.0,
            augment_fn=None,
            img_resize=img_resize,
        )
        if len(dataset) > 0:
            datasets.append(dataset)
    
    if not datasets:
        raise ValueError("No valid val datasets found")
    
    dataset = ConcatDataset(datasets)
    
    # 限制图像对数量（均匀采样）
    if max_pairs is not None and len(dataset) > max_pairs:
        import numpy as np
        indices = np.linspace(
            0, len(dataset) - 1, max_pairs, dtype=int
        ).tolist()
        dataset = Subset(dataset, indices)
        print(f"采样 {max_pairs} 个图像对 (总共 {len(indices)})")
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


def evaluate_posenet_on_scannet_val(
    enhancer: torch.nn.Module,
    device: torch.device,
    output_dir: Path | str,
    num_workers: int = 4,
    batch_size: int = 1,
    img_resize: tuple[int, int] | None = (800, 608),
    autocast_context=None,
    max_samples: int | None = 50,
    max_pairs: int | None = 1000,
) -> Dict[str, Any]:
    """
    在 ScanNet 训练集的验证集上评测
    
    与测试集评测的区别：
    - 使用 val/ 目录的 npz 文件
    - 数据格式与训练集相同
    - 可以访问 depth 信息
    
    Args:
        enhancer: PoseNet 模型
        device: 评测设备
        output_dir: 结果输出目录
        num_workers: DataLoader 线程数
        batch_size: batch 大小
        img_resize: 图像 resize 尺寸 (H, W)
        autocast_context: 混合精度上下文
        max_samples: 限制场景数量（用于快速测试）
        max_pairs: 限制图像对数量（均匀采样）
    
    Returns:
        评测结果字典
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = _build_scannet_val_loader(
        batch_size=batch_size,
        num_workers=num_workers,
        img_resize=img_resize,
        max_samples=max_samples,
        max_pairs=max_pairs,
    )

    enhancer_module = (
        enhancer.module if hasattr(enhancer, "module") else enhancer
    )
    was_training = enhancer_module.training
    enhancer_module.eval()
    enhancer_module.to(device)

    rot_list = []
    trans_list = []
    t_err_list = []
    R_err_list = []
    err_max_list = []

    if autocast_context is None:
        from contextlib import nullcontext
        autocast_context = nullcontext()

    with torch.inference_mode(), autocast_context:
        for d in tqdm(
            loader, desc="Evaluating on ScanNet Val Set"
        ):
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            T_1to0 = d["T_1to0"].to(device)

            # ScanNet dataset 已经处理了 resize 和 scale
            # 这里不需要额外的 resize（与训练集一致）
            
            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)

            images = torch.stack([img0, img1], dim=1)

            # 归一化内参到 [0,1] 坐标系
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] = K0[:, 0, 0] / float(Wt)
            K0[:, 1, 1] = K0[:, 1, 1] / float(Ht)
            K0[:, 0, 2] = K0[:, 0, 2] / float(Wt)
            K0[:, 1, 2] = K0[:, 1, 2] / float(Ht)
            K1[:, 0, 0] = K1[:, 0, 0] / float(Wt)
            K1[:, 1, 1] = K1[:, 1, 1] / float(Ht)
            K1[:, 0, 2] = K1[:, 0, 2] / float(Wt)
            K1[:, 1, 2] = K1[:, 1, 2] / float(Ht)
            intrinsics = torch.stack([K0, K1], dim=1)
            
            B, V, C, H, W = images.shape
            near = torch.full(
                (B, V), 0.01, device=device, dtype=images.dtype
            )
            far = torch.full(
                (B, V), 1000.0, device=device, dtype=images.dtype
            )

            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1,
                "gt_pose_1to0": T_1to0,
            }
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()(
                    {"context": context}
                )["context"]
            
            ctx, _ = enhancer_module(context, ())
            
            eo = ctx.get("_enhancer_outputs", {}) if isinstance(
                ctx, dict
            ) else {}
            pred_01 = eo.get("pred_pose_0to1", None)
            if pred_01 is None:
                continue

            rot_deg, trans_l2 = pose_metrics_from_se3(pred_01, T_0to1)
            rot_list.append(float(rot_deg.item()))
            trans_list.append(float(trans_l2.item()))

            t_err_deg, R_err_deg = pose_err_components_deg(
                pred_01, T_0to1
            )
            t_val = float(t_err_deg.mean().item())
            R_val = float(R_err_deg.mean().item())
            t_err_list.append(t_val)
            R_err_list.append(R_val)
            err_max_list.append(max(t_val, R_val))

    summary = {
        "num_samples": len(rot_list),
        "rot_deg_mean": (
            float(sum(rot_list) / max(len(rot_list), 1))
            if rot_list else None
        ),
        "trans_l2_mean": (
            float(sum(trans_list) / max(len(trans_list), 1))
            if trans_list else None
        ),
        "trans_deg_mean": (
            float(sum(t_err_list) / max(len(t_err_list), 1))
            if t_err_list else None
        ),
        "rot_auc": error_auc(rot_list) if rot_list else {},
        "maa_auc": error_auc(err_max_list) if err_max_list else {},
        "macc": {},
    }
    
    if err_max_list:
        import numpy as _np
        e = _np.array(err_max_list)
        for thr in (5, 10, 20):
            summary["macc"][f"mAcc@{thr}"] = float(
                (e <= thr).sum() / len(e)
            )

    out_path = Path(output_dir) / "posenet_eval_scannet_val.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    if was_training:
        enhancer_module.train()

    return summary

