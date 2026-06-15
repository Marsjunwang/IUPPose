"""
深度误差评测指标

参考自 mapanything/utils/metrics.py
"""

import numpy as np


def valid_mean(arr, mask, axis=None, keepdims=np._NoValue):
    """
    计算数组中有效元素的均值
    
    公式:
        valid_mean = sum(arr * mask) / sum(mask)
    
    Args:
        arr: 要计算均值的数组
        mask: 数值或布尔值数组，表示元素权重或有效性
              对于布尔型，False 表示无效
        axis: 要规约的维度
        keepdims: 若为 True，保留长度为 1 的规约维度
    
    Returns:
        valid_mean: 均值数组/标量
        is_valid: 布尔数组/标量，指示均值是否计算成功
    """
    mask = mask.astype(arr.dtype) if mask.dtype == bool else mask
    num_valid = np.sum(mask, axis=axis, keepdims=keepdims)
    masked_arr = arr * mask
    masked_arr_sum = np.sum(masked_arr, axis=axis, keepdims=keepdims)

    with np.errstate(divide="ignore", invalid="ignore"):
        valid_mean_val = masked_arr_sum / num_valid
        is_valid = np.isfinite(valid_mean_val)
        valid_mean_val = np.nan_to_num(
            valid_mean_val, nan=0, posinf=0, neginf=0
        )

    return valid_mean_val, is_valid


def m_rel_ae(gt, pred, mask=None, output_scaling_factor=1.0):
    """
    计算平均相对绝对误差（Mean Relative Absolute Error）
    
    公式:
        m_rel_ae = mean(||pred - gt|| / ||gt||)
    
    对场景尺度不敏感，适用于归一化深度/3D点云评测。
    
    来源:
        常用于深度估计和3D重建评测
    
    Args:
        gt: GT图（HxWxC 的 numpy 数组）
        pred: 预测图（HxWxC 的 numpy 数组）
        mask: HxW 布尔数组，False 表示无效。默认: None
        output_scaling_factor: 输出缩放因子（如转换为百分比）。默认: 1
    
    Returns:
        m_rel_ae: 标量，若无效则返回 np.nan
    """
    error_norm = np.linalg.norm(pred - gt, axis=-1)
    gt_norm = np.linalg.norm(gt, axis=-1)

    gt_norm_valid = (gt_norm) > 0
    if mask is not None:
        combined_mask = mask & gt_norm_valid
    else:
        combined_mask = gt_norm_valid

    with np.errstate(divide="ignore", invalid="ignore"):
        rel_ae = np.nan_to_num(
            error_norm / gt_norm, nan=0, posinf=0, neginf=0
        )

    m_rel_ae_val, valid = valid_mean(rel_ae, combined_mask)

    m_rel_ae_val = m_rel_ae_val * output_scaling_factor
    m_rel_ae_val = m_rel_ae_val if valid else np.nan

    return m_rel_ae_val


def thresh_inliers(gt, pred, thresh=1.03, mask=None, 
                   output_scaling_factor=1.0):
    """
    计算 inlier 比例（误差在阈值内的像素比例）
    
    公式:
        inlier_ratio = mean(max(||pred||/||gt||, ||gt||/||pred||) < thresh)
    
    统计相对误差在阈值内的像素比例。
    
    来源:
        常用于深度估计和3D重建评测，默认阈值 1.03 表示 3% 误差
    
    Args:
        gt: GT深度图（HxW 的 numpy 数组）。负值或 0 表示无效
        pred: 预测深度图（HxW 的 numpy 数组）
        thresh: 相对差异阈值。默认: 1.03 (3%)
        mask: HxW 布尔数组，False 表示无效。默认: None
        output_scaling_factor: 输出缩放因子（如转换为百分比）。默认: 1
    
    Returns:
        inlier_ratio: 标量，若无效则返回 np.nan
    """
    # 计算范数
    gt_norm = np.linalg.norm(gt, axis=-1)
    pred_norm = np.linalg.norm(pred, axis=-1)

    gt_norm_valid = (gt_norm) > 0
    if mask is not None:
        combined_mask = mask & gt_norm_valid
    else:
        combined_mask = gt_norm_valid

    with np.errstate(divide="ignore", invalid="ignore"):
        # pred=0 应为 outlier
        rel_1 = np.nan_to_num(
            gt_norm / pred_norm,
            nan=thresh + 1,
            posinf=thresh + 1,
            neginf=thresh + 1,
        )
        # gt=0 会被 mask 过滤
        rel_2 = np.nan_to_num(
            pred_norm / gt_norm, nan=0, posinf=0, neginf=0
        )

    max_rel = np.maximum(rel_1, rel_2)
    # 1 for inliers, 0 for outliers
    inliers = ((0 < max_rel) & (max_rel < thresh)).astype(np.float32)

    inlier_ratio, valid = valid_mean(inliers, combined_mask)

    inlier_ratio = inlier_ratio * output_scaling_factor
    inlier_ratio = inlier_ratio if valid else np.nan

    return inlier_ratio


def abs_rel(gt, pred, mask=None, output_scaling_factor=1.0):
    """
    计算绝对相对误差（Absolute Relative Error）
    
    公式:
        abs_rel = mean(|pred - gt| / gt)
    
    标准的深度估计误差指标，对深度值的相对误差进行评测。
    
    来源:
        Eigen et al. "Depth Map Prediction from a Single Image
        using a Multi-Scale Deep Network" (NIPS 2014)
        https://arxiv.org/abs/1406.2283
    
    Args:
        gt: GT深度图（HxW 的 numpy 数组）
        pred: 预测深度图（HxW 的 numpy 数组）
        mask: HxW 布尔数组，False 表示无效。默认: None
        output_scaling_factor: 输出缩放因子（如转换为百分比）。默认: 1
    
    Returns:
        abs_rel: 标量，若无效则返回 np.nan
    """
    # 确保输入是二维（对于深度图）
    if gt.ndim > 2:
        gt = np.linalg.norm(gt, axis=-1)
    if pred.ndim > 2:
        pred = np.linalg.norm(pred, axis=-1)
    
    gt_valid = (gt > 0) & np.isfinite(gt)
    if mask is not None:
        combined_mask = mask & gt_valid
    else:
        combined_mask = gt_valid

    with np.errstate(divide="ignore", invalid="ignore"):
        rel_error = np.abs(pred - gt) / gt
        rel_error = np.nan_to_num(rel_error, nan=0, posinf=0, neginf=0)

    abs_rel_val, valid = valid_mean(rel_error, combined_mask)

    abs_rel_val = abs_rel_val * output_scaling_factor
    abs_rel_val = abs_rel_val if valid else np.nan

    return abs_rel_val

