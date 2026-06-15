"""
深度-姿态尺度一致性损失（职责分离设计）

实现三种互补的损失：
1. Geometric Consistency: 预测值间的几何自洽（与GT尺度无关）
2. Scale Ratio: 尺度比率对齐GT（统计量约束）
3. Photometric: 光度重投影（视觉约束）

参考设计文档：深度-姿态尺度一致性Loss（职责分离版）
"""
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional

from .warp_utils import (
    warp_depth,
    warp_image,
    invert_pose,
    compute_ssim,
)


class LossScaleConsistency(nn.Module):
    """
    深度-姿态尺度一致性损失
    
    核心思想：
    - Geometric Loss: 确保 D0、D1、T 在同一尺度下几何协调
    - Scale Ratio Loss: 确保深度和平移以相同比例偏离GT
    - Photometric Loss: 通过图像重建隐式约束深度和姿态
    
    参考：
    - MVSNet (ECCV 2018): 循环一致性检查
    - Monodepth2 (ICCV 2019): 自监督光度损失
    """
    
    def __init__(
        self,
        use_geometric: bool = True,
        use_scale_ratio: bool = True,
        use_photometric: bool = True,
        geometric_weight: float = 1.0,
        scale_ratio_weight: float = 0.1,
        photometric_weight: float = 1.0,
        use_ssim: bool = True,
        ssim_weight: float = 0.85,
        depth_min_threshold: float = 0.1,
    ):
        """
        Args:
            use_geometric: 是否使用几何一致性损失
            use_scale_ratio: 是否使用尺度比率损失
            use_photometric: 是否使用光度重投影损失
            geometric_weight: 几何一致性损失权重
            scale_ratio_weight: 尺度比率损失权重
            photometric_weight: 光度重投影损失权重
            use_ssim: 是否在光度损失中使用SSIM
            ssim_weight: SSIM在光度损失中的权重
            depth_min_threshold: 有效深度的最小阈值
        """
        super().__init__()
        self.use_geometric = use_geometric
        self.use_scale_ratio = use_scale_ratio
        self.use_photometric = use_photometric
        
        self.geometric_weight = geometric_weight
        self.scale_ratio_weight = scale_ratio_weight
        self.photometric_weight = photometric_weight
        
        self.use_ssim = use_ssim
        self.ssim_weight = ssim_weight
        self.depth_min_threshold = depth_min_threshold
    
    def forward(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
    ) -> Tensor:
        """
        计算尺度一致性损失
        
        Args:
            enhancer_outputs: Enhancer输出，包含:
                - depth_map: [B, 2, H, W] 预测深度
                - pred_pose_0to1: [B, 4, 4] 预测位姿
            batch: 批次数据，包含:
                - depth0, depth1: [B, H, W] GT深度
                - T_0to1: [B, 4, 4] GT位姿
                - K: [B, 3, 3] 相机内参
            images: [B, 2, 3, H, W] 输入图像
        
        Returns:
            loss: 总损失
        """
        loss = torch.tensor(0.0, device=images.device)
        
        # 提取数据
        depth_map = enhancer_outputs.get('depth_map')
        T_pred = enhancer_outputs.get('pred_pose_0to1')
        
        if depth_map is None or T_pred is None:
            return loss
        
        D0_pred = depth_map[:, 0]  # [B, H, W]
        D1_pred = depth_map[:, 1]  # [B, H, W]
        K0 = batch.get('K0')
        K1 = batch.get('K1')
        
        
        # 1. 几何一致性损失（仅预测值间）
        if self.use_geometric and K0 is not None and K1 is not None:
            loss_geo = self._geometric_consistency_loss(
                D0_pred, D1_pred, T_pred, K0, K1
            )
            loss = loss + self.geometric_weight * loss_geo
        
        B, Hf, Wf = D0_pred.shape
        Ht, Wt = batch.get('depth0').shape[-2:]
        
        if Hf != Ht or Wf != Wt:
            D0_pred_up = F.interpolate(
                D0_pred.unsqueeze(1),  # [B, 1, H, W] - 添加通道维
                size=(Ht, Wt),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)  # [B, H, W]
            D1_pred_up = F.interpolate(
                D1_pred.unsqueeze(1),  # [B, 1, H, W] - 添加通道维
                size=(Ht, Wt),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)  # [B, H, W]
        else:
            D0_pred_up = D0_pred
            D1_pred_up = D1_pred
        # 2. 尺度比率一致性损失（对齐GT）
        if self.use_scale_ratio:
            D0_gt = batch.get('depth0')
            D1_gt = batch.get('depth1')
            T_gt = batch.get('T_0to1')
            
            if (D0_gt is not None and D1_gt is not None and 
                T_gt is not None):
                loss_scale = self._scale_ratio_consistency_loss(
                    D0_pred_up, D1_pred_up, T_pred,
                    D0_gt, D1_gt, T_gt
                )
                loss = loss + self.scale_ratio_weight * loss_scale
        
        # 3. 光度重投影损失
        if self.use_photometric and K0 is not None and K1 is not None:
            I0 = images[:, 0]  # [B, 3, H, W]
            I1 = images[:, 1]  # [B, 3, H, W]
            loss_photo = self._photometric_loss(
                I0, I1, D0_pred_up, D1_pred_up, T_pred, K0, K1
            )
            loss = loss + self.photometric_weight * loss_photo
        
        return loss
    
    def _geometric_consistency_loss(
        self,
        D0_pred: Tensor,
        D1_pred: Tensor,
        T_pred: Tensor,
        K0: Tensor,
        K1: Tensor,
    ) -> Tensor:
        """
        几何一致性损失：确保D0、D1、T在同一尺度下自洽
        
        使用反向 Warp 实现循环一致性约束：
        
        前向：用 D1 的深度反向采样 D0
        - 从 D1 视图出发，用 D1_pred 反投影到 3D
        - 变换到 D0 坐标系，采样 D0_pred
        - 比较采样结果与 D1_pred 的一致性
        
        后向：用 D0 的深度反向采样 D1
        - 从 D0 视图出发，用 D0_pred 反投影到 3D
        - 变换到 D1 坐标系，采样 D1_pred
        - 比较采样结果与 D0_pred 的一致性
        
        参考：
        MVSNet系列的循环一致性检查
        论文: Yao et al. "MVSNet: Depth Inference for Unstructured 
              Multi-view Stereo" (ECCV 2018)
        
        Args:
            D0_pred: [B, H, W] view0深度预测
            D1_pred: [B, H, W] view1深度预测
            T_pred: [B, 4, 4] view0到view1的变换
            K0: [B, 3, 3] view0相机内参
            K1: [B, 3, 3] view1相机内参
        
        Returns:
            loss: 几何一致性损失
        """
        # 前向：用 D1 反向采样 D0，比较结果与 D1
        # depth_dst=D1_pred 用于反投影
        # depth_src=D0_pred 用于采样
        # 输出：在 D1 视图下采样到的 D0 深度值
        D0_warped_to_1, mask_fwd = warp_depth(
            depth_src=D0_pred,
            depth_dst=D1_pred,
            T_src_to_dst=T_pred,
            K0=K0,
            K1=K1
        )
        
        # 后向：用 D0 反向采样 D1，比较结果与 D0
        T_inv = invert_pose(T_pred)
        D1_warped_to_0, mask_bwd = warp_depth(
            depth_src=D1_pred,
            depth_dst=D0_pred,
            T_src_to_dst=T_inv,
            K0=K1,
            K1=K0
        )
        
        # 一致性误差（使用相对误差，对尺度不敏感）
        # 前向：D0投影到D1视图，应该与D1_pred一致
        loss_fwd = (
            (D0_warped_to_1 - D1_pred).abs() / (D1_pred + 1e-6)
        )[mask_fwd.bool()].mean()
        
        # 后向：D1投影到D0视图，应该与D0_pred一致
        loss_bwd = (
            (D1_warped_to_0 - D0_pred).abs() / (D0_pred + 1e-6)
        )[mask_bwd.bool()].mean()
        
        # 处理空mask的情况
        if loss_fwd.isnan():
            loss_fwd = torch.tensor(0.0, device=D0_pred.device)
        if loss_bwd.isnan():
            loss_bwd = torch.tensor(0.0, device=D0_pred.device)
        
        return (loss_fwd + loss_bwd) / 2
    
    def _scale_ratio_consistency_loss(
        self,
        D0_pred: Tensor,
        D1_pred: Tensor,
        T_pred: Tensor,
        D0_gt: Tensor,
        D1_gt: Tensor,
        T_gt: Tensor,
    ) -> Tensor:
        """
        尺度比率一致性：确保深度和平移以相同比例偏离GT
        
        单向实现（view1方向）：
        - 只使用 D1_pred 和 depth1 计算深度比率
        - 使用 T_pred 的逆变换计算平移比率（等价于pred_pose_1to0）
        - 约束 depth_ratio ≈ trans_ratio
        
        核心思想：
        即使预测值都是GT的2倍，只要depth和trans都是2倍，就能保持一致
        
        Args:
            D0_pred: [B, H, W] view0预测深度（未使用）
            D1_pred: [B, H, W] view1预测深度
            T_pred: [B, 4, 4] view0到view1的预测位姿
            D0_gt: [B, H, W] view0 GT深度（未使用）
            D1_gt: [B, H, W] view1 GT深度
            T_gt: [B, 4, 4] view0到view1的GT位姿
        
        Returns:
            loss: 尺度比率损失
        """
        # 深度尺度比率（使用中位数，对异常值鲁棒）
        # 只使用 view1 的深度
        valid_1 = D1_gt > self.depth_min_threshold
        
        if valid_1.sum() == 0:
            return torch.tensor(0.0, device=D0_pred.device)
        
        depth_pred_median = D1_pred[valid_1].median()
        depth_gt_median = D1_gt[valid_1].median()
        depth_ratio = depth_pred_median / (depth_gt_median + 1e-8)
        
        # 平移尺度比率（使用逆变换，等价于1to0方向）
        T_pred_inv = invert_pose(T_pred)
        T_gt_inv = invert_pose(T_gt)
        
        trans_pred_norm = T_pred_inv[:, :3, 3].norm(dim=-1).mean()
        trans_gt_norm = T_gt_inv[:, :3, 3].norm(dim=-1).mean()
        trans_ratio = trans_pred_norm / (trans_gt_norm + 1e-8)
        
        # 对数空间约束（尺度不变）
        loss = (depth_ratio.log() - trans_ratio.log()).abs().mean()
        
        return loss
    
    def _photometric_loss(
        self,
        I0: Tensor,
        I1: Tensor,
        D0_pred: Tensor,
        D1_pred: Tensor,
        T_pred: Tensor,
        K0: Tensor,
        K1: Tensor
    ) -> Tensor:
        """
        光度重投影损失：通过图像重建隐式约束深度和姿态
        
        单向实现（0to1）：
        - 使用 D1_pred 作为目标深度
        - 用 T_pred (view0到view1) 反向采样 I0
        - 比较采样结果与 I1 的光度一致性
        
        参考：
        Monodepth2: "Digging Into Self-Supervised Monocular Depth 
        Estimation" (ICCV 2019)
        论文: https://arxiv.org/abs/1806.01260
        
        公式：
        L = α·SSIM(I1, I1') + (1-α)·L1(I1, I1')
        其中 I1' 是用反向 warp 从 I0 采样得到的结果
        
        Args:
            I0: [B, 3, H, W] view0图像（源）
            I1: [B, 3, H, W] view1图像（目标）
            D0_pred: [B, H, W] view0深度预测（未使用）
            D1_pred: [B, H, W] view1深度预测
            T_pred: [B, 4, 4] view0到view1的位姿预测
            K0: [B, 3, 3] view0相机内参
            K1: [B, 3, 3] view1相机内参
        
        Returns:
            loss: 光度重投影损失
        """
        # 单向 warp：从 view1 (目标) 反向采样 view0 (源)
        # depth_dst=D1_pred 用于反投影
        # image_src=I0 用于采样
        I1_warped, mask_0to1 = warp_image(
            image_src=I0,
            depth_dst=D1_pred,
            T_src_to_dst=T_pred,
            K0=K0,
            K1=K1
        )
        
        if mask_0to1.sum() == 0:
            return torch.tensor(0.0, device=I0.device)
        
        # SSIM + L1 组合（Monodepth2配置）
        if self.use_ssim:
            ssim_map_0to1 = compute_ssim(I1, I1_warped)
            loss_ssim_0to1 = (1 - ssim_map_0to1) / 2
            loss_l1_0to1 = (I1 - I1_warped).abs()
            
            # 按通道合并
            loss0to1 = (
                self.ssim_weight * loss_ssim_0to1
                + (1 - self.ssim_weight) * loss_l1_0to1
            )
        else:
            loss0to1 = (I1 - I1_warped).abs()
        
        # 只在有效区域计算
        mask_expanded0to1 = mask_0to1.unsqueeze(1).expand_as(loss0to1)
        loss = loss0to1[mask_expanded0to1.bool()].mean()
        
        return loss


class LossScaleConsistencyWrapper(nn.Module):
    """
    尺度一致性损失的包装器，用于与训练框架集成
    
    提供统一的接口供loss_computer调用
    """
    
    def __init__(
        self,
        weight: float = 0.1,
        use_geometric: bool = True,
        use_scale_ratio: bool = True,
        use_photometric: bool = True,
        geometric_weight: float = 1.0,
        scale_ratio_weight: float = 0.1,
        photometric_weight: float = 1.0,
        use_ssim: bool = True,
        ssim_weight: float = 0.85,
    ):
        """
        Args:
            weight: 整体损失权重
            其他参数见 LossScaleConsistency
        """
        super().__init__()
        self.weight = weight
        self.loss_fn = LossScaleConsistency(
            use_geometric=use_geometric,
            use_scale_ratio=use_scale_ratio,
            use_photometric=use_photometric,
            geometric_weight=geometric_weight,
            scale_ratio_weight=scale_ratio_weight,
            photometric_weight=photometric_weight,
            use_ssim=use_ssim,
            ssim_weight=ssim_weight,
        )
    
    def compute_loss(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
    ) -> Tensor:
        """
        计算加权后的尺度一致性损失
        
        Args:
            enhancer_outputs: Enhancer输出
            batch: 批次数据
            images: 输入图像
        
        Returns:
            loss: 加权损失
        """
        loss = self.loss_fn(enhancer_outputs, batch, images)
        return self.weight * loss

