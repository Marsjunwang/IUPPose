"""损失计算器模块

PoseJointEnhancerV2 专用损失计算器
"""
import math
import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Dict, Any

from src.model.decoder.decoder import DecoderOutput


class V2LossComputer:
    """
    PoseJointEnhancerV2 专用损失计算器
    
    计算以下损失：
    1. 位姿损失（旋转 + 平移）
    2. 深度损失（双通道逆深度）
    3. 可选：双向位姿损失（1->0方向）
    4. 可选：尺度一致性损失（几何+比率+光度）
    
    尺度一致性配置示例：
        scale_consistency_cfg = {
            "enabled": True,
            "weight": 0.1,
            "use_geometric": True,
            "use_scale_ratio": True,
            "use_photometric": True,
            "geometric_weight": 1.0,
            "scale_ratio_weight": 0.1,
            "photometric_weight": 0.5,
            "use_ssim": True,
            "ssim_weight": 0.85,
        }
    """
    
    def __init__(
        self,
        pose_loss_fn,
        depth_weight: float = 0.1,
        enable_bidir: bool = False,
        depth_loss_type: str = "silog",
        silog_alpha: float = 0.5,
        scale_consistency_cfg: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            pose_loss_fn: LossPoseRelative 实例
            depth_weight: 深度损失权重
            enable_bidir: 是否启用双向位姿监督
            depth_loss_type: 深度损失类型 ("l1" 或 "silog")
            silog_alpha: SILOG损失的alpha参数，默认0.5
            scale_consistency_cfg: 尺度一致性损失配置字典（可选）
        """
        self.pose_loss_fn = pose_loss_fn
        self.depth_weight = depth_weight
        self.enable_bidir = enable_bidir
        self.depth_loss_type = depth_loss_type
        self.silog_alpha = silog_alpha
        
        # 内部创建尺度一致性损失
        self.scale_consistency_loss = None
        if (scale_consistency_cfg 
            and scale_consistency_cfg.get("enabled", False)):
            from src.loss.loss_scale_consistency import (
                LossScaleConsistencyWrapper
            )
            self.scale_consistency_loss = LossScaleConsistencyWrapper(
                weight=scale_consistency_cfg.get("weight", 0.1),
                use_geometric=scale_consistency_cfg.get(
                    "use_geometric", True
                ),
                use_scale_ratio=scale_consistency_cfg.get(
                    "use_scale_ratio", True
                ),
                use_photometric=scale_consistency_cfg.get(
                    "use_photometric", True
                ),
                geometric_weight=scale_consistency_cfg.get(
                    "geometric_weight", 1.0
                ),
                scale_ratio_weight=scale_consistency_cfg.get(
                    "scale_ratio_weight", 0.1
                ),
                photometric_weight=scale_consistency_cfg.get(
                    "photometric_weight", 1.0
                ),
                use_ssim=scale_consistency_cfg.get("use_ssim", True),
                ssim_weight=scale_consistency_cfg.get("ssim_weight", 0.85),
            )
    
    def compute_loss(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
        global_step: int,
    ) -> tuple[Tensor, dict]:
        """
        计算所有损失
        
        支持多级监督：如果 enhancer_outputs 包含 is_multi_stage=True
        和 all_iterations 字段，则对所有迭代计算加权损失
        
        Args:
            enhancer_outputs: Enhancer 输出字典，包含:
                - pred_pose_0to1: [B, 4, 4]
                - pred_pose_1to0: [B, 4, 4] (可选)
                - depth_map: [B, 2, H, W] (可选)
                - is_multi_stage: bool (可选，表示是否为多级监督)
                - all_iterations: list[dict] (可选，所有迭代的输出)
                - is_multi_stage_rot: bool (可选，多级旋转监督)
            batch: 批次数据，包含:
                - T_0to1: GT pose [B, 4, 4]
                - T_1to0: GT pose [B, 4, 4] (可选)
                - depth0, depth1: GT depth [B, H, W]
                - K0, K1: 相机内参 [B, 3, 3] (可选)
                - rotation_stage1_mode: "full" or "yaw_only" (可选)
            images: 输入图像 [B, 2, 3, H, W]
            global_step: 当前训练步数
        
        Returns:
            loss: 总损失
            metrics: 记录指标 {
                'loss_pose': float,
                'loss_depth': float,
                'rot_deg': float,
                'trans_deg': float,
                ...
            }
        """
        # FM iterative rotation mode
        if enhancer_outputs.get("fm_enabled", False):
            return self.compute_fm_rotation_loss(
                enhancer_outputs, batch, images, global_step
            )

        # 检测多级旋转监督模式
        if enhancer_outputs.get("is_multi_stage_rot", False):
            return self.compute_multi_stage_rotation_loss(
                enhancer_outputs, batch, images, global_step
            )
        
        # 如果是迭代式监督模式，调用专门的方法
        if enhancer_outputs.get("is_multi_stage", False):
            return self.compute_iter_loss(
                enhancer_outputs, batch, images, global_step
            )
        
        metrics = {}
        total_loss = 0.0
        
        # 单级旋转监督（非 is_multi_stage_rot 时，若有 pred_rot_coarse_0to1）
        gt_01 = batch.get("T_0to1")
        pred_rot_coarse_01 = enhancer_outputs.get("pred_rot_coarse_0to1")
        if pred_rot_coarse_01 is not None and gt_01 is not None:
            rotation_stage1_mode = batch.get("rotation_stage1_mode", "full")
            pred_rot_refined = enhancer_outputs.get(
                "pred_rot_coarse_fine_0to1"
            )
            rot_log_var_coarse = enhancer_outputs.get("rot0_log_var_0to1")
            rot_log_var_refined = (
                enhancer_outputs.get("rot_combined_log_var_0to1")
                or enhancer_outputs.get("rot_log_var")
            )
            stage_res = self._compute_single_stage_rotation_loss(
                pred_rot_coarse=pred_rot_coarse_01,
                pred_rot_refined=pred_rot_refined,
                gt_transform=gt_01,
                rotation_stage1_mode=rotation_stage1_mode,
                rot_log_var_coarse=rot_log_var_coarse,
                rot_log_var_refined=rot_log_var_refined,
                images=images,
                global_step=global_step,
            )
            total_loss = total_loss + stage_res["coarse_loss"]
            if stage_res["refined_loss"] is not None:
                total_loss = total_loss + stage_res["refined_loss"]
            metrics["coarse_rot_deg"] = stage_res["coarse_res"]["rot_deg"]
            if stage_res["refined_res"] is not None:
                metrics["refined_rot_deg"] = (
                    stage_res["refined_res"]["rot_deg"]
                )
            # 1->0 方向（仅当 enable_bidir 且 batch 有 T_1to0）
            if self.enable_bidir:
                gt_10 = batch.get("T_1to0")
                pred_rot_coarse_10 = enhancer_outputs.get(
                    "pred_rot_coarse_1to0"
                )
                if gt_10 is not None and pred_rot_coarse_10 is not None:
                    pred_rot_refined_rev = enhancer_outputs.get(
                        "pred_rot_coarse_fine_1to0"
                    )
                    rot_log_var_coarse_rev = enhancer_outputs.get(
                        "rot0_log_var_1to0"
                    )
                    rot_log_var_refined_rev = (
                        enhancer_outputs.get("rot_combined_log_var_1to0")
                        or enhancer_outputs.get("rot_log_var")
                    )
                    stage_res_rev = (
                        self._compute_single_stage_rotation_loss(
                            pred_rot_coarse=pred_rot_coarse_10,
                            pred_rot_refined=pred_rot_refined_rev,
                            gt_transform=gt_10,
                            rotation_stage1_mode=rotation_stage1_mode,
                            rot_log_var_coarse=rot_log_var_coarse_rev,
                            rot_log_var_refined=rot_log_var_refined_rev,
                            images=images,
                            global_step=global_step,
                        )
                    )
                    total_loss = total_loss + stage_res_rev["coarse_loss"]
                    if stage_res_rev["refined_loss"] is not None:
                        total_loss = (
                            total_loss + stage_res_rev["refined_loss"]
                        )
                    metrics["coarse_rot_deg_rev"] = (
                        stage_res_rev["coarse_res"]["rot_deg"]
                    )
                    if stage_res_rev["refined_res"] is not None:
                        metrics["refined_rot_deg_rev"] = (
                            stage_res_rev["refined_res"]["rot_deg"]
                        )
        
        # 1. 主方向位姿损失 (0->1)
        pred_01 = enhancer_outputs.get("pred_pose_0to1")
        gt_01 = batch.get("T_0to1")
        
        if pred_01 is not None and gt_01 is not None:
            output = DecoderOutput(color=images)
            output.pred_pose_0to1 = pred_01  #当时用homoenhancer，这里无旋转
            output.gt_pose_0to1 = gt_01
            
            # 传递旋转不确定性
            log_var_total = enhancer_outputs.get("log_var_total")
            if log_var_total is not None:
                output.rot_log_var = log_var_total
            
            loss_pose, res = self.pose_loss_fn.forward_posenet(
                output, None, None, global_step
            )
            
            total_loss = total_loss + loss_pose
            metrics['loss_pose'] = loss_pose.item()
            metrics['rot_deg'] = res['rot_deg']
            metrics['trans_deg'] = res['trans_deg']
            metrics['trans_scale'] = res['trans_scale']
            
            # 记录不确定性损失（如果有）
            if 'loss_rot_uncertainty' in res:
                metrics['loss_rot_uncertainty'] = res[
                    'loss_rot_uncertainty'
                ]
        
        # 2. 可选：反向位姿损失 (1->0)
        if self.enable_bidir:
            pred_10 = enhancer_outputs.get("pred_pose_1to0")
            gt_10 = batch.get("T_1to0")
            
            if pred_10 is not None and gt_10 is not None:
                output_rev = DecoderOutput(color=images)
                output_rev.pred_pose_0to1 = pred_10
                output_rev.gt_pose_0to1 = gt_10
                
                loss_pose_rev, res_rev = self.pose_loss_fn.forward_posenet(
                    output_rev, None, None, global_step
                )
                
                total_loss = total_loss + loss_pose_rev
                metrics['loss_pose_rev'] = loss_pose_rev.item()
                metrics['rot_deg_rev'] = res_rev['rot_deg']
        
        # 3. 深度损失
        depth_map = enhancer_outputs.get("depth_map")
        if depth_map is not None and self.depth_weight > 0:
            depth_loss = self._compute_depth_loss(
                depth_map, batch
            )
            if depth_loss is not None:
                total_loss = total_loss + self.depth_weight * depth_loss
                metrics['loss_depth'] = depth_loss.item()
        
        # 3.1 逆深度损失（inv_depth_map / inv_depth_map_based）
        inv_depth_map = enhancer_outputs.get("inv_depth_map")
        use_simple_inv_depth = False
        if inv_depth_map is None:
            inv_depth_map = enhancer_outputs.get("inv_depth_map_based")
            use_simple_inv_depth = True  # based 基于原图，不做 homography warp
        if inv_depth_map is not None and self.depth_weight > 0:
            inv_depth_loss = self._compute_inv_depth_loss(
                inv_depth_map, enhancer_outputs, batch,
                use_simple_loss=use_simple_inv_depth,
            )
            if inv_depth_loss is not None:
                total_loss = total_loss + self.depth_weight * inv_depth_loss
                metrics['loss_inv_depth'] = inv_depth_loss.item()
        
        # 4. 尺度一致性损失
        if self.scale_consistency_loss is not None:
            scale_loss = self.scale_consistency_loss.compute_loss(
                enhancer_outputs, batch, images
            )
            total_loss = total_loss + scale_loss
            metrics['loss_scale_consistency'] = scale_loss.item()
        
        metrics['loss_total'] = total_loss.item()
        return total_loss, metrics
    
    def compute_iter_loss(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
        global_step: int,
    ) -> tuple[Tensor, dict]:
        """
        计算迭代式损失（多级监督）
        
        对每次迭代计算损失，后期迭代权重更大
        V2: 支持单视角深度监督（>=2次迭代只监督 channel 1）
        
        Args:
            enhancer_outputs: 包含 all_iterations 字段的输出
            batch: 批次数据
            images: 输入图像
            global_step: 当前训练步数
        
        Returns:
            loss: 总损失
            metrics: 记录指标（包含每次迭代的指标）
        """
        all_iterations = enhancer_outputs.get("all_iterations", [])
        if not all_iterations:
            # 降级为普通计算
            return self.compute_loss(
                enhancer_outputs, batch, images, global_step
            )
        
        num_iters = len(all_iterations)
        
        # 为每次迭代分配权重（coarse-to-fine）
        # 最后一次迭代权重为 1.0，之前的递减
        if num_iters == 2:
            weights = [0.3, 1.0]
        elif num_iters == 3:
            weights = [0.3, 0.3, 0.4]
        else:
            # 通用：线性递增
            weights = [(i + 1) / num_iters for i in range(num_iters)]
        
        total_loss = 0.0
        metrics = {}
        
        # 对每次迭代计算损失
        for iter_idx, iter_output in enumerate(all_iterations):
            # 临时构造 outputs（不包含多级监督标记）
            temp_outputs = {
                "pred_pose_0to1": iter_output['pred_01'],
                "pred_pose_1to0": iter_output['pred_10'],
                "depth_map": iter_output.get('depth_map'),
                "is_multi_stage": False,  # 避免递归
                "iteration_idx": iter_idx,  # V2: 传递迭代索引
            }
            
            # 计算当前迭代的损失（传递 iteration_idx）
            iter_loss, iter_metrics = self._compute_single_iter_loss(
                temp_outputs, batch, images, global_step, iter_idx
            )
            
            # 加权累加
            weighted_loss = weights[iter_idx] * iter_loss
            total_loss = total_loss + weighted_loss
            
            # 记录每次迭代的指标
            for key, value in iter_metrics.items():
                metrics[f"iter{iter_idx}_{key}"] = value
            metrics[f"iter{iter_idx}_weight"] = weights[iter_idx]
        
        # 记录总损失
        metrics['loss_total'] = total_loss.item()
        
        # 记录最后一次迭代的主要指标（用于监控）
        final_idx = num_iters - 1
        final_prefix = f"iter{final_idx}_"
        
        # 优先使用正向指标，不存在则使用反向指标
        if f"{final_prefix}rot_deg" in metrics:
            metrics['rot_deg'] = metrics[f"{final_prefix}rot_deg"]
        elif f"{final_prefix}rot_deg_rev" in metrics:
            metrics['rot_deg'] = metrics[f"{final_prefix}rot_deg_rev"]
        
        if f"{final_prefix}trans_deg" in metrics:
            metrics['trans_deg'] = metrics[f"{final_prefix}trans_deg"]
        elif f"{final_prefix}trans_deg_rev" in metrics:
            metrics['trans_deg'] = metrics[f"{final_prefix}trans_deg_rev"]
        
        if f"{final_prefix}trans_scale" in metrics:
            metrics['trans_scale'] = metrics[f"{final_prefix}trans_scale"]
        elif f"{final_prefix}trans_scale_rev" in metrics:
            metrics['trans_scale'] = metrics[f"{final_prefix}trans_scale_rev"]
            
        if f"{final_prefix}loss_depth" in metrics:
            metrics['loss_depth'] = metrics[f"{final_prefix}loss_depth"]
        
        return total_loss, metrics
    
    def _compute_single_iter_loss(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
        global_step: int,
        iteration_idx: int,
    ) -> tuple[Tensor, dict]:
        """
        计算单次迭代的损失（支持单视角深度监督）
        
        Args:
            enhancer_outputs: 单次迭代的输出
            batch: 批次数据
            images: 输入图像
            global_step: 当前训练步数
            iteration_idx: 迭代索引（0表示第1次）
        
        Returns:
            loss: 总损失
            metrics: 记录指标
        """
        metrics = {}
        total_loss = 0.0
        
        # 1. 主方向位姿损失 (0->1)
        # 只在第一次迭代时计算
        if iteration_idx == 0:
            pred_01 = enhancer_outputs.get("pred_pose_0to1")
            gt_01 = batch.get("T_0to1")
            
            if pred_01 is not None and gt_01 is not None:
                output = DecoderOutput(color=images)
                output.pred_pose_0to1 = pred_01
                output.gt_pose_0to1 = gt_01
                
                loss_pose, res = self.pose_loss_fn.forward_posenet(
                    output, None, None, global_step
                )
                
                total_loss = total_loss + loss_pose
                metrics['loss_pose'] = loss_pose.item()
                metrics['rot_deg'] = res['rot_deg']
                metrics['trans_deg'] = res['trans_deg']
                metrics['trans_scale'] = res['trans_scale']
        
        # 2. 反向位姿损失 (1->0)
        # 所有迭代都计算（如果启用双向监督）
        if self.enable_bidir:
            pred_10 = enhancer_outputs.get("pred_pose_1to0")
            gt_10 = batch.get("T_1to0")
            
            if pred_10 is not None and gt_10 is not None:
                output_rev = DecoderOutput(color=images)
                output_rev.pred_pose_0to1 = pred_10
                output_rev.gt_pose_0to1 = gt_10
                
                loss_pose_rev, res_rev = self.pose_loss_fn.forward_posenet(
                    output_rev, None, None, global_step
                )
                
                total_loss = total_loss + loss_pose_rev
                metrics['loss_pose_rev'] = loss_pose_rev.item()
                metrics['rot_deg_rev'] = res_rev['rot_deg']
                metrics['trans_deg_rev'] = res_rev['trans_deg']
                metrics['trans_scale_rev'] = res_rev['trans_scale']
        
        # 3. 深度损失（支持单视角监督）
        depth_map = enhancer_outputs.get("depth_map")
        if depth_map is not None and self.depth_weight > 0:
            depth_loss = self._compute_depth_loss(
                depth_map, batch, iteration_idx
            )
            if depth_loss is not None:
                total_loss = total_loss + self.depth_weight * depth_loss
                metrics['loss_depth'] = depth_loss.item()
        
        # 4. 尺度一致性损失
        if self.scale_consistency_loss is not None:
            scale_loss = self.scale_consistency_loss.compute_loss(
                enhancer_outputs, batch, images
            )
            total_loss = total_loss + scale_loss
            metrics['loss_scale_consistency'] = scale_loss.item()
        
        metrics['loss_total'] = total_loss.item()
        return total_loss, metrics
    
    def _compute_depth_loss(
        self,
        depth_map: Tensor,
        batch: dict,
        iteration_idx: Optional[int] = None,
    ) -> Tensor | None:
        """
        计算深度损失（双通道深度，归一化空间）
        
        Args:
            depth_map: 预测的深度图 [B, 2, H, W]
                - Channel 0: view0 的深度
                - Channel 1: view1 的深度
            batch: 包含 depth0, depth1 的批次数据
            iteration_idx: 迭代索引（0表示第1次）
                - None: 监督所有通道（默认，向后兼容）
                - 0: 第一次迭代，监督双通道
                - >=1: 后续迭代，只监督 Channel 1
        
        Returns:
            depth_loss: L1 或 SILOG 损失
        """
        if depth_map is None:
            return None
        
        depth0 = batch.get("depth0")
        depth1 = batch.get("depth1")
        
        if depth0 is None or depth1 is None:
            return None
        
        # Upsample 预测到 GT 尺寸
        B, C, Hf, Wf = depth_map.shape
        Ht, Wt = depth0.shape[-2:]
        
        if Hf != Ht or Wf != Wt:
            depth_map_up = F.interpolate(
                depth_map,
                size=(Ht, Wt),
                mode="bilinear",
                align_corners=False,
            )
        else:
            depth_map_up = depth_map
        
        # Valid mask
        valid0 = (depth0 > 0.1) & torch.isfinite(depth0)
        valid1 = (depth1 > 0.1) & torch.isfinite(depth1)
        
        loss_terms = []
        
        # 根据迭代索引决定监督哪些通道
        # 第一次迭代(iter 0)或非迭代模式(None)：监督双通道
        if iteration_idx == 0 or iteration_idx is None:
            # Channel 0: view0
            if C >= 1 and valid0.any():
                pred0 = depth_map_up[:, 0]
                loss_terms.append(
                    self._compute_single_depth_loss(
                        pred0, depth0, valid0
                    )
                )
            
            # Channel 1: view1
            if C >= 2 and valid1.any():
                pred1 = depth_map_up[:, 1]
                loss_terms.append(
                    self._compute_single_depth_loss(
                        pred1, depth1, valid1
                    )
                )
        
        # 后续迭代(iter >= 1)：只监督 Channel 1
        else:
            if C >= 2 and valid1.any():
                pred1 = depth_map_up[:, 1]
                loss_terms.append(
                    self._compute_single_depth_loss(
                        pred1, depth1, valid1
                    )
                )
        
        if len(loss_terms) == 0:
            return None
        
        return sum(loss_terms) / len(loss_terms)
    
    def _compute_single_depth_loss(
        self,
        pred: Tensor,
        gt: Tensor,
        valid: Tensor,
    ) -> Tensor:
        """
        计算单个深度通道的损失
        
        Args:
            pred: 预测深度 [B, H, W]
            gt: GT深度 [B, H, W]
            valid: 有效mask [B, H, W]
        
        Returns:
            loss: 标量损失
        """
        pred_valid = pred[valid]
        gt_valid = gt[valid]
        
        if self.depth_loss_type == "l1":
            return (pred_valid - gt_valid).abs().mean()
        
        elif self.depth_loss_type == "silog":
            return self._silog_loss(pred_valid, gt_valid)
        
        else:
            raise ValueError(
                f"Unknown depth_loss_type: {self.depth_loss_type}"
            )
    
    def _silog_loss(
        self,
        pred: Tensor,
        gt: Tensor,
    ) -> Tensor:
        """
        计算 Scale-Invariant Logarithmic (SILOG) 损失
        
        公式来自 Eigen et al. NIPS 2014:
        "Depth Map Prediction from a Single Image using a 
        Multi-Scale Deep Network"
        
        SILOG = sqrt(
            (1/n)·Σ(log d - log d*)² 
            - α·((1/n)·Σ(log d - log d*))²
        )
        
        Args:
            pred: 预测深度 [N]
            gt: GT深度 [N]
        
        Returns:
            loss: 标量损失
        """
        # 确保正值 (防止log(0))
        pred = torch.clamp(pred, min=1e-6)
        gt = torch.clamp(gt, min=1e-6)
        
        # 计算log空间差值
        log_diff = torch.log(pred) - torch.log(gt)
        
        # 第一项：方差
        loss = (log_diff ** 2).mean()
        
        # 第二项：均值的平方（减去以确保尺度不变性）
        loss = loss - self.silog_alpha * (log_diff.mean() ** 2)
        
        return torch.sqrt(loss.clamp(min=1e-6))
    
    def compute_multi_stage_rotation_loss(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
        global_step: int,
    ) -> tuple[Tensor, dict]:
        """
        计算多级旋转监督损失 (PoseHierarchicalHomoEnhancer)
        
        处理解码器内部多层输出，对每个 stage 计算 coarse + refined 
        旋转损失
        
        Args:
            enhancer_outputs: 包含多级旋转预测的输出
                - all_pred_rot_coarse_0to1: list[Tensor [B,4,4]]
                - all_pred_rot_refined_0to1: list[Tensor [B,4,4]]
                - all_rot0_log_var_0to1: list[Tensor] (可选)
                - all_rot_combined_log_var_0to1: list[Tensor] (可选)
                - all_rot1_log_var_0to1: list[Tensor] (可选)
                - pred_pose_0to1: 最终位姿 [B,4,4]
                - inv_depth_map: 逆深度图 (可选)
            batch: 批次数据
            images: 输入图像
            global_step: 当前训练步数
        
        Returns:
            loss: 总损失
            metrics: 记录指标
        """
        from src.model.enhancer.utils.rotation_utils import (
            extract_yaw_rotation_matrix
        )
        
        metrics = {}
        total_loss = 0.0
        
        # 提取所有 stage 的预测
        all_rot_coarse_0to1 = enhancer_outputs.get(
            "all_pred_rot_coarse_0to1", []
        )
        all_rot_refined_0to1 = enhancer_outputs.get(
            "all_pred_rot_refined_0to1", []
        )
        all_rot0_log_var_0to1 = enhancer_outputs.get(
            "all_rot0_log_var_0to1", []
        )
        all_rot_combined_log_var_0to1 = enhancer_outputs.get(
            "all_rot_combined_log_var_0to1", []
        )
        all_rot1_log_var_0to1 = enhancer_outputs.get(
            "all_rot1_log_var_0to1", []
        )
        
        # GT 变换矩阵
        gt_01 = batch["T_0to1"]
        rotation_stage1_mode = batch.get("rotation_stage1_mode", "full")
        
        # 对每个 stage 计算旋转损失
        stage_loss_list = []
        
        for stage_idx in range(len(all_rot_coarse_0to1)):
            # 提取当前 stage 的预测
            pred_rot_coarse = all_rot_coarse_0to1[stage_idx]
            pred_rot_refined = (
                all_rot_refined_0to1[stage_idx]
                if (all_rot_refined_0to1 
                    and stage_idx < len(all_rot_refined_0to1))
                else None
            )
            rot_log_var_coarse = (
                all_rot0_log_var_0to1[stage_idx]
                if (all_rot0_log_var_0to1 
                    and stage_idx < len(all_rot0_log_var_0to1))
                else None
            )
            
            # refined 不确定性优先使用 combined
            if (all_rot_combined_log_var_0to1 
                and stage_idx < len(all_rot_combined_log_var_0to1)):
                rot_log_var_refined = (
                    all_rot_combined_log_var_0to1[stage_idx]
                )
            elif (all_rot1_log_var_0to1 
                  and stage_idx < len(all_rot1_log_var_0to1)):
                rot_log_var_refined = all_rot1_log_var_0to1[stage_idx]
            else:
                rot_log_var_refined = None
            
            # 计算单个 stage 的损失
            stage_results = self._compute_single_stage_rotation_loss(
                pred_rot_coarse=pred_rot_coarse,
                pred_rot_refined=pred_rot_refined,
                gt_transform=gt_01,
                rotation_stage1_mode=rotation_stage1_mode,
                rot_log_var_coarse=rot_log_var_coarse,
                rot_log_var_refined=rot_log_var_refined,
                images=images,
                global_step=global_step,
            )
            
            # 累积损失
            stage_loss_list.append(stage_results['coarse_loss'])
            if stage_results['refined_loss'] is not None:
                stage_loss_list.append(stage_results['refined_loss'])
            
            # 记录每个 stage 的指标
            coarse_res = stage_results['coarse_res']
            metrics[f'stage{stage_idx}_coarse_rot_deg'] = (
                coarse_res['rot_deg']
            )
            if stage_results['refined_res'] is not None:
                refined_res = stage_results['refined_res']
                metrics[f'stage{stage_idx}_refined_rot_deg'] = (
                    refined_res['rot_deg']
                )
        
        # 1->0 方向（如果启用双向监督）
        if self.enable_bidir:
            all_rot_coarse_1to0 = enhancer_outputs.get(
                "all_pred_rot_coarse_1to0", []
            )
            all_rot_refined_1to0 = enhancer_outputs.get(
                "all_pred_rot_refined_1to0", []
            )
            all_rot0_log_var_1to0 = enhancer_outputs.get(
                "all_rot0_log_var_1to0", []
            )
            all_rot_combined_log_var_1to0 = enhancer_outputs.get(
                "all_rot_combined_log_var_1to0", []
            )
            all_rot1_log_var_1to0 = enhancer_outputs.get(
                "all_rot1_log_var_1to0", []
            )
            gt_10 = batch.get("T_1to0")
            
            if gt_10 is not None and all_rot_coarse_1to0:
                for stage_idx in range(len(all_rot_coarse_1to0)):
                    pred_rot_coarse = all_rot_coarse_1to0[stage_idx]
                    pred_rot_refined = (
                        all_rot_refined_1to0[stage_idx]
                        if (all_rot_refined_1to0 
                            and stage_idx < len(all_rot_refined_1to0))
                        else None
                    )
                    rot_log_var_coarse = (
                        all_rot0_log_var_1to0[stage_idx]
                        if (all_rot0_log_var_1to0 
                            and stage_idx < len(all_rot0_log_var_1to0))
                        else None
                    )
                    
                    if (all_rot_combined_log_var_1to0 
                        and stage_idx < len(all_rot_combined_log_var_1to0)):
                        rot_log_var_refined = (
                            all_rot_combined_log_var_1to0[stage_idx]
                        )
                    elif (all_rot1_log_var_1to0 
                          and stage_idx < len(all_rot1_log_var_1to0)):
                        rot_log_var_refined = all_rot1_log_var_1to0[stage_idx]
                    else:
                        rot_log_var_refined = None
                    
                    stage_results_rev = (
                        self._compute_single_stage_rotation_loss(
                            pred_rot_coarse=pred_rot_coarse,
                            pred_rot_refined=pred_rot_refined,
                            gt_transform=gt_10,
                            rotation_stage1_mode=rotation_stage1_mode,
                            rot_log_var_coarse=rot_log_var_coarse,
                            rot_log_var_refined=rot_log_var_refined,
                            images=images,
                            global_step=global_step,
                        )
                    )
                    
                    stage_loss_list.append(
                        stage_results_rev['coarse_loss']
                    )
                    if stage_results_rev['refined_loss'] is not None:
                        stage_loss_list.append(
                            stage_results_rev['refined_loss']
                        )
                    
                    coarse_res_rev = stage_results_rev['coarse_res']
                    metrics[f'stage{stage_idx}_coarse_rot_deg_rev'] = (
                        coarse_res_rev['rot_deg']
                    )
                    if stage_results_rev['refined_res'] is not None:
                        refined_res_rev = stage_results_rev['refined_res']
                        metrics[f'stage{stage_idx}_refined_rot_deg_rev'] = (
                            refined_res_rev['rot_deg']
                        )
        
        # 平均所有 stage 的旋转损失
        if stage_loss_list:
            multi_stage_rot_loss = torch.stack(stage_loss_list).mean()
            total_loss = total_loss + multi_stage_rot_loss
            metrics['loss_multi_stage_rot'] = (
                multi_stage_rot_loss.item()
            )
        
        # 最终的平移损失（使用最后一级的 pred_pose_0to1）
        pred_01 = enhancer_outputs.get("pred_pose_0to1")
        if pred_01 is not None:
            output = DecoderOutput(color=images)
            output.pred_pose_0to1 = pred_01
            output.gt_pose_0to1 = gt_01
            
            loss_pose, res = self.pose_loss_fn.forward_posenet(
                output, None, None, global_step
            )
            
            total_loss = total_loss + loss_pose
            metrics['loss_pose_final'] = loss_pose.item()
            metrics['rot_deg'] = res['rot_deg']
            metrics['trans_deg'] = res['trans_deg']
            metrics['trans_scale'] = res['trans_scale']
        
        # 逆深度损失（如果有）
        inv_depth_map = enhancer_outputs.get("inv_depth_map")
        if inv_depth_map is not None and self.depth_weight > 0:
            inv_depth_loss = self._compute_inv_depth_loss(
                inv_depth_map, enhancer_outputs, batch
            )
            if inv_depth_loss is not None:
                total_loss = total_loss + self.depth_weight * inv_depth_loss
                metrics['loss_inv_depth'] = inv_depth_loss.item()
        
        metrics['loss_total'] = total_loss.item()
        return total_loss, metrics
    
    # ------------------------------------------------------------------
    # FM iterative rotation loss
    # ------------------------------------------------------------------
    @staticmethod
    def _geodesic_angle(R_pred: Tensor, R_target: Tensor) -> Tensor:
        """Geodesic angle (radians) between two rotation matrices [B,3,3]."""
        R_rel = R_pred.transpose(-2, -1) @ R_target
        tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
        cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        return torch.acos(cos_theta)

    @staticmethod
    def _so3_log_static(R: Tensor) -> Tensor:
        """SO(3) log map: rotation matrix [...,3,3] -> axis-angle [...,3]."""
        tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cos_theta)
        vx = R[..., 2, 1] - R[..., 1, 2]
        vy = R[..., 0, 2] - R[..., 2, 0]
        vz = R[..., 1, 0] - R[..., 0, 1]
        v = torch.stack([vx, vy, vz], dim=-1)
        sin_theta = torch.sin(theta)
        scale = torch.where(
            sin_theta.abs() < 1e-6,
            torch.full_like(theta, 0.5),
            theta / (2.0 * sin_theta + 1e-9),
        )
        return scale.unsqueeze(-1) * v

    @staticmethod
    def _so3_exp_static(vec: Tensor) -> Tensor:
        """SO(3) exp map: axis-angle [...,3] -> rotation matrix [...,3,3]."""
        from src.model.enhancer.utils.transformation_pose import rot_from_axisangle
        return rot_from_axisangle(vec)[..., :3, :3]

    @classmethod
    def _slerp_rotation_static(
        cls, R_start: Tensor, R_end: Tensor, t: float
    ) -> Tensor:
        """Geodesic interpolation on SO(3)."""
        Rt = torch.einsum(
            "...ij,...kj->...ik", R_end, R_start.transpose(-2, -1)
        )
        v = cls._so3_log_static(Rt)
        v_scaled = v * t
        R_step = cls._so3_exp_static(v_scaled)
        return torch.einsum("...ij,...jk->...ik", R_step, R_start)

    def compute_fm_rotation_loss(
        self,
        enhancer_outputs: dict,
        batch: dict,
        images: Tensor,
        global_step: int,
    ) -> tuple[Tensor, dict]:
        """Compute per-step geodesic loss for FM iterative rotation.

        Each FM step k is supervised against a SLERP target on the GT
        rotation geodesic: ``R_target_k = slerp(I, R_gt, (k+1)/N)``.
        The overall rotation loss is the mean across all steps.

        In addition, the full pose loss (rotation + translation) is
        computed on the final composed SE3 prediction as usual.
        """
        metrics: dict[str, Any] = {}
        total_loss: Tensor = torch.tensor(
            0.0, device=images.device, dtype=images.dtype
        )

        fm_rot_list = enhancer_outputs.get("fm_step_rot_0to1")
        fm_rot_log_var_list = enhancer_outputs.get("fm_step_log_var")
        gt_01 = batch.get("T_0to1")
        N = enhancer_outputs.get("fm_n_steps", 4)

        if (
            fm_rot_list is not None
            and gt_01 is not None
            and len(fm_rot_list) > 0
            and N > 0
        ):
            R_gt = gt_01[:, :3, :3]
            B = R_gt.shape[0]
            I3 = torch.eye(
                3, device=R_gt.device, dtype=R_gt.dtype
            ).unsqueeze(0).expand(B, -1, -1)
            
            step_weights = [(k + 1) / N for k in range(N)]
            weight_scale = N / sum(step_weights)  # 归一化使 sum = N

            step_losses = []
            step_degs = []
            step_rot_uncertainty_losses = []
            for k, R_accum_4x4 in enumerate(fm_rot_list):
                t_k = (k + 1) / N
                R_target = self._slerp_rotation_static(I3, R_gt, t_k)
                gt_4x4 = torch.eye(
                    4, device=R_accum_4x4.device, dtype=R_accum_4x4.dtype
                ).unsqueeze(0).expand_as(R_accum_4x4).clone()
                gt_4x4[:, :3, :3] = R_target
                output_k = DecoderOutput(color=images)
                output_k.pred_pose_0to1 = R_accum_4x4
                output_k.gt_pose_0to1 = gt_4x4
                output_k.rot_log_var = fm_rot_log_var_list[k][:,0,0]
                loss_k, res_k = self.pose_loss_fn.forward_posenet(
                    output_k, None, None, global_step
                )
                
                w_k = weight_scale * step_weights[k]
                step_losses.append(w_k * loss_k)

                step_degs.append(res_k["rot_deg"])
                step_rot_uncertainty_losses.append(res_k["loss_rot_uncertainty"].item())

            fm_rot_loss = torch.stack(step_losses).sum() / N  # 等价于加权平均
            total_loss = total_loss + fm_rot_loss
            metrics["fm_rot_loss"] = fm_rot_loss.item()
            metrics["fm_rot_avg_deg"] = sum(step_degs) / len(step_degs)
            for k, d in enumerate(step_degs):
                metrics[f"fm_rot_step{k}_deg"] = d
                metrics[f"fm_rot_step{k}_rot_uncertainty_loss"] = \
                    step_rot_uncertainty_losses[k]

            # Optional: explicit residual delta supervision (ideal vs predicted delta per step)
            residual_weight = float(
                enhancer_outputs.get("fm_rotation_residual_loss_weight", 0.0)
            )
            resudal_supervision = enhancer_outputs.get("fm_rotation_residual_supervision", False)
            if residual_weight > 0 and resudal_supervision:
                step_residual_losses = []
                step_residual_degs = []
                for k in range(N):
                    R_accum_k = fm_rot_list[k][:, :3, :3]
                    R_accum_prev = (
                        I3
                        if k == 0
                        else fm_rot_list[k - 1][:, :3, :3].detach()
                    )
                    t_k = (k + 1) / N
                    R_target_k = self._slerp_rotation_static(I3, R_gt, t_k)
                    R_residual_ideal = torch.einsum(
                        "bij,bkj->bik", R_target_k, R_accum_prev.transpose(-2, -1)
                    )
                    R_delta_pred = torch.einsum(
                        "bij,bkj->bik", R_accum_k, R_accum_prev.transpose(-2, -1)
                    )
                    angle_rad = self._geodesic_angle(R_delta_pred, R_residual_ideal)
                    w_k = weight_scale * step_weights[k]
                    step_residual_losses.append(w_k * angle_rad.mean())
                    step_residual_degs.append(
                        angle_rad.mean().item() * 180.0 / math.pi
                    )
                fm_rot_residual_loss = (
                    torch.stack(step_residual_losses).sum() / N
                ) * residual_weight
                total_loss = total_loss + fm_rot_residual_loss
                metrics["fm_rot_residual_loss"] = fm_rot_residual_loss.item()
                metrics["fm_rot_residual_avg_deg"] = (
                    sum(step_residual_degs) / len(step_residual_degs)
                )
                for k, d in enumerate(step_residual_degs):
                    metrics[f"fm_rot_step{k}_residual_deg"] = d
        # Full pose loss on the final SE3 prediction
        pred_01 = enhancer_outputs.get("pred_pose_0to1")
        if pred_01 is not None and gt_01 is not None:
            output = DecoderOutput(color=images)
            output.pred_pose_0to1 = pred_01
            output.gt_pose_0to1 = gt_01
            loss_pose, res = self.pose_loss_fn.forward_posenet(
                output, None, None, global_step
            )
            total_loss = total_loss + loss_pose
            metrics["loss_pose"] = loss_pose.item()
            metrics["rot_deg"] = res["rot_deg"]
            metrics["trans_deg"] = res["trans_deg"]
            metrics["trans_scale"] = res["trans_scale"]

        # Depth losses (reuse existing helpers)
        depth_map = enhancer_outputs.get("inv_depth_map")
        if depth_map is not None:
            depth_loss = self._compute_depth_loss(depth_map, batch)
            if depth_loss is not None:
                total_loss = total_loss + depth_loss
                metrics["loss_depth"] = depth_loss.item()

        depth_map_based = enhancer_outputs.get("inv_depth_map_based")
        if depth_map_based is not None:
            depth_loss_based = self._compute_depth_loss(
                depth_map_based, batch
            )
            if depth_loss_based is not None:
                total_loss = total_loss + depth_loss_based
                metrics["loss_depth_based"] = depth_loss_based.item()

        metrics["loss_total"] = total_loss.item()
        return total_loss, metrics

    def _compute_single_stage_rotation_loss(
        self,
        pred_rot_coarse: Tensor,
        pred_rot_refined: Tensor | None,
        gt_transform: Tensor,
        rotation_stage1_mode: str,
        rot_log_var_coarse: Tensor | None,
        rot_log_var_refined: Tensor | None,
        images: Tensor,
        global_step: int,
    ) -> dict:
        """
        计算单个 stage 的旋转损失（coarse + refined）
        
        Args:
            pred_rot_coarse: 粗旋转预测 [B, 4, 4]
            pred_rot_refined: 精细旋转预测（残差）[B, 4, 4] or None
            gt_transform: GT变换矩阵 [B, 4, 4]
            rotation_stage1_mode: "full" or "yaw_only"
            rot_log_var_coarse: coarse 不确定性 (可选)
            rot_log_var_refined: refined 不确定性 (可选)
            images: 图像数据
            global_step: 当前训练步数
        
        Returns:
            dict: {
                'coarse_loss': Tensor,
                'refined_loss': Tensor or None,
                'coarse_res': dict (包含 rot_deg 等指标),
                'refined_res': dict or None
            }
        """
        from src.model.enhancer.utils.rotation_utils import (
            extract_yaw_rotation_matrix
        )
        
        results = {}
        
        # 准备 GT（coarse: 零平移）
        gt_coarse = gt_transform.clone()
        if rotation_stage1_mode == "yaw_only":
            gt_R = gt_transform[:, :3, :3]
            gt_yaw_R = extract_yaw_rotation_matrix(gt_R)
            gt_coarse[:, :3, :3] = gt_yaw_R
        gt_coarse[:, :3, 3] = 0.0
        
        # Coarse loss
        output = DecoderOutput(color=images)
        output.pred_pose_0to1 = pred_rot_coarse
        output.gt_pose_0to1 = gt_coarse
        output.rot_log_var = rot_log_var_coarse
        
        coarse_loss, coarse_res = self.pose_loss_fn.forward_posenet(
            output, None, None, global_step
        )
        results['coarse_loss'] = coarse_loss
        results['coarse_res'] = coarse_res
        
        # Refined loss（如果有）
        if pred_rot_refined is not None:
            # 组合 refined（残差）与 coarse（detached）
            pred_composed = pred_rot_refined @ pred_rot_coarse.detach()
            
            output_refined = DecoderOutput(color=images)
            output_refined.pred_pose_0to1 = pred_composed
            output_refined.gt_pose_0to1 = gt_coarse
            output_refined.rot_log_var = rot_log_var_refined
            
            refined_loss, refined_res = self.pose_loss_fn.forward_posenet(
                output_refined, None, None, global_step
            )
            results['refined_loss'] = refined_loss
            results['refined_res'] = refined_res
        else:
            results['refined_loss'] = None
            results['refined_res'] = None
        
        return results
    
    def _compute_inv_depth_loss(
        self,
        inv_depth_map: Tensor,
        enhancer_outputs: dict,
        batch: dict,
        use_simple_loss: bool = False,
    ) -> Tensor | None:
        """
        计算逆深度损失。
        
        use_simple_loss=True（inv_depth_map_based）：基于原图，不做 warp，
        逐通道与 GT 逆深度做 L1。
        use_simple_loss=False：Channel 0 通过 homography 对齐到目标后再算 L1。
        公式：H = K_t @ R @ K_s^{-1}
        
        参考: MegaDepth (Li et al., CVPR 2018)
        
        Args:
            inv_depth_map: 预测的逆深度图 [B, C, Hf, Wf]
            enhancer_outputs: 包含预测旋转的输出字典
            batch: depth0, depth1, K0, K1 等
            use_simple_loss: 若 True 则不做 homography，仅逐通道 L1
        """
        if inv_depth_map is None:
            return None
        
        depth0 = batch.get("depth0")
        depth1 = batch.get("depth1")
        
        if depth1 is None:
            return None
        
        if inv_depth_map.dim() == 3:
            inv_depth_map = inv_depth_map.unsqueeze(1)
        
        B, C, Hf, Wf = inv_depth_map.shape
        Ht, Wt = depth1.shape[-2:]
        
        pred_up = F.interpolate(
            inv_depth_map,
            size=(Ht, Wt),
            mode="bilinear",
            align_corners=False,
        )
        
        valid_t = torch.isfinite(depth1) & (depth1 > 0)
        inv_gt_t = 1.0 / depth1.clamp(min=1e-6)
        loss_terms = []
        
        if C >= 2:
            pred_t = pred_up[:, 1]
            if valid_t.any():
                loss_terms.append(
                    (pred_t[valid_t] - inv_gt_t[valid_t]).abs().mean()
                )
            
            # Channel 0
            if use_simple_loss:
                # inv_depth_map_based：基于原图，直接与 depth0 逆深度比较
                if depth0 is not None:
                    valid_s = torch.isfinite(depth0) & (depth0 > 0)
                    inv_gt_s = 1.0 / depth0.clamp(min=1e-6)
                    pred_s = pred_up[:, 0]
                    if valid_s.any():
                        loss_terms.append(
                            (pred_s[valid_s] - inv_gt_s[valid_s]).abs().mean()
                        )
            elif depth0 is not None:
                from src.model.enhancer.utils.homo_rot import (
                    denorm_intrinsics_for_feature
                )
                from src.model.enhancer.utils.wrap_persepective_torch import (
                    warp_perspective_torch
                )
                inv_gt_s = 1.0 / depth0.clamp(min=1e-6)
                # 构建 homography: H = K_t @ R @ K_s^{-1}
                pred_rot = enhancer_outputs.get("pred_rot_coarse_0to1")
                if pred_rot is None:
                    # 尝试从最后一级获取
                    all_rot_coarse = enhancer_outputs.get(
                        "all_pred_rot_coarse_0to1", []
                    )
                    if all_rot_coarse:
                        pred_rot = all_rot_coarse[-1]
                
                if pred_rot is not None:
                    R_total = pred_rot[:, :3, :3]
                    
                    # 检查是否有 refined 旋转
                    pred_rot_refined = enhancer_outputs.get(
                        "pred_rot_coarse_fine_0to1"
                    )
                    if pred_rot_refined is None:
                        all_rot_refined = enhancer_outputs.get(
                            "all_pred_rot_refined_0to1", []
                        )
                        if all_rot_refined:
                            pred_rot_refined = all_rot_refined[-1]
                    
                    if pred_rot_refined is not None:
                        R_total = (
                            pred_rot_refined[:, :3, :3] @ R_total
                        )
                    
                    # 反归一化内参到像素坐标
                    K0 = batch.get("K0")
                    K1 = batch.get("K1")
                    
                    if K0 is not None and K1 is not None:
                        K0_px = denorm_intrinsics_for_feature(K0, Ht, Wt)
                        K1_px = denorm_intrinsics_for_feature(K1, Ht, Wt)
                        
                        # H = K_t @ R @ K_s^{-1}
                        Hmat = K1_px @ R_total @ torch.inverse(K0_px)
                        
                        # Warp 源视角逆深度到目标视角
                        inv_s = inv_gt_s.unsqueeze(1)  # [B,1,H,W]
                        inv_s_warp, valid_s = warp_perspective_torch(
                            inv_s,
                            Hmat.detach(),  # detach 避免旋转梯度
                            (Ht, Wt),
                            mode="bilinear",
                            padding_mode="zeros",
                            align_corners=True,
                        )
                        inv_s_warp = inv_s_warp.squeeze(1)
                        valid_s = valid_s.squeeze(1) > 0.5
                        
                        if valid_s.any():
                            pred_s = pred_up[:, 0]
                            loss_terms.append(
                                (
                                    pred_s[valid_s] 
                                    - inv_s_warp[valid_s]
                                ).abs().mean()
                            )
        else:
            # 单通道预测：仅监督目标视角
            pred_t = pred_up[:, 0]
            if valid_t.any():
                loss_terms.append(
                    (pred_t[valid_t] - inv_gt_t[valid_t]).abs().mean()
                )
        
        if len(loss_terms) == 0:
            return None
        
        return sum(loss_terms) / len(loss_terms)

