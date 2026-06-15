from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossPoseRelativeCfg:
    weight_rot: float
    weight_trans: float
    # Optional fine-grained translation weights
    weight_trans_dir: float = 1.0
    weight_trans_scale: float = 1.0
    weight_rot_uncertainty: float = 0.0
    
    # HuberLoss configuration
    use_huber: bool = False  # Whether to use HuberLoss instead of mean()
    huber_delta_rot: float = 0.15  # ~17 degrees, suitable for pose tasks
    huber_delta_trans: float = 0.5  # Delta for translation error
    
    # Epipolar consistency loss configuration
    weight_epipolar: float = 0.0
    epipolar_num_samples: int = 512
    use_sampson: bool = True
    epipolar_min_depth: float = 0.1
    epipolar_min_translation: float = 0.01


@dataclass
class LossPoseRelativeCfgWrapper:
    pose_relative: LossPoseRelativeCfg


class LossPoseRelative(Loss[LossPoseRelativeCfg, LossPoseRelativeCfgWrapper]):
    def __init__(self, cfg: LossPoseRelativeCfgWrapper):
        super().__init__(cfg)
        
        # Initialize HuberLoss if configured
        if getattr(self.cfg, 'use_huber', False):
            self.huber_rot = torch.nn.HuberLoss(
                delta=getattr(self.cfg, 'huber_delta_rot', 0.3),
                reduction='mean'
            )
            self.huber_trans = torch.nn.HuberLoss(
                delta=getattr(self.cfg, 'huber_delta_trans', 0.5),
                reduction='mean'
            )
        else:
            self.huber_rot = None
            self.huber_trans = None
    
    @staticmethod
    def _so3_log(R: Tensor, eps: float = 1e-6) -> Tensor:
        trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        cos_theta = ((trace - 1.0) * 0.5).clamp(min=-1.0 + eps, max=1.0 - eps)
        theta = torch.acos(cos_theta)
        sin_theta = torch.sin(theta)
        vee = torch.stack(
            [
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
            ],
            dim=-1,
        )
        coef = torch.where(
            sin_theta.abs() > eps,
            theta / (2.0 * sin_theta + 1e-9),
            0.5 + theta.pow(2) / 12.0,
        )
        return coef.unsqueeze(-1) * vee

    @staticmethod
    def _matrix_to_axisangle(pose: Tensor) -> Tensor:
        R = pose[..., :3, :3]
        return LossPoseRelative._so3_log(R)

    @staticmethod
    def _aleatoric_loss(error_vec: Tensor, log_var: Tensor) -> Tensor:
        """
        Aleatoric L1 NLL.
        error_vec: [B, 3], 旋转误差向量
        log_var: [B, 3], 模型预测的 3 轴对数方差
        """
        # 数值稳定性：限制 log_var 范围
        log_var = log_var.clamp(min=-10.0, max=10.0)
        
        precision = torch.exp(-0.5 * log_var)
        # 误差取绝对值
        error_vec = error_vec
        # Laplace distribution NLL
        loss = torch.abs(error_vec) * precision + 0.5 * log_var
        # # Gaussian distribution NLL
        # loss = error_vec.pow(2) * torch.exp(-log_var) + log_var
        return loss.mean()

    def _compute_rot_uncertainty_loss(
        self,
        prediction: DecoderOutput,
        gt_pose: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """计算基于 3D 旋转误差向量的不确定性 Loss"""
        device = gt_pose.device
        weight = getattr(self.cfg, "weight_rot_uncertainty", 0.0) or 0.0
        log_var = getattr(prediction, "rot_log_var", None) # 预期形状 [B, 3]
        
        if log_var is None or weight <= 0.0:
            return torch.zeros((), device=device), torch.zeros((), device=device)

        R_pred = prediction.pred_pose_0to1[..., :3, :3]
        R_gt = gt_pose[..., :3, :3]

        # 1. 计算相对旋转矩阵 R_rel = R_pred^T @ R_gt
        R_rel = torch.einsum("...ij,...jk->...ik", R_pred.transpose(-1, -2), R_gt)
        
        # 2. 映射到 Lie 代数空间 (误差向量)，形状 [B, 3]
        error_vec = self._so3_log(R_rel)
        
        # 3. 计算带权重的偶然不确定性 Loss
        raw_loss = self._aleatoric_loss(error_vec, log_var.view_as(error_vec))
        return weight * raw_loss, raw_loss

    @staticmethod
    def _se3_residual(pred_01: Tensor, gt_01: Tensor) -> tuple[Tensor, Tensor]:
        """Compute geodesic rotation error (radians) and translation L2 for SE(3) delta.

        Numerically stable variant without explicit 4x4 inverse:
        R_rel = R_pred^T R_gt, t_rel = R_pred^T (t_gt - t_pred)
        Returns (angle, trans_norm) per batch.
        Shapes: pred_01, gt_01: [B, 4, 4]
        """
        assert pred_01.shape == gt_01.shape and pred_01.shape[-2:] == (4, 4)
        R_pred = pred_01[..., :3, :3]
        t_pred = pred_01[..., :3, 3]
        R_gt = gt_01[..., :3, :3]
        t_gt = gt_01[..., :3, 3]

        R_rel = R_pred.transpose(-2, -1) @ R_gt
        t_rel = torch.einsum("...ij,...j->...i", R_pred.transpose(-2, -1), (t_gt - t_pred))

        # Clamp trace to valid range for numerical stability
        trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
        eps = 1e-6
        cos_theta = ((trace - 1.0) * 0.5).clamp(min=-1.0 + eps, max=1.0 - eps)
        angle = torch.acos(cos_theta)
        trans_norm = t_rel.norm(dim=-1)
        return angle, trans_norm

    @staticmethod
    def _trans_dir_scale(
        pred_01: Tensor,
        gt_01: Tensor,
        eps: float = 1e-6,
    ) -> tuple[Tensor, Tensor]:
        """Decompose translation into direction error (radians) and scale ratio loss.

        We compare translations in the predicted rotation frame to avoid explicit inverses.
        Let a = R_pred^T t_gt, b = R_pred^T t_pred.
        - Direction term: angle between a and b (acos of cosine similarity)
        - Scale term: |log(||a||) - log(||b||)|, a symmetric ratio penalty
        Shapes: pred_01, gt_01: [B, 4, 4]
        Returns (dir_angle, scale_loss) per batch.
        """
        assert pred_01.shape == gt_01.shape and pred_01.shape[-2:] == (4, 4)
        R_pred = pred_01[..., :3, :3]
        t_pred = pred_01[..., :3, 3]
        R_gt = gt_01[..., :3, :3]
        t_gt = gt_01[..., :3, 3]

        if t_gt.abs().sum() == 0.0 and t_pred.abs().sum() == 0.0:
            return torch.zeros((), device=t_gt.device), torch.zeros((), device=t_gt.device)
        # # Project GT and predicted translations into predicted frame
        # Rt = R_pred.transpose(-2, -1)
        # a = torch.einsum("...ij,...j->...i", Rt, t_gt)
        # b = torch.einsum("...ij,...j->...i", Rt, t_pred)
        a = t_gt
        b = t_pred

        # Direction angle
        an = a.norm(dim=-1).clamp_min(eps)
        bn = b.norm(dim=-1).clamp_min(eps)
        cos_dir = ((a * b).sum(dim=-1) / (an * bn)).clamp(min=-1.0 + eps, max=1.0 - eps)
        dir_angle = torch.acos(cos_dir)

        # Scale ratio penalty (symmetric): |log(||a||) - log(||b||)|
        scale_loss = (torch.log(an) - torch.log(bn)).abs()
        return dir_angle, scale_loss

    @staticmethod
    def _trans_dir_scale_bkp(
        pred_01: Tensor,
        gt_01: Tensor,
        eps: float = 1e-6,
    ) -> tuple[Tensor, Tensor]:
        """Decompose translation into direction error (radians) and scale ratio loss.

        We compare translations in the predicted rotation frame to avoid explicit inverses.
        Let a = R_pred^T t_gt, b = R_pred^T t_pred.
        - Direction term: angle between a and b (acos of cosine similarity)
        - Scale term: |log(||a||) - log(||b||)|, a symmetric ratio penalty
        Shapes: pred_01, gt_01: [B, 4, 4]
        Returns (dir_angle, scale_loss) per batch.
        """
        assert pred_01.shape == gt_01.shape and pred_01.shape[-2:] == (4, 4)
        R_pred = pred_01[..., :3, :3]
        t_pred = pred_01[..., :3, 3]
        R_gt = gt_01[..., :3, :3]
        t_gt = gt_01[..., :3, 3]

        # Project GT and predicted translations into predicted frame
        Rt = R_pred.transpose(-2, -1)
        a = torch.einsum("...ij,...j->...i", Rt, t_gt)
        b = torch.einsum("...ij,...j->...i", Rt, t_pred)

        # Direction angle
        an = a.norm(dim=-1).clamp_min(eps)
        bn = b.norm(dim=-1).clamp_min(eps)
        cos_dir = ((a * b).sum(dim=-1) / (an * bn)).clamp(min=-1.0 + eps, max=1.0 - eps)
        dir_angle = torch.acos(cos_dir)

        # Scale ratio penalty (symmetric): |log(||a||) - log(||b||)|
        scale_loss = (torch.log(an) - torch.log(bn)).abs()
        return dir_angle, scale_loss

    @staticmethod
    def _fundamental_matrix(
        R: Tensor,
        t: Tensor,
        K0: Tensor,
        K1: Tensor,
        eps: float = 1e-8
    ) -> Tensor:
        """
        构造基础矩阵 F = K1^{-T} [t]_x R K0^{-1}
        
        Args:
            R: (B,3,3) 旋转矩阵
            t: (B,3) 平移向量
            K0: (B,3,3) view0 内参矩阵
            K1: (B,3,3) view1 内参矩阵
            
        Returns:
            F: (B,3,3) 基础矩阵
            
        本质矩阵: E = [t]_x R
        基础矩阵: F = K1^{-T} E K0^{-1}
        参考: Hartley & Zisserman, "Multiple View Geometry", Ch.9
        https://www.robots.ox.ac.uk/~vgg/hzbook/
        """
        B = R.shape[0]
        device = R.device
        dtype = R.dtype
        
        # 构造反对称矩阵 [t]_x
        tx = torch.zeros(B, 3, 3, device=device, dtype=dtype)
        tx[:, 0, 1] = -t[:, 2]
        tx[:, 0, 2] = t[:, 1]
        tx[:, 1, 0] = t[:, 2]
        tx[:, 1, 2] = -t[:, 0]
        tx[:, 2, 0] = -t[:, 1]
        tx[:, 2, 1] = t[:, 0]
        
        # E = [t]_x @ R
        E = tx @ R
        
        # F = K1^{-T} @ E @ K0^{-1}
        K1_inv_T = torch.linalg.inv(K1).transpose(-1, -2)
        K0_inv = torch.linalg.inv(K0)
        
        return K1_inv_T @ E @ K0_inv

    @staticmethod
    def _sampson_distance(
        p0_h: Tensor,
        p1_h: Tensor,
        F: Tensor,
        eps: float = 1e-8
    ) -> Tensor:
        """
        计算点对与基础矩阵间的 Sampson 距离
        
        Args:
            p0_h: (B, N, 3) view0 中的齐次坐标点
            p1_h: (B, N, 3) view1 中的齐次坐标点
            F: (B, 3, 3) 基础矩阵
            
        Returns:
            distances: (B, N) Sampson 距离
            
        Sampson 距离是对极约束的一阶几何误差近似:
        d = (p1^T F p0)^2 / (
            (Fp0)_0^2 + (Fp0)_1^2 + (F^T p1)_0^2 + (F^T p1)_1^2
        )
        
        相比简单的点到极线距离，Sampson 距离对 F 矩阵的估计误差更鲁棒。
        参考: Hartley & Zisserman, Eq.(11.9)
        """
        # Fp0: (B, N, 3)
        Fp0 = torch.einsum('bij,bnj->bni', F, p0_h)
        # F^T p1: (B, N, 3)
        FTp1 = torch.einsum('bji,bnj->bni', F, p1_h)
        
        # 代数误差: p1^T F p0
        # (B, N)
        numerator = (p1_h * Fp0).sum(-1).pow(2)
        
        # 分母: (Fp0)_x^2 + (Fp0)_y^2 + (F^T p1)_x^2 + (F^T p1)_y^2
        denominator = (
            Fp0[..., :2].pow(2).sum(-1) +
            FTp1[..., :2].pow(2).sum(-1) +
            eps
        )
        
        return numerator / denominator

    def _compute_epipolar_consistency(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample | None = None,
    ) -> tuple[Tensor, dict]:
        """
        计算基于深度真值的极线一致性 loss
        
        从 depth0 采样 3D 点，用预测位姿投影到 image1，
        计算投影点到 GT 基础矩阵定义的极线距离。
        
        Args:
            prediction: 包含 pred_pose_0to1, gt_pose_0to1
            batch: 包含 depth0, K0_resized, K1_resized
            
        Returns:
            loss: 标量 loss (若无效数据返回 0)
            diagnostics: 包含统计信息的字典
        """
        device = prediction.color.device
        weight = getattr(self.cfg, "weight_epipolar", 0.1)
        
        # Early return if disabled or batch is None
        if weight <= 0.0 or batch is None:
            return torch.zeros((), device=device), {}
        
        # 提取必要字段
        pred_pose = getattr(prediction, "pred_pose_0to1", None)
        gt_pose = getattr(prediction, "gt_pose_0to1", None)
        depth0 = batch.get("depth0", None)
        K0 = batch.get("K0_resized", None)
        K1 = batch.get("K1_resized", None)
        
        if (pred_pose is None or gt_pose is None or
            depth0 is None or K0 is None or K1 is None):
            return torch.zeros((), device=device), {}
        
        B = pred_pose.shape[0]
        num_samples = getattr(self.cfg, "epipolar_num_samples", 512)
        min_depth = getattr(self.cfg, "epipolar_min_depth", 0.1)
        min_trans = getattr(self.cfg, "epipolar_min_translation", 0.01)
        
        # 提取 R, t
        R_pred = pred_pose[..., :3, :3]
        t_pred = pred_pose[..., :3, 3]
        R_gt = gt_pose[..., :3, :3]
        t_gt = gt_pose[..., :3, 3]
        
        # 检查退化: 平移太小时跳过(纯旋转场景，F 矩阵奇异)
        t_gt_norm = t_gt.norm(dim=-1)
        valid_translation = t_gt_norm > min_trans
        if not valid_translation.any():
            return torch.zeros((), device=device), {
                "epipolar_samples": 0,
                "epipolar_valid_ratio": 0.0,
            }
        
        # 构造 GT 基础矩阵
        F_gt = self._fundamental_matrix(R_gt, t_gt, K0, K1)
        
        # 处理 depth0 形状: 可能是 (B, H, W) 或 (B, 1, H, W)
        if depth0.dim() == 4:
            depth0 = depth0.squeeze(1)
        H, W = depth0.shape[-2:]
        
        # 采样: 从 valid depth mask 中随机选取点
        losses_per_batch = []
        stats_per_batch = []
        
        for b in range(B):
            if not valid_translation[b]:
                continue
            
            depth_b = depth0[b]
            valid_mask = depth_b > min_depth
            
            if valid_mask.sum() < 10:
                continue
            
            # 随机采样 N 个有效像素
            valid_indices = torch.nonzero(valid_mask, as_tuple=False)
            if valid_indices.shape[0] > num_samples:
                sample_idx = torch.randperm(
                    valid_indices.shape[0],
                    device=device
                )[:num_samples]
                valid_indices = valid_indices[sample_idx]
            
            # 像素坐标 (N, 2): (v, u) -> (y, x)
            vu = valid_indices.float()
            u = vu[:, 1]
            v = vu[:, 0]
            d = depth_b[valid_indices[:, 0], valid_indices[:, 1]]
            
            # 反投影到 3D: P = d * K0^{-1} [u, v, 1]^T
            K0_inv = torch.linalg.inv(K0[b])
            uv1 = torch.stack([u, v, torch.ones_like(u)], dim=-1)
            # (N, 3)
            P_cam0 = d.unsqueeze(-1) * (K0_inv @ uv1.T).T
            
            # 用预测位姿变换到 cam1: P' = R_pred @ P + t_pred
            # 注意: t_pred 可能无尺度，这里用 GT t 的尺度归一化
            t_pred_normalized = (
                t_pred[b] / (t_pred[b].norm() + 1e-8) *
                t_gt_norm[b]
            )
            P_cam1 = (R_pred[b] @ P_cam0.T).T + t_pred_normalized
            
            # 投影到 image1: p1 = K1 @ P' / P'_z
            p1_h = (K1[b] @ P_cam1.T).T
            p1_z = p1_h[:, 2:3].clamp(min=1e-6)
            p1_uv = p1_h[:, :2] / p1_z
            
            # 过滤投影点: 必须在 image1 范围内
            in_bounds = (
                (p1_uv[:, 0] >= 0) & (p1_uv[:, 0] < W) &
                (p1_uv[:, 1] >= 0) & (p1_uv[:, 1] < H) &
                (p1_z[:, 0] > 0)
            )
            
            if in_bounds.sum() < 4:
                continue
            
            # 构造齐次坐标
            p0_homo = torch.cat(
                [uv1[in_bounds], torch.ones(in_bounds.sum(), 1, device=device)],
                dim=-1
            )[:, :3]
            p1_homo = torch.cat(
                [p1_uv[in_bounds], torch.ones(in_bounds.sum(), 1, device=device)],
                dim=-1
            )
            
            # 计算 Sampson distance (unsqueeze batch dim)
            p0_b = p0_homo.unsqueeze(0)
            p1_b = p1_homo.unsqueeze(0)
            F_b = F_gt[b:b+1]
            
            distances = self._sampson_distance(p0_b, p1_b, F_b)
            
            # 平均距离
            loss_b = distances.mean()
            losses_per_batch.append(loss_b)
            
            stats_per_batch.append({
                "samples": in_bounds.sum().item(),
                "mean_dist": distances.mean().item(),
                "median_dist": distances.median().item(),
            })
        
        if len(losses_per_batch) == 0:
            return torch.zeros((), device=device), {
                "epipolar_samples": 0,
                "epipolar_valid_ratio": 0.0,
            }
        
        # 汇总 loss
        total_loss = weight * torch.stack(losses_per_batch).mean()
        
        # 汇总统计
        diagnostics = {
            "epipolar_samples": sum(s["samples"] for s in stats_per_batch),
            "epipolar_mean_dist": sum(
                s["mean_dist"] for s in stats_per_batch
            ) / len(stats_per_batch),
            "epipolar_median_dist": sum(
                s["median_dist"] for s in stats_per_batch
            ) / len(stats_per_batch),
            "epipolar_valid_ratio": len(losses_per_batch) / B,
        }
        
        return total_loss, diagnostics

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample | None = None,
        gaussians: Gaussians | None = None,
        global_step: int | None = None,
    ) -> Float[Tensor, ""]:
        pred_01 = getattr(prediction, "pred_pose_0to1", None)
        gt_01 = getattr(prediction, "gt_pose_0to1", None)
        if pred_01 is None or gt_01 is None:
            device = prediction.color.device
            return torch.zeros((), device=device)
        angle, _ = self._se3_residual(pred_01, gt_01)
        trans_dir, trans_scale = self._trans_dir_scale(pred_01, gt_01)

        # Optional fine-grained weights (fallback defaults keep prior behavior: no scale)
        dir_w = getattr(self.cfg, "weight_trans_dir", 1.0)
        scale_w = getattr(self.cfg, "weight_trans_scale", 0.0)
        trans_combined = dir_w * trans_dir + scale_w * trans_scale

        # Compute rotation loss (with optional HuberLoss)
        if self.huber_rot is not None:
            loss_rot = self.cfg.weight_rot * self.huber_rot(
                angle, torch.zeros_like(angle)
            )
        else:
            loss_rot = self.cfg.weight_rot * angle.mean()
        
        # Compute translation loss (with optional HuberLoss)
        if self.huber_trans is not None:
            loss_trans = self.cfg.weight_trans * self.huber_trans(
                trans_combined, torch.zeros_like(trans_combined)
            )
        else:
            loss_trans = self.cfg.weight_trans * trans_combined.mean()
        
        loss = loss_rot + loss_trans
        extra_loss, _ = self._compute_rot_uncertainty_loss(prediction, gt_01)
        loss = loss + extra_loss

        # Diagnostics for logging
        self.last_rot_deg_mean = angle.mean() * 180.0 / torch.pi
        self.last_trans_mean = trans_combined.mean()
        self.last_trans_dir_mean = trans_dir.mean()
        self.last_trans_scale_mean = trans_scale.mean()
        return loss
    
    def forward_posenet(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample | None = None,
        gaussians: Gaussians | None = None,
        global_step: int | None = None,
        compute_epipolar: bool = False,
    ):
        pred_01 = getattr(prediction, "pred_pose_0to1", None)
        gt_01 = getattr(prediction, "gt_pose_0to1", None)
        if pred_01 is None or gt_01 is None:
            device = prediction.color.device
            return torch.zeros((), device=device)
        angle, _ = self._se3_residual(pred_01, gt_01)
        trans_dir, trans_scale = self._trans_dir_scale(pred_01, gt_01)
        uncert_loss, raw_uncert = self._compute_rot_uncertainty_loss(prediction, gt_01)

        dir_w = getattr(self.cfg, "weight_trans_dir", 1.0)
        scale_w = getattr(self.cfg, "weight_trans_scale", 0.0)
        trans_combined = dir_w * trans_dir + scale_w * trans_scale
        
        # Compute rotation loss (with optional HuberLoss)
        if self.huber_rot is not None:
            loss_rot = self.cfg.weight_rot * self.huber_rot(
                angle, torch.zeros_like(angle)
            )
        else:
            loss_rot = self.cfg.weight_rot * angle.mean()
        
        # Compute translation loss (with optional HuberLoss)
        if self.huber_trans is not None:
            loss_trans = self.cfg.weight_trans * self.huber_trans(
                trans_combined, torch.zeros_like(trans_combined)
            )
        else:
            loss_trans = self.cfg.weight_trans * trans_combined.mean()

        total_loss = loss_rot + loss_trans + uncert_loss

        epipolar_loss = 0.0
        epipolar_diag = None
        if compute_epipolar:
            # Compute epipolar consistency loss
            epipolar_loss, epipolar_diag = self._compute_epipolar_consistency(
                prediction, batch
            )
            total_loss = total_loss + epipolar_loss

        # Store diagnostics for logging (similar to file_context_0)
        res = {
            "rot_deg":angle.mean().item() * 180.0 / torch.pi,
            "trans_deg": trans_dir.mean().item() * 180.0 / torch.pi,
            "trans_scale": trans_scale.mean().item() * 180.0 / torch.pi,
            "loss_rot": self.cfg.weight_rot * angle.mean(),
            "loss_trans": self.cfg.weight_trans * trans_combined.mean(),
            "loss_rot_uncertainty": (
                raw_uncert.detach()
                if torch.is_tensor(raw_uncert)
                else 0.0
            ),
            "loss_epipolar": (
                epipolar_loss.detach()
                if torch.is_tensor(epipolar_loss)
                else 0.0
            ),
        }
        
        # 添加 epipolar 统计信息
        if epipolar_diag is not None:
            res.update(epipolar_diag)
        
        return total_loss, res
    
    def dynamic_forward(
        self,
        prediction: DecoderOutput,
        gt_image: Tensor,
        global_step: int,
        weight: float | None = None,
    ) -> Float[Tensor, ""]:
        # Not applicable for pose supervision; return zero to satisfy interface.
        return torch.zeros((), device=gt_image.device)

