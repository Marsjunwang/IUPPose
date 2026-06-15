"""
光度一致性损失
用于自监督深度和姿态估计
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class PhotometricLoss(nn.Module):
    """
    光度一致性损失
    
    基于假设: 静态场景下，同一物理点在不同视图中应该有相同的颜色/强度
    
    损失形式:
    L = α * SSIM(I_dst, I_warped) + (1-α) * L1(I_dst, I_warped)
    
    Args:
        ssim_weight: SSIM 损失的权重 (0-1)
        window_size: SSIM 计算的窗口大小
    """
    def __init__(self, ssim_weight: float = 0.85, window_size: int = 3):
        super(PhotometricLoss, self).__init__()
        self.ssim_weight = ssim_weight
        self.window_size = window_size
        
        # SSIM 窗口
        self.register_buffer(
            'ssim_window',
            self._create_window(window_size, 3)
        )
    
    def _create_window(self, window_size: int, num_channels: int):
        """创建高斯窗口用于 SSIM 计算"""
        # 1D 高斯核
        sigma = 1.5
        gauss = torch.Tensor([
            torch.exp(torch.tensor(-(x - window_size//2)**2 / (2.0 * sigma**2)))
            for x in range(window_size)
        ])
        gauss = gauss / gauss.sum()
        
        # 2D 高斯窗口
        _2D_window = gauss.unsqueeze(1) @ gauss.unsqueeze(0)
        window = _2D_window.unsqueeze(0).unsqueeze(0)
        window = window.expand(num_channels, 1, window_size, window_size)
        
        return window.contiguous()
    
    def _ssim(
        self, 
        img1: torch.Tensor, 
        img2: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 SSIM (Structural Similarity Index)
        
        Args:
            img1, img2: [B, C, H, W] 图像
        
        Returns:
            ssim_map: [B, 1, H, W] SSIM 图
        """
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        window = self.ssim_window
        window_size = self.window_size
        
        # 计算均值
        mu1 = F.conv2d(
            img1, window, padding=window_size//2, groups=img1.shape[1]
        )
        mu2 = F.conv2d(
            img2, window, padding=window_size//2, groups=img2.shape[1]
        )
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        # 计算方差和协方差
        sigma1_sq = F.conv2d(
            img1 * img1, window, 
            padding=window_size//2, groups=img1.shape[1]
        ) - mu1_sq
        sigma2_sq = F.conv2d(
            img2 * img2, window,
            padding=window_size//2, groups=img2.shape[1]
        ) - mu2_sq
        sigma12 = F.conv2d(
            img1 * img2, window,
            padding=window_size//2, groups=img1.shape[1]
        ) - mu1_mu2
        
        # SSIM 公式
        ssim_map = (
            (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        ) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        
        # 转换为损失 (1 - SSIM) / 2
        return (1 - ssim_map) / 2.0
    
    def forward(
        self,
        img_dst: torch.Tensor,
        img_src_warped: torch.Tensor,
        valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        计算光度损失
        
        Args:
            img_dst: [B, C, H, W] 目标图像
            img_src_warped: [B, C, H, W] warp后的源图像
            valid_mask: [B, 1, H, W] 有效像素掩码
        
        Returns:
            loss: 标量损失值
            metrics: 损失分量字典
        """
        # L1 损失
        l1_loss = torch.abs(img_dst - img_src_warped)
        
        # SSIM 损失
        if img_dst.shape[1] == 1:
            # 灰度图：直接计算
            ssim_loss = self._ssim(img_dst, img_src_warped)
        else:
            # 彩色图：对每个通道计算后取平均
            ssim_loss = self._ssim(img_dst, img_src_warped).mean(1, keepdim=True)
        
        # 组合损失
        photo_loss = (
            self.ssim_weight * ssim_loss + 
            (1 - self.ssim_weight) * l1_loss
        )
        
        # 仅计算有效区域
        valid_pixels = valid_mask.sum() + 1e-7
        photo_loss = (photo_loss * valid_mask).sum() / valid_pixels
        l1_loss = (l1_loss * valid_mask).sum() / valid_pixels
        ssim_loss = (ssim_loss * valid_mask).sum() / valid_pixels
        
        metrics = {
            'photo_loss': photo_loss.item(),
            'l1_loss': l1_loss.item(),
            'ssim_loss': ssim_loss.item(),
            'valid_ratio': (valid_pixels / valid_mask.numel()).item()
        }
        
        return photo_loss, metrics


class AutoMaskPhotometricLoss(nn.Module):
    """
    自动掩码光度损失
    
    处理动态物体和遮挡:
    - 对于每个像素，选择最小的重投影误差
    - 自动过滤动态物体（reprojection error 大的区域）
    
    Args:
        ssim_weight: SSIM 权重
        auto_mask: 是否使用自动掩码
    """
    def __init__(
        self, 
        ssim_weight: float = 0.85,
        auto_mask: bool = True
    ):
        super(AutoMaskPhotometricLoss, self).__init__()
        self.photo_loss = PhotometricLoss(ssim_weight=ssim_weight)
        self.auto_mask = auto_mask
    
    def forward(
        self,
        img_dst: torch.Tensor,
        img_src_warped: torch.Tensor,
        valid_mask: torch.Tensor,
        identity_reprojection_error: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        计算自动掩码光度损失
        
        Args:
            img_dst: [B, C, H, W] 目标图像
            img_src_warped: [B, C, H, W] warped 源图像
            valid_mask: [B, 1, H, W] 几何有效掩码
            identity_reprojection_error: [B, 1, H, W] 
                恒等变换的重投影误差（用于自动掩码）
        
        Returns:
            loss: 损失值
            metrics: 指标字典
        """
        # 基础光度损失
        loss, metrics = self.photo_loss(
            img_dst, img_src_warped, valid_mask
        )
        
        # 自动掩码: 过滤可能的动态物体
        if self.auto_mask and identity_reprojection_error is not None:
            # 计算当前重投影误差
            current_error = torch.abs(img_dst - img_src_warped).mean(1, keepdim=True)
            
            # 只保留误差小于恒等变换的像素
            auto_mask = (current_error < identity_reprojection_error).float()
            combined_mask = valid_mask * auto_mask
            
            # 重新计算损失
            loss, metrics = self.photo_loss(
                img_dst, img_src_warped, combined_mask
            )
            
            metrics['auto_mask_ratio'] = combined_mask.mean().item()
        
        return loss, metrics

