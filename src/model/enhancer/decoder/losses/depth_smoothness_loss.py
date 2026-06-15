"""
深度平滑损失
用于正则化深度预测，避免过度不连续
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthSmoothnessLoss(nn.Module):
    """
    边缘感知深度平滑损失
    
    鼓励深度图平滑，但在图像边缘处保留不连续性
    
    损失形式:
    L = Σ |∂_x depth| * exp(-|∂_x image|) + |∂_y depth| * exp(-|∂_y image|)
    
    其中:
    - ∂_x, ∂_y 是水平和垂直梯度
    - exp(-|∂_x image|) 在图像边缘处较小，允许深度不连续
    
    Args:
        edge_aware: 是否使用边缘感知（基于图像梯度）
    """
    def __init__(self, edge_aware: bool = True):
        super(DepthSmoothnessLoss, self).__init__()
        self.edge_aware = edge_aware
    
    def forward(
        self, 
        depth: torch.Tensor, 
        image: torch.Tensor
    ) -> torch.Tensor:
        """
        计算深度平滑损失
        
        Args:
            depth: [B, 1, H, W] 深度图
            image: [B, C, H, W] 对应的图像
        
        Returns:
            loss: 标量损失值
        """
        # 计算深度梯度
        grad_depth_x = torch.abs(
            depth[:, :, :, :-1] - depth[:, :, :, 1:]
        )
        grad_depth_y = torch.abs(
            depth[:, :, :-1, :] - depth[:, :, 1:, :]
        )
        
        if self.edge_aware:
            # 计算图像梯度（用于边缘感知）
            grad_img_x = torch.abs(
                image[:, :, :, :-1] - image[:, :, :, 1:]
            )
            grad_img_y = torch.abs(
                image[:, :, :-1, :] - image[:, :, 1:, :]
            )
            
            # 对多通道图像取平均
            grad_img_x = grad_img_x.mean(1, keepdim=True)
            grad_img_y = grad_img_y.mean(1, keepdim=True)
            
            # 边缘权重: exp(-|∇I|)
            # 在边缘处权重小，允许深度不连续
            weight_x = torch.exp(-grad_img_x)
            weight_y = torch.exp(-grad_img_y)
            
            # 加权平滑损失
            smooth_x = (grad_depth_x * weight_x).mean()
            smooth_y = (grad_depth_y * weight_y).mean()
        else:
            # 简单平滑损失（不考虑图像边缘）
            smooth_x = grad_depth_x.mean()
            smooth_y = grad_depth_y.mean()
        
        return smooth_x + smooth_y


class NormalizedDepthSmoothnessLoss(nn.Module):
    """
    归一化深度平滑损失
    
    对深度进行归一化后计算梯度，避免深度尺度影响
    
    L = Σ |∂_x (depth/mean(depth))| * exp(-|∂_x image|) + ...
    
    Args:
        edge_aware: 是否使用边缘感知
        normalize_depth: 是否归一化深度
    """
    def __init__(
        self, 
        edge_aware: bool = True,
        normalize_depth: bool = True
    ):
        super(NormalizedDepthSmoothnessLoss, self).__init__()
        self.edge_aware = edge_aware
        self.normalize_depth = normalize_depth
    
    def forward(
        self,
        depth: torch.Tensor,
        image: torch.Tensor
    ) -> torch.Tensor:
        """
        计算归一化深度平滑损失
        
        Args:
            depth: [B, 1, H, W] 深度图
            image: [B, C, H, W] 图像
        
        Returns:
            loss: 标量损失值
        """
        if self.normalize_depth:
            # 归一化深度: depth / mean(depth)
            mean_depth = depth.mean(dim=(2, 3), keepdim=True)
            depth = depth / (mean_depth + 1e-7)
        
        # 计算深度梯度
        grad_depth_x = torch.abs(
            depth[:, :, :, :-1] - depth[:, :, :, 1:]
        )
        grad_depth_y = torch.abs(
            depth[:, :, :-1, :] - depth[:, :, 1:, :]
        )
        
        if self.edge_aware:
            # 计算图像梯度
            grad_img_x = torch.abs(
                image[:, :, :, :-1] - image[:, :, :, 1:]
            )
            grad_img_y = torch.abs(
                image[:, :, :-1, :] - image[:, :, 1:, :]
            )
            
            grad_img_x = grad_img_x.mean(1, keepdim=True)
            grad_img_y = grad_img_y.mean(1, keepdim=True)
            
            # 边缘权重
            weight_x = torch.exp(-grad_img_x)
            weight_y = torch.exp(-grad_img_y)
            
            smooth_x = (grad_depth_x * weight_x).mean()
            smooth_y = (grad_depth_y * weight_y).mean()
        else:
            smooth_x = grad_depth_x.mean()
            smooth_y = grad_depth_y.mean()
        
        return smooth_x + smooth_y


class MultiScaleSmoothnessLoss(nn.Module):
    """
    多尺度平滑损失
    
    在多个尺度上计算平滑损失，提升对不同尺度结构的鲁棒性
    
    Args:
        num_scales: 尺度数量
        edge_aware: 是否边缘感知
    """
    def __init__(
        self,
        num_scales: int = 4,
        edge_aware: bool = True
    ):
        super(MultiScaleSmoothnessLoss, self).__init__()
        self.num_scales = num_scales
        self.smoothness_loss = DepthSmoothnessLoss(edge_aware=edge_aware)
    
    def forward(
        self,
        depth: torch.Tensor,
        image: torch.Tensor
    ) -> torch.Tensor:
        """
        计算多尺度平滑损失
        
        Args:
            depth: [B, 1, H, W] 深度图
            image: [B, C, H, W] 图像
        
        Returns:
            loss: 平均多尺度损失
        """
        total_loss = 0.0
        
        for scale in range(self.num_scales):
            # 下采样
            if scale > 0:
                scale_factor = 2 ** scale
                depth_scaled = F.avg_pool2d(
                    depth, scale_factor, scale_factor
                )
                image_scaled = F.avg_pool2d(
                    image, scale_factor, scale_factor
                )
            else:
                depth_scaled = depth
                image_scaled = image
            
            # 计算该尺度的平滑损失
            loss = self.smoothness_loss(depth_scaled, image_scaled)
            total_loss = total_loss + loss / (2 ** scale)
        
        return total_loss / self.num_scales


def compute_depth_gradient_regularization(
    depth: torch.Tensor,
    weight: float = 0.01
) -> torch.Tensor:
    """
    深度梯度正则化
    
    惩罚过大的深度梯度，鼓励分段平滑
    
    Args:
        depth: [B, 1, H, W] 深度图
        weight: 正则化权重
    
    Returns:
        loss: 正则化损失
    """
    # 一阶梯度
    grad_x = depth[:, :, :, 1:] - depth[:, :, :, :-1]
    grad_y = depth[:, :, 1:, :] - depth[:, :, :-1, :]
    
    # 二阶梯度（曲率）
    grad_xx = grad_x[:, :, :, 1:] - grad_x[:, :, :, :-1]
    grad_yy = grad_y[:, :, 1:, :] - grad_y[:, :, :-1, :]
    
    # L2 正则
    loss = weight * (grad_xx.pow(2).mean() + grad_yy.pow(2).mean())
    
    return loss

