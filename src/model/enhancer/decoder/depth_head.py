"""
轻量级深度预测头模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightDepthHead(nn.Module):
    """
    轻量级深度预测头
    
    特点:
    - 参数量: ~50K (对于 in_channels=256)
    - Sigmoid + scale 参数化确保深度在合理范围
    - 可选的不确定性估计用于 loss 加权
    
    Args:
        in_channels: 输入特征通道数
        depth_min: 最小深度值 (米)
        depth_max: 最大深度值 (米)
        predict_uncertainty: 是否预测不确定性
    """
    def __init__(
        self, 
        in_channels: int, 
        depth_min: float = 0.1, 
        depth_max: float = 200.0,
        predict_uncertainty: bool = True
    ):
        super(LightweightDepthHead, self).__init__()
        
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.predict_uncertainty = predict_uncertainty
        
        # 特征提取 (逐步降维)
        mid_channels = max(16, in_channels // 2)
        out_channels = max(8, in_channels // 4)
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 深度预测头
        self.depth_head = nn.Conv2d(out_channels, 1, 1)
        
        # 不确定性预测头 (可选)
        if self.predict_uncertainty:
            self.uncertainty_head = nn.Conv2d(out_channels, 1, 1)
        
        self.relu = nn.ReLU(inplace=False)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: [B, C, H, W] 输入特征
        
        Returns:
            depth: [B, 1, H, W] 深度图，范围 [depth_min, depth_max]
            uncertainty: [B, 1, H, W] 不确定性图 (可选)
            disp: [B, 1, H, W] 逆深度图（用于 V3 迭代编码）
        """
        # 特征提取
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        
        # 深度预测: inverse depth
        disp_logits = self.depth_head(x)
        disp = torch.sigmoid(disp_logits)
        disp = (1 / self.depth_max + 
                disp * (1 / self.depth_min - 1 / self.depth_max))
        depth = 1 / (disp + 1e-8)  # 避免除零
        
        # 不确定性预测 (可选)
        if self.predict_uncertainty:
            # Sigmoid 确保范围 [0, 1]
            uncertainty = torch.sigmoid(self.uncertainty_head(x))
        else:
            uncertainty = None
        
        return depth, uncertainty, disp


class MultiScaleDepthHead(nn.Module):
    """
    多尺度深度预测头
    
    通过多个尺度的特征融合提升深度预测质量
    参数量: ~100K (对于 in_channels=256)
    
    Args:
        in_channels: 输入特征通道数
        depth_min: 最小深度值
        depth_max: 最大深度值
        num_scales: 尺度数量 (2 或 3)
        predict_uncertainty: 是否预测不确定性
    """
    def __init__(
        self,
        in_channels: int,
        depth_min: float = 0.1,
        depth_max: float = 1000.0,
        num_scales: int = 2,
        predict_uncertainty: bool = True
    ):
        super(MultiScaleDepthHead, self).__init__()
        
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.num_scales = num_scales
        self.predict_uncertainty = predict_uncertainty
        
        # 共享特征提取
        mid_channels = max(16, in_channels // 2)
        self.squeeze = nn.Conv2d(in_channels, mid_channels, 1)
        
        # 多尺度分支
        self.scale_branches = nn.ModuleList()
        for i in range(num_scales):
            scale_factor = 2 ** i
            branch = nn.ModuleDict({
                'downsample': nn.AvgPool2d(scale_factor) if i > 0 else nn.Identity(),
                'conv': nn.Sequential(
                    nn.Conv2d(mid_channels, mid_channels // 2, 3, 1, 1),
                    nn.ReLU(inplace=False),
                ),
                'upsample': nn.Upsample(
                    scale_factor=scale_factor, mode='bilinear', align_corners=False
                ) if i > 0 else nn.Identity(),
                'head': nn.Conv2d(mid_channels // 2, 1, 1)
            })
            self.scale_branches.append(branch)
        
        # 融合权重 (可学习)
        self.fusion_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
        
        # 不确定性头
        if self.predict_uncertainty:
            self.uncertainty_head = nn.Conv2d(mid_channels // 2, 1, 1)
        
        self.relu = nn.ReLU(inplace=False)
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: [B, C, H, W] 输入特征
        
        Returns:
            depth: [B, 1, H, W] 融合的深度图
            uncertainty: [B, 1, H, W] 不确定性图 (可选)
            disp: [B, 1, H, W] 逆深度图（用于 V3 迭代编码）
        """
        # 共享特征
        x = self.relu(self.squeeze(x))
        
        # 多尺度预测
        depth_preds = []
        for i, branch in enumerate(self.scale_branches):
            feat = branch['downsample'](x)
            feat = branch['conv'](feat)
            feat = branch['upsample'](feat)
            depth_logits = branch['head'](feat)
            depth_preds.append(depth_logits)
        
        # 加权融合
        weights = F.softmax(self.fusion_weights, dim=0)
        fused_logits = sum(w * d for w, d in zip(weights, depth_preds))
        
        # Sigmoid + scale (输出真实深度)
        depth = self.depth_min + torch.sigmoid(fused_logits) * (
            self.depth_max - self.depth_min
        )
        
        # 计算逆深度用于 V3 编码
        disp = 1 / (depth + 1e-8)
        
        # 不确定性
        if self.predict_uncertainty:
            # 使用最高分辨率特征，Sigmoid 确保范围 [0, 1]
            uncertainty = torch.sigmoid(
                self.uncertainty_head(self.scale_branches[0]['conv'](x))
            )
        else:
            uncertainty = None
        
        return depth, uncertainty, disp

