"""
深度和姿态估计的损失函数
"""
from .photometric_loss import (
    PhotometricLoss,
    AutoMaskPhotometricLoss
)
from .depth_smoothness_loss import (
    DepthSmoothnessLoss,
    NormalizedDepthSmoothnessLoss,
    MultiScaleSmoothnessLoss,
    compute_depth_gradient_regularization
)

__all__ = [
    'PhotometricLoss',
    'AutoMaskPhotometricLoss',
    'DepthSmoothnessLoss',
    'NormalizedDepthSmoothnessLoss',
    'MultiScaleSmoothnessLoss',
    'compute_depth_gradient_regularization',
]

