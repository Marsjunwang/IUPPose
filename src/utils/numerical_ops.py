"""
Utility functions for numerical operations with mixed precision support.
"""
import torch
from torch import Tensor


def inverse_with_fp32_fallback(matrix: Tensor) -> Tensor:
    """
    Compute matrix inverse with automatic FP32 fallback for FP16/BF16.
    
    torch.inverse() doesn't support low precision dtypes (FP16/BF16),
    so we temporarily convert to FP32, compute inverse, and convert back.
    
    Args:
        matrix: Input matrix tensor [..., N, N]
    
    Returns:
        Inverted matrix tensor with same dtype as input
    """
    orig_dtype = matrix.dtype
    
    # Convert to FP32 if needed
    if orig_dtype in (torch.float16, torch.bfloat16):
        matrix_fp32 = matrix.float()
        inv_fp32 = torch.inverse(matrix_fp32)
        return inv_fp32.to(orig_dtype)
    else:
        return torch.inverse(matrix)

