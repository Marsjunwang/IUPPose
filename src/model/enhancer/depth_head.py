import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class DepthHeadUpsample(nn.Module):
    def __init__(self, in_channels):
        super(DepthHeadUpsample, self).__init__()
        # 中间通道数
        mid_channels = in_channels // 2
        out_channels = in_channels // 8
        
        # 第一阶段: 2x 上采样
        # (B*V, C, H, W) -> (B*V, C//2, 2H, 2W)
        self.up_block1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=32, num_channels=mid_channels),
            nn.ReLU(inplace=True)
        )
        
        # 第二阶段: 2x 上采样
        # (B*V, C//2, 2H, 2W) -> (B*V, C//4, 4H, 4W)
        self.up_block2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=32, num_channels=mid_channels),
            nn.ReLU(inplace=True)
        )
        
        self.up_block3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=32, num_channels=out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 深度预测头
        # (B*V, C//4, 4H, 4W) -> (B*V, 1, 4H, 4W)
        self.pred_conv = nn.Conv2d(out_channels, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        """
        Args:
            x: 输入特征 (B, C, V, H, W)
        Returns:
            depth: 预测深度 (B, V, 4H, 4W)
        """
        if x.dim() == 5:
            B, C, V, H, W = x.shape
            # 1. Fold: 将 Batch 和 View 维度合并
            # (B, C, V, H, W) -> (B, V, C, H, W) -> (B*V, C, H, W)
            x_reshaped = x.permute(0, 2, 1, 3, 4).reshape(B * V, C, H, W)
        else:
            x_reshaped = x
        # 2. 上采样过程
        feat = self.up_block1(x_reshaped) # -> 2H, 2W
        feat = self.up_block2(feat)       # -> 4H, 4W
        feat = self.up_block3(feat)       # -> 8H, 8W
        depth = self.pred_conv(feat)
        
        depth = rearrange(depth, "(b v) c h w -> b (v c) h w", v=2)
        
        inv_depth_map = F.softplus(depth) + 1e-6
        
        return inv_depth_map

# --- 测试代码 ---
if __name__ == "__main__":
    # 模拟输入数据: Batch=2, Channel=64, View=2, Height=24, Width=24
    B, C, V, H, W = 2, 512, 2, 19, 25
    dummy_input = torch.randn(B, C, V, H, W)
    
    model = DepthHeadUpsample(in_channels=C)
    output = model(dummy_input)
    
    print(f"输入 shape: {dummy_input.shape}")
    print(f"输出 shape: {output.shape}") 
    # 预期输出: torch.Size([2, 2, 96, 96]) -> (B, V, 4H, 4W)
