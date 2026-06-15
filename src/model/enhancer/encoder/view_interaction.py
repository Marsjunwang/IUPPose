import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal

from .attn.C2PSA import C2CrossPSA
from ..utils.model import Conv


class View3DConvInteraction(nn.Module):
    """
    Mix two-view features using lightweight 3D conv over [C, V, H, W].
    Input/Output: [B, 2, C, H, W]
    """
    def __init__(self, channels: int, blocks: int = 2, k_spatial: int = 3, dilation_spatial: int = 1):
        super().__init__()
        d = max(1, int(dilation_spatial))
        pad_sp = (k_spatial // 2) * d
        layers: list[nn.Module] = []
        for _ in range(max(1, int(blocks))):
            layers += [
                nn.Conv3d(channels, channels,
                          kernel_size=(3, k_spatial, k_spatial),
                          padding=(1, pad_sp, pad_sp),
                          dilation=(1, d, d),
                          bias=True),
                nn.ReLU(inplace=True),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, C, H, W]
        b, v, c, h, w = x.shape
        x3 = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, V, H, W]
        y3 = self.net(x3)
        y = y3.permute(0, 2, 1, 3, 4).contiguous()
        return y


class PairwiseLocalCrossAttention(nn.Module):
    """
    Local windowed cross-attention between two views.
    - Partition spatial map into non-overlapping windows of size `window_size`
    - For each window, apply cross-attention between the two views
    - Merge windows back, optional residual and 1x1 FFN
    IO: [B, 2, C, H, W]
    """
    def __init__(self,
                 channels: int,
                 n_blocks: int = 1,
                 num_heads: int | None = None,
                 window_size: int = 7,
                 attn_dropout: float = 0.0,
                 ds: int = 1,              # kept for config backward-compat (unused)
                 shortcut: bool = True,
                 ffn_dilation: int = 1):
        super().__init__()
        if num_heads is None:
            num_heads = max(1, channels // 64)
        self.window_size = int(window_size)
        self.shortcut = bool(shortcut)
        # Multi-block windowed cross-attn with simple 1x1 feed-forward after each block
        self.attn_blocks = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=channels,
                                  num_heads=num_heads,
                                  dropout=attn_dropout,
                                  batch_first=True)
            for _ in range(max(1, int(n_blocks)))
        ])
        fd = max(1, int(ffn_dilation))
        self.ffn_blocks = nn.ModuleList()
        for _ in range(max(1, int(n_blocks))):
            if fd > 1:
                # Dilated depthwise + pointwise to enlarge spatial RF with low cost
                self.ffn_blocks.append(
                    nn.Sequential(
                        Conv(channels, channels, 3, d=fd, g=channels, act=False),
                        Conv(channels, channels, 1, act=False),
                    )
                )
            else:
                self.ffn_blocks.append(Conv(channels, channels, 1, act=False))

    def _pad_to_window(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        # x: [B,C,H,W]
        B, C, H, W = x.shape
        ws = self.window_size
        pad_h = (ws - (H % ws)) % ws
        pad_w = (ws - (W % ws)) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return x, pad_h, pad_w

    def _windows_partition(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int, int, int]:
        # x: [B,C,H,W] -> tokens: [B*nw, L, C]
        B, C, H, W = x.shape
        ws = self.window_size
        x, pad_h, pad_w = self._pad_to_window(x)
        Hp, Wp = x.shape[-2], x.shape[-1]
        x = x.view(B, C, Hp // ws, ws, Wp // ws, ws).permute(0, 2, 4, 3, 5, 1).contiguous()
        # [B, Nh, Nw, ws, ws, C] -> [B*Nh*Nw, L=ws*ws, C]
        tokens = x.view(-1, ws * ws, C)
        return tokens, Hp, Wp, pad_h, pad_w

    def _windows_reverse(self, tokens: torch.Tensor, B: int, C: int, Hp: int, Wp: int, pad_h: int, pad_w: int) -> torch.Tensor:
        # tokens: [B*Nh*Nw, L, C] -> [B,C,H,W] (cropped)
        ws = self.window_size
        Nh = Hp // ws
        Nw = Wp // ws
        x = tokens.view(B, Nh, Nw, ws, ws, C).permute(0, 5, 1, 3, 2, 4).contiguous()
        x = x.view(B, C, Hp, Wp)
        if pad_h > 0:
            x = x[:, :, : Hp - pad_h, :]
        if pad_w > 0:
            x = x[:, :, :, : Wp - pad_w]
        return x

    def _cross_attend_windows(self, q_map: torch.Tensor, kv_map: torch.Tensor, attn: nn.MultiheadAttention, ffn: nn.Module) -> torch.Tensor:
        # q_map/kv_map: [B,C,H,W]
        B, C, H, W = q_map.shape
        q_tokens, Hp, Wp, pad_h, pad_w = self._windows_partition(q_map)
        kv_tokens, _, _, _, _ = self._windows_partition(kv_map)
        # attn expects [Bwin, L, C]
        out_tokens, _ = attn(q_tokens, kv_tokens, kv_tokens, need_weights=False)
        out_map = self._windows_reverse(out_tokens, B, C, Hp, Wp, pad_h, pad_w)
        # simple per-pixel FFN
        out_map = ffn(out_map)
        return out_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, C, H, W]
        x0, x1 = x[:, 0], x[:, 1]
        y0 = x0
        y1 = x1
        for attn, ffn in zip(self.attn_blocks, self.ffn_blocks):
            z0 = self._cross_attend_windows(y0, y1, attn, ffn)
            z1 = self._cross_attend_windows(y1, y0, attn, ffn)
            y0 = y0 + z0 if self.shortcut else z0
            y1 = y1 + z1 if self.shortcut else z1
        y = torch.stack([y0, y1], dim=1)
        return y


class PairwiseGlobalCrossAttention(nn.Module):
    """
    Global cross-attention using C2CrossPSA blocks at native resolution.
    IO: [B, 2, C, H, W]
    """
    def __init__(self,
                 channels: int,
                 n_blocks: int = 1,
                 attn_ratio: float = 0.5,
                 num_heads: int | None = None,
                 shortcut: bool = True):
        super().__init__()
        if num_heads is None:
            num_heads = max(1, channels // 64)
        self.blocks = nn.ModuleList([
            C2CrossPSA(c1=channels, c2=channels, ctx_channels=channels, n=1, e=0.5)
            for _ in range(max(1, int(n_blocks)))
        ])
        self.shortcut = bool(shortcut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0, x1 = x[:, 0], x[:, 1]
        y0 = x0
        y1 = x1
        for blk in self.blocks:
            y0 = blk(y0, x1)
            y1 = blk(y1, x0)
        y = torch.stack([y0, y1], dim=1)
        return y + x if self.shortcut else y


VIEW_INTERACTION = {
    "3d_conv": View3DConvInteraction,
    "local_cross_attn": PairwiseLocalCrossAttention,
    "global_cross_attn": PairwiseGlobalCrossAttention,
}


