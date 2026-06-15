from torch import nn
import torch

from src.model.enhancer.utils.model import SPPF
from src.model.enhancer.encoder.attn.C2PSA import (
    CrossPSABlock, 
    PSABlock
)


class HybridAttentionBlock(nn.Module):
    """
    Hybrid block combining cross-attention and self-attention.
    
    Cross attention 处理视图间交互，self attention 进行视图内细化。
    这种设计让信息在视图间和视图内交替流动，形成更紧密的交互。
    
    Args:
        channels: Feature channels
        attn_ratio: Attention key dimension ratio
        num_heads: Number of attention heads
        shortcut: Whether to use residual connections
        use_attn_pos_enc: Whether to use attention position encoding
        attn_pos_enc_mode: Mode for attention position encoding
        use_cpe_qk: Whether to apply CPE to query and key in cross attn
        use_self_attn: Whether to apply self-attention after cross
        use_cpe_self: Whether to apply CPE in self-attention
        cpe_kernel_size: Kernel size for CPE convolution
        use_match_mask: Whether to generate match mask in cross-attention
        mask_mode: Mode for mask aggregation ('min' or 'mean')
        mask_scale: Sigmoid scale for mask
        use_sigmoid: Whether to use sigmoid for mask
    """
    
    def __init__(
        self,
        channels: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        use_attn_pos_enc: bool = False,
        attn_pos_enc_mode: str = 'weighted',
        use_cpe_qk: bool = False,
        use_self_attn: bool = False,
        use_cpe_self: bool = False,
        cpe_kernel_size: int = 7,
        use_match_mask: bool = False,
        mask_mode: str = 'min',
        mask_scale: float = 2.0,
        use_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        self.use_self_attn = use_self_attn
        
        # Cross-attention for inter-view interaction
        self.cross_attn = CrossPSABlock(
            c_q=channels,
            c_kv=channels,
            attn_ratio=attn_ratio,
            num_heads=num_heads,
            shortcut=shortcut,
            use_attn_pos_enc=use_attn_pos_enc,
            attn_pos_enc_mode=attn_pos_enc_mode,
            use_cpe_qk=use_cpe_qk,
            cpe_kernel_size=cpe_kernel_size,
            use_match_mask=use_match_mask,
            mask_mode=mask_mode,
            mask_scale=mask_scale,
            use_sigmoid=use_sigmoid,
        )
        
        # Self-attention for intra-view refinement
        if self.use_self_attn:
            self.self_attn = PSABlock(
                c=channels,
                attn_ratio=attn_ratio,
                num_heads=num_heads,
                shortcut=shortcut,
                use_cpe=use_cpe_self,
                cpe_kernel_size=cpe_kernel_size,
            )
    
    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with cross-attention and optional self-attention.
        
        Args:
            x: Query tensor [B, C, H, W]
            ctx: Context tensor [B, C, H, W]
            
        Returns:
            Enhanced tensor [B, C, H, W]
        """
        # Cross-attention: inter-view interaction
        out = self.cross_attn(x, ctx)
        
        # Self-attention: intra-view refinement
        if self.use_self_attn:
            out = self.self_attn(out)
        
        return out


class PairwiseFeatAttention(nn.Module):
    """
    Enhance features by:
    1) Applying SPPF on each single view independently
    2) Applying hybrid blocks with cross-attention and self-attention
    
    每个 hybrid block 内部：cross attn → self attn，形成紧密的
    视图间和视图内交互模式。

    Expected input: either a tuple/list of two tensors or a tensor of 
    shape [B, 2, C, H, W].
    Returns the same structure with enhanced features.
    """

    def __init__(
        self,
        name: str,
        channels: int,
        num_heads: int | None = None,
        attn_ratio: float = 0.5,
        n_blocks: int = 1,
        shortcut: bool = True,
        sppf_kernel: int = 5,
        use_attn_pos_enc: bool = False,
        attn_pos_enc_mode: str = 'weighted',
        use_cpe_qk: bool = False,
        use_self_attn: bool = False,
        use_cpe_self: bool = False,
        cpe_kernel_size: int = 7,
        use_match_mask: bool = False,
        mask_mode: str = 'min',
        mask_scale: float = 2.0,
        use_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.sppf = SPPF(channels, channels, k=sppf_kernel)
        if num_heads is None:
            num_heads = max(1, channels // 64)
        
        # Hybrid attention blocks combining cross and self attention
        self.hybrid_blocks = nn.ModuleList(
            [
                HybridAttentionBlock(
                    channels=channels,
                    attn_ratio=attn_ratio,
                    num_heads=num_heads,
                    shortcut=shortcut,
                    use_attn_pos_enc=use_attn_pos_enc,
                    attn_pos_enc_mode=attn_pos_enc_mode,
                    use_cpe_qk=use_cpe_qk,
                    use_self_attn=use_self_attn,
                    use_cpe_self=use_cpe_self,
                    cpe_kernel_size=cpe_kernel_size,
                    use_match_mask=use_match_mask,
                    mask_mode=mask_mode,
                    mask_scale=mask_scale,
                    use_sigmoid=use_sigmoid,
                )
                for _ in range(n_blocks)
            ]
        )

    def _apply_hybrid(
        self, x: torch.Tensor, ctx: torch.Tensor
    ) -> torch.Tensor:
        """Apply hybrid attention blocks."""
        out = x
        for blk in self.hybrid_blocks:
            out = blk(out, ctx)
        return out

    def forward(self, x):
        # Normalize input to (x0, x1)
        input_is_tensor = torch.is_tensor(x)
        if input_is_tensor:
            if x.dim() != 5 or x.size(1) != 2:
                raise ValueError(
                    "Expected tensor of shape [B, 2, C, H, W]"
                )
            x0, x1 = x[:, 0], x[:, 1]
        else:
            if not isinstance(x, (list, tuple)) or len(x) != 2:
                raise ValueError(
                    "Expected a list/tuple with two tensors [x0, x1]"
                )
            x0, x1 = x

        # Per-view SPPF
        x0 = self.sppf(x0)
        x1 = self.sppf(x1)

        # Bidirectional hybrid attention (cross + self per block)
        y0 = self._apply_hybrid(x0, x1)  # view0 attends to view1
        y1 = self._apply_hybrid(x1, x0)  # view1 attends to view0

        if input_is_tensor:
            return torch.stack([y0, y1], dim=1)
        return y0, y1


