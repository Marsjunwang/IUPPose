import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
import cv2


def CCL_global(c1, warp, kernel_size=3, stride=1, dilation=1, 
               padding="same", softmax_scale=10):
    """
    Global CCL
    """
    b, c, h, w = warp.shape
    if padding == "same":
        pad_h = ((h-1)*stride - h + dilation*(kernel_size-1) + 1) // 2
        pad_w = ((w-1)*stride - w + dilation*(kernel_size-1) + 1) // 2
    elif padding == "valid":
        pass
    else:
        raise ValueError(f"Invalid padding: {padding}")
    warp_padded = F.pad(warp, [pad_w, pad_w, pad_h, pad_h])
    patches_unfolded = F.unfold(warp_padded,
                                kernel_size,
                                stride=stride,
                                dilation=dilation)
    L = patches_unfolded.shape[-1]
    matching_filters = patches_unfolded.view(
        b, c, kernel_size, kernel_size, L).permute(0, 4, 1, 2, 3)

    input_reshaped = c1.view(1, b * c, h, w)
    weight_reshaped = matching_filters.reshape(
        b * L, c, kernel_size, kernel_size)

    out = F.conv2d(
        input_reshaped,
        weight_reshaped,
        bias=None,
        stride=1,
        padding=(pad_h, pad_w),
        dilation=dilation,
        groups=b,
    )
    # Reshape back to [b, L, h, w]
    match_vol = out.view(b, L, h, w)
    match_vol = F.softmax(match_vol * softmax_scale, dim=1)
    
    flow = correlation_to_flow_global(match_vol)
    return flow

def _global_match_volume(c_src: torch.Tensor,
                         c_tgt: torch.Tensor,
                         kernel_size=3, stride=1, dilation=1,
                         padding="same", softmax_scale=10) -> torch.Tensor:
    """
    Compute normalized match volume from src to tgt using CCL-global conv trick.
    Returns: match_vol [B, L, H, W] where L is the number of sliding windows on tgt.
    For stride=1 and padding='same', L == H*W (full global).
    """
    b, c, h, w = c_tgt.shape
    if padding == "same":
        pad_h = ((h - 1) * stride - h + dilation * (kernel_size - 1) + 1) // 2
        pad_w = ((w - 1) * stride - w + dilation * (kernel_size - 1) + 1) // 2
    elif padding == "valid":
        pad_h = 0
        pad_w = 0
    else:
        raise ValueError(f"Invalid padding: {padding}")
    tgt_padded = F.pad(c_tgt, [pad_w, pad_w, pad_h, pad_h])
    patches_unfolded = F.unfold(
        tgt_padded,
        kernel_size,
        stride=stride,
        dilation=dilation,
    )  # [B, C*ks*ks, L]
    L = patches_unfolded.shape[-1]
    matching_filters = patches_unfolded.view(
        b, c, kernel_size, kernel_size, L
    ).permute(0, 4, 1, 2, 3)  # [B, L, C, ks, ks]
    input_reshaped = c_src.view(1, b * c, h, w)
    weight_reshaped = matching_filters.reshape(b * L, c, kernel_size, kernel_size)
    out = F.conv2d(
        input_reshaped,
        weight_reshaped,
        bias=None,
        stride=1,
        padding=(pad_h, pad_w),
        dilation=dilation,
        groups=b,
    )
    match_vol = out.view(b, L, h, w)
    match_vol = F.softmax(match_vol * softmax_scale, dim=1)
    return match_vol

def _aggregate_features_global(match_vol: torch.Tensor,
                               values: torch.Tensor) -> torch.Tensor:
    """
    Aggregate 'values' using match_vol attention weights.
    match_vol: [B, L, H, W], values: [B, C, H, W] (assumes stride=1 same -> L==H*W).
    Returns: fused: [B, C, H, W]
    """
    B, C, H, W = values.shape
    V = values.view(B, C, H * W)                    # [B, C, L]
    fused = torch.einsum("blhw,bcl->bchw", match_vol, V)  # weighted sum over L
    return fused

def CCL_global_attend_bidirectional(a: torch.Tensor,
                                    b: torch.Tensor,
                                    kernel_size=3, stride=1, dilation=1,
                                    padding="same", softmax_scale=10,
                                    values_a: torch.Tensor | None = None,
                                    values_b: torch.Tensor | None = None):
    """
    Bidirectional CCL (global):
    - A attends to B -> flow_ab, fused_a_from_b
    - B attends to A -> flow_ba, fused_b_from_a
    Returns:
      flow_ab [B,2,H,W], flow_ba [B,2,H,W],
      fused_a_from_b [B,C,H,W], fused_b_from_a [B,C,H,W]
    """
    match_ab = _global_match_volume(
        a, b, kernel_size, stride, dilation, padding, softmax_scale)
    flow_ab = correlation_to_flow_global(match_ab)
    vals_b = b if values_b is None else values_b
    fused_a_from_b = _aggregate_features_global(match_ab, vals_b)
    match_ba = _global_match_volume(
        b, a, kernel_size, stride, dilation, padding, softmax_scale)
    flow_ba = correlation_to_flow_global(match_ba)
    vals_a = a if values_a is None else values_a
    fused_b_from_a = _aggregate_features_global(match_ba, vals_a)
    return flow_ab, flow_ba, fused_a_from_b, fused_b_from_a

def correlation_to_flow_global(match_vol: torch.Tensor) -> torch.Tensor:
    # match_vol: [B, L, H, W], L = H * W
    B, L, H, W = match_vol.shape
    device = match_vol.device
    dtype = match_vol.dtype

    # 通道索引 → 全局坐标 (iy, ix)
    idx = torch.arange(L, device=device, dtype=dtype)
    iy = (idx // W).view(1, L, 1, 1)   # [1, L, 1, 1]
    ix = (idx %  W).view(1, L, 1, 1)   # [1, L, 1, 1]

    # 当前像素坐标网格 (y, x)
    y = torch.arange(H, device=device, dtype=dtype
                     ).view(1, 1, H, 1).expand(1, 1, H, W)
    x = torch.arange(W, device=device, dtype=dtype
                     ).view(1, 1, 1, W).expand(1, 1, H, W)

    # 加权位移期望（沿 L 聚合）
    flow_h = torch.sum(match_vol * (iy - y), dim=1, keepdim=True)  # [B, 1, H, W]
    flow_w = torch.sum(match_vol * (ix - x), dim=1, keepdim=True)  # [B, 1, H, W]

    # 与 TF 一致的通道顺序: [flow_w, flow_h]
    flow = torch.cat([flow_w, flow_h], dim=1)  # [B, 2, H, W]
    return flow

def correlation_to_flow_tile(match_vol: torch.Tensor,
                             tile_origin_y: int,
                             tile_origin_x: int,
                             tile_h: int,
                             tile_w: int) -> torch.Tensor:
    """
    将局部匹配体转换为光流，坐标按照全局坐标计算位移期望。
    match_vol: [B, L_t, tile_h, tile_w], L_t = tile_h * tile_w (stride=1, same)
    返回: [B, 2, tile_h, tile_w]
    """
    B, L_t, Ht, Wt = match_vol.shape
    device = match_vol.device
    dtype = match_vol.dtype

    idx = torch.arange(L_t, device=device, dtype=dtype)
    iy_local = (idx // tile_w).view(1, L_t, 1, 1)
    ix_local = (idx %  tile_w).view(1, L_t, 1, 1)
    iy = iy_local + float(tile_origin_y)
    ix = ix_local + float(tile_origin_x)

    y = (torch.arange(Ht, device=device, dtype=dtype) + float(tile_origin_y)
         ).view(1, 1, Ht, 1).expand(1, 1, Ht, Wt)
    x = (torch.arange(Wt, device=device, dtype=dtype) + float(tile_origin_x)
         ).view(1, 1, 1, Wt).expand(1, 1, Ht, Wt)

    flow_h = torch.sum(match_vol * (iy - y), dim=1, keepdim=True)
    flow_w = torch.sum(match_vol * (ix - x), dim=1, keepdim=True)
    return torch.cat([flow_w, flow_h], dim=1)


def CCL_local_tiled(c1,
                    warp,
                    warp_values: torch.Tensor | None = None,
                    tiles_y: int = 2,
                    tiles_x: int = 2,
                    kernel_size: int = 3,
                    stride: int = 1,
                    dilation: int = 1,
                    padding: str = "same",
                    softmax_scale: float = 10):
    """
    局部(分块)版本的全局相关：将图像均匀分成 tiles_y × tiles_x 个块，
    每个块内做“全局相关”，并将结果拼接为整图光流。
    - 当 tiles_y == tiles_x == 1 时，数值上等价于 CCL_global。
    若提供 warp_values，则用于融合阶段的取值（不参与打分），
    典型用法是用未归一化特征作为 values 以保持幅值尺度。
    返回: [B, 2, H, W]
    """
    b, c, h, w = warp.shape

    if tiles_y <= 0 or tiles_x <= 0:
        raise ValueError("tiles_y/tiles_x must be positive")

    flow_out = torch.empty(b, 2, h, w, device=c1.device, dtype=c1.dtype)
    fused_out = torch.empty(b, c, h, w, device=c1.device, dtype=c1.dtype)

    # 计算每个 tile 的边界（尽量均匀切分，最后一个 tile 承担余数）
    y_boundaries = [ (i * h) // tiles_y for i in range(tiles_y) ] + [h]
    x_boundaries = [ (j * w) // tiles_x for j in range(tiles_x) ] + [w]

    for ti in range(tiles_y):
        y0, y1 = y_boundaries[ti], y_boundaries[ti + 1]
        Ht = y1 - y0
        if Ht <= 0:
            continue
        for tj in range(tiles_x):
            x0, x1 = x_boundaries[tj], x_boundaries[tj + 1]
            Wt = x1 - x0
            if Wt <= 0:
                continue

            c1_tile = c1[:, :, y0:y1, x0:x1]
            warp_tile = warp[:, :, y0:y1, x0:x1]

            if padding == "same":
                pad_h = ((Ht - 1) * stride - Ht + dilation * (kernel_size - 1) + 1) // 2
                pad_w = ((Wt - 1) * stride - Wt + dilation * (kernel_size - 1) + 1) // 2
            elif padding == "valid":
                pad_h = 0
                pad_w = 0
            else:
                raise ValueError(f"Invalid padding: {padding}")

            warp_t_padded = F.pad(warp_tile, [pad_w, pad_w, pad_h, pad_h])
            patches_unfolded = F.unfold(warp_t_padded,
                                        kernel_size,
                                        stride=stride,
                                        dilation=dilation)  # [b, c*ks*ks, Lt]
            Lt = patches_unfolded.shape[-1]
            matching_filters = patches_unfolded.view(
                b, c, kernel_size, kernel_size, Lt).permute(0, 4, 1, 2, 3)

            input_reshaped = c1_tile.view(1, b * c, Ht, Wt)
            weight_reshaped = matching_filters.reshape(b * Lt, c, kernel_size, kernel_size)

            out = F.conv2d(
                input_reshaped,
                weight_reshaped,
                bias=None,
                stride=1,
                padding=(pad_h, pad_w),
                dilation=dilation,
                groups=b,
            )
            match_vol_t = out.view(b, Lt, Ht, Wt)
            match_vol_t = F.softmax(match_vol_t * softmax_scale, dim=1)

            flow_t = correlation_to_flow_tile(match_vol_t, y0, x0, Ht, Wt)
            flow_out[:, :, y0:y1, x0:x1] = flow_t
            # Aggregate features within tile
            if warp_values is None:
                warp_vals = warp_tile
            else:
                warp_vals = warp_values[:, :, y0:y1, x0:x1]
            warp_tile_flat = warp_vals.view(b, c, Ht * Wt)
            fused_t = torch.einsum("blhw,bcl->bchw", match_vol_t, warp_tile_flat)
            fused_out[:, :, y0:y1, x0:x1] = fused_t

    return flow_out, fused_out


def CCL_local_tiled_vec(c1,
                        warp,
                        warp_values: torch.Tensor | None = None,
                        tiles_y: int = 2,
                        tiles_x: int = 2,
                        kernel_size: int = 3,
                        stride: int = 1,
                        dilation: int = 1,
                        padding: str = "same",
                        softmax_scale: float = 10):
    """
    无 Python for 循环的向量化局部(tile) CCL。
    约束：
    - H 可被 tiles_y 整除，W 可被 tiles_x 整除；
    - stride == 1 且 padding == "same"（保证 Lt = tile_h * tile_w，坐标映射简洁）。
    条件不满足请使用 CCL_local_tiled。
    若提供 warp_values，则仅用于融合 values（不参与打分）。
    返回: [B, 2, H, W]
    """
    b, c, h, w = warp.shape
    if (h % tiles_y != 0) or (w % tiles_x != 0):
        raise ValueError("For vectorized tiles, H%tiles_y and W%tiles_x must be 0")
    if stride != 1 or padding != "same":
        raise ValueError("Vectorized tiled CCL requires stride==1 and padding=='same'")

    tile_h = h // tiles_y
    tile_w = w // tiles_x
    bt = b * tiles_y * tiles_x

    # [B, C, Ty, Th, Tx, Tw] -> [Bt, C, Th, Tw]
    c1_tiles = c1.view(b, c, tiles_y, tile_h, tiles_x, tile_w)
    c1_tiles = c1_tiles.permute(0, 2, 4, 1, 3, 5).contiguous().view(
        bt, c, tile_h, tile_w)
    warp_tiles = warp.view(b, c, tiles_y, tile_h, tiles_x, tile_w)
    warp_tiles = warp_tiles.permute(0, 2, 4, 1, 3, 5).contiguous().view(
        bt, c, tile_h, tile_w)

    # 统一 padding（same, stride=1）
    pad_h = (dilation * (kernel_size - 1)) // 2
    pad_w = (dilation * (kernel_size - 1)) // 2

    warp_t_padded = F.pad(warp_tiles, [pad_w, pad_w, pad_h, pad_h])
    patches_unfolded = F.unfold(
        warp_t_padded,
        kernel_size,
        stride=1,
        dilation=dilation,
    )  # [bt, c*ks*ks, Lt]
    Lt = patches_unfolded.shape[-1]
    # 对于 stride=1 & same，Lt == tile_h * tile_w

    matching_filters = patches_unfolded.view(bt, c, kernel_size, kernel_size, Lt)
    matching_filters = matching_filters.permute(0, 4, 1, 2, 3).contiguous()  # [bt, Lt, c, ks, ks]

    # 分组卷积同时计算所有 tiles
    input_reshaped = c1_tiles.view(1, bt * c, tile_h, tile_w)
    weight_reshaped = matching_filters.view(bt * Lt, c, kernel_size, kernel_size)
    out = F.conv2d(
        input_reshaped,
        weight_reshaped,
        bias=None,
        stride=1,
        padding=(pad_h, pad_w),
        dilation=dilation,
        groups=bt,
    )
    match_vol_t = out.view(bt, Lt, tile_h, tile_w)
    match_vol_t = F.softmax(match_vol_t * softmax_scale, dim=1)

    # 将匹配体转换为全局位移（向量化坐标）
    device = match_vol_t.device
    dtype = match_vol_t.dtype
    # 通道索引 -> tile 内坐标
    idx = torch.arange(Lt, device=device, dtype=dtype)
    iy_local = (idx // tile_w).view(1, Lt, 1, 1)  # [1, Lt, 1, 1]
    ix_local = (idx %  tile_w).view(1, Lt, 1, 1)  # [1, Lt, 1, 1]

    # 每个 tile 的原点偏移（按 Bt 展开）：
    ty = torch.arange(tiles_y, device=device, dtype=dtype)
    tx = torch.arange(tiles_x, device=device, dtype=dtype)
    ty_grid, tx_grid = torch.meshgrid(ty, tx, indexing='ij')  # [Ty, Tx]
    y0_per_tile = (ty_grid * tile_h).reshape(1, tiles_y * tiles_x)  # [1, T]
    x0_per_tile = (tx_grid * tile_w).reshape(1, tiles_y * tiles_x)  # [1, T]
    # 扩展到 Bt（为每个 batch 复制）
    y0_bt = y0_per_tile.repeat(b, 1).reshape(bt, 1, 1, 1)
    x0_bt = x0_per_tile.repeat(b, 1).reshape(bt, 1, 1, 1)

    iy = iy_local + y0_bt  # [bt, Lt, 1, 1] 广播到 [bt, Lt, Th, Tw]
    ix = ix_local + x0_bt

    # 当前像素全局坐标网格
    y_base = (torch.arange(tile_h, device=device, dtype=dtype).view(1, 1, tile_h, 1)
              + y0_bt)  # [bt, 1, Th, 1]
    x_base = (torch.arange(tile_w, device=device, dtype=dtype).view(1, 1, 1, tile_w)
              + x0_bt)  # [bt, 1, 1, Tw]

    flow_h_t = torch.sum(match_vol_t * (iy - y_base), dim=1, keepdim=True)
    flow_w_t = torch.sum(match_vol_t * (ix - x_base), dim=1, keepdim=True)
    flow_t = torch.cat([flow_w_t, flow_h_t], dim=1)  # [bt, 2, Th, Tw]

    # 还原到整图
    flow = flow_t.view(b, tiles_y, tiles_x, 2, tile_h, tile_w)
    flow = flow.permute(0, 3, 1, 4, 2, 5).contiguous().view(b, 2, h, w)
    # Aggregate fused features per tile (vectorized)
    if warp_values is None:
        value_tiles = warp_tiles
    else:
        value_tiles = warp_values.view(b, c, tiles_y, tile_h, tiles_x, tile_w)
        value_tiles = value_tiles.permute(0, 2, 4, 1, 3, 5).contiguous().view(
            bt, c, tile_h, tile_w)
    warp_tiles_flat = value_tiles.view(bt, c, tile_h * tile_w)  # [bt, C, Lt]
    fused_t = torch.einsum("blhw,bcl->bchw", match_vol_t, warp_tiles_flat)  # [bt,C,Th,Tw]
    fused = fused_t.view(b, tiles_y, tiles_x, c, tile_h, tile_w)
    fused = fused.permute(0, 3, 1, 4, 2, 5).contiguous().view(b, c, h, w)

    return flow, fused


class CCL_Module(nn.Module):
    """
    CCL as a PyTorch module for easy integration into networks
    """
    def __init__(self, 
                ccl_mode="global", # "global" or "local"
                softmax_scale=10,
                 kernel_size=3,
                 stride=1,
                 dilation=1,
                 padding="same",
                 tiles_y: int = 2,
                 tiles_x: int = 2,
                 tile_h: int | None = None,
                 tile_w: int | None = None,
                 score_dim_ratio: float = 0.25,
                 score_min_dim: int = 32,
                 use_score_projection: bool = False,
                 return_bidir: bool = False,
                 return_fused: bool = False,
                 use_norm: bool = True,
                 device: torch.device | None = 'cuda',
                 ):
        super(CCL_Module, self).__init__()
        self.ccl_mode = ccl_mode
        self.softmax_scale = float(softmax_scale)
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.padding = padding
        self.tiles_y = tiles_y
        self.tiles_x = tiles_x
        # 可选：直接指定 tile 大小（如 8x8），内部自动补齐并向量化
        self.tile_h = tile_h
        self.tile_w = tile_w
        # 降维打分设置
        self.score_dim_ratio = float(score_dim_ratio)
        self.score_min_dim = int(score_min_dim)
        self.use_score_projection = bool(use_score_projection)
        self._proj_inited = False
        self.q_proj: nn.Conv2d | None = None
        self.k_proj: nn.Conv2d | None = None
        self.return_bidir = bool(return_bidir)
        self.return_fused = bool(return_fused)
        
        self.use_norm = bool(use_norm)
        
        if self.use_score_projection:
            D = max(self.score_min_dim, int(round(512 * self.score_dim_ratio)))
            D = min(D, 512)
            pad_k = (self.dilation * (self.kernel_size - 1)) // 2
            self.q_proj = nn.Conv2d(512, D, kernel_size=self.kernel_size,
                                    dilation=self.dilation, padding=pad_k,
                                    bias=False)
            self.k_proj = nn.Conv2d(512, D, kernel_size=self.kernel_size,
                                    dilation=self.dilation, padding=pad_k,
                                    bias=False)
            self.q_proj = self.q_proj.to(device)
            self.k_proj = self.k_proj.to(device)
        
    def forward(self, feature1, feature2):
        """
        Args:
            feature1: [batch_size, channels, height, width] - feature map from image 1
            feature2: [batch_size, channels, height, width] - feature map from image 2
        Returns:
            - if return_bidir==False and return_fused==False:
                flow12: [B,2,H,W]
              else:
                dict with:
                  flow_12, flow_21: [B,2,H,W]
                  fused_1_from_2, fused_2_from_1: [B,C,H,W]
        """
        # TODO：1,缩小通道维度 2,sigmod是局部归一化，全局归一化靠softmax
        # Normalize features (as done in TensorFlow version)
        if self.use_norm:
            norm_feature1 = F.normalize(feature1, p=2, dim=1)
            norm_feature2 = F.normalize(feature2, p=2, dim=1)
        else:
            norm_feature1 = feature1
            norm_feature2 = feature2
        
        # Compute CCL
        if self.ccl_mode == "global":
            if not self.return_bidir and not self.return_fused:
                flow = CCL_global(norm_feature1, norm_feature2, self.kernel_size, 
                                  self.stride, self.dilation, self.padding, 
                                  self.softmax_scale)
                return flow
            else:
                flow12, flow21, fused1_from2, fused2_from1 = CCL_global_attend_bidirectional(
                    norm_feature1, norm_feature2,
                    self.kernel_size, self.stride, self.dilation,
                    self.padding, self.softmax_scale,
                    values_a=feature1, values_b=feature2
                )
                return {
                    "flow_12": flow12,
                    "flow_21": flow21,
                    "fused_1_from_2": fused1_from2,  # 1 attends to 2
                    "fused_2_from_1": fused2_from1,  # 2 attends to 1
                }
        elif self.ccl_mode == "local":
            b, c, h, w = norm_feature1.shape
            can_vec = (h % self.tiles_y == 0) and (w % self.tiles_x == 0) \
                      and (self.stride == 1) and (self.padding == "same")
            if not self.return_bidir and not self.return_fused:
                if can_vec:
                    flow, _ = CCL_local_tiled_vec(
                        norm_feature1, norm_feature2,
                        tiles_y=self.tiles_y, tiles_x=self.tiles_x,
                        kernel_size=self.kernel_size, stride=self.stride,
                        dilation=self.dilation, padding=self.padding,
                        softmax_scale=self.softmax_scale)
                else:
                    # 若提供 tile_h/tile_w，优先使用局部窗口向量化实现
                    if (self.tile_h is not None and self.tile_w is not None
                        and self.stride == 1 and self.padding == "same"):
                        # 可选：降维打分（Q/K 投影）
                        if self.use_score_projection:
                            q = self.q_proj(norm_feature1)
                            kf = self.k_proj(norm_feature2)
                            flow, _ = CCL_local_tiled_vec_pad(
                                norm_feature1, norm_feature2,
                                self.tile_h, self.tile_w,
                                self.kernel_size, self.stride,
                                self.dilation, self.padding,
                                self.softmax_scale,
                                q=q, k=kf)
                        else:
                            flow, _ = CCL_local_tiled_vec_pad(
                                norm_feature1, norm_feature2,
                                self.tile_h, self.tile_w,
                                self.kernel_size, self.stride,
                                self.dilation, self.padding,
                                self.softmax_scale)
                    else:
                        flow, _ = CCL_local_tiled(
                            norm_feature1, norm_feature2,
                            tiles_y=self.tiles_y, tiles_x=self.tiles_x,
                            kernel_size=self.kernel_size, stride=self.stride,
                            dilation=self.dilation, padding=self.padding,
                            softmax_scale=self.softmax_scale)
                return flow
            else:
                if can_vec:
                    flow12, fused1_from2 = CCL_local_tiled_vec(
                        norm_feature1, norm_feature2,
                        warp_values=feature2,
                        tiles_y=self.tiles_y, tiles_x=self.tiles_x,
                        kernel_size=self.kernel_size, stride=self.stride,
                        dilation=self.dilation, padding=self.padding,
                        softmax_scale=self.softmax_scale)
                    flow21, fused2_from1 = CCL_local_tiled_vec(
                        norm_feature2, norm_feature1,
                        warp_values=feature1,
                        tiles_y=self.tiles_y, tiles_x=self.tiles_x,
                        kernel_size=self.kernel_size, stride=self.stride,
                        dilation=self.dilation, padding=self.padding,
                        softmax_scale=self.softmax_scale)
                else:
                    # 若提供 tile_h/tile_w，使用向量化补齐版本
                    if (self.tile_h is not None and self.tile_w is not None
                        and self.stride == 1 and self.padding == "same"):
                        if self.use_score_projection:
                            q12 = self.q_proj(norm_feature1) 
                            k12 = self.k_proj(norm_feature2) 
                            q21 = self.q_proj(norm_feature2) 
                            k21 = self.k_proj(norm_feature1)
                            flow12, fused1_from2 = CCL_local_tiled_vec_pad(
                                norm_feature1, norm_feature2,
                                self.tile_h, self.tile_w,
                                self.kernel_size, self.stride,
                                self.dilation, self.padding,
                                self.softmax_scale,
                                warp_values=feature2,
                                q=q12, k=k12)
                            flow21, fused2_from1 = CCL_local_tiled_vec_pad(
                                norm_feature2, norm_feature1,
                                self.tile_h, self.tile_w,
                                self.kernel_size, self.stride,
                                self.dilation, self.padding,
                                self.softmax_scale,
                                warp_values=feature1,
                                q=q21, k=k21)
                        else:
                            flow12, fused1_from2 = CCL_local_tiled_vec_pad(
                                norm_feature1, norm_feature2,
                                self.tile_h, self.tile_w,
                                self.kernel_size, self.stride,
                                self.dilation, self.padding,
                                self.softmax_scale,
                                warp_values=feature2)
                            flow21, fused2_from1 = CCL_local_tiled_vec_pad(
                                norm_feature2, norm_feature1,
                                self.tile_h, self.tile_w,
                                self.kernel_size, self.stride,
                                self.dilation, self.padding,
                                self.softmax_scale,
                                warp_values=feature1)
                    else:
                        flow12, fused1_from2 = CCL_local_tiled(
                            norm_feature1, norm_feature2,
                            warp_values=feature2,
                            tiles_y=self.tiles_y, tiles_x=self.tiles_x,
                            kernel_size=self.kernel_size, stride=self.stride,
                            dilation=self.dilation, padding=self.padding,
                            softmax_scale=self.softmax_scale)
                        flow21, fused2_from1 = CCL_local_tiled(
                            norm_feature2, norm_feature1,
                            warp_values=feature1,
                            tiles_y=self.tiles_y, tiles_x=self.tiles_x,
                            kernel_size=self.kernel_size, stride=self.stride,
                            dilation=self.dilation, padding=self.padding,
                            softmax_scale=self.softmax_scale)
                return {
                    "flow_12": flow12,
                    "flow_21": flow21,
                    "fused_1_from_2": fused1_from2,
                    "fused_2_from_1": fused2_from1,
                }
        else:
            raise ValueError(f"Invalid ccl_mode: {self.ccl_mode}")
        
    
def _ceil_div(a: int, b: int) -> int:
    """Return ceil(a / b) for positive integers."""
    return (a + b - 1) // b

def CCL_local_tiled_vec_pad(c1,
                            warp,
                            tile_h: int,
                            tile_w: int,
                            kernel_size: int = 3,
                            stride: int = 1,
                            dilation: int = 1,
                            padding: str = "same",
                            softmax_scale: float = 10.0,
                            warp_values: torch.Tensor | None = None,
                            q: torch.Tensor | None = None,
                            k: torch.Tensor | None = None):
    """
    局部 cross-attention（中心窗口，任意 H×W）：
    - 对每个像素 (y,x) 的 src patch（ks×ks），
      仅与以 (y,x) 为中心、大小 tile_h×tile_w 的
      tgt patch 候选做相关性，降低计算量。

    相关性核大小由 kernel_size 确定：
      s_k(y,x) = Σ_{c,i,j} src[c,y+i,x+j] · tgt[c,y+dy_k+i,x+dx_k+j]
    归一化权重：
      p_k(y,x) = softmax_k( softmax_scale · s_k(y,x) )
    位移期望：
      dy(y,x) = Σ_k p_k(y,x) · dy_k
      dx(y,x) = Σ_k p_k(y,x) · dx_k
    融合特征：
      fused[:,y,x] = Σ_k p_k(y,x) · tgt[:,y+dy_k,x+dx_k]
    """
    if stride != 1 or padding != "same":
        raise ValueError("Requires stride==1 and padding=='same'")
    softmax_scale = float(softmax_scale)
    b, c, h, w = c1.shape
    assert warp.shape == c1.shape, "c1/warp shape mismatch"
    rh = int(tile_h // 2)
    rw = int(tile_w // 2)
    K = tile_h * tile_w
    Hn = h + 2 * rh - tile_h + 1
    Wn = w + 2 * rw - tile_w + 1
    if q is not None and k is not None:
        # 降维打分路径：q/k 为 [B,D,H,W]
        D = q.shape[1]
        # 聚合候选: [B,D,K,H,W]
        k_neighbors = F.unfold(
            k, kernel_size=(tile_h, tile_w),
            dilation=1, padding=(rh, rw), stride=1
        ).view(b, D, K, Hn, Wn)[..., :h, :w]
        scores = torch.einsum("bdhw,bdkhw->bkhw", q, k_neighbors)
    else:
        # 原始 patch 向量打分路径
        pad_k = (dilation * (kernel_size - 1)) // 2
        d = c * kernel_size * kernel_size
        c1_v = F.unfold(
            c1, kernel_size=kernel_size, dilation=dilation,
            padding=pad_k, stride=1
        ).view(b, d, h, w)
        warp_v = F.unfold(
            warp, kernel_size=kernel_size, dilation=dilation,
            padding=pad_k, stride=1
        ).view(b, d, h, w)
        warp_v_neighbors = F.unfold(
            warp_v, kernel_size=(tile_h, tile_w),
            dilation=1, padding=(rh, rw), stride=1
        ).view(b, d, K, Hn, Wn)[..., :h, :w]
        scores = torch.einsum("bdhw,bdkhw->bkhw", c1_v, warp_v_neighbors)
    weights = F.softmax(scores * softmax_scale, dim=1)
    device, dtype = weights.device, weights.dtype
    # 位移映射（中心对齐）
    dx_vals = torch.arange(-rw, rw + 1, device=device, dtype=dtype)
    dy_vals = torch.arange(-rh, rh + 1, device=device, dtype=dtype)
    dy_grid, dx_grid = torch.meshgrid(dy_vals, dx_vals, indexing="ij")
    dx_map = dx_grid.reshape(1, K, 1, 1)
    dy_map = dy_grid.reshape(1, K, 1, 1)
    flow_w = (weights * dx_map).sum(dim=1, keepdim=True)
    flow_h = (weights * dy_map).sum(dim=1, keepdim=True)
    flow = torch.cat([flow_w, flow_h], dim=1)  # [B,2,H,W]
    # cross-attn 融合：收集窗口内的原始值并按权重聚合
    value_src = warp if warp_values is None else warp_values
    warp_neighbors = F.unfold(
        value_src, kernel_size=(tile_h, tile_w),
        dilation=1, padding=(rh, rw), stride=1
    ).view(b, c, K, Hn, Wn)[..., :h, :w]
    fused = torch.einsum("bkhw,bckhw->bchw", weights, warp_neighbors)
    return flow, fused

if __name__ == "__main__":
    torch.manual_seed(0)
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # B, C, H, W = 2, 8, 16, 16
    # ks, st, dil = 3, 1, 1
    # c1 = torch.randn(B, C, H, W, device=device)
    # warp = torch.randn(B, C, H, W, device=device)
    
    # c1 = F.normalize(c1, p=2, dim=1)
    # warp = F.normalize(warp, p=2, dim=1)

    # out_vec = CCL_global(c1, warp, kernel_size=ks, stride=st, dilation=dil, padding="same")
    # out_naive = CCL_global_naive(c1, warp, kernel_size=ks, stride=st, dilation=dil, padding="same")

    # diff = (out_vec - out_naive).abs()
    # print(f"shape: {tuple(out_vec.shape)}")
    # print(f"mean|diff|: {diff.mean().item():.6e}")
    # print(f"max |diff|: {diff.max().item():.6e}")
    # assert torch.allclose(out_vec, out_naive, rtol=1e-4, atol=1e-5), "Vectorized CCL_global mismatches naive baseline"
    # print("CCL_global vectorized vs naive: OK")
    
    # out = CCL_global(c1, c1, kernel_size=ks, stride=st, dilation=dil, padding="same")
    # B, _, H, W = c1.shape
    # yy = torch.arange(H, device=out.device).unsqueeze(1).expand(H, W)
    # xx = torch.arange(W, device=out.device).unsqueeze(0).expand(H, W)
    # l = yy * W + xx  # 对应每个 (y,x) 的通道索引

    # # 取 batch=0 的对角响应图
    # diag_map = out[0][l.reshape(-1), yy.reshape(-1), xx.reshape(-1)].view(H, W)
    # print("diag center (未归一化):", diag_map[H//2, W//2].item())          # 约 ks*ks（内点）
    # print("diag center (归一化):", (diag_map/(ks*ks))[H//2, W//2].item())   # 约 1.0

    # # 可选：统计
    # interior = diag_map[1:-1, 1:-1]
    # print("interior mean (未归一化):", interior.float().mean().item())
    # print("interior mean (归一化):", (interior/(ks*ks)).float().mean().item())

    # 运行测试入口
    try:
        from src.model.enhancer.test.ccl_test import run_all_tests
        run_all_tests()
    except Exception as e:
        print("Tests failed:", e)