from torch import nn
from src.model.enhancer.utils.model import Conv
import torch
import torch.nn.functional as F

class Attention(nn.Module):
    """
    Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to 
                           the head dimension.
        use_cpe (bool): Whether to apply CPE to input. Default: False.
        cpe_kernel_size (int): Kernel size for CPE convolution. 
                               Default: 7.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, 
                    and value.
        proj (Conv): Convolutional layer for projecting the attended 
                     values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(
        self, 
        dim, 
        num_heads=8, 
        attn_ratio=0.5, 
        use_cpe=False,
        cpe_kernel_size=7
    ):
        """
        Initialize multi-head attention module.

        Args:
            dim (int): Input dimension.
            num_heads (int): Number of attention heads.
            attn_ratio (float): Attention ratio for key dimension.
            use_cpe (bool): Whether to apply CPE to input.
            cpe_kernel_size (int): Kernel size for CPE convolution.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        self.use_cpe = use_cpe
        
        # CPE for input
        if self.use_cpe:
            self.cpe = CPE(dim, kernel_size=cpe_kernel_size)
        
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        """
        Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        
        # Apply CPE to input before projection
        if self.use_cpe:
            x = self.cpe(x)
        
        qkv = self.qkv(x)
        q, k, v = qkv.view(
            B, self.num_heads, self.key_dim * 2 + self.head_dim, N
        ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)

        # Use Flash Attention 2 via scaled_dot_product_attention
        # Reshape: [B, heads, dim, N] -> [B, heads, N, dim]
        q_sdpa = q.transpose(2, 3)  # [B, heads, N, key_dim]
        k_sdpa = k.transpose(2, 3)  # [B, heads, N, key_dim]
        v_sdpa = v.transpose(2, 3)  # [B, heads, N, head_dim]
        
        # PyTorch's SDPA automatically uses Flash Attention 2 when available
        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale
        )  # [B, heads, N, head_dim]
        
        # Reshape back and add positional encoding
        x = out_sdpa.transpose(2, 3).reshape(B, C, H, W) + self.pe(
            v.reshape(B, C, H, W)
        )
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """
    PSABlock class implementing a Position-Sensitive Attention block.

    This class encapsulates the functionality for applying multi-head 
    attention and feed-forward neural network layers with optional 
    shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying 
                attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, 
        ...                     shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(
        self, 
        c, 
        attn_ratio=0.5, 
        num_heads=4, 
        shortcut=True,
        use_cpe=False,
        cpe_kernel_size=7
    ) -> None:
        """
        Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
            use_cpe (bool): Whether to apply CPE to input.
            cpe_kernel_size (int): Kernel size for CPE convolution.
        """
        super().__init__()

        self.attn = Attention(
            c, 
            attn_ratio=attn_ratio, 
            num_heads=num_heads,
            use_cpe=use_cpe,
            cpe_kernel_size=cpe_kernel_size
        )
        self.ffn = nn.Sequential(
            Conv(c, c * 2, 1), 
            Conv(c * 2, c, 1, act=False)
        )
        self.add = shortcut

    def forward(self, x):
        """
        Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x

class CPE(nn.Module):
    """
    Conditional Position Encoding using depthwise convolution.
    
    CPE dynamically generates position encoding through depthwise 
    separable convolution: CPE(x) = x + DWConv(x)
    
    Args:
        dim (int): Channel dimension
        kernel_size (int): Kernel size for depthwise convolution
    """
    def __init__(self, dim, kernel_size=7):
        super().__init__()
        # 使用深度可分离卷积捕捉局部空间相对位置关系
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size, 1, kernel_size // 2, groups=dim
        )

    def forward(self, x):
        """
        Apply conditional position encoding.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)
            
        Returns:
            torch.Tensor: Output with position encoding added
        """
        return x + self.dwconv(x)


class CrossAttention(nn.Module):
    """
    Cross-attention module where queries come from `x_q` 
    and keys/values come from `x_kv`.

    Args:
        dim_q (int): Channel dimension of the query tensor.
        dim_kv (int): Channel dimension of the key/value tensor.
        num_heads (int): Number of attention heads.
        attn_ratio (float): Ratio to determine key dimension from head dim.
        use_attn_pos_enc (bool): Whether to use attention-based position 
                                 encoding. Default: False.
        attn_pos_enc_mode (str): Mode for attention position encoding:
            - 'weighted': Use weighted position center (lightweight)
            - 'entropy': Add attention entropy/concentration  
            - 'conv': Direct convolution to compress Nk dimension
            Default: 'weighted'.
        use_cpe_qk (bool): Whether to apply CPE to query and key inputs.
                           Default: False.
        cpe_kernel_size (int): Kernel size for CPE convolution. 
                               Default: 7.
            
    Note:
        - 'weighted' mode: +17.4K params, +5.6% FLOPs (推荐)
        - 'entropy' mode: +18.4K params, +6.0% FLOPs
        - 'conv' mode: +121.6K params, +20.8% FLOPs (参数量大)
    """

    def __init__(
        self, 
        dim_q, 
        dim_kv, 
        num_heads=8, 
        attn_ratio=0.5,
        use_attn_pos_enc=False,
        attn_pos_enc_mode='weighted',
        use_cpe_qk=False,
        cpe_kernel_size=7,
        use_match_mask=False,
        mask_mode='min',
        mask_scale=4.0,
        use_sigmoid=True
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_q // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        self.use_attn_pos_enc = use_attn_pos_enc
        self.attn_pos_enc_mode = attn_pos_enc_mode
        self.use_cpe_qk = use_cpe_qk
        
        # Match mask parameters
        self.use_match_mask = use_match_mask
        if use_match_mask:
            self.mask_mode = mask_mode
            self.mask_scale = mask_scale
            self.use_sigmoid = use_sigmoid
            self.last_attn_mask = None

        nh_kd = self.key_dim * num_heads
        nh_hd = self.head_dim * num_heads

        # CPE for query and key inputs
        if self.use_cpe_qk:
            self.cpe_q = CPE(dim_q, kernel_size=cpe_kernel_size)
            self.cpe_k = CPE(dim_kv, kernel_size=cpe_kernel_size)

        # q from query, k/v from context
        self.q_proj = Conv(dim_q, nh_kd, 1, act=False)
        self.kv_proj = Conv(dim_kv, nh_kd + nh_hd, 1, act=False)

        self.proj = Conv(dim_q, dim_q, 1, act=False)
        
        # Dilated depthwise positional encoding to enlarge receptive field
        self.pe = nn.Sequential(
            Conv(dim_q, dim_q, 3, 1, g=dim_q, d=2, act=False),
            Conv(dim_q, dim_q, 3, 1, g=dim_q, d=3, act=False),
        )
        
        # Attention-based position encoding (optional)
        if self.use_attn_pos_enc:
            if self.attn_pos_enc_mode == 'weighted' or self.attn_pos_enc_mode == 'entropy':
                # 创建位置网格 (归一化到 [-1, 1])，固定支持 Hk=19, Wk=25
                Hk, Wk = 19, 25
                grid_y = torch.arange(Hk, dtype=torch.float32)
                grid_x = torch.arange(Wk, dtype=torch.float32)
                grid_y = (grid_y / max(Hk - 1, 1)) * 2 - 1  # [-1, 1]
                grid_x = (grid_x / max(Wk - 1, 1)) * 2 - 1  # [-1, 1]
                grid_y = grid_y.view(1, 1, 1, 1, Hk, 1)
                grid_x = grid_x.view(1, 1, 1, 1, 1, Wk)
                
                # 注册为buffer，不需要梯度，会随模型移动设备
                self.register_buffer('grid_y', grid_y)
                self.register_buffer('grid_x', grid_x)
            
            if attn_pos_enc_mode == 'weighted':
                # 方案1a: 加权位置中心
                attn_enc_in_ch = num_heads * 2  # center_y, center_x
                self.attn_encoder = nn.Sequential(
                    Conv(attn_enc_in_ch, dim_q // 4, 1, act=True),
                    Conv(dim_q // 4, dim_q, 1, act=False)
                )
            elif attn_pos_enc_mode == 'entropy':
                # 方案1b: 加权位置 + 熵
                attn_enc_in_ch = num_heads * 3  # center_y, center_x, entropy
                self.attn_encoder = nn.Sequential(
                    Conv(attn_enc_in_ch, dim_q // 4, 1, act=True),
                    Conv(dim_q // 4, dim_q, 1, act=False)
                )
            elif attn_pos_enc_mode == 'conv':
                # 方案2: 直接卷积压缩 Nk 维度
                # 注意：Nk 在运行时确定，这里先不初始化
                # 将在 forward 中动态创建或使用 Linear
                # 475 = Hk * Wk
                self.attn_compress = nn.Linear(475, self.head_dim)  # 占位
            else:
                raise ValueError(
                    f"Invalid attn_pos_enc_mode: {attn_pos_enc_mode}. "
                    f"Choose from: 'weighted', 'entropy', 'conv'"
                )

    def forward(self, x_q, x_kv):
        """
        Forward pass of cross-attention.

        Args:
            x_q (torch.Tensor): Query tensor of shape [B, Cq, Hq, Wq].
            x_kv (torch.Tensor): Key/Value tensor of shape [B, Ck, Hk, Wk].

        Returns:
            (torch.Tensor): Output tensor of shape [B, Cq, Hq, Wq].
        """
        B, Cq, Hq, Wq = x_q.shape
        B2, _, Hk, Wk = x_kv.shape
        assert B == B2

        Nq = Hq * Wq
        Nk = Hk * Wk

        # Apply CPE to query and key inputs before projection
        if self.use_cpe_qk:
            x_q = self.cpe_q(x_q)
            x_kv = self.cpe_k(x_kv)

        q = self.q_proj(x_q).view(B, self.num_heads, self.key_dim, Nq)
        kv = self.kv_proj(x_kv).view(
            B, self.num_heads, self.key_dim + self.head_dim, Nk
        )
        k, v = kv.split([self.key_dim, self.head_dim], dim=2)

        # Use Flash Attention 2 via scaled_dot_product_attention
        # Reshape: [B, heads, dim, N] -> [B, heads, N, dim]
        q_sdpa = q.transpose(2, 3)  # [B, heads, Nq, key_dim]
        k_sdpa = k.transpose(2, 3)  # [B, heads, Nk, key_dim]
        v_sdpa = v.transpose(2, 3)  # [B, heads, Nk, head_dim]
        
        # PyTorch's SDPA automatically uses Flash Attention 2 when available
        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale
        )  # [B, heads, Nq, head_dim]
        
        # For match mask and attention position encoding, compute attn weights
        # Note: This adds overhead, but these features require explicit attn
        if self.use_match_mask or self.use_attn_pos_enc:
            attn = (q.transpose(-2, -1) @ k) * self.scale  # [B, heads, Nq, Nk]
            attn = attn.softmax(dim=-1)
        # For match mask and attention position encoding, compute attn weights
        # Note: This adds overhead, but these features require explicit attn
        if self.use_match_mask or self.use_attn_pos_enc:
            attn = (q.transpose(-2, -1) @ k) * self.scale  # [B, heads, Nq, Nk]
            attn = attn.softmax(dim=-1)
        
        # Generate attention-based match mask
        if self.use_match_mask:
            self.last_attn_mask = self._compute_attn_mask(attn, Hq, Wq)
        
        # Main path: attention-weighted value aggregation
        # Reshape back: [B, heads, Nq, head_dim] -> [B, Cq, Hq, Wq]
        out = out_sdpa.transpose(2, 3).reshape(B, Cq, Hq, Wq)
        
        # Optional: Attention-based position encoding
        if self.use_attn_pos_enc:
            attn_pos_feat = self._encode_attention_position(
                attn, Hq, Wq, Hk, Wk
            )  # [B, Cq, Hq, Wq]
            out = out + attn_pos_feat
        
        out = self.proj(out + self.pe(out))
        return out
    
    def _encode_attention_position(self, attn, Hq, Wq, Hk, Wk):
        """
        编码注意力分布为位置特征
        
        Args:
            attn: [B, heads, Nq, Nk] 注意力权重
            Hq, Wq: Query feature map的高和宽
            Hk, Wk: Key/Value feature map的高和宽
        
        Returns:
            attn_feat: [B, Cq, Hq, Wq] 注意力位置特征
        """
        B, heads = attn.shape[:2]
        Nq, Nk = Hq * Wq, Hk * Wk
        device = attn.device
        
        if self.attn_pos_enc_mode == 'conv':
            # attn: [B, heads, Nq, Nk]
            # 对每个head的每个query，压缩Nk维度
            attn_reshaped = attn.view(B * heads, Nq, Nk)
            
            # 压缩: [B*heads, Nq, Nk] -> [B*heads, Nq, head_dim]
            attn_compressed = self.attn_compress(attn_reshaped)
            
            # Reshape回spatial维度
            # [B*heads, Nq, head_dim] -> [B, heads*head_dim, Hq, Wq]
            attn_feat = attn_compressed.view(
                B, heads, Hq, Wq, self.head_dim
            ).permute(0, 1, 4, 2, 3).reshape(B, heads * self.head_dim, Hq, Wq)
            # [B, Cq, Hq, Wq] (因为 heads * head_dim = Cq)
            
            return attn_feat
        
        # 方案1: 加权位置编码
        # Reshape attention to 2D: [B, heads, Hq, Wq, Hk, Wk]
        attn_2d = attn.view(B, heads, Hq, Wq, Hk, Wk)
        

        grid_y = self.grid_y
        grid_x = self.grid_x
        
        # 计算加权位置中心 (相对位置的期望)
        center_y = (attn_2d * grid_y).sum(dim=(-2, -1))  # [B, heads, Hq, Wq]
        center_x = (attn_2d * grid_x).sum(dim=(-2, -1))  # [B, heads, Hq, Wq]
        
        if self.attn_pos_enc_mode == 'weighted':
            # 只使用加权位置中心
            pos_features = torch.stack([center_y, center_x], dim=2)
            # [B, heads, 2, Hq, Wq] -> [B, heads*2, Hq, Wq]
            pos_features = pos_features.view(B, heads * 2, Hq, Wq)
        
        elif self.attn_pos_enc_mode == 'entropy':
            # 添加注意力集中度（熵）
            # 熵越小，注意力越集中
            attn_entropy = -(
                attn_2d * torch.clamp(attn_2d, min=1e-8).log()
            ).sum(dim=(-2, -1))
            # 归一化到 [0, 1]
            max_entropy = torch.log(
                torch.tensor(Hk * Wk, dtype=attn.dtype, device=device)
            )
            attn_entropy = attn_entropy / max_entropy
            
            pos_features = torch.stack(
                [center_y, center_x, attn_entropy], dim=2
            )
            # [B, heads, 3, Hq, Wq] -> [B, heads*3, Hq, Wq]
            pos_features = pos_features.view(B, heads * 3, Hq, Wq)
        
        # 通过轻量级编码器转换为特征
        attn_feat = self.attn_encoder(pos_features)  # [B, Cq, Hq, Wq]
        
        return attn_feat
    
    def _compute_attn_mask(self, attn, Hq, Wq):
        """
        计算基于熵的attention mask用于稠密匹配任务。
        
        熵越小表示注意力越集中，匹配越确定，mask值越大。
        
        Args:
            attn: [B, heads, Nq, Nk] 注意力权重（softmax后）
            Hq, Wq: Query feature map的高和宽
        
        Returns:
            mask: [B, 1, Hq, Wq] 匹配置信度mask，范围(0,1)
            
        参考:
            - RoMa (CVPR 2024): 密集特征匹配中的置信度预测
            - LoFTR系列: 基于注意力的匹配置信度
        """
        B, heads, Nq, Nk = attn.shape
        
        # 1. 计算每个head的熵
        # H = -sum(p * log(p))，熵越大表示分布越均匀（不确定）
        entropy_per_head = -(
            attn * torch.clamp(attn, min=1e-8).log()
        ).sum(dim=-1)  # [B, heads, Nq]
        
        # 2. 归一化熵到[0, 1]
        max_entropy = torch.log(
            torch.tensor(Nk, dtype=attn.dtype, device=attn.device)
        )
        entropy_norm = entropy_per_head / max_entropy  # [B, heads, Nq]
        
        # 3. 聚合多头：取最小熵（最确定的head）
        if self.mask_mode == 'min':
            entropy = entropy_norm.min(dim=1)[0]  # [B, Nq]
        elif self.mask_mode == 'mean':
            entropy = entropy_norm.mean(dim=1)  # [B, Nq]
        else:
            raise ValueError(
                f"Unknown mask_mode: {self.mask_mode}. "
                f"Choose from: 'min', 'mean'"
            )
        
        # 4. 转换为置信度：熵小 -> 置信度高
        confidence = 1.0 - entropy  # [B, Nq], 范围[0, 1]
        
        # 5. 可选的sigmoid增强对比度
        if self.use_sigmoid:
            # 以0.5为中心点，增强高低置信度区域的对比
            mask = torch.sigmoid(
                self.mask_scale * (confidence - 0.5)
            )  # [B, Nq], 范围(0, 1)
        else:
            mask = confidence  # [B, Nq], 范围[0, 1]
        
        return mask.view(B, 1, Hq, Wq)


class SymmetricMutualAttention(nn.Module):
    """
    对称互注意力: Q=K 共享投影,一次计算双向attention
    
    相比标准cross-attention:
    - 参数量: 节省 25% (2C² -> 1.5C²)  
    - 计算量: 节省 40% (只算一次 QK^T 和 softmax)
    
    适用场景:
    - 双view特征对称交互
    - 分辨率相同的特征图
    - 特征来自相同或相似的特征空间
    
    参考:
    - LoFTR: self-attention in feature matching
    - Sinkhorn: symmetric cost matrix
    
    数学原理:
    对于对称的双向交互场景,可以令 Q = K:
      attn_ab = softmax(Q_a @ Q_b^T / sqrt(d))  # [B,heads,Na,Nb]
      attn_ba = attn_ab.transpose(-2,-1)        # [B,heads,Nb,Na]
    关键性质: Q_a @ Q_b^T 是对称的,只需计算一次
    
    Args:
        dim (int): 输入通道数
        num_heads (int): 注意力头数
        attn_ratio (float): 注意力key维度比例
        use_attn_pos_enc (bool): 是否使用attention位置编码
        attn_pos_enc_mode (str): attention位置编码模式
        use_cpe_qk (bool): 是否对输入使用CPE
        cpe_kernel_size (int): CPE卷积核大小
        use_match_mask (bool): 是否生成匹配mask
        mask_mode (str): mask聚合模式
        mask_scale (float): sigmoid缩放因子
        use_sigmoid (bool): 是否使用sigmoid
    """
    
    def __init__(
        self, 
        dim, 
        num_heads=8, 
        attn_ratio=0.5,
        use_attn_pos_enc=False,
        attn_pos_enc_mode='weighted',
        use_cpe_qk=False,
        cpe_kernel_size=7,
        use_match_mask=False,
        mask_mode='min',
        mask_scale=4.0,
        use_sigmoid=True
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        self.use_attn_pos_enc = use_attn_pos_enc
        self.attn_pos_enc_mode = attn_pos_enc_mode
        self.use_cpe_qk = use_cpe_qk
        
        # Match mask parameters
        self.use_match_mask = use_match_mask
        if use_match_mask:
            self.mask_mode = mask_mode
            self.mask_scale = mask_scale
            self.use_sigmoid = use_sigmoid
            self.last_attn_mask = None
        
        nh_kd = self.key_dim * num_heads
        nh_hd = self.head_dim * num_heads
        
        # CPE for inputs (optional)
        if self.use_cpe_qk:
            self.cpe_a = CPE(dim, kernel_size=cpe_kernel_size)
            self.cpe_b = CPE(dim, kernel_size=cpe_kernel_size)
        
        # 关键优化: Q和K共享投影
        self.qk_proj = Conv(dim, nh_kd, 1, act=False)    #Tddo： layernorm or GroupNorm Now is BatchNorm
        self.v_proj = Conv(dim, nh_hd, 1, act=False)
        
        # 输出投影 (分别为两个view)
        self.proj_a = Conv(dim, dim, 1, act=False)
        self.proj_b = Conv(dim, dim, 1, act=False)
        
        # Dilated depthwise positional encoding
        self.pe_a = nn.Sequential(
            Conv(dim, dim, 3, 1, g=dim, d=2, act=False),
            Conv(dim, dim, 3, 1, g=dim, d=3, act=False),
        )
        self.pe_b = nn.Sequential(
            Conv(dim, dim, 3, 1, g=dim, d=2, act=False),
            Conv(dim, dim, 3, 1, g=dim, d=3, act=False),
        )
        
        # Attention-based position encoding (optional)
        if self.use_attn_pos_enc:
            self._init_attn_pos_enc()
    
    def _init_attn_pos_enc(self):
        """初始化attention position encoding"""
        dim = self.num_heads * self.head_dim
        
        if (self.attn_pos_enc_mode == 'weighted' or 
            self.attn_pos_enc_mode == 'entropy'):
            # 固定支持 Hk=19, Wk=25
            Hk, Wk = 19, 25
            grid_y = torch.arange(Hk, dtype=torch.float32)
            grid_x = torch.arange(Wk, dtype=torch.float32)
            grid_y = (grid_y / max(Hk - 1, 1)) * 2 - 1
            grid_x = (grid_x / max(Wk - 1, 1)) * 2 - 1
            grid_y = grid_y.view(1, 1, 1, 1, Hk, 1)
            grid_x = grid_x.view(1, 1, 1, 1, 1, Wk)
            
            self.register_buffer('grid_y', grid_y)
            self.register_buffer('grid_x', grid_x)
        
        if self.attn_pos_enc_mode == 'weighted':
            attn_enc_in_ch = self.num_heads * 2
            self.attn_encoder_a = nn.Sequential(
                Conv(attn_enc_in_ch, dim // 4, 1, act=True),
                Conv(dim // 4, dim, 1, act=False)
            )
            self.attn_encoder_b = nn.Sequential(
                Conv(attn_enc_in_ch, dim // 4, 1, act=True),
                Conv(dim // 4, dim, 1, act=False)
            )
        elif self.attn_pos_enc_mode == 'entropy':
            attn_enc_in_ch = self.num_heads * 3
            self.attn_encoder_a = nn.Sequential(
                Conv(attn_enc_in_ch, dim // 4, 1, act=True),
                Conv(dim // 4, dim, 1, act=False)
            )
            self.attn_encoder_b = nn.Sequential(
                Conv(attn_enc_in_ch, dim // 4, 1, act=True),
                Conv(dim // 4, dim, 1, act=False)
            )
    
    def forward(self, x_a, x_b):
        """
        前向传播
        
        Args:
            x_a: [B, C, Ha, Wa] 第一个view的特征
            x_b: [B, C, Hb, Wb] 第二个view的特征
        
        Returns:
            out_a: [B, C, Ha, Wa] 融合后的第一个view特征
            out_b: [B, C, Hb, Wb] 融合后的第二个view特征
        """
        B, C, Ha, Wa = x_a.shape
        _, _, Hb, Wb = x_b.shape
        Na, Nb = Ha * Wa, Hb * Wb
        
        # Apply CPE (optional)
        if self.use_cpe_qk:
            x_a = self.cpe_a(x_a)
            x_b = self.cpe_b(x_b)
        
        # Q=K 共享投影
        q_a = self.qk_proj(x_a).view(
            B, self.num_heads, self.key_dim, Na
        )
        q_b = self.qk_proj(x_b).view(
            B, self.num_heads, self.key_dim, Nb
        )
        
        # V 投影
        v_a = self.v_proj(x_a).view(
            B, self.num_heads, self.head_dim, Na
        )
        v_b = self.v_proj(x_b).view(
            B, self.num_heads, self.head_dim, Nb
        )
        
        # 核心: 只计算一次 attention map
        # [B,heads,key_dim,Na] -> [B,heads,Na,key_dim]
        q_a_t = q_a.transpose(-2, -1)
        # [B,heads,Na,key_dim] @ [B,heads,key_dim,Nb]
        attn_ab = (q_a_t @ q_b) * self.scale  # [B,heads,Na,Nb]
        attn_ab = attn_ab.softmax(dim=-1)
        
        # 转置复用
        attn_ba = attn_ab.transpose(-2, -1)  # [B,heads,Nb,Na]
        
        # Match mask
        if self.use_match_mask:
            mask_a = self._compute_attn_mask(attn_ab, Ha, Wa)
            mask_b = self._compute_attn_mask(attn_ba, Hb, Wb)
            self.last_attn_mask = (mask_a, mask_b)
        
        # 计算输出
        # [B,heads,Na,Nb] @ [B,heads,Nb,head_dim]
        v_b_t = v_b.transpose(-2, -1)
        out_a = attn_ab @ v_b_t  # [B,heads,Na,head_dim]
        
        # [B,heads,Nb,Na] @ [B,heads,Na,head_dim]
        v_a_t = v_a.transpose(-2, -1)
        out_b = attn_ba @ v_a_t  # [B,heads,Nb,head_dim]
        
        # Reshape: [B,heads,N,head_dim] -> [B,C,H,W]
        out_a = out_a.transpose(-2, -1).reshape(B, C, Ha, Wa)
        out_b = out_b.transpose(-2, -1).reshape(B, C, Hb, Wb)
        
        # Attention position encoding (optional)
        if self.use_attn_pos_enc:
            attn_feat_a = self._encode_attention_position(
                attn_ab, Ha, Wa, Hb, Wb, self.attn_encoder_a
            )
            attn_feat_b = self._encode_attention_position(
                attn_ba, Hb, Wb, Ha, Wa, self.attn_encoder_b
            )
            out_a = out_a + attn_feat_a
            out_b = out_b + attn_feat_b
        
        # Output projection + PE
        out_a = self.proj_a(out_a + self.pe_a(out_a))
        out_b = self.proj_b(out_b + self.pe_b(out_b))
        
        return out_a, out_b
    
    def _compute_attn_mask(self, attn, Hq, Wq):
        """
        计算匹配置信度mask
        
        Args:
            attn: [B, heads, Nq, Nk] 注意力权重
            Hq, Wq: Query特征图的高和宽
        
        Returns:
            mask: [B, 1, Hq, Wq] 匹配置信度mask
        """
        B, heads, Nq, Nk = attn.shape
        
        # 计算熵
        entropy_per_head = -(
            attn * torch.clamp(attn, min=1e-8).log()
        ).sum(dim=-1)
        
        # 归一化
        max_entropy = torch.log(
            torch.tensor(Nk, dtype=attn.dtype, device=attn.device)
        )
        entropy_norm = entropy_per_head / max_entropy
        
        # 聚合多头
        if self.mask_mode == 'min':
            entropy = entropy_norm.min(dim=1)[0]
        elif self.mask_mode == 'mean':
            entropy = entropy_norm.mean(dim=1)
        else:
            raise ValueError(f"Unknown mask_mode: {self.mask_mode}")
        
        # 转换为置信度
        confidence = 1.0 - entropy
        
        # 可选的sigmoid增强对比度
        if self.use_sigmoid:
            mask = torch.sigmoid(
                self.mask_scale * (confidence - 0.5)
            )
        else:
            mask = confidence
        
        return mask.view(B, 1, Hq, Wq)
    
    def _encode_attention_position(
        self, attn, Hq, Wq, Hk, Wk, encoder
    ):
        """
        编码注意力位置特征
        
        Args:
            attn: [B, heads, Nq, Nk] 注意力权重
            Hq, Wq: Query特征图的高和宽
            Hk, Wk: Key特征图的高和宽
            encoder: 位置编码器
        
        Returns:
            pos_feat: [B, C, Hq, Wq] 位置特征
        """
        B, heads = attn.shape[:2]
        
        attn_2d = attn.view(B, heads, Hq, Wq, Hk, Wk)
        
        center_y = (attn_2d * self.grid_y).sum(dim=(-2, -1))
        center_x = (attn_2d * self.grid_x).sum(dim=(-2, -1))
        
        if self.attn_pos_enc_mode == 'weighted':
            pos_features = torch.stack(
                [center_y, center_x], dim=2
            ).view(B, heads * 2, Hq, Wq)
        elif self.attn_pos_enc_mode == 'entropy':
            device = attn.device
            attn_entropy = -(
                attn_2d * torch.clamp(attn_2d, min=1e-8).log()
            ).sum(dim=(-2, -1))
            max_entropy = torch.log(
                torch.tensor(
                    Hk * Wk, dtype=attn.dtype, device=device
                )
            )
            attn_entropy = attn_entropy / max_entropy
            pos_features = torch.stack(
                [center_y, center_x, attn_entropy], dim=2
            ).view(B, heads * 3, Hq, Wq)
        
        return encoder(pos_features)


class CrossPSABlock(nn.Module):
    """
    Position-Sensitive cross-attention block.

    Applies cross-attention with context followed by a feed-forward network,
    with optional residuals.
    
    Args:
        c_q: Query channels
        c_kv: Key/Value channels
        attn_ratio: Attention key dimension ratio
        num_heads: Number of attention heads
        shortcut: Whether to use residual connections
        use_attn_pos_enc: Whether to use attention-based position encoding
        attn_pos_enc_mode: Mode for attention position encoding
        use_cpe_qk: Whether to apply CPE to query and key inputs
        cpe_kernel_size: Kernel size for CPE convolution
        use_match_mask: Whether to generate match mask
        mask_mode: Mode for mask aggregation ('min' or 'mean')
        mask_scale: Sigmoid scale for mask
        use_sigmoid: Whether to use sigmoid for mask
    """

    def __init__(
        self, 
        c_q, 
        c_kv, 
        attn_ratio=0.5, 
        num_heads=4, 
        shortcut=True,
        use_attn_pos_enc=False,
        attn_pos_enc_mode='conv',
        use_cpe_qk=False,
        cpe_kernel_size=7,
        use_match_mask=False,
        mask_mode='min',
        mask_scale=4.0,
        use_sigmoid=True
    ) -> None:
        super().__init__()
        self.attn = CrossAttention(
            c_q, c_kv, 
            num_heads=num_heads, 
            attn_ratio=attn_ratio,
            use_attn_pos_enc=use_attn_pos_enc,
            attn_pos_enc_mode=attn_pos_enc_mode,
            use_cpe_qk=use_cpe_qk,
            cpe_kernel_size=cpe_kernel_size,
            use_match_mask=use_match_mask,
            mask_mode=mask_mode,
            mask_scale=mask_scale,
            use_sigmoid=use_sigmoid
        )
        self.use_match_mask = use_match_mask
        self.ffn = nn.Sequential(
            Conv(c_q, c_q * 2, 1), 
            Conv(c_q * 2, c_q, 1, act=False)
        )
        self.add = shortcut

    def forward(self, x, context):
        x_out = self.attn(x, context)
        x = x + x_out if self.add else x_out
        
        # 在残差连接后应用mask，真正抑制无匹配区域的特征
        # 使用detach()避免梯度通过mask反向传播，防止attention学习"作弊"
        # mask作为门控信号，attention权重已通过主路径参与梯度传播
        if self.use_match_mask:
            mask = self.attn.last_attn_mask
            x = x * mask.detach()
        
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """
    C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """
        Initialize C2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        """
        Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2CrossPSA(nn.Module):
    """
    Cross-attention variant of C2PSA, where the attention blocks attend to 
    an external context.

    Args:
        c1 (int): Input channels of the main stream.
        c2 (int): Output channels (must equal c1 to match the original 
                  design).
        ctx_channels (int): Channel dimension of the context tensor passed 
                            to cross-attention.
        n (int): Number of CrossPSABlock modules.
        e (float): Expansion ratio.
        use_cpe_qk (bool): Whether to apply CPE to query and key inputs.
        cpe_kernel_size (int): Kernel size for CPE convolution.
    """

    def __init__(
        self, 
        c1, 
        c2, 
        ctx_channels, 
        n=1, 
        e=0.5,
        use_cpe_qk=False,
        cpe_kernel_size=7
    ):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.ModuleList([
            CrossPSABlock(
                self.c, 
                ctx_channels, 
                attn_ratio=0.5, 
                num_heads=self.c // 64,
                use_cpe_qk=use_cpe_qk,
                cpe_kernel_size=cpe_kernel_size
            )
            for _ in range(n)
        ])

    def forward(self, x, context):
        """
        Forward pass with external context.

        Args:
            x (torch.Tensor): Main input tensor of shape [B, C, H, W].
            context (torch.Tensor): Context tensor of shape [B, C_ctx, Hc, Wc].
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        for blk in self.m:
            b = blk(b, context)
        return self.cv2(torch.cat((a, b), 1))


class MutualCrossPSABlock(nn.Module):
    """
    对称互注意力块,封装SymmetricMutualAttention + FFN
    
    对称互注意力使用Q=K共享投影,一次计算双向attention,
    相比标准cross-attention节省参数和计算量。
    
    Args:
        c (int): 通道数
        attn_ratio (float): 注意力key维度比例
        num_heads (int): 注意力头数
        shortcut (bool): 是否使用残差连接
        use_attn_pos_enc (bool): 是否使用attention位置编码
        attn_pos_enc_mode (str): attention位置编码模式
        use_cpe_qk (bool): 是否对输入使用CPE
        cpe_kernel_size (int): CPE卷积核大小
        use_match_mask (bool): 是否生成匹配mask
        mask_mode (str): mask聚合模式
        mask_scale (float): sigmoid缩放因子
        use_sigmoid (bool): 是否使用sigmoid
    """
    
    def __init__(
        self, 
        c, 
        attn_ratio=0.5, 
        num_heads=4, 
        shortcut=True,
        use_attn_pos_enc=False,
        attn_pos_enc_mode='weighted',
        use_cpe_qk=False,
        cpe_kernel_size=7,
        use_match_mask=False,
        mask_mode='min',
        mask_scale=4.0,
        use_sigmoid=True
    ):
        super().__init__()
        self.attn = SymmetricMutualAttention(
            c, 
            num_heads=num_heads, 
            attn_ratio=attn_ratio,
            use_attn_pos_enc=use_attn_pos_enc,
            attn_pos_enc_mode=attn_pos_enc_mode,
            use_cpe_qk=use_cpe_qk,
            cpe_kernel_size=cpe_kernel_size,
            use_match_mask=use_match_mask,
            mask_mode=mask_mode,
            mask_scale=mask_scale,
            use_sigmoid=use_sigmoid
        )
        self.use_match_mask = use_match_mask
        
        # 分别的FFN
        self.ffn_a = nn.Sequential(
            Conv(c, c * 2, 1), 
            Conv(c * 2, c, 1, act=False)
        )
        self.ffn_b = nn.Sequential(
            Conv(c, c * 2, 1), 
            Conv(c * 2, c, 1, act=False)
        )
        self.add = shortcut
    
    def forward(self, x_a, x_b):
        """
        前向传播
        
        Args:
            x_a: [B, C, Ha, Wa] 第一个view的特征
            x_b: [B, C, Hb, Wb] 第二个view的特征
        
        Returns:
            out_a: [B, C, Ha, Wa] 处理后的第一个view特征
            out_b: [B, C, Hb, Wb] 处理后的第二个view特征
        """
        out_a, out_b = self.attn(x_a, x_b)
        
        x_a = x_a + out_a if self.add else out_a
        x_b = x_b + out_b if self.add else out_b
        
        # Match mask: 在残差连接后应用
        if self.use_match_mask:
            mask_a, mask_b = self.attn.last_attn_mask
            x_a = x_a * mask_a.detach()
            x_b = x_b * mask_b.detach()
        
        x_a = x_a + self.ffn_a(x_a) if self.add else self.ffn_a(x_a)
        x_b = x_b + self.ffn_b(x_b) if self.add else self.ffn_b(x_b)
        
        return x_a, x_b
