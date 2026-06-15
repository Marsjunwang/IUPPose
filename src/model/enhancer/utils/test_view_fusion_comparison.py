"""比较 Conv3DViewFusion 和 EfficientConv3DViewFusion 的 FLOPs 和 latency"""
from re import T
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# 直接导入模型类
import importlib.util
spec = importlib.util.spec_from_file_location(
    "model_utils", 
    "/ws/src/model/enhancer/utils/model.py"
)
model_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_utils)

Conv3DViewFusion = model_utils.Conv3DViewFusion
EfficientConv3DViewFusion = model_utils.EfficientConv3DViewFusion
Conv3DViewFusion_v2 = model_utils.Conv3DViewFusion_v2

def test_model_performance(model, x, model_name, device):
    """测试单个模型的性能"""
    model = model.to(device)
    model.eval()
    
    # 基础功能测试
    with torch.no_grad():
        fused, alpha = model(x)
    print(f"\n=== {model_name} 基础功能测试 ===")
    print(f"Input: {x.shape}")
    print(f"Fused: {fused.shape}, Alpha: {alpha.shape if alpha is not None else None}")
    if alpha is not None:
        if len(alpha.shape) == 5:
            alpha_sum = alpha.sum(dim=2).mean() if alpha.shape[1] == 1 else alpha.sum(dim=1).mean()
        else:
            alpha_sum = alpha.sum(dim=1).mean()
        print(f"Alpha sum: {alpha_sum:.4f} ~1.0 OK")
    
    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() 
                          if p.requires_grad)
    print(f"\n=== {model_name} 参数量 ===")
    print(f"Total params: {total_params/1e6:.3f}M")
    print(f"Trainable params: {trainable_params/1e6:.3f}M")
    
    # FLOPs 计算
    print(f"\n=== {model_name} FLOPs 计算 ===")
    flops_value = None
    try:
        from thop import profile, clever_format
        with torch.no_grad():
            flops, params = profile(model, inputs=(x,), verbose=False)
        flops_g, params_m = clever_format([flops, params], "%.3f")
        print(f"FLOPs: {flops_g} ({flops/1e9:.3f}G)")
        print(f"Params: {params_m}")
        flops_value = flops
    except ImportError:
        print("thop not installed, skipping FLOPs calculation")
        print("Install with: pip install thop")
        try:
            from fvcore.nn import FlopCountMode, flop_count
            with torch.no_grad():
                flops_dict = flop_count(
                    model, (x,), mode=FlopCountMode.FLOP
                )
                total_flops = sum(flops_dict.values())
            print(f"FLOPs: {total_flops/1e9:.3f}G (fvcore)")
            flops_value = total_flops
        except ImportError:
            print("fvcore not installed either")
    
    # Latency 测试
    print(f"\n=== {model_name} Latency 测试 ===")
    num_warmup = 10
    num_runs = 100
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(x)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    # 测试
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms
    
    mean_time = sum(times) / len(times)
    std_time = (sum((t - mean_time) ** 2 for t in times) / len(times)) ** 0.5
    min_time = min(times)
    max_time = max(times)
    
    print(f"Warmup: {num_warmup} runs")
    print(f"Test runs: {num_runs}")
    print(f"Mean latency: {mean_time:.3f} ms")
    print(f"Std latency: {std_time:.3f} ms")
    print(f"Min latency: {min_time:.3f} ms")
    print(f"Max latency: {max_time:.3f} ms")
    print(f"Throughput: {1000/mean_time:.2f} FPS")
    
    return {
        'params': total_params,
        'flops': flops_value,
        'mean_latency': mean_time,
        'std_latency': std_time,
        'min_latency': min_time,
        'max_latency': max_time,
        'throughput': 1000/mean_time
    }


def main():
    """主测试函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80)
    print(f"Device: {device}")
    print("=" * 80)
    
    # 测试配置
    B, C, V, H, W = 2, 512, 2, 19, 25
    print(f"\n测试配置: B={B}, C={C}, V={V}, H={H}, W={W}")
    print("=" * 80)
    
    # 测试 Conv3DViewFusion
    # 注意：Conv3DViewFusion 输入格式是 [B, V, C, H, W]
    print("\n" + "=" * 80)
    print("测试 Conv3DViewFusion")
    print("=" * 80)
    x_conv3d = torch.randn(B, V, C, H, W).to(device)
    model_conv3d = Conv3DViewFusion(channels=C, num_views=V)
    results_conv3d = test_model_performance(
        model_conv3d, x_conv3d, "Conv3DViewFusion", device
    )
    
    # 测试 EfficientConv3DViewFusion
    # 注意：EfficientConv3DViewFusion 输入格式是 [B, C, V, H, W]
    print("\n" + "=" * 80)
    print("测试 EfficientConv3DViewFusion")
    print("=" * 80)
    x_efficient = torch.randn(B, C, V, H, W).to(device)
    model_efficient = EfficientConv3DViewFusion(
        channels=C, 
        num_views=V,
        cross_view_strength='strong',
        use_intra_att=True,
        view_branch=True,
        view_fused=True,
        block_type='enhanced_bottleneck',  # enhanced_bottleneck or robust_geometric_block
        num_blocks = 3, 
        bottleneck_ratio = 4, 
    )
    results_efficient = test_model_performance(
        model_efficient, x_efficient, "EfficientConv3DViewFusion", device
    )
    
    # 性能对比
    print("\n" + "=" * 80)
    print("性能对比总结")
    print("=" * 80)
    
    if results_conv3d['flops'] is not None and results_efficient['flops'] is not None:
        flops_ratio = results_efficient['flops'] / results_conv3d['flops']
        print(f"\nFLOPs 对比:")
        print(f"  Conv3DViewFusion:        {results_conv3d['flops']/1e9:.3f}G")
        print(f"  EfficientConv3DViewFusion: {results_efficient['flops']/1e9:.3f}G")
        print(f"  比例: {flops_ratio:.3f}x ({'更少' if flops_ratio < 1 else '更多'})")
    
    params_ratio = results_efficient['params'] / results_conv3d['params']
    print(f"\n参数量对比:")
    print(f"  Conv3DViewFusion:        {results_conv3d['params']/1e6:.3f}M")
    print(f"  EfficientConv3DViewFusion: {results_efficient['params']/1e6:.3f}M")
    print(f"  比例: {params_ratio:.3f}x ({'更少' if params_ratio < 1 else '更多'})")
    
    latency_ratio = results_efficient['mean_latency'] / results_conv3d['mean_latency']
    print(f"\n延迟对比:")
    print(f"  Conv3DViewFusion:        {results_conv3d['mean_latency']:.3f} ms")
    print(f"  EfficientConv3DViewFusion: {results_efficient['mean_latency']:.3f} ms")
    print(f"  比例: {latency_ratio:.3f}x ({'更快' if latency_ratio < 1 else '更慢'})")
    
    throughput_ratio = results_efficient['throughput'] / results_conv3d['throughput']
    print(f"\n吞吐量对比:")
    print(f"  Conv3DViewFusion:        {results_conv3d['throughput']:.2f} FPS")
    print(f"  EfficientConv3DViewFusion: {results_efficient['throughput']:.2f} FPS")
    print(f"  比例: {throughput_ratio:.3f}x ({'更高' if throughput_ratio > 1 else '更低'})")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

