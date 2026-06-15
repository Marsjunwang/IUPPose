"""
Benchmark PoseNet inference speed on MegaDepth-1500.
Supports FP16/BF16 mixed precision for faster inference.
Includes detailed profiling for performance optimization.
"""
import os
import sys
import json
import time
from pathlib import Path
from copy import deepcopy
from contextlib import nullcontext
from collections import defaultdict, OrderedDict

# Add project root to Python path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from omegaconf import DictConfig
from tqdm import tqdm
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt

from jaxtyping import install_import_hook

# Set MEGADEPTH_DIR environment variable if not set
if "MEGADEPTH_DIR" not in os.environ:
    if os.path.exists("/ws/datasets/megadepth_test_1500"):
        os.environ["MEGADEPTH_DIR"] = "/ws/datasets"
    else:
        os.environ["MEGADEPTH_DIR"] = "/mnt/data/jun.wang03/megadepth"

# Ensure typed modules are importable with beartype/jaxtyping
with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.model.enhancer import get_enhancer

from pose_tools.eval_posenet_lib import (
    _build_megadepth1500_loader,
    _build_scannet1500_loader,
    pose_err_components_deg,
)


class ModuleTimer:
    """跟踪模型各模块的耗时"""
    def __init__(self, device):
        self.device = device
        self.timings = defaultdict(list)
        self.hooks = []
        self.current_step = {}
        
    def register_module(self, module, name):
        """为模块注册 forward hook"""
        if module is None:
            return
        
        def pre_hook(mod, inp):
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            self.current_step[name] = time.perf_counter()
        
        def post_hook(mod, inp, out):
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            if name in self.current_step:
                elapsed = (
                    time.perf_counter() - self.current_step[name]
                ) * 1000
                self.timings[name].append(elapsed)
                del self.current_step[name]
        
        h1 = module.register_forward_pre_hook(pre_hook)
        h2 = module.register_forward_hook(post_hook)
        self.hooks.extend([h1, h2])
    
    def clear(self):
        """清除所有 hooks"""
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
    
    def get_summary(self, total_time_ms):
        """获取耗时统计摘要"""
        summary = {}
        for name, times in self.timings.items():
            if len(times) == 0:
                continue
            times_arr = np.array(times)
            mean_time = times_arr.mean()
            summary[f"module_{name}_ms"] = float(mean_time)
            summary[f"module_{name}_std_ms"] = float(times_arr.std())
            if total_time_ms > 0:
                summary[f"module_{name}_pct"] = float(
                    mean_time / total_time_ms * 100
                )
        return summary


def plot_module_timings(summary, output_dir):
    """
    绘制模块耗时分布图
    
    Args:
        summary: 包含模块耗时信息的字典
        output_dir: 输出目录
    """
    module_keys = [k for k in summary.keys() if k.startswith('module_') 
                   and k.endswith('_ms') and not k.endswith('_std_ms')]
    
    if not module_keys:
        return
    
    # 提取模块名称和耗时
    module_data = []
    for key in module_keys:
        name = key.replace('module_', '').replace('_ms', '')
        ms = summary[key]
        pct = summary.get(f"module_{name}_pct", 0.0)
        module_data.append((name, ms, pct))
    
    # 按耗时排序
    module_data.sort(key=lambda x: x[1], reverse=True)
    
    # 只显示前 15 个最耗时的模块
    if len(module_data) > 15:
        module_data = module_data[:15]
    
    names = [x[0] for x in module_data]
    times = [x[1] for x in module_data]
    pcts = [x[2] for x in module_data]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 绘制耗时条形图（毫秒）
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(names)))
    bars1 = ax1.barh(range(len(names)), times, color=colors)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_xlabel('Time (ms)', fontsize=11)
    ax1.set_title('Module Timing (Absolute)', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # 在条形上添加数值标签
    for i, (bar, time_val) in enumerate(zip(bars1, times)):
        ax1.text(time_val, i, f' {time_val:.2f}ms', 
                va='center', fontsize=8)
    
    # 绘制百分比条形图
    bars2 = ax2.barh(range(len(names)), pcts, color=colors)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel('Percentage (%)', fontsize=11)
    ax2.set_title('Module Timing (Relative %)', fontsize=12, 
                  fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # 在条形上添加百分比标签
    for i, (bar, pct_val) in enumerate(zip(bars2, pcts)):
        ax2.text(pct_val, i, f' {pct_val:.1f}%', 
                va='center', fontsize=8)
    
    plt.tight_layout()
    
    # 保存图表
    out_path = Path(output_dir) / "module_timings.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"模块耗时可视化已保存到: {out_path}")


def benchmark_inference_speed(
    enhancer: nn.Module,
    device: torch.device,
    output_dir: Path | str,
    *,
    num_workers: int = 4,
    batch_size: int = 1,
    img_resize: tuple[int, int] = (608, 800),
    use_amp: bool = False,
    amp_dtype: str = "float16",
    warmup_iters: int = 10,
    benchmark_iters: int = 100,
) -> dict:
    """
    Benchmark PoseNet inference speed and accuracy.
    
    Args:
        enhancer: initialized model
        device: device to run on
        output_dir: directory to save results
        num_workers: DataLoader workers
        batch_size: batch size (usually 1 for pose estimation)
        img_resize: resize input images to (H, W)
        use_amp: use automatic mixed precision
        amp_dtype: "float16" or "bfloat16"
        warmup_iters: number of warmup iterations
        benchmark_iters: number of iterations for speed benchmark
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    loader = _build_megadepth1500_loader(
        batch_size=batch_size, num_workers=num_workers
    )
    
    enhancer_module = (
        enhancer.module if hasattr(enhancer, "module") else enhancer
    )
    was_training = enhancer_module.training
    enhancer_module.eval()
    enhancer_module.to(device)
    
    # Convert to FP16/BF16 if requested
    if use_amp:
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        target_dtype = dtype_map.get(amp_dtype, torch.float16)
        print(f"Converting model to {amp_dtype}")
        enhancer_module = enhancer_module.to(dtype=target_dtype)
    
    # Prepare AMP context
    amp_context = (
        autocast(device_type=device.type, dtype=target_dtype)
        if use_amp else nullcontext()
    )
    
    print(f"Dataset size: {len(loader.dataset)} pairs")
    print(f"Warmup iterations: {warmup_iters}")
    print(f"Benchmark iterations: {benchmark_iters}")
    
    # === Warmup ===
    print("\n[1/2] Warming up...")
    with torch.inference_mode(), amp_context:
        for idx, d in enumerate(tqdm(loader, desc="Warmup", total=warmup_iters)):
            if idx >= warmup_iters:
                break
            
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            T_1to0 = d["T_1to0"].to(device)
            
            if use_amp:
                img0 = img0.to(dtype=target_dtype)
                img1 = img1.to(dtype=target_dtype)
            
            # Adjust K for scaling (before resize)
            if "scale0" in d and "scale1" in d:
                s0 = d["scale0"].to(device)
                s1 = d["scale1"].to(device)
                sx0, sy0 = (1.0 / s0[:, 0]), (1.0 / s0[:, 1])
                sx1, sy1 = (1.0 / s1[:, 0]), (1.0 / s1[:, 1])
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * sx0
                K0[:, 1, 1] = K0[:, 1, 1] * sy0
                K0[:, 0, 2] = K0[:, 0, 2] * sx0
                K0[:, 1, 2] = K0[:, 1, 2] * sy0
                K1[:, 0, 0] = K1[:, 0, 0] * sx1
                K1[:, 1, 1] = K1[:, 1, 1] * sy1
                K1[:, 0, 2] = K1[:, 0, 2] * sx1
                K1[:, 1, 2] = K1[:, 1, 2] * sy1
            
            # Resize if needed
            if img_resize is not None:
                import torch.nn.functional as F
                _, _, h0_old, w0_old = img0.shape
                _, _, h1_old, w1_old = img1.shape
                
                img0 = F.interpolate(img0, size=img_resize, mode="bilinear", align_corners=False)
                img1 = F.interpolate(img1, size=img_resize, mode="bilinear", align_corners=False)
                
                # Adjust intrinsics for resize
                s0x, s0y = (w0_old / float(img_resize[1])), (h0_old / float(img_resize[0]))
                s1x, s1y = (w1_old / float(img_resize[1])), (h1_old / float(img_resize[0]))
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * (1.0 / s0x)
                K0[:, 1, 1] = K0[:, 1, 1] * (1.0 / s0y)
                K0[:, 0, 2] = K0[:, 0, 2] * (1.0 / s0x)
                K0[:, 1, 2] = K0[:, 1, 2] * (1.0 / s0y)
                K1[:, 0, 0] = K1[:, 0, 0] * (1.0 / s1x)
                K1[:, 1, 1] = K1[:, 1, 1] * (1.0 / s1y)
                K1[:, 0, 2] = K1[:, 0, 2] * (1.0 / s1x)
                K1[:, 1, 2] = K1[:, 1, 2] * (1.0 / s1y)
            
            # Pad to same size (following eval_posenet_lib.py)
            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)
            
            # Stack images
            images = torch.stack([img0, img1], dim=1)  # [B, V, C, H, W]
            
            # Normalize intrinsics
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] = K0[:, 0, 0] / float(Wt)
            K0[:, 1, 1] = K0[:, 1, 1] / float(Ht)
            K0[:, 0, 2] = K0[:, 0, 2] / float(Wt)
            K0[:, 1, 2] = K0[:, 1, 2] / float(Ht)
            K1[:, 0, 0] = K1[:, 0, 0] / float(Wt)
            K1[:, 1, 1] = K1[:, 1, 1] / float(Ht)
            K1[:, 0, 2] = K1[:, 0, 2] / float(Wt)
            K1[:, 1, 2] = K1[:, 1, 2] / float(Ht)
            
            intrinsics = torch.stack([K0, K1], dim=1)  # [B, V, 3, 3]
            B, V, C, H, W = images.shape
            near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
            far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
            
            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1,
                "gt_pose_1to0": T_1to0,
            }
            
            # Apply batch shim if available
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()(
                    {"context": context})["context"]
            
            # Forward
            _ = enhancer_module(context, ())
    
    # Synchronize for accurate timing
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    # === Benchmark Speed ===
    print("\n[2/2] Benchmarking speed...")
    elapsed_times = []
    module_times = {'encoder': [], 'feat_attn': [], 'decoder': []}
    
    # Simple hooks to track module timing
    def make_hook(name, times_dict):
        def hook(module, input, output):
            if device.type == "cuda":
                torch.cuda.synchronize()
            if not hasattr(module, '_t_start'):
                module._t_start = time.perf_counter()
            else:
                elapsed = time.perf_counter() - module._t_start
                times_dict[name].append(elapsed * 1000)
                module._t_start = time.perf_counter()
        return hook
    
    hooks = []
    if hasattr(enhancer_module, 'pose_enhancer'):
        pe = enhancer_module.pose_enhancer
        if hasattr(pe, 'pose_encoder'):
            hooks.append(pe.pose_encoder.register_forward_hook(
                make_hook('encoder', module_times)))
        if hasattr(pe, 'feat_attn'):
            hooks.append(pe.feat_attn.register_forward_hook(
                make_hook('feat_attn', module_times)))
        if hasattr(pe, 'pose_decoder'):
            hooks.append(pe.pose_decoder.register_forward_hook(
                make_hook('decoder', module_times)))
    
    with torch.inference_mode(), amp_context:
        for idx, d in enumerate(
            tqdm(loader, desc="Benchmark", total=benchmark_iters)
        ):
            if idx >= benchmark_iters:
                break
            
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d.get("T_0to1", None)
            T_1to0 = d.get("T_1to0", None)
            if T_0to1 is not None:
                T_0to1 = T_0to1.to(device)
            if T_1to0 is not None:
                T_1to0 = T_1to0.to(device)
            
            if use_amp:
                img0 = img0.to(dtype=target_dtype)
                img1 = img1.to(dtype=target_dtype)
            
            # Adjust K for scaling
            if "scale0" in d and "scale1" in d:
                s0 = d["scale0"].to(device)
                s1 = d["scale1"].to(device)
                sx0, sy0 = (1.0 / s0[:, 0]), (1.0 / s0[:, 1])
                sx1, sy1 = (1.0 / s1[:, 0]), (1.0 / s1[:, 1])
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * sx0
                K0[:, 1, 1] = K0[:, 1, 1] * sy0
                K0[:, 0, 2] = K0[:, 0, 2] * sx0
                K0[:, 1, 2] = K0[:, 1, 2] * sy0
                K1[:, 0, 0] = K1[:, 0, 0] * sx1
                K1[:, 1, 1] = K1[:, 1, 1] * sy1
                K1[:, 0, 2] = K1[:, 0, 2] * sx1
                K1[:, 1, 2] = K1[:, 1, 2] * sy1
            
            # Resize if needed
            if img_resize is not None:
                import torch.nn.functional as F
                _, _, h0_old, w0_old = img0.shape
                _, _, h1_old, w1_old = img1.shape
                img0 = F.interpolate(img0, size=img_resize, mode="bilinear", align_corners=False)
                img1 = F.interpolate(img1, size=img_resize, mode="bilinear", align_corners=False)
                
                s0x, s0y = (w0_old / float(img_resize[1])), (h0_old / float(img_resize[0]))
                s1x, s1y = (w1_old / float(img_resize[1])), (h1_old / float(img_resize[0]))
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * (1.0 / s0x)
                K0[:, 1, 1] = K0[:, 1, 1] * (1.0 / s0y)
                K0[:, 0, 2] = K0[:, 0, 2] * (1.0 / s0x)
                K0[:, 1, 2] = K0[:, 1, 2] * (1.0 / s0y)
                K1[:, 0, 0] = K1[:, 0, 0] * (1.0 / s1x)
                K1[:, 1, 1] = K1[:, 1, 1] * (1.0 / s1y)
                K1[:, 0, 2] = K1[:, 0, 2] * (1.0 / s1x)
                K1[:, 1, 2] = K1[:, 1, 2] * (1.0 / s1y)
            
            # Pad to same size
            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)
            
            images = torch.stack([img0, img1], dim=1)
            
            # Normalize intrinsics
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] = K0[:, 0, 0] / float(Wt)
            K0[:, 1, 1] = K0[:, 1, 1] / float(Ht)
            K0[:, 0, 2] = K0[:, 0, 2] / float(Wt)
            K0[:, 1, 2] = K0[:, 1, 2] / float(Ht)
            K1[:, 0, 0] = K1[:, 0, 0] / float(Wt)
            K1[:, 1, 1] = K1[:, 1, 1] / float(Ht)
            K1[:, 0, 2] = K1[:, 0, 2] / float(Wt)
            K1[:, 1, 2] = K1[:, 1, 2] / float(Ht)
            intrinsics = torch.stack([K0, K1], dim=1)
            
            B, V, C, H, W = images.shape
            near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
            far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
            
            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
            }
            if T_0to1 is not None:
                context["gt_pose_0to1"] = T_0to1
            if T_1to0 is not None:
                context["gt_pose_1to0"] = T_1to0
            
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()(
                    {"context": context})["context"]
            
            # Time the forward pass
            if device.type == "cuda":
                torch.cuda.synchronize()
            
            t0 = time.perf_counter()
            _ = enhancer_module(context, ())
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            
            t1 = time.perf_counter()
            elapsed_times.append(t1 - t0)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # === Compute Statistics ===
    import numpy as np
    elapsed_times = np.array(elapsed_times)
    mean_time = elapsed_times.mean()
    std_time = elapsed_times.std()
    median_time = np.median(elapsed_times)
    p95_time = np.percentile(elapsed_times, 95)
    fps = 1.0 / mean_time
    
    summary = {
        "mean_time_ms": float(mean_time * 1000),
        "std_time_ms": float(std_time * 1000),
        "median_time_ms": float(median_time * 1000),
        "p95_time_ms": float(p95_time * 1000),
        "fps": float(fps),
        "num_iterations": len(elapsed_times),
        "use_amp": use_amp,
        "amp_dtype": amp_dtype if use_amp else "float32",
        "img_resize": img_resize,
        "batch_size": batch_size,
    }
    
    # Add module timing breakdown
    for name, times in module_times.items():
        if len(times) > 0:
            times_arr = np.array(times)
            summary[f"module_{name}_ms"] = float(times_arr.mean())
            summary[f"module_{name}_pct"] = float(
                times_arr.mean() / (mean_time * 1000) * 100
            )
    
    # === Full Accuracy Evaluation (optional) ===
    print("\n[3/3] Evaluating accuracy on full dataset...")
    t_err_list = []
    R_err_list = []
    err_max_list = []
    
    with torch.inference_mode(), amp_context:
        for d in tqdm(loader, desc="Accuracy evaluation"):
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            
            if use_amp:
                img0 = img0.to(dtype=target_dtype)
                img1 = img1.to(dtype=target_dtype)
            
            # Adjust K for scaling
            if "scale0" in d and "scale1" in d:
                s0 = d["scale0"].to(device)
                s1 = d["scale1"].to(device)
                sx0, sy0 = (1.0 / s0[:, 0]), (1.0 / s0[:, 1])
                sx1, sy1 = (1.0 / s1[:, 0]), (1.0 / s1[:, 1])
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] = K0[:, 0, 0] * sx0
                K0[:, 1, 1] = K0[:, 1, 1] * sy0
                K0[:, 0, 2] = K0[:, 0, 2] * sx0
                K0[:, 1, 2] = K0[:, 1, 2] * sy0
                K1[:, 0, 0] = K1[:, 0, 0] * sx1
                K1[:, 1, 1] = K1[:, 1, 1] * sy1
                K1[:, 0, 2] = K1[:, 0, 2] * sx1
                K1[:, 1, 2] = K1[:, 1, 2] * sy1
            
            # Resize if needed
            if img_resize is not None:
                import torch.nn.functional as F
                h_new, w_new = img_resize
                img0 = F.interpolate(img0, size=img_resize, mode="bilinear", align_corners=False)
                img1 = F.interpolate(img1, size=img_resize, mode="bilinear", align_corners=False)
                
                _, _, h0, w0 = d["image0"].shape
                _, _, h1, w1 = d["image1"].shape
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, :] *= (w_new / w0)
                K0[:, 1, :] *= (h_new / h0)
                K1[:, 0, :] *= (w_new / w1)
                K1[:, 1, :] *= (h_new / h1)
            
            # Prepare context
            images = torch.stack([img0, img1], dim=1)
            intrinsics = torch.stack([K0, K1], dim=1)
            B, V, C, H, W = images.shape
            near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
            far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
            
            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1,
            }
            
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()(
                    {"context": context})["context"]
            
            ctx, _ = enhancer_module(context, ())
            eo = ctx.get("_enhancer_outputs", {}) if isinstance(ctx, dict) else {}
            pred_T_0to1 = eo.get("pred_pose_0to1", None)
            
            if pred_T_0to1 is None:
                continue
            
            # Compute errors
            t_err_deg, R_err_deg = pose_err_components_deg(
                pred_T_0to1.float(), T_0to1.float()
            )
            
            t_err_list.append(t_err_deg.item())
            R_err_list.append(R_err_deg.item())
            err_max_list.append(max(t_err_deg.item(), R_err_deg.item()))
    
    # Compute pose AUC and mAcc
    from pose_tools.eval_posenet_lib import error_auc
    import numpy as np
    
    summary["pose_auc"] = error_auc(err_max_list) if err_max_list else {}
    
    # Compute mAcc
    if err_max_list:
        e = np.array(err_max_list)
        macc = {}
        for thr in (5, 10, 20):
            macc[f"mAcc@{thr}"] = float((e <= thr).sum() / len(e))
        summary["macc"] = macc
    else:
        summary["macc"] = {}
    summary["mean_t_err"] = float(np.mean(t_err_list))
    summary["mean_R_err"] = float(np.mean(R_err_list))
    summary["median_t_err"] = float(np.median(t_err_list))
    summary["median_R_err"] = float(np.median(R_err_list))
    
    # Restore training state
    if was_training:
        enhancer_module.train()
    
    return summary


@hydra.main(
    version_base=None, config_path="../config", config_name="main_enhanced"
)
def main(cfg_dict: DictConfig):
    """Benchmark inference speed with optional FP16/BF16."""
    out_root = Path("outputs") / (
        cfg_dict.get("output_dir") or "posenet_benchmark"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    
    # Build typed cfg
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Build enhancer (force pose mode, same as eval_posenet.py)
    enh_cfg = deepcopy(cfg.model.enhancer)
    if hasattr(enh_cfg, "enhance_type"):
        enh_cfg.enhance_type = "pose"
    enhancer, _ = get_enhancer(enh_cfg)
    print(f"Enhancer type: {getattr(enh_cfg, 'enhance_type', 'N/A')}")
    
    # Load checkpoint
    ckpt_path = cfg.checkpointing.load
    if ckpt_path is not None and os.path.exists(ckpt_path):
        print(f"Loading checkpoint from: {ckpt_path}")
        obj = torch.load(ckpt_path, map_location="cpu")
        
        # Handle different checkpoint formats
        if isinstance(obj, dict):
            # Try state_dict first (training checkpoint)
            if "state_dict" in obj:
                sd = obj["state_dict"]
                print(f"  Loaded training checkpoint (epoch/step info available)")
            else:
                sd = obj
                print(f"  Loaded raw state dict")
        else:
            sd = obj
            print(f"  Loaded raw weights")
        
        # Remove module. prefix if present (DDP checkpoint)
        if any(k.startswith("module.") for k in sd.keys()):
            sd = {k[len("module."):]: v for k, v in sd.items()}
            print(f"  Removed 'module.' prefix from keys")
        
        # Try to load with strict=True (same as eval_posenet.py)
        try:
            enhancer.load_state_dict(sd, strict=True)
            print(f"  ✓ Checkpoint loaded successfully")
        except Exception as e:
            print(f"  ✗ Failed to load checkpoint strictly: {e}")
            print(f"  Trying with strict=False...")
            try:
                missing_keys, unexpected_keys = enhancer.load_state_dict(
                    sd, strict=False
                )
                if missing_keys:
                    print(f"  ⚠ Missing keys: {len(missing_keys)}")
                    if len(missing_keys) <= 10:
                        for k in missing_keys:
                            print(f"    - {k}")
                if unexpected_keys:
                    print(f"  ⚠ Unexpected keys: {len(unexpected_keys)}")
                    if len(unexpected_keys) <= 10:
                        for k in unexpected_keys:
                            print(f"    - {k}")
                print(f"  ⚠ Loaded with mismatches - results may be incorrect!")
            except Exception as e2:
                print(f"  ✗ Failed completely: {e2}")
                print(f"  Using random weights...")
    else:
        if ckpt_path is None:
            print("⚠ No checkpoint specified, using random weights")
        else:
            print(f"⚠ Checkpoint not found: {ckpt_path}")
            print("  Using random weights...")
    
    enhancer.to(device).eval()
    
    # Parse benchmark settings from config
    use_amp = cfg_dict.get("benchmark", {}).get("use_amp", False)
    amp_dtype = cfg_dict.get("benchmark", {}).get("amp_dtype", "float16")
    warmup_iters = cfg_dict.get("benchmark", {}).get("warmup_iters", 10)
    benchmark_iters = cfg_dict.get("benchmark", {}).get(
        "benchmark_iters", 100
    )
    eval_dataset = cfg_dict.get("benchmark", {}).get(
        "eval_dataset", "megadepth"
    )
    img_resize_cfg = cfg_dict.get("benchmark", {}).get("img_resize", None)
    if img_resize_cfg is not None and isinstance(img_resize_cfg, list):
        img_resize = tuple(img_resize_cfg)
    elif eval_dataset == "scannet":
        img_resize = (480, 640)  # ScanNet default
    else:
        img_resize = (608, 800)  # MegaDepth default
    
    # Setup AMP context (use autocast instead of converting model)
    amp_dtype_torch = None
    amp_context = nullcontext()
    if use_amp:
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        amp_dtype_torch = dtype_map.get(amp_dtype, torch.float16)
        amp_context = autocast(device_type=device.type, dtype=amp_dtype_torch)
        print(f"\n✓ Using autocast with {amp_dtype}")
    
    print("=" * 60)
    print("PoseNet Inference Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Dataset: {eval_dataset}")
    print(f"Image Resize: {img_resize}")
    print(f"Mixed Precision: {use_amp} ({amp_dtype if use_amp else 'FP32'})")
    print(f"Checkpoint: {ckpt_path}")
    print("=" * 60)
    
    # Run benchmark - use the same evaluation function for consistency
    from pose_tools.eval_posenet_lib import (
        evaluate_posenet_on_megadepth1500,
        evaluate_posenet_on_scannet1500,
    )
    
    print("\n" + "=" * 60)
    print("Running accuracy evaluation (using eval_posenet_lib)")
    if use_amp:
        print(f"Note: Accuracy evaluation with {amp_dtype} (autocast)")
    print("=" * 60)
    
    # First, run full accuracy evaluation using the proven correct method
    # Pass autocast context for mixed precision
    if eval_dataset == "scannet":
        accuracy_summary = evaluate_posenet_on_scannet1500(
            enhancer=enhancer,
            device=device,
            output_dir=out_root,
            num_workers=4,
            batch_size=1,
            img_resize=img_resize,
            autocast_context=amp_context,
        )
    else:
        accuracy_summary = evaluate_posenet_on_megadepth1500(
            enhancer=enhancer,
            device=device,
            output_dir=out_root,
            num_workers=4,
            batch_size=1,
            img_resize=img_resize,
            autocast_context=amp_context,
        )
    
    # Then run speed benchmark separately (reusing the loader)
    print("\n" + "=" * 60)
    print("Running speed benchmark")
    print("=" * 60)
    
    if eval_dataset == "scannet":
        loader = _build_scannet1500_loader(batch_size=1, num_workers=4)
    else:
        loader = _build_megadepth1500_loader(batch_size=1, num_workers=4)
    enhancer_module = (
        enhancer.module if hasattr(enhancer, "module") else enhancer
    )
    enhancer_module.eval()
    
    # Speed benchmark with timing
    elapsed_times = []
    
    print(f"Warmup iterations: {warmup_iters}")
    print(f"Benchmark iterations: {benchmark_iters}")
    
    # Warmup
    print("\n[1/2] Warming up...")
    with torch.inference_mode(), amp_context:
        for idx, d in enumerate(tqdm(loader, desc="Warmup", total=warmup_iters)):
            if idx >= warmup_iters:
                break
            
            # Prepare inputs (same as eval_posenet_lib)
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            T_1to0 = d["T_1to0"].to(device)
            
            if "scale0" in d and "scale1" in d:
                s0 = d["scale0"].to(device)
                s1 = d["scale1"].to(device)
                sx0, sy0 = (1.0 / s0[:, 0]), (1.0 / s0[:, 1])
                sx1, sy1 = (1.0 / s1[:, 0]), (1.0 / s1[:, 1])
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] *= sx0
                K0[:, 1, 1] *= sy0
                K0[:, 0, 2] *= sx0
                K0[:, 1, 2] *= sy0
                K1[:, 0, 0] *= sx1
                K1[:, 1, 1] *= sy1
                K1[:, 0, 2] *= sx1
                K1[:, 1, 2] *= sy1
            
            _, _, h0_old, w0_old = img0.shape
            _, _, h1_old, w1_old = img1.shape
            img0 = F.interpolate(img0, size=(608, 800), mode="bilinear", align_corners=False)
            img1 = F.interpolate(img1, size=(608, 800), mode="bilinear", align_corners=False)
            
            s0x, s0y = (w0_old / 800.0), (h0_old / 608.0)
            s1x, s1y = (w1_old / 800.0), (h1_old / 608.0)
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] *= (1.0 / s0x)
            K0[:, 1, 1] *= (1.0 / s0y)
            K0[:, 0, 2] *= (1.0 / s0x)
            K0[:, 1, 2] *= (1.0 / s0y)
            K1[:, 0, 0] *= (1.0 / s1x)
            K1[:, 1, 1] *= (1.0 / s1y)
            K1[:, 0, 2] *= (1.0 / s1x)
            K1[:, 1, 2] *= (1.0 / s1y)
            
            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)
            
            images = torch.stack([img0, img1], dim=1)
            
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] /= float(Wt)
            K0[:, 1, 1] /= float(Ht)
            K0[:, 0, 2] /= float(Wt)
            K0[:, 1, 2] /= float(Ht)
            K1[:, 0, 0] /= float(Wt)
            K1[:, 1, 1] /= float(Ht)
            K1[:, 0, 2] /= float(Wt)
            K1[:, 1, 2] /= float(Ht)
            intrinsics = torch.stack([K0, K1], dim=1)
            
            B, V, C, H, W = images.shape
            near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
            far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
            
            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1,
                "gt_pose_1to0": T_1to0,
            }
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()({"context": context})["context"]
            
            _ = enhancer_module(context, ())
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    # Speed benchmark with detailed module timing
    print("\n[2/2] Benchmarking speed with module profiling...")
    loader = _build_megadepth1500_loader(batch_size=1, num_workers=4)
    
    # 注册所有关键模块的性能监控
    timer = ModuleTimer(device)
    if hasattr(enhancer_module, 'pose_enhancer'):
        pe = enhancer_module.pose_enhancer
        
        # 核心模块
        if hasattr(pe, 'pose_encoder'):
            timer.register_module(pe.pose_encoder, 'encoder')
        
        # 特征处理模块
        if hasattr(pe, 'feat_fusion') and pe.feat_fusion is not None:
            timer.register_module(pe.feat_fusion, 'feat_fusion')
        
        if hasattr(pe, 'feat_attn') and pe.feat_attn is not None:
            timer.register_module(pe.feat_attn, 'feat_attn')
        
        # 旋转预测模块
        if hasattr(pe, 'pose_decoder_rotation'):
            timer.register_module(
                pe.pose_decoder_rotation, 'decoder_rotation_coarse'
            )
        
        if (hasattr(pe, 'pose_decoder_rotation_fine') and 
            pe.pose_decoder_rotation_fine is not None):
            timer.register_module(
                pe.pose_decoder_rotation_fine, 'decoder_rotation_fine'
            )
        
        # 深度分支
        if hasattr(pe, 'depth_branch') and pe.depth_branch is not None:
            timer.register_module(pe.depth_branch, 'depth_branch')
        
        # 分组特征交互模块
        if (hasattr(pe, 'group_feature_interaction_rotation') and 
            pe.group_feature_interaction_rotation is not None):
            timer.register_module(
                pe.group_feature_interaction_rotation, 'group_feat_interact_rot'
            )
        
        if (hasattr(pe, 'group_feature_interaction_translation') and 
            pe.group_feature_interaction_translation is not None):
            timer.register_module(
                pe.group_feature_interaction_translation, 
                'group_feat_interact_trans'
            )
        
        # CCL 增强模块
        if hasattr(pe, 'trans_ccl') and pe.trans_ccl is not None:
            timer.register_module(pe.trans_ccl, 'trans_ccl')
        
        if (hasattr(pe, 'trans_flow_encoder') and 
            pe.trans_flow_encoder is not None):
            timer.register_module(pe.trans_flow_encoder, 'trans_flow_encoder')
        
        # 最终解码器
        if hasattr(pe, 'pose_decoder'):
            timer.register_module(pe.pose_decoder, 'decoder_final')
        
        # 相邻层融合（如果是 ModuleDict）
        if hasattr(pe, '_adjacent_fuse') and pe._adjacent_fuse is not None:
            if isinstance(pe._adjacent_fuse, nn.ModuleDict):
                for idx, fuse_module in pe._adjacent_fuse.items():
                    timer.register_module(
                        fuse_module, f'adjacent_fuse_lvl{idx}'
                    )
        
        # 视图交互（如果是 ModuleDict）
        if (hasattr(pe, 'view_interactions') and 
            pe.view_interactions is not None):
            if isinstance(pe.view_interactions, nn.ModuleDict):
                for idx, vi_module in pe.view_interactions.items():
                    timer.register_module(vi_module, f'view_interact_lvl{idx}')
        
        # 包装 _get_wrapped_features 方法以监控 warping 耗时
        if hasattr(pe, '_get_wrapped_features'):
            original_get_wrapped = pe._get_wrapped_features
            warping_times = []
            
            def wrapped_get_wrapped_features(pose_features, intrinsics, 
                                            axisangle, R_gt=None):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_start = time.perf_counter()
                result = original_get_wrapped(
                    pose_features, intrinsics, axisangle, R_gt
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - t_start) * 1000
                warping_times.append(elapsed)
                return result
            
            pe._get_wrapped_features = wrapped_get_wrapped_features
            timer.timings['feature_warping'] = warping_times
        
        # 包装上采样和特征交互方法
        if hasattr(pe, '_upsample_and_feature_interaction'):
            original_upsample = pe._upsample_and_feature_interaction
            upsample_times = []
            
            def wrapped_upsample(pose_features, target_idx=None, 
                                start_from_idx=None):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_start = time.perf_counter()
                result = original_upsample(
                    pose_features, target_idx, start_from_idx
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - t_start) * 1000
                upsample_times.append(elapsed)
                return result
            
            pe._upsample_and_feature_interaction = wrapped_upsample
            timer.timings['upsample_fuse'] = upsample_times
    
    with torch.inference_mode(), amp_context:
        for idx, d in enumerate(tqdm(loader, desc="Benchmark", total=benchmark_iters)):
            if idx >= benchmark_iters:
                break
            
            # Same preprocessing
            img0 = d["image0"].to(device)
            img1 = d["image1"].to(device)
            K0 = d["K0"].to(device)
            K1 = d["K1"].to(device)
            T_0to1 = d["T_0to1"].to(device)
            T_1to0 = d["T_1to0"].to(device)
            
            if "scale0" in d and "scale1" in d:
                s0 = d["scale0"].to(device)
                s1 = d["scale1"].to(device)
                sx0, sy0 = (1.0 / s0[:, 0]), (1.0 / s0[:, 1])
                sx1, sy1 = (1.0 / s1[:, 0]), (1.0 / s1[:, 1])
                K0 = K0.clone()
                K1 = K1.clone()
                K0[:, 0, 0] *= sx0
                K0[:, 1, 1] *= sy0
                K0[:, 0, 2] *= sx0
                K0[:, 1, 2] *= sy0
                K1[:, 0, 0] *= sx1
                K1[:, 1, 1] *= sy1
                K1[:, 0, 2] *= sx1
                K1[:, 1, 2] *= sy1
            
            _, _, h0_old, w0_old = img0.shape
            _, _, h1_old, w1_old = img1.shape
            img0 = F.interpolate(img0, size=(608, 800), mode="bilinear", align_corners=False)
            img1 = F.interpolate(img1, size=(608, 800), mode="bilinear", align_corners=False)
            
            s0x, s0y = (w0_old / 800.0), (h0_old / 608.0)
            s1x, s1y = (w1_old / 800.0), (h1_old / 608.0)
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] *= (1.0 / s0x)
            K0[:, 1, 1] *= (1.0 / s0y)
            K0[:, 0, 2] *= (1.0 / s0x)
            K0[:, 1, 2] *= (1.0 / s0y)
            K1[:, 0, 0] *= (1.0 / s1x)
            K1[:, 1, 1] *= (1.0 / s1y)
            K1[:, 0, 2] *= (1.0 / s1x)
            K1[:, 1, 2] *= (1.0 / s1y)
            
            _, _, h0, w0 = img0.shape
            _, _, h1, w1 = img1.shape
            Ht = max(h0, h1)
            Wt = max(w0, w1)
            if h0 != Ht or w0 != Wt:
                pad0 = (0, Wt - w0, 0, Ht - h0)
                img0 = F.pad(img0, pad0, mode="constant", value=0.0)
            if h1 != Ht or w1 != Wt:
                pad1 = (0, Wt - w1, 0, Ht - h1)
                img1 = F.pad(img1, pad1, mode="constant", value=0.0)
            
            images = torch.stack([img0, img1], dim=1)
            
            K0 = K0.clone()
            K1 = K1.clone()
            K0[:, 0, 0] /= float(Wt)
            K0[:, 1, 1] /= float(Ht)
            K0[:, 0, 2] /= float(Wt)
            K0[:, 1, 2] /= float(Ht)
            K1[:, 0, 0] /= float(Wt)
            K1[:, 1, 1] /= float(Ht)
            K1[:, 0, 2] /= float(Wt)
            K1[:, 1, 2] /= float(Ht)
            intrinsics = torch.stack([K0, K1], dim=1)
            
            B, V, C, H, W = images.shape
            near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
            far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
            
            context = {
                "image": images,
                "intrinsics": intrinsics,
                "near": near,
                "far": far,
                "gt_pose_0to1": T_0to1,
                "gt_pose_1to0": T_1to0,
            }
            if hasattr(enhancer_module, "get_batch_shim"):
                context = enhancer_module.get_batch_shim()({"context": context})["context"]
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            
            t0 = time.perf_counter()
            _ = enhancer_module(context, ())
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            
            t1 = time.perf_counter()
            elapsed_times.append(t1 - t0)
    
    # 清理 hooks
    timer.clear()
    
    # Compute speed statistics
    elapsed_times = np.array(elapsed_times)
    mean_time = elapsed_times.mean()
    std_time = elapsed_times.std()
    median_time = np.median(elapsed_times)
    p95_time = np.percentile(elapsed_times, 95)
    fps = 1.0 / mean_time
    
    # 获取模块耗时统计
    module_summary = timer.get_summary(mean_time * 1000)
    
    # Combine accuracy and speed results
    summary = {
        **accuracy_summary,
        "mean_time_ms": float(mean_time * 1000),
        "std_time_ms": float(std_time * 1000),
        "median_time_ms": float(median_time * 1000),
        "p95_time_ms": float(p95_time * 1000),
        "fps": float(fps),
        "num_speed_iterations": len(elapsed_times),
        "use_amp": use_amp,
        "amp_dtype": amp_dtype if use_amp else "float32",
        **module_summary,
    }
    
    # Save results
    out_path = out_root / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    # 保存详细的模块耗时信息到单独文件
    module_timings = {}
    for key, value in summary.items():
        if key.startswith('module_'):
            module_timings[key] = value
    
    if module_timings:
        module_path = out_root / "module_timings.json"
        with open(module_path, "w") as f:
            json.dump(module_timings, f, indent=2)
        print(f"\n详细模块耗时已保存到: {module_path}")
        
        # 生成可视化图表
        try:
            plot_module_timings(summary, out_root)
        except Exception as e:
            print(f"警告: 无法生成可视化图表: {e}")
    
    print("\n" + "=" * 60)
    print("Benchmark Results")
    print("=" * 60)
    print(f"Precision: {amp_dtype if use_amp else 'FP32'}")
    print(f"Mean inference time: {summary['mean_time_ms']:.2f} ms")
    print(f"Std inference time:  {summary['std_time_ms']:.2f} ms")
    print(f"Median time:         {summary['median_time_ms']:.2f} ms")
    print(f"95th percentile:     {summary['p95_time_ms']:.2f} ms")
    print(f"Throughput (FPS):    {summary['fps']:.2f}")
    
    # Print detailed module breakdown
    module_keys = [k for k in summary.keys() if k.startswith('module_') 
                   and k.endswith('_ms') and not k.endswith('_std_ms')]
    if module_keys:
        print("-" * 60)
        print("Module Timing Breakdown (详细耗时分析):")
        print("-" * 60)
        
        # 按耗时排序
        module_data = []
        for key in module_keys:
            name = key.replace('module_', '').replace('_ms', '')
            ms = summary[key]
            pct_key = f"module_{name}_pct"
            pct = summary.get(pct_key, 0.0)
            module_data.append((name, ms, pct))
        
        module_data.sort(key=lambda x: x[1], reverse=True)
        
        # 分类打印
        print("\n核心编码器:")
        for name, ms, pct in module_data:
            if 'encoder' in name and 'flow' not in name:
                print(f"  {name:30s}: {ms:7.2f}ms ({pct:5.1f}%)")
        
        print("\n旋转预测模块:")
        for name, ms, pct in module_data:
            if 'rotation' in name or 'decoder_rotation' in name:
                print(f"  {name:30s}: {ms:7.2f}ms ({pct:5.1f}%)")
        
        print("\n平移预测模块:")
        for name, ms, pct in module_data:
            if 'decoder_final' in name or 'trans' in name:
                print(f"  {name:30s}: {ms:7.2f}ms ({pct:5.1f}%)")
        
        print("\n特征处理模块:")
        for name, ms, pct in module_data:
            if any(x in name for x in ['feat', 'fuse', 'attn', 'view', 
                                       'warping', 'upsample']):
                print(f"  {name:30s}: {ms:7.2f}ms ({pct:5.1f}%)")
        
        print("\n其他模块:")
        printed = set()
        for name, ms, pct in module_data:
            if not any(x in name for x in [
                'encoder', 'rotation', 'decoder', 'trans', 'feat', 
                'fuse', 'attn', 'view', 'warping', 'upsample'
            ]) or 'flow_encoder' in name:
                print(f"  {name:30s}: {ms:7.2f}ms ({pct:5.1f}%)")
                printed.add(name)
        
        # 计算已统计模块的总耗时
        total_module_time = sum(ms for _, ms, _ in module_data)
        total_time = summary['mean_time_ms']
        unaccounted = total_time - total_module_time
        if abs(unaccounted) > 0.1:
            unaccounted_pct = unaccounted / total_time * 100
            print(f"\n  {'其他开销(未统计)':30s}: "
                  f"{unaccounted:7.2f}ms ({unaccounted_pct:5.1f}%)")
    
    print("=" * 60)
    print(f"Rotation error (mean):    {summary.get('rot_deg_mean', 0):.2f}°")
    print(f"Translation error (mean): {summary.get('trans_deg_mean', 0):.2f}°")
    
    # Print mAA AUC
    if "maa_auc" in summary and summary["maa_auc"]:
        maa_auc = summary["maa_auc"]
        for k, v in maa_auc.items():
            print(f"{k}: {v*100:.1f}%")
    
    # Print mAcc
    if "macc" in summary:
        macc = summary["macc"]
        for thr in [5, 10, 20]:
            key = f"mAcc@{thr}"
            if key in macc:
                print(f"{key}: {macc[key]*100:.1f}%")
    print("=" * 60)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()

