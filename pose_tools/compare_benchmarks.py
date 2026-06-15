"""
比较多个 benchmark 结果的工具
用于对比不同配置或优化前后的性能差异
"""
import json
import argparse
from pathlib import Path
from typing import Dict, List
import numpy as np


def load_benchmark(path: Path) -> Dict:
    """加载 benchmark 结果"""
    with open(path, 'r') as f:
        return json.load(f)


def compare_overall(results: Dict[str, Dict]):
    """比较总体性能"""
    print("\n" + "=" * 80)
    print("总体性能对比")
    print("=" * 80)
    print(f"{'配置':30s} {'FPS':>10s} {'延迟(ms)':>12s} {'mAcc@5':>10s} "
          f"{'mAcc@10':>10s} {'mAcc@20':>10s}")
    print("-" * 80)
    
    for name, data in results.items():
        fps = data.get('fps', 0)
        latency = data.get('mean_time_ms', 0)
        macc = data.get('macc', {})
        macc5 = macc.get('mAcc@5', 0) * 100
        macc10 = macc.get('mAcc@10', 0) * 100
        macc20 = macc.get('mAcc@20', 0) * 100
        
        print(f"{name:30s} {fps:10.2f} {latency:12.2f} {macc5:9.1f}% "
              f"{macc10:9.1f}% {macc20:9.1f}%")


def compare_modules(results: Dict[str, Dict], top_n: int = 10):
    """比较模块级性能"""
    print("\n" + "=" * 80)
    print(f"模块级性能对比 (Top {top_n})")
    print("=" * 80)
    
    # 收集所有模块名称
    all_modules = set()
    for data in results.values():
        for key in data.keys():
            if key.startswith('module_') and key.endswith('_ms'):
                module = key.replace('module_', '').replace('_ms', '')
                all_modules.add(module)
    
    # 按第一个配置的耗时排序
    first_result = list(results.values())[0]
    module_times = []
    for module in all_modules:
        key = f'module_{module}_ms'
        time_ms = first_result.get(key, 0)
        module_times.append((module, time_ms))
    
    module_times.sort(key=lambda x: x[1], reverse=True)
    top_modules = [m for m, _ in module_times[:top_n]]
    
    # 打印表头
    header = f"{'模块':30s}"
    for name in results.keys():
        header += f" {name[:12]:>14s}"
    print(header)
    print("-" * 80)
    
    # 打印每个模块的耗时
    for module in top_modules:
        row = f"{module:30s}"
        for name, data in results.items():
            key_ms = f'module_{module}_ms'
            key_pct = f'module_{module}_pct'
            time_ms = data.get(key_ms, 0)
            pct = data.get(key_pct, 0)
            row += f" {time_ms:6.2f}ms({pct:4.1f}%)"
        print(row)


def compare_speedup(results: Dict[str, Dict], baseline: str):
    """计算相对于 baseline 的加速比"""
    if baseline not in results:
        print(f"\n警告: baseline '{baseline}' 不在结果中")
        return
    
    baseline_fps = results[baseline].get('fps', 0)
    baseline_latency = results[baseline].get('mean_time_ms', 0)
    
    print("\n" + "=" * 80)
    print(f"加速比分析 (相对于 {baseline})")
    print("=" * 80)
    print(f"{'配置':30s} {'FPS 加速比':>15s} {'延迟降低':>15s}")
    print("-" * 80)
    
    for name, data in results.items():
        fps = data.get('fps', 0)
        latency = data.get('mean_time_ms', 0)
        
        fps_speedup = fps / baseline_fps if baseline_fps > 0 else 0
        latency_reduction = (
            (baseline_latency - latency) / baseline_latency * 100
            if baseline_latency > 0 else 0
        )
        
        marker = ""
        if name == baseline:
            marker = " (baseline)"
        elif fps_speedup > 1.0:
            marker = " ✓"
        
        print(f"{name:30s} {fps_speedup:14.2f}x "
              f"{latency_reduction:13.1f}%{marker}")


def main():
    parser = argparse.ArgumentParser(
        description='比较多个 benchmark 结果'
    )
    parser.add_argument(
        'results',
        nargs='+',
        help='Benchmark 结果目录或 JSON 文件路径'
    )
    parser.add_argument(
        '--baseline',
        default=None,
        help='用作 baseline 的配置名称'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=10,
        help='显示前 N 个最耗时的模块'
    )
    
    args = parser.parse_args()
    
    # 加载所有结果
    results = {}
    for path_str in args.results:
        path = Path(path_str)
        
        # 如果是目录，查找 benchmark_results.json
        if path.is_dir():
            result_file = path / 'benchmark_results.json'
            if not result_file.exists():
                print(f"警告: {result_file} 不存在，跳过")
                continue
            name = path.name
        else:
            result_file = path
            name = path.parent.name
        
        try:
            results[name] = load_benchmark(result_file)
            print(f"✓ 加载: {name}")
        except Exception as e:
            print(f"✗ 加载失败 {path}: {e}")
    
    if len(results) < 2:
        print("\n错误: 至少需要 2 个有效的 benchmark 结果进行对比")
        return
    
    # 执行对比分析
    compare_overall(results)
    compare_modules(results, top_n=args.top_n)
    
    # 如果指定了 baseline，计算加速比
    if args.baseline:
        compare_speedup(results, args.baseline)
    elif len(results) == 2:
        # 如果只有两个结果，自动使用第一个作为 baseline
        baseline = list(results.keys())[0]
        compare_speedup(results, baseline)
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()

































