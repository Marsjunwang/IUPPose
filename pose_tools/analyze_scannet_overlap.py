#!/usr/bin/env python3
"""
分析 ScanNet1500 数据集的 overlap 分布

使用示例:
    python pose_tools/analyze_scannet_overlap.py
    python pose_tools/analyze_scannet_overlap.py --scannet_path /path/to/scannet
    python pose_tools/analyze_scannet_overlap.py --plot
"""
import sys
import os
import argparse
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from third_party.accelerated_features.modules.eval.scannet1500_dataset import (
    ScanNet1500Dataset
)


def plot_overlap_distribution(dataset, output_path='scannet_overlap.png'):
    """绘制 overlap 分布图"""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("错误: 需要安装 matplotlib 来绘图")
        print("  pip install matplotlib")
        return
    
    overlaps = [p['overlap'] for p in dataset.pairs]
    rotations = [p['rotation_deg'] for p in dataset.pairs]
    translations = [p['translation_m'] for p in dataset.pairs]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Overlap 直方图
    ax = axes[0, 0]
    ax.hist(overlaps, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(np.mean(overlaps), color='red', linestyle='--',
               label=f'Mean: {np.mean(overlaps):.3f}')
    ax.axvline(np.median(overlaps), color='green', linestyle='--',
               label=f'Median: {np.median(overlaps):.3f}')
    ax.set_xlabel('Overlap Score')
    ax.set_ylabel('Count')
    ax.set_title('Overlap Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 旋转角度直方图
    ax = axes[0, 1]
    ax.hist(rotations, bins=50, alpha=0.7, color='orange', edgecolor='black')
    ax.axvline(np.mean(rotations), color='red', linestyle='--',
               label=f'Mean: {np.mean(rotations):.1f}°')
    ax.set_xlabel('Rotation Angle (degrees)')
    ax.set_ylabel('Count')
    ax.set_title('Rotation Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 平移距离直方图
    ax = axes[1, 0]
    ax.hist(translations, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax.axvline(np.mean(translations), color='red', linestyle='--',
               label=f'Mean: {np.mean(translations):.3f}m')
    ax.set_xlabel('Translation Distance (meters)')
    ax.set_ylabel('Count')
    ax.set_title('Translation Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Overlap vs Rotation 散点图
    ax = axes[1, 1]
    scatter = ax.scatter(rotations, overlaps, c=translations,
                        cmap='viridis', alpha=0.5, s=20)
    ax.set_xlabel('Rotation Angle (degrees)')
    ax.set_ylabel('Overlap Score')
    ax.set_title('Overlap vs Rotation (color: translation)')
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Translation (m)')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ 图表已保存: {output_path}")


def save_overlap_data(dataset, output_path='scannet_overlap_data.txt'):
    """保存 overlap 数据到文本文件"""
    with open(output_path, 'w') as f:
        f.write("# ScanNet1500 Overlap Data\n")
        f.write("# idx scene pair_name overlap rotation(deg) "
                "translation(m)\n")
        
        for idx, pair in enumerate(dataset.pairs):
            f.write(f"{idx} {pair['scene']} {pair['pair_name']} "
                   f"{pair['overlap']:.4f} {pair['rotation_deg']:.2f} "
                   f"{pair['translation_m']:.4f}\n")
    
    print(f"✓ 数据已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='分析 ScanNet1500 的 overlap 分布'
    )
    parser.add_argument(
        '--scannet_path',
        type=str,
        default=os.environ.get('SCANNET_1500_ROOT', '/mnt/data/scannet_test_1500'),
        help='ScanNet1500 数据集路径 (默认从环境变量 SCANNET_1500_ROOT 读取)'
    )
    parser.add_argument(
        '--use_depth',
        action='store_true',
        help='使用深度图计算精确 overlap（较慢但更准确）'
    )
    parser.add_argument(
        '--depth_downsample',
        type=int,
        default=4,
        choices=[1, 2, 4, 8],
        help='深度图下采样因子 (1=原始, 2=1/2, 4=1/4, 8=1/8)'
             '默认4，平衡速度和精度'
    )
    parser.add_argument(
        '--depth_no_consistency',
        action='store_true',
        help='跳过深度一致性检查（更快但可能不够精确）'
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='生成可视化图表'
    )
    parser.add_argument(
        '--save_data',
        action='store_true',
        help='保存详细数据到文本文件'
    )
    parser.add_argument(
        '--min_overlap',
        type=float,
        default=None,
        help='过滤: 最小 overlap 阈值'
    )
    parser.add_argument(
        '--max_overlap',
        type=float,
        default=None,
        help='过滤: 最大 overlap 阈值'
    )
    
    args = parser.parse_args()
    
    # 加载数据集
    if args.use_depth:
        print(f"加载 ScanNet1500 数据集 (使用深度图计算 overlap): {args.scannet_path}")
        print(f"优化设置:")
        print(f"  下采样因子: {args.depth_downsample}x "
              f"(分辨率: 1/{args.depth_downsample})")
        print(f"  深度一致性检查: {'否' if args.depth_no_consistency else '是'}")
        
        # 速度估计
        speed_estimates = {1: "慢", 2: "中等", 4: "快", 8: "很快"}
        print(f"  预计速度: {speed_estimates.get(args.depth_downsample, '未知')}")
        print("⚠ 注意: 请耐心等待...")
    else:
        print(f"加载 ScanNet1500 数据集 (快速位姿估计): {args.scannet_path}")
    
    try:
        dataset = ScanNet1500Dataset(
            args.scannet_path,
            use_depth_for_overlap=args.use_depth,
            depth_downsample=args.depth_downsample,
            depth_check_consistency=not args.depth_no_consistency
        )
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("\n提示:")
        print("  1. 确保数据集路径正确")
        print("  2. 或设置环境变量: export SCANNET_1500_ROOT=/path/to/scannet")
        sys.exit(1)
    
    print(f"✓ 成功加载 {len(dataset)} 个图像对\n")
    
    # 显示计算方法统计
    if args.use_depth:
        methods = [p['overlap_method'] for p in dataset.pairs]
        depth_count = methods.count('depth')
        pose_count = methods.count('pose')
        print(f"Overlap 计算方法:")
        print(f"  深度图: {depth_count} pairs ({depth_count/len(dataset)*100:.1f}%)")
        print(f"  位姿估计: {pose_count} pairs ({pose_count/len(dataset)*100:.1f}%)")
        print()
    
    # 过滤 (如果指定)
    if args.min_overlap is not None or args.max_overlap is not None:
        min_ovlp = args.min_overlap if args.min_overlap is not None else 0.0
        max_ovlp = args.max_overlap if args.max_overlap is not None else 1.0
        
        original_len = len(dataset)
        dataset = dataset.filter_by_overlap(min_ovlp, max_ovlp)
        print(f"过滤 overlap ∈ [{min_ovlp}, {max_ovlp}]: "
              f"{len(dataset)}/{original_len} pairs\n")
    
    # 打印统计信息
    dataset.print_overlap_statistics()
    
    # 绘图
    if args.plot:
        plot_overlap_distribution(dataset)
    
    # 保存数据
    if args.save_data:
        save_overlap_data(dataset)


if __name__ == '__main__':
    main()

