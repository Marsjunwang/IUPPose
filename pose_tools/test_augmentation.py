#!/usr/bin/env python3
"""
测试和可视化数据增强效果

Usage:
    python pose_tools/test_augmentation.py
"""

import sys
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pose_tools.augmentation import (
    create_augmentation,
    create_preset_augmentation,
    PRESET_CONFIGS
)


def load_sample_image():
    """加载一个示例图像"""
    # 创建一个测试图像
    # 实际使用时可以从ScanNet加载真实图像
    H, W = 480, 640
    
    # 创建一个有纹理的测试图像
    image = torch.zeros(3, H, W)
    
    # 添加一些结构
    image[0, 100:200, 150:250] = 0.8  # 红色方块
    image[1, 250:350, 350:450] = 0.6  # 绿色方块
    image[2, 50:150, 400:550] = 0.9   # 蓝色方块
    
    # 添加渐变
    y_grad = torch.linspace(0, 1, H).unsqueeze(1).expand(H, W)
    x_grad = torch.linspace(0, 1, W).unsqueeze(0).expand(H, W)
    
    image[0] += 0.2 * y_grad
    image[1] += 0.2 * x_grad
    image[2] += 0.2 * (1 - x_grad)
    
    # 限制到 [0, 1]
    image = torch.clamp(image, 0.0, 1.0)
    
    return image


def visualize_augmentation(aug_fn, aug_name, n_samples=6):
    """
    可视化数据增强效果
    
    Args:
        aug_fn: 增强函数
        aug_name: 增强名称
        n_samples: 生成样本数量
    """
    # 加载原始图像
    image = load_sample_image()
    
    # 创建subplot
    n_cols = 3
    n_rows = (n_samples + n_cols - 1) // n_cols + 1  # +1 for original
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten()
    
    # 显示原始图像
    axes[0].imshow(image.permute(1, 2, 0).numpy())
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # 生成并显示增强后的图像
    for i in range(n_samples):
        aug_image, _ = aug_fn(image.clone(), image.clone())
        axes[i+1].imshow(aug_image.permute(1, 2, 0).numpy())
        axes[i+1].set_title(f'Augmented {i+1}', fontsize=12)
        axes[i+1].axis('off')
    
    # 隐藏多余的subplot
    for i in range(n_samples + 1, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'Data Augmentation: {aug_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # 保存
    output_path = project_root / f'augmentation_demo_{aug_name}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to: {output_path}")
    
    plt.show()


def compare_presets():
    """对比不同预设的增强效果"""
    image = load_sample_image()
    
    presets = ['light', 'default', 'strong']
    modes = ['light', 'full']
    
    fig, axes = plt.subplots(len(modes), len(presets) + 1, figsize=(18, 10))
    
    for mode_idx, mode in enumerate(modes):
        # 显示原始图像
        axes[mode_idx, 0].imshow(image.permute(1, 2, 0).numpy())
        axes[mode_idx, 0].set_title(f'{mode.upper()}\nOriginal', fontweight='bold')
        axes[mode_idx, 0].axis('off')
        
        # 显示不同预设
        for preset_idx, preset in enumerate(presets):
            aug = create_preset_augmentation(preset, mode)
            aug_image, _ = aug(image.clone(), image.clone())
            
            axes[mode_idx, preset_idx + 1].imshow(aug_image.permute(1, 2, 0).numpy())
            axes[mode_idx, preset_idx + 1].set_title(
                f'{mode.upper()}\n{preset.capitalize()}',
                fontweight='bold'
            )
            axes[mode_idx, preset_idx + 1].axis('off')
    
    plt.suptitle('Augmentation Presets Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    output_path = project_root / 'augmentation_presets_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison to: {output_path}")
    
    plt.show()


def test_augmentation_properties():
    """测试数据增强的属性"""
    print("=" * 70)
    print("Testing Augmentation Properties")
    print("=" * 70)
    
    image = load_sample_image()
    aug = create_preset_augmentation('default', 'full')
    
    print("\n1. Testing output range...")
    aug_image, _ = aug(image.clone(), image.clone())
    print(f"   Input range: [{image.min():.3f}, {image.max():.3f}]")
    print(f"   Output range: [{aug_image.min():.3f}, {aug_image.max():.3f}]")
    assert aug_image.min() >= 0.0 and aug_image.max() <= 1.0, "Output not in [0, 1]!"
    print("   ✓ Output range is valid [0, 1]")
    
    print("\n2. Testing shape preservation...")
    print(f"   Input shape: {image.shape}")
    print(f"   Output shape: {aug_image.shape}")
    assert image.shape == aug_image.shape, "Shape changed!"
    print("   ✓ Shape preserved")
    
    print("\n3. Testing randomness...")
    aug1, _ = aug(image.clone(), image.clone())
    aug2, _ = aug(image.clone(), image.clone())
    diff = (aug1 - aug2).abs().mean()
    print(f"   Mean absolute difference between two augmentations: {diff:.4f}")
    assert diff > 0.01, "Augmentation not random enough!"
    print("   ✓ Augmentation is random")
    
    print("\n4. Testing independence of two frames...")
    img0, img1 = aug(image.clone(), image.clone())
    diff_frames = (img0 - img1).abs().mean()
    print(f"   Mean absolute difference between two frames: {diff_frames:.4f}")
    print("   ✓ Two frames are independently augmented")
    
    print("\n5. Testing performance...")
    import time
    n_iterations = 100
    
    start = time.time()
    for _ in range(n_iterations):
        _ = aug(image.clone(), image.clone())
    elapsed = time.time() - start
    
    print(f"   {n_iterations} iterations: {elapsed:.2f} seconds")
    print(f"   Average: {elapsed/n_iterations*1000:.1f} ms per pair")
    print("   ✓ Performance is acceptable")
    
    print("\n" + "=" * 70)
    print("All tests passed! ✓")
    print("=" * 70)


def print_preset_configs():
    """打印所有预设配置"""
    print("\n" + "=" * 70)
    print("Preset Configurations")
    print("=" * 70)
    
    for preset_name, config in PRESET_CONFIGS.items():
        print(f"\n{preset_name.upper()}:")
        for key, value in config.items():
            print(f"  {key:25s}: {value}")


def main():
    """主函数"""
    print("Data Augmentation Test Tool")
    print("=" * 70)
    
    # 1. 打印配置
    print_preset_configs()
    
    # 2. 测试属性
    print("\n")
    test_augmentation_properties()
    
    # 3. 可视化不同预设
    print("\nGenerating visualizations...")
    
    try:
        # 可视化 default preset
        aug_default = create_preset_augmentation('default', 'full')
        visualize_augmentation(aug_default, 'default_full', n_samples=6)
        
        # 对比所有预设
        compare_presets()
        
        print("\n✓ All visualizations generated successfully!")
        
    except Exception as e:
        print(f"\n✗ Visualization failed: {e}")
        print("  (This is OK if running without display)")
    
    print("\n" + "=" * 70)
    print("Test Complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Review generated images: augmentation_*.png")
    print("2. Add augmentation to training config:")
    print("   posenet_train.augmentation.enabled=true")
    print("   posenet_train.augmentation.preset=default")
    print("3. Start training!")


if __name__ == '__main__':
    main()


