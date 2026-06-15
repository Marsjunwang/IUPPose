"""
测试 ScanNet1500 评测 dataset 实现

用法:
    export SCANNET1500_DIR=/path/to/scannet/scannet_test_1500
    python pose_tools/test_scannet_eval_dataset.py
"""
import os
import sys
from pathlib import Path

# 添加第三方库路径
repo_root = Path(__file__).resolve().parents[1]
sys.path.append(
    str(repo_root / "third_party" / "accelerated_features")
)

from modules.eval.scannet1500_dataset import ScanNet1500Dataset


def test_scannet1500_dataset():
    scannet_dir = os.environ.get("SCANNET1500_DIR", None)
    if scannet_dir is None:
        print("请设置 SCANNET1500_DIR 环境变量")
        print("例如: export SCANNET1500_DIR=/path/to/scannet_test_1500")
        return
    
    print(f"ScanNet1500 路径: {scannet_dir}")
    
    try:
        dataset = ScanNet1500Dataset(scannet_path=scannet_dir)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("\n数据集结构应为:")
        print("$SCANNET1500_DIR/")
        print("├── test.npz")
        print("└── scannet_test_1500/  (或直接在根目录)")
        print("    └── scene0000_00/")
        print("        ├── color/")
        print("        ├── pose/")
        print("        └── intrinsic/")
        return
    
    print(f"数据集大小: {len(dataset)}")
    
    if len(dataset) == 0:
        print("数据集为空")
        return
    
    # 测试加载第一个样本
    print("\n测试加载第一个样本...")
    try:
        sample = dataset[0]
    except Exception as e:
        print(f"加载失败: {e}")
        return
    
    print("\n样本键:")
    for key, value in sample.items():
        if hasattr(value, "shape"):
            print(
                f"  {key}: shape={value.shape}, "
                f"dtype={value.dtype}"
            )
        else:
            print(f"  {key}: {type(value)} = {value}")
    
    # 验证必需的字段
    required_keys = [
        'image0', 'image1', 'K0', 'K1',
        'T_0to1', 'T_1to0', 'pair_name'
    ]
    
    missing = [k for k in required_keys if k not in sample]
    if missing:
        print(f"\n警告: 缺少字段: {missing}")
    else:
        print("\n✓ 所有必需字段存在")
    
    # 验证数据形状
    print("\n验证数据形状:")
    img0 = sample['image0']
    assert img0.dim() == 3, "image0 应为 (C, H, W)"
    assert img0.shape[0] == 3, "image0 应为 RGB (3 channels)"
    
    assert sample['K0'].shape == (3, 3), "K0 应为 (3, 3)"
    assert sample['T_0to1'].shape == (4, 4), "T_0to1 应为 (4, 4)"
    print("✓ 数据形状正确")
    
    # 验证图像值范围
    print("\n验证图像值范围:")
    print(
        f"  image0: min={img0.min():.3f}, "
        f"max={img0.max():.3f}"
    )
    assert img0.min() >= 0.0 and img0.max() <= 1.0, \
        "图像应归一化到 [0, 1]"
    print("✓ 图像值范围正确")
    
    # 测试加载多个样本
    print("\n测试加载多个样本...")
    num_test = min(10, len(dataset))
    for i in range(num_test):
        try:
            _ = dataset[i]
        except Exception as e:
            print(f"样本 {i} 加载失败: {e}")
            return
    print(f"✓ 成功加载前 {num_test} 个样本")
    
    print("\n✓ 所有测试通过!")


if __name__ == "__main__":
    test_scannet1500_dataset()

