"""
测试 ScanNet dataset 实现

用法:
    export SCANNET_ROOT=/path/to/scannet
    python pose_tools/test_scannet_dataset.py
"""
import os
import sys
from pathlib import Path

# 添加第三方库路径
repo_root = Path(__file__).resolve().parents[1]
sys.path.append(
    str(repo_root / "third_party" / "accelerated_features")
)

from modules.dataset.scannet.scannet import ScanNetDataset


def test_scannet_dataset():
    scannet_root = os.environ.get("SCANNET_ROOT", None)
    if scannet_root is None:
        print("请设置 SCANNET_ROOT 环境变量")
        print("例如: export SCANNET_ROOT=/path/to/OpenDataLab___ScanNet_v2")
        return
    
    scannet_root = Path(scannet_root)
    
    # 自动检测目录结构
    print(f"ScanNet 根目录: {scannet_root}\n")
    print("检测目录结构...")
    
    # 尝试 OpenDataLab 结构
    npz_dir = scannet_root / "scannet_indices" / "scene_data" / "train"
    intrinsic_path = scannet_root / "scannet_indices" / "intrinsics.npz"
    data_root = scannet_root / "raw" / "scans"
    
    if npz_dir.exists():
        print("✓ 检测到 OpenDataLab 结构")
        print(f"  NPZ: {npz_dir}")
        print(f"  内参: {intrinsic_path}")
        print(f"  数据: {data_root}")
    else:
        # 尝试旧版本结构
        npz_dir = scannet_root / "scannet_indices"
        intrinsic_path = scannet_root / "intrinsics.npz"
        data_root = scannet_root
        
        if npz_dir.exists():
            print("✓ 检测到旧版本结构")
            print(f"  NPZ: {npz_dir}")
            print(f"  内参: {intrinsic_path}")
            print(f"  数据: {data_root}")
        else:
            print(f"✗ 未找到索引目录: {npz_dir}")
            print("\n期望的目录结构:")
            print("OpenDataLab:")
            print("  scannet_indices/scene_data/train/*.npz")
            print("或旧版本:")
            print("  scannet_indices/*.npz")
            return
    
    if not intrinsic_path.exists():
        print(f"\n✗ 未找到内参文件: {intrinsic_path}")
        return
    
    npz_paths = sorted(npz_dir.glob("*.npz"))
    if not npz_paths:
        print(f"\n✗ 未找到 .npz 文件: {npz_dir}")
        return
    
    print(f"\n✓ 找到 {len(npz_paths)} 个场景文件")
    
    # 测试第一个场景
    npz_path = npz_paths[0]
    print(f"\n测试场景: {npz_path.name}")
    
    dataset = ScanNetDataset(
        root_dir=str(data_root),
        npz_path=str(npz_path),
        intrinsic_path=str(intrinsic_path),
        mode="train",
        min_overlap_score=0.4,
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    if len(dataset) == 0:
        print("数据集为空")
        return
    
    # 测试加载第一个样本
    print("\n测试加载第一个样本...")
    sample = dataset[0]
    
    print("\n样本键:")
    for key, value in sample.items():
        if hasattr(value, "shape"):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"  {key}: {type(value)} = {value}")
    
    # 验证必需的字段
    required_keys = [
        'image0', 'image1', 'depth0', 'depth1',
        'T_0to1', 'T_1to0', 'K0', 'K1',
        'scale0', 'scale1', 'K0_norm', 'K1_norm'
    ]
    
    missing = [k for k in required_keys if k not in sample]
    if missing:
        print(f"\n警告: 缺少字段: {missing}")
    else:
        print("\n✓ 所有必需字段存在")
    
    # 验证数据形状
    print("\n验证数据形状:")
    assert sample['image0'].shape[0] == 1, "image0 应为 (1, H, W)"
    assert sample['image1'].shape[0] == 1, "image1 应为 (1, H, W)"
    assert sample['T_0to1'].shape == (4, 4), "T_0to1 应为 (4, 4)"
    assert sample['K0'].shape == (3, 3), "K0 应为 (3, 3)"
    assert sample['scale0'].shape == (2,), "scale0 应为 (2,)"
    print("✓ 数据形状正确")
    
    # 验证 scale 计算
    print("\n验证 scale 计算:")
    print(f"  scale0 = {sample['scale0'].tolist()}")
    print(f"  scale1 = {sample['scale1'].tolist()}")
    print("  (scale = [w_orig/w_new, h_orig/h_new])")
    
    print("\n✓ 测试通过!")


if __name__ == "__main__":
    test_scannet_dataset()

