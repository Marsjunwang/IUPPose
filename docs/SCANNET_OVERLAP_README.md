# ScanNet1500 Overlap 统计工具

## 功能

1. **快速计算 overlap**: 基于相对位姿（旋转+平移）估计图像对之间的重叠率
2. **精确计算 overlap**: 基于深度图的像素级重叠率计算（可选）
3. **统计分析**: 提供 overlap、旋转、平移的详细统计信息
4. **可视化**: 生成分布图表
5. **数据过滤**: 支持按 overlap 阈值筛选数据

## Overlap 计算方法

### 方法 1: 快速位姿估计（默认）

```python
# 旋转角度 (Rodrigues formula)
θ = arccos((trace(R) - 1) / 2)

# Overlap 估计 (启发式)
overlap_rot = exp(-θ / 30°)      # 旋转越大，overlap 越小
overlap_trans = exp(-||t|| / 0.5m)  # 平移越大，overlap 越小
overlap = √(overlap_rot × overlap_trans)
```

**优点**: 速度快，无需深度图
**缺点**: 启发式估计，可能不够精确

### 方法 2: 深度图精确计算（`--use_depth`）

```python
# 1. 反投影: P_3d = K^-1 @ [u, v, 1]^T * depth
# 2. 变换: P_3d' = R @ P_3d + t
# 3. 投影: [u', v', 1]^T = K' @ P_3d' / z'
# 4. 检查可见性和深度一致性
# 5. 双向验证 (0→1 和 1→0)
overlap = (valid_0to1 + valid_1to0) / 2
```

**优点**: 精确的像素级重叠率，考虑遮挡
**缺点**: 计算较慢，需要深度图

参考文献：
- LoFTR: "LoFTR: Detector-Free Local Feature Matching with Transformers" (CVPR 2021)
- SuperGlue: "SuperGlue: Learning Feature Matching with Graph Neural Networks" (CVPR 2020)
- MiDaS: "Towards Robust Monocular Depth Estimation" (TPAMI 2021)

## 使用方法

### 1. 快速统计（位姿估计）

```bash
# 基本用法（快速，推荐用于初步分析）
python pose_tools/analyze_scannet_overlap.py

# 指定数据路径
python pose_tools/analyze_scannet_overlap.py \
    --scannet_path /path/to/scannet_test_1500

# 或设置环境变量
export SCANNET_1500_ROOT=/mnt/data/jun.wang03/IUPPose/OpenDataLab___ScanNet_v2
python pose_tools/analyze_scannet_overlap.py
```

### 2. 精确统计（深度图）

```bash
# 快速模式（推荐）: 4倍下采样，约 2-3 分钟
python pose_tools/analyze_scannet_overlap.py \
    --use_depth \
    --depth_downsample 4

# 平衡模式: 2倍下采样，约 5-8 分钟
python pose_tools/analyze_scannet_overlap.py \
    --use_depth \
    --depth_downsample 2

# 精确模式: 原始分辨率，约 20-30 分钟
python pose_tools/analyze_scannet_overlap.py \
    --use_depth \
    --depth_downsample 1

# 极速模式: 8倍下采样 + 跳过一致性检查，约 1 分钟
python pose_tools/analyze_scannet_overlap.py \
    --use_depth \
    --depth_downsample 8 \
    --depth_no_consistency

# 完整命令
python pose_tools/analyze_scannet_overlap.py \
    --scannet_path /mnt/data/jun.wang03/IUPPose/OpenDataLab___ScanNet_v2 \
    --use_depth \
    --depth_downsample 4 \
    --plot
```

**性能对比** (1500对图像)：
| 下采样因子 | 分辨率 | 速度 | 精度 |
|-----------|-------|------|------|
| 1 | 968×1296 | ~30分钟 | ★★★★★ |
| 2 | 484×648  | ~8分钟  | ★★★★☆ |
| 4 | 242×324  | ~3分钟  | ★★★☆☆ |
| 8 | 121×162  | ~1分钟  | ★★☆☆☆ |

```bash
python pose_tools/analyze_scannet_overlap.py --plot
# 输出: scannet_overlap.png

# 使用深度图 + 可视化
python pose_tools/analyze_scannet_overlap.py --use_depth --plot
```

### 3. 保存详细数据

```bash
python pose_tools/analyze_scannet_overlap.py --save_data
# 输出: scannet_overlap_data.txt
```

### 4. 过滤数据

```bash
# 只看高 overlap 的数据 (>= 0.5)
python pose_tools/analyze_scannet_overlap.py --min_overlap 0.5

# 只看低 overlap 的数据 (< 0.3)
python pose_tools/analyze_scannet_overlap.py --max_overlap 0.3

# 特定范围
python pose_tools/analyze_scannet_overlap.py \
    --min_overlap 0.3 --max_overlap 0.7
```

### 5. 完整示例

```bash
python pose_tools/analyze_scannet_overlap.py \
    --scannet_path /mnt/data/jun.wang03/IUPPose/OpenDataLab___ScanNet_v2 \
    --plot \
    --save_data \
    --min_overlap 0.4
```

## 代码集成示例

### 在 Python 代码中使用

```python
from third_party.accelerated_features.modules.eval.scannet1500_dataset import (
    ScanNet1500Dataset
)

# === 方法 1: 快速位姿估计（默认） ===
dataset = ScanNet1500Dataset('/path/to/scannet_test_1500')

# === 方法 2: 精确深度计算 ===
dataset_depth = ScanNet1500Dataset(
    '/path/to/scannet_test_1500',
    use_depth_for_overlap=True
)

# 打印统计信息
dataset.print_overlap_statistics()

# 获取统计数据
stats = dataset.get_overlap_statistics()
print(f"平均 overlap: {stats['overlap']['mean']:.3f}")
print(f"中位数旋转角度: {stats['rotation_deg']['median']:.1f}°")

# 访问单个样本的 overlap
for i in range(len(dataset)):
    pair = dataset.pairs[i]
    print(f"{pair['pair_name']}: "
          f"overlap={pair['overlap']:.3f}, "
          f"method={pair['overlap_method']}, "  # 'pose' or 'depth'
          f"rot={pair['rotation_deg']:.1f}°, "
          f"trans={pair['translation_m']:.3f}m")
    
    # 如果使用深度计算，还有双向 overlap
    if 'overlap_0to1' in pair:
        print(f"  overlap_0to1={pair['overlap_0to1']:.3f}, "
              f"overlap_1to0={pair['overlap_1to0']:.3f}")

# 过滤数据
high_overlap_dataset = dataset.filter_by_overlap(min_overlap=0.5)
print(f"高 overlap 样本: {len(high_overlap_dataset)} / {len(dataset)}")
```

## 输出示例

```
======================================================================
ScanNet1500 Dataset Overlap Statistics
======================================================================
Total image pairs: 1500

Overlap Score:
  Min:    0.1234
  Max:    0.9876
  Mean:   0.6543
  Median: 0.6789
  Std:    0.1234

Rotation Angle (degrees):
  Min:    1.23
  Max:    89.45
  Mean:   23.45
  Median: 19.87
  Std:    15.67

Translation Distance (meters):
  Min:    0.0123
  Max:    2.3456
  Mean:   0.4567
  Median: 0.3456
  Std:    0.2345

Overlap Distribution:
  >=0.1: 1500 pairs (100.0%)
  >=0.2: 1450 pairs ( 96.7%)
  >=0.3: 1350 pairs ( 90.0%)
  >=0.4: 1200 pairs ( 80.0%)
  >=0.5: 1000 pairs ( 66.7%)
  >=0.6:  800 pairs ( 53.3%)
  >=0.7:  500 pairs ( 33.3%)
  >=0.8:  200 pairs ( 13.3%)
  >=0.9:   50 pairs (  3.3%)
======================================================================
```

## 注意事项

### 计算方法选择

1. **快速位姿估计（默认）**:
   - ✅ 速度快（秒级）
   - ✅ 无需深度图
   - ⚠️ 启发式估计，可能偏差较大
   - 💡 适合快速分析和初步筛选

2. **深度图精确计算（`--use_depth`）**:
   - ✅ 像素级精确度
   - ✅ 考虑遮挡和深度一致性
   - ⚠️ 计算较慢（约 5-10 分钟）
   - ⚠️ 需要深度图文件
   - 💡 适合最终评估和论文实验

### 深度计算原理

深度图方法通过以下步骤计算：

1. **反投影**: 将像素坐标和深度值转换为 3D 点
2. **变换**: 应用相对位姿将点从 view0 变换到 view1
3. **投影**: 将 3D 点投影回 view1 的像素坐标
4. **可见性检查**: 检查投影点是否在视野内
5. **深度一致性**: 检查投影深度与实际深度是否匹配（防止遮挡）
6. **双向验证**: 同时计算 0→1 和 1→0 的 overlap

### 经验阈值

- **overlap >= 0.6**: 高重叠（适合 matching）
- **0.3 <= overlap < 0.6**: 中等重叠
- **overlap < 0.3**: 低重叠（challenging cases）

### 深度图失败回退

如果深度图不存在或计算失败，会自动回退到位姿估计方法。

## 相关文件

- `third_party/accelerated_features/modules/eval/scannet1500_dataset.py`: Dataset 类实现
- `pose_tools/analyze_scannet_overlap.py`: 分析脚本

