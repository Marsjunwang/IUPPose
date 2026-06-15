## 重要修复：深度图内参问题

### 问题发现

在使用深度图计算 overlap 时，发现了一个关键的内参不匹配问题：

#### ScanNet 数据格式

ScanNet 提供两套相机参数：

1. **彩色相机** (`intrinsic_color.txt`)
   - 分辨率：1296 × 968
   - 示例内参：fx=1169.6, fy=1167.1, cx=646.3, cy=489.9

2. **深度相机** (`intrinsic_depth.txt`)
   - 分辨率：640 × 480
   - 示例内参：fx=577.6, fy=578.7, cx=318.9, cy=242.7

#### 原始问题

原代码使用 `intrinsic_color.txt` 来处理深度图（640×480），导致：

```python
# 错误：彩色内参用于深度图
K_color = [[1169.6,  0,      646.3],   # for 1296x968
           [0,       1167.1,  489.9],
           [0,       0,       1.0  ]]

depth = read_depth()  # 640x480
# 内参严重不匹配！ cx=646 > 640, cy=489 接近 480
```

这导致：
- 主点 (cx, cy) 超出或接近图像边界
- 焦距 (fx, fy) 尺度错误（约2倍）
- 反投影的3D点坐标完全错误
- overlap 计算结果不准确

### 修复方案

现在代码会：

1. **优先使用深度内参**：
   ```python
   depth_intrinsic_path = scene_root / 'intrinsic' / 'intrinsic_depth.txt'
   if depth_intrinsic_path.exists():
       K_depth = np.loadtxt(depth_intrinsic_path)
   ```

2. **回退策略**（如果深度内参不存在）：
   ```python
   # 从彩色内参按分辨率比例缩放
   scale_w = 640 / 1296  # ≈ 0.494
   scale_h = 480 / 968   # ≈ 0.496
   K_depth = K_color * scale
   ```

### 验证

检查你的数据集是否有深度内参：

```bash
# 检查是否有 intrinsic_depth.txt
find /path/to/scannet -name "intrinsic_depth.txt" | head -5

# 对比两个内参
cat scene0000_00/intrinsic/intrinsic_color.txt
cat scene0000_00/intrinsic/intrinsic_depth.txt
```

### 影响

- ✅ 修复后深度 overlap 计算正确
- ✅ 3D反投影坐标准确
- ✅ 内参和深度图分辨率匹配
- 📊 overlap 数值可能与修复前有显著差异（这是正确的）

### 相关文件

- 修复位置：`compute_overlap_with_depth()` 函数
- 文件：`third_party/accelerated_features/modules/eval/scannet1500_dataset.py`
- 行数：76-225

