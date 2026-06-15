# MegaDepth 训练集与测试集重合检测

## 功能说明

此脚本用于检测 MegaDepth 训练集与 MegaDepth1500 测试集之间是否存在重合的图像对，确保数据集划分的正确性。

**主要功能**:
- **Overlap Score 过滤**: 支持基于 overlap score 的过滤
- **Train List 过滤**: 支持基于 `train_list.txt` 的场景过滤（与训练时完全一致）

## 使用方法

### 方法1: 直接运行Python脚本

```bash
# 使用环境变量 MEGADEPTH_ROOT (默认启用 train_list 过滤)
export MEGADEPTH_ROOT="/path/to/xfeat_data"
python pose_tools/check_megadepth_overlap.py

# 或者通过命令行参数指定
python pose_tools/check_megadepth_overlap.py \
    --megadepth_root /path/to/xfeat_data \
    --output_file overlap_report.txt

# 自定义 overlap 过滤范围 (默认 [0.3, 1.0))
python pose_tools/check_megadepth_overlap.py \
    --megadepth_root /path/to/xfeat_data \
    --min_overlap 0.3 \
    --max_overlap 0.7

# 禁用 train_list 过滤 (使用所有场景)
python pose_tools/check_megadepth_overlap.py \
    --megadepth_root /path/to/xfeat_data \
    --no_train_list
```

### 方法2: 使用便捷脚本

```bash
# 默认启用 train_list 过滤
bash pose_tools/check_overlap.sh

# 自定义 overlap 范围，启用 train_list
bash pose_tools/check_overlap.sh 0.3 0.7

# 禁用 train_list 过滤
bash pose_tools/check_overlap.sh 0.3 1.0 no_train_list
```

## 参数说明

- `--megadepth_root`: MegaDepth 数据集根目录
- `--output_file`: 输出报告文件路径 (默认: `megadepth_overlap_report.txt`)
- `--min_overlap`: 训练集最小 overlap score (默认: `0.3`)
- `--max_overlap`: 训练集最大 overlap score (默认: `1.0`)
- `--use_train_list`: 使用 train_list.txt 过滤场景 (默认启用)
- `--no_train_list`: 禁用 train_list.txt 过滤，使用所有场景

**注意**: 
- `min_overlap` 和 `max_overlap` 应与训练时的配置保持一致
- `use_train_list` 应与训练配置一致（推荐启用）

## 输出说明

脚本会生成一个文本报告（默认为 `megadepth_overlap_report.txt`），包含以下信息：

```
======================================================================
MegaDepth 训练集与测试集重合检测报告
======================================================================

训练集统计：
  - 场景数量: X
  - 图像对总数 (含重复): Y
  - 唯一图像对数量: Z

Train List 过滤：
  - 状态: 启用 (train_list.txt)
  - 已排除场景: N 个

Overlap 过滤设置：
  - 过滤范围: [0.3, 1.0)
  - 已过滤图像对: N 个 (不在范围内)

训练集 Overlap Score 统计 (过滤后)：
  - 均值: 0.XXXX
  - 中位数: 0.XXXX
  - 最小值: 0.XXXX
  - 最大值: 0.XXXX

Overlap Score 分布 (过滤后)：
  - 0.0-0.3:     0 (  0.00%)
  - 0.3-0.5:  XXXX ( XX.XX%)
  - 0.5-0.7:  XXXX ( XX.XX%)
  - 0.7-1.0:  XXXX ( XX.XX%)

测试集统计：
  - 图像对总数: 1500

重合检测结果：
  - 重合图像对数量: N
  - 重合比例: X.XX%

✓ 未发现重合，数据集划分正确!
或
⚠️  警告: 发现训练集与测试集重合!

重合图像对列表：
   1. scene_id/image0 <-> scene_id/image1
   2. ...
======================================================================
```

## 技术细节

### Train List 过滤

脚本支持基于 `train_list.txt` 的场景过滤，与训练时的逻辑完全一致：

```python
# 在 train_posenet.py 和 check_megadepth_overlap.py 中的过滤逻辑
if use_train_list:
    with open(train_list_path, "r") as f:
        train_scenes = set(
            line.strip().split()[0] for line in f if line.strip()
        )
    
    # 只保留在 train_list 中的场景
    npz_paths = [
        path for path in all_npz_paths
        if Path(path).stem in train_scenes
    ]
```

**数据集划分**:
- `train_list.txt`: 368 个场景
- `val_list.txt`: 5 个场景
- `test_list.txt`: 24 个场景

这确保了检测时使用的训练集与实际训练时完全一致。

### Overlap Score 过滤

脚本支持基于 overlap score 的过滤，与 MegaDepthDataset 训练时的过滤逻辑保持一致：

```python
# 在 megadepth.py 中的过滤逻辑
self.pair_infos = [
    pair_info for pair_info in self.pair_infos 
    if pair_info[1] > min_overlap_score and 
       pair_info[1] < max_overlap_score
]
```

默认设置:
- `min_overlap_score = 0.3`: 过滤掉 overlap 小于等于 0.3 的图像对
- `max_overlap_score = 1.0`: 过滤掉 overlap 大于等于 1.0 的图像对

这确保了检测时使用的训练集数据与实际训练时完全一致。

### 路径标准化

脚本会将不同格式的路径标准化为统一格式进行比较：

- 训练集路径示例: `phoenix/S6/zl548/MegaDepth_v1/0015/dense0/imgs/8589340.jpg`
- 测试集路径示例: `Undistorted_SfM/0015/images/205993922_4ad25ed386_o.jpg`
- 标准化格式: `0015/8589340` 或 `0015/205993922_4ad25ed386_o`

### 图像对匹配

- 使用 `frozenset` 实现无序匹配，即 (A, B) 和 (B, A) 被视为同一图像对
- 通过集合交集操作快速检测重合

## 预期结果

根据 LoFTR、XFeat 等工作的数据划分协议，MegaDepth1500 测试集应该与训练集完全不重合。

如果发现重合，可能存在以下问题：
- 数据集划分错误
- 训练集配置不正确
- 需要重新划分数据集

## 依赖

- Python 3.7+
- NumPy (用于加载 .npz 文件)
- 标准库: pathlib, json, glob, argparse

