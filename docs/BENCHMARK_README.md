# PoseNet 详细性能分析工具

本工具用于详细分析 PoseNet 模型各个模块的耗时占比，帮助定位性能瓶颈。

## 功能特性

- ✅ 完整的推理速度测试（FPS、延迟统计）
- ✅ 精度评估（mAcc@5/10/20, AUC 等）
- ✅ **详细的模块级性能分析**
- ✅ 自动生成可视化图表
- ✅ 支持 FP16/BF16 混合精度
- ✅ 输出 JSON 格式的详细统计

## 分析的模块

### 核心模块
- `encoder` - 特征编码器（backbone）
- `decoder_rotation_coarse` - 粗粒度旋转预测
- `decoder_rotation_fine` - 精细旋转预测（可选）
- `decoder_final` - 最终位姿解码器

### 特征处理模块
- `feat_fusion` - 特征融合模块
- `feat_attn` - 特征注意力
- `feature_warping` - **特征 Warping 操作（单应变换）**
- `upsample_fuse` - **上采样和特征融合**
- `adjacent_fuse_lvl*` - 相邻层特征融合（多层）
- `view_interact_lvl*` - 视图交互模块（多层）

### 增强模块
- `trans_ccl` - CCL 增强模块
- `trans_flow_encoder` - 光流编码器
- `depth_branch` - 深度分支
- `group_feat_interact_rot` - 旋转分组特征交互
- `group_feat_interact_trans` - 平移分组特征交互

## 快速开始

### 1. 快速性能分析（推荐用于调试）

```bash
./scripts/quick_profile.sh <checkpoint_path>
```

- 20 次 warmup + 50 次 benchmark
- 约 2-3 分钟完成
- 适合快速迭代和调试

### 2. 完整性能测试

```bash
./scripts/run_benchmark_detailed.sh <checkpoint_path> <output_dir> <use_amp> <amp_dtype>
```

参数说明:
- `checkpoint_path`: 模型权重路径
- `output_dir`: 输出目录（可选）
- `use_amp`: 是否使用混合精度（true/false，默认 false）
- `amp_dtype`: 混合精度类型（float16/bfloat16，默认 float16）

示例:
```bash
# FP32 测试
./scripts/run_benchmark_detailed.sh checkpoints/model.ckpt

# FP16 测试
./scripts/run_benchmark_detailed.sh checkpoints/model.ckpt outputs/fp16_test true float16

# BF16 测试
./scripts/run_benchmark_detailed.sh checkpoints/model.ckpt outputs/bf16_test true bfloat16
```

### 3. 手动运行（完全自定义）

```bash
python pose_tools/benchmark_posenet.py \
    +experiment=acid_enhancer \
    checkpointing.load=<checkpoint_path> \
    model/enhancer=enhancer_hier_homo_ff \
    benchmark.warmup_iters=10 \
    benchmark.benchmark_iters=100 \
    benchmark.use_amp=false
```

## 输出文件

运行完成后，会在输出目录生成以下文件:

1. **benchmark_results.json** - 完整的测试结果
   - 速度指标（FPS、延迟等）
   - 精度指标（mAcc、AUC 等）
   - 所有模块的详细耗时

2. **module_timings.json** - 模块耗时详情
   - 仅包含模块级统计
   - 便于后续分析

3. **module_timings.png** - 耗时可视化图表
   - 绝对耗时（毫秒）
   - 相对占比（百分比）
   - 按耗时排序

4. **posenet_eval_megadepth.json** - 精度评估详情

## 结果解读

### 控制台输出示例

```
==============================================================
Benchmark Results
==============================================================
Precision: FP32
Mean inference time: 45.23 ms
Std inference time:  2.15 ms
Median time:         44.98 ms
95th percentile:     48.76 ms
Throughput (FPS):    22.11
--------------------------------------------------------------
Module Timing Breakdown (详细耗时分析):
--------------------------------------------------------------

核心编码器:
  encoder                       :   12.34ms (27.3%)

旋转预测模块:
  decoder_rotation_coarse       :    8.76ms (19.4%)
  decoder_rotation_fine         :    3.21ms ( 7.1%)

平移预测模块:
  decoder_final                 :    6.54ms (14.5%)
  trans_ccl                     :    2.10ms ( 4.6%)
  trans_flow_encoder            :    0.45ms ( 1.0%)

特征处理模块:
  feat_attn                     :    4.32ms ( 9.6%)
  adjacent_fuse_lvl-2           :    1.89ms ( 4.2%)
  view_interact_lvl-2           :    1.23ms ( 2.7%)
  adjacent_fuse_lvl-1           :    0.98ms ( 2.2%)

其他模块:
  depth_branch                  :    1.56ms ( 3.4%)
  
  其他开销(未统计)               :    1.85ms ( 4.1%)
==============================================================
```

### 性能分析建议

1. **查看占比最高的模块** - 重点优化耗时最多的前 3-5 个模块
2. **检查 "其他开销"** - 如果占比超过 10%，可能存在：
   - 数据传输开销（CPU-GPU）
   - 内存分配/拷贝
   - 未被追踪的小模块

3. **对比不同精度** - FP16/BF16 通常能带来 1.5-2x 加速
4. **关注 std** - 标准差过大说明性能不稳定

## 高级用法

### 分析特定配置

修改模型配置来测试不同的架构：

```bash
python pose_tools/benchmark_posenet.py \
    +experiment=acid_enhancer \
    model.enhancer.pose_enhancer.depth_branch=false \
    model.enhancer.pose_enhancer.feat_attn=null \
    ...
```

### 导出分析结果

使用 jq 提取关键信息:

```bash
# 查看所有模块耗时（按占比排序）
cat outputs/xxx/module_timings.json | jq -r 'to_entries | 
    map(select(.key | endswith("_pct"))) | 
    sort_by(.value) | reverse | 
    .[] | "\(.key): \(.value)%"'

# 提取速度指标
cat outputs/xxx/benchmark_results.json | jq '{
    fps: .fps,
    mean_ms: .mean_time_ms,
    accuracy: .macc
}'
```

## 常见问题

### Q: 为什么模块耗时加起来小于总耗时？

A: 有以下几种可能：
1. 存在未被追踪的小模块或辅助操作
2. Hook 本身有少量开销
3. Python 层面的调度和同步开销

### Q: FP16 测试精度下降怎么办？

A: 
1. 尝试使用 BF16（更稳定）
2. 检查关键模块是否适合低精度
3. 考虑混合精度策略（敏感层保持 FP32）

### Q: 如何优化特定模块？

A: 参考优化策略：
- **Encoder**: 考虑更轻量的 backbone（MobileNet、EfficientNet）
- **Decoder**: 减少 stride、降低特征分辨率
- **Attention**: 使用 Flash Attention、减少 head 数量
- **Fusion**: 简化融合策略、减少层数

## 相关工具

- `eval_posenet.py` - 精度评估（无性能分析）
- `train_posenet.py` - 模型训练
- `auc_fps.py` - AUC-FPS 曲线分析



