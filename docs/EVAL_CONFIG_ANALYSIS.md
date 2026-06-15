# 训练与评测配置差异分析报告

## 问题诊断

### 原因 1: 评测数据集不一致 ⚠️ **主要原因**

```bash
# 训练时评测的数据集 (配置文件 config/posenet_train/scannet.yaml)
eval_dataset: scannet  # 评测 ScanNet1500

# 原评测脚本缺少此参数，默认使用
eval_dataset: megadepth  # ❌ 错误！评测的是 MegaDepth1500
```

**影响**: 评测了完全不同的数据集，结果不可比较。

### 原因 2: 模型配置不一致

#### 2.1 深度分支设置不同

```bash
# 训练配置
model.enhancer.pose_enhancer.depth_branch=true  ✓

# 原评测配置 (benchmark)
model.enhancer.pose_enhancer.depth_branch=false  ✗
```

#### 2.2 特征注意力配置缺失

```bash
# 训练配置
model.enhancer.pose_enhancer.feat_attn.use_attn_pos_enc=true
model.enhancer.pose_enhancer.feat_attn.attn_pos_enc_mode=weighted

# 原评测配置
# ❌ 缺失这些配置
```

## 性能对比

### 训练时评测 (ScanNet1500, step 120000)

```json
{
  "rot_deg_mean": 7.72°,
  "trans_deg_mean": 11.80°,
  "maa_auc": {
    "auc@5": 10.5%,
    "auc@10": 28.5%,
    "auc@20": 51.5%
  },
  "macc": {
    "mAcc@5": 29.7%,
    "mAcc@10": 60.0%,
    "mAcc@20": 83.5%
  }
}
```

### 原评测脚本 (错误配置)

```json
{
  "数据集": "MegaDepth1500 (错误!)",
  "rot_deg_mean": 11.35°,
  "trans_deg_mean": 46.34°,
  "maa_auc": {
    "auc@5": 0.1%,
    "auc@10": 1.1%,
    "auc@20": 5.1%
  },
  "macc": {
    "mAcc@5": 0.6%,
    "mAcc@10": 3.7%,
    "mAcc@20": 15.3%
  }
}
```

## 修复方案

### 已修复的关键配置

1. **添加数据集指定**
   ```bash
   eval_dataset=scannet
   ```

2. **修复深度分支**
   ```bash
   model.enhancer.pose_enhancer.depth_branch=true
   ```

3. **添加特征注意力配置**
   ```bash
   model.enhancer.pose_enhancer.feat_attn.use_attn_pos_enc=true
   model.enhancer.pose_enhancer.feat_attn.attn_pos_enc_mode=weighted
   ```

## 完整配置对比表

| 配置项 | 训练 | 原评测 | 修复后评测 |
|--------|------|--------|------------|
| **数据集** | ScanNet1500 | MegaDepth1500 ❌ | ScanNet1500 ✓ |
| **depth_branch** | true | false ❌ | true ✓ |
| **feat_attn.use_attn_pos_enc** | true | 缺失 ❌ | true ✓ |
| **feat_attn.attn_pos_enc_mode** | weighted | 缺失 ❌ | weighted ✓ |
| **pose_decoder.name** | pose_decoder_depth_aware | 一致 ✓ | 一致 ✓ |
| **feat_index** | -1 | -1 ✓ | -1 ✓ |
| **adapter_k** | 2 | 2 ✓ | 2 ✓ |
| **stride** | [2,1,1] | [2,1,1] ✓ | [2,1,1] ✓ |
| **use_rot_context** | true | true ✓ | true ✓ |
| **predict_rot_uncertainty** | true | true ✓ | true ✓ |
| **view_fused_dict.type** | conv3d_efficient | conv3d_efficient ✓ | conv3d_efficient ✓ |

## 使用说明

```bash
# 正确的评测脚本
bash pose_tools/eval_scannet_v3.sh
```

评测结果应该与训练时的评测结果接近：
- mAcc@5: ~30%
- mAcc@10: ~60%
- mAcc@20: ~83%







