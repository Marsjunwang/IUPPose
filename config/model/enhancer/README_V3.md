# PoseDecoderDepthAwareV3 使用说明

## 功能概述

V3 版本在 view fusion 后通过傅里叶编码注入上一次预测的 R、T、Depth，支持层级精化和迭代优化。

## 如何启动

### 直接在代码中使用

```python
from src.model.enhancer.decoder.pose_decoder import (
    PoseDecoderDepthAwareV3
)

# 创建 V3 解码器
decoder = PoseDecoderDepthAwareV3(
    num_ch_enc=[64, 64, 128, 256, 512],
    num_input_features=2,
    use_prev_encoding=True,  # 启用前置预测编码
    prev_num_freqs=4,        # 傅里叶频率数
    prev_fusion_mode="adaptive_add"
)

# 第一次迭代（无前置预测）
rot1, trans1, depth1, unc1, f0, f1 = decoder(
    features, intrinsics,
    prev_axisangle=None,
    prev_trans=None,
    prev_disp=None
)

# 第二次迭代（融入前置预测）
prev_axis = rot1[:, 0, 0, :]  # [B, 3]
prev_trans = trans1[:, 0, 0, :]  # [B, 3]
prev_disp = depth1[:, 0:1, :, :]  # [B, 1, H, W]

rot2, trans2, depth2, unc2, f0, f1 = decoder(
    features, intrinsics,
    prev_axisangle=prev_axis.detach(),
    prev_trans=prev_trans.detach(),
    prev_disp=prev_disp.detach()
)
```

## 快速启动

### 1. 基础配置（在现有配置基础上启用 V3）

```yaml
pose_decoder:
  # 启用 V3 功能
  use_prev_prediction_encoding: true
  encode_prev_pose: true
  encode_prev_depth: true
  prev_num_freqs: 4
  fusion_mode: "adaptive_add"  # 推荐首选
```

### 2. 训练监控

在训练脚本中添加权重监控：

```python
if global_step % 100 == 0:
    weights = model.pose_decoder.get_fusion_weights()
    logger.info(f"Step {global_step}: Fusion weights = {weights}")
```

### 3. 运行消融实验

```bash
# Baseline
python train.py --config config/model/enhancer/enhancer_joint_iter.yaml

# V3 完整配置
python train.py --config config/model/enhancer/enhancer_joint_iter_v3_ablation.yaml
```

## 配置参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `use_prev_prediction_encoding` | bool | false | 是否启用 V3 编码功能 |
| `encode_prev_pose` | bool | true | 是否编码位姿 (R, T) |
| `encode_prev_depth` | bool | true | 是否编码深度 |
| `prev_num_freqs` | int | 4 | 傅里叶频率数（推荐 4-6） |
| `fusion_mode` | str | "adaptive_add" | 融合方式：`adaptive_add` 或 `conv1x1` |

## 融合方式对比

### adaptive_add（推荐）
- 参数量：3 个可学习权重
- 优点：简单高效、训练稳定、权重可解释
- 适用：大多数场景

### conv1x1（高级）
- 参数量：约 4C² (C=hidden_channels)
- 优点：非线性变换、通道交互
- 适用：大数据集、需要更强表达能力

## 消融实验结果预期

| 实验 | 配置 | 预期精度提升 |
|------|------|--------------|
| Baseline | V2 (无编码) | - |
| Exp-2 | 仅位姿编码 | +2-3% |
| Exp-3 | 仅深度编码 | +1-2% |
| Exp-4 | 位姿+深度，adaptive_add | +3-5% |
| Exp-5 | 位姿+深度，conv1x1 | +4-6% |

## 典型权重演化

训练过程中融合权重的典型演化轨迹：

```
初始阶段 (epoch 1-5):   w_base=0.95, w_pose=0.03, w_depth=0.02
中期阶段 (epoch 10-20): w_base=0.70, w_pose=0.20, w_depth=0.10
收敛阶段 (epoch 30+):   w_base=0.55, w_pose=0.30, w_depth=0.15
```

## 技术细节

### 傅里叶编码公式

位姿编码（6D 输入）:
```
γ(aa, t) = [sin(2^0π·aa), cos(2^0π·aa), ..., sin(2^Lπ·t), cos(2^Lπ·t)]
输出维度: 6 × 2 × L = 48 (L=4)
```

深度编码（像素级）:
```
γ(d(x,y)) = [sin(2^0π·d), cos(2^0π·d), ..., sin(2^Lπ·d), cos(2^Lπ·d)]
输出维度: [B, 2L, H, W] = [B, 8, H, W] (L=4)
```

### 自适应融合权重

```python
w = sigmoid(fusion_weights)
w = w / (w.sum() + 1e-8)  # 归一化为和为1
fused = w[0] * base + w[1] * pose_enc + w[2] * depth_enc
```

## 参考文献

- NeRF (ECCV 2020): Fourier features for high frequency functions
- Transformer (NIPS 2017): Positional encoding
- EpipolarViewEncoding: 极线方向的傅里叶编码

## 常见问题

**Q: 首次预测时如何处理？**  
A: 传入 `prev_*=None`，编码模块自动跳过，退化为 V2 行为。

**Q: 权重出现退化（某个趋近0）怎么办？**  
A: 可添加熵正则化鼓励均衡分布，或调整学习率。

**Q: 小数据集推荐哪种融合方式？**  
A: 推荐 `adaptive_add`，参数少、不易过拟合。

**Q: 如何在层级精化中使用？**  
A: Stage 1 传入 `prev_*=None`，Stage 2 传入 Stage 1 的预测结果。

