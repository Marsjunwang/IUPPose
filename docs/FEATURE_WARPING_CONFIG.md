# 特征 Warping 配置说明

## 功能描述

在 PoseHierarchicalHomoEnhancer 中，`_get_wrapped_features` 方法使用旋转矩阵对特征进行几何warping，以提高姿态估计的精度。现在可以通过配置项关闭此功能。

## 配置方法

### 方法 1：通过配置文件

在 Hydra 配置文件中添加或修改：

```yaml
model:
  enhancer:
    pose_enhancer:
      enable_feature_warping: false  # 关闭特征warping
      # enable_feature_warping: true   # 启用特征warping（默认）
```

### 方法 2：通过命令行参数

```bash
python train_posenet.py \
    model.enhancer.pose_enhancer.enable_feature_warping=false \
    # ... 其他参数
```

## 默认行为

- **默认值**：`true`（启用）
- **兼容性**：为保持向后兼容，未指定此参数时默认启用特征warping

## 影响范围

该配置影响以下方法：
- `_get_wrapped_features`：前向方向的特征warping (0->1)
- `_get_wrapped_features_reverse`：反向方向的特征warping (1->0)

当禁用时：
- 所有 `_get_wrapped_features` 调用直接返回原始特征
- 不进行任何几何变换
- 可能降低姿态估计精度，但减少计算开销

## 使用场景

**启用特征warping（默认）**：
- 需要高精度姿态估计
- 训练阶段（利用GT旋转进行特征对齐）
- 测试阶段（利用预测旋转进行特征对齐）

**禁用特征warping**：
- 调试模型性能瓶颈
- 消融实验：评估特征warping的贡献
- 减少计算复杂度
- 快速推理场景

## 代码实现

```python
# 在 PoseEnhancerCfg 中添加
class PoseEnhancerCfg:
    # ... 其他配置 ...
    enable_feature_warping: bool | None  # 新增配置项

# 在 _init_model 中读取
self.enable_feature_warping = bool(
    getattr(cfg, "enable_feature_warping", True)
)

# 在 _get_wrapped_features 中检查
def _get_wrapped_features(self, pose_features, intrinsics, axisangle, R_gt=None):
    if not getattr(self, 'enable_feature_warping', True):
        return pose_features, None
    # ... 正常的warping逻辑
```

## 示例

### 完整训练命令（禁用特征warping）

```bash
torchrun --nproc_per_node=4 --master_port=29500 ./pose_tools/train_posenet.py \
    +experiment=acid_enhancer \
    output_dir=posenet_scannet_no_warping \
    seed=42 \
    posenet_train=scannet \
    posenet_train.training_res=[800,608] \
    model/enhancer=enhancer_hier_homo_ff \
    model.enhancer.pose_enhancer.enable_feature_warping=false \
    posenet_train.optimizer.lr=2.e-4
```

## 注意事项

1. **性能影响**：禁用特征warping可能显著降低姿态估计精度
2. **消融实验**：建议先在验证集上评估影响后再决定是否禁用
3. **兼容性**：此配置仅适用于 PoseHierarchicalHomoEnhancer 及其子类
4. **调试建议**：可结合 TensorBoard 日志观察禁用前后的loss和精度变化








