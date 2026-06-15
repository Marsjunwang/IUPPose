ScanNet 验证集评测说明
=======================

## 目的
在训练集的验证集上评测模型，判断性能差是泛化问题还是模型/配置问题：
- 验证集好 + 测试集差 → 泛化问题
- 验证集差 + 测试集差 → 模型/配置问题

## 使用方法

### 1. 运行验证集评测
cd /mnt/data/jun.wang03/IUPPose
bash pose_tools/eval_scannet_val.sh

### 2. 查看结果
cat outputs/posenet_scannet_eval_val/posenet_eval_scannet_val.json

### 3. 对比验证集与测试集
python pose_tools/compare_val_test.py

或指定文件路径：
python pose_tools/compare_val_test.py \
    outputs/posenet_scannet_eval_val/posenet_eval_scannet_val.json \
    outputs/posenet_scannet_eval_v3/posenet_eval_scannet1500.json

## 快速测试（限制场景数）
如果想快速验证，可以修改 eval_posenet_lib.py 中的：
evaluate_posenet_on_scannet_val(..., max_samples=50)

## 文件说明
- eval_scannet_val.py: 验证集评测脚本
- eval_scannet_val.sh: Shell 启动脚本
- compare_val_test.py: 验证集/测试集对比工具
- eval_posenet_lib.py: 包含 _build_scannet_val_loader 和 
  evaluate_posenet_on_scannet_val 函数

## 预期结果
| 场景 | 验证集性能 | 测试集性能 | 诊断 |
|------|-----------|-----------|------|
| A    | >70%      | <50%      | 泛化问题 |
| B    | <50%      | <50%      | 模型/配置问题 |
| C    | 50-70%    | <50%      | 轻度泛化问题 |


