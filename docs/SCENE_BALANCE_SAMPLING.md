# 场景平衡采样（Scene Balance Sampling）

基于 LoFTR 的场景平衡采样策略，用于 ScanNet 数据集的训练。

## 核心思想

传统的数据采样方式会将所有场景的所有样本混合后随机采样，这导致：
- **场景不平衡**：大场景（样本多）主导训练，小场景（样本少）很少被采样
- **过拟合风险**：模型可能对大场景过拟合，泛化能力差

场景平衡采样通过以下方式解决：
- 每个场景采样**固定数量**的样本（如 200 个）
- 所有场景权重**相等**，无论场景大小
- 分布式训练时，不同 GPU 处理**不同的场景子集**

## 文件说明

- `sampler.py`: `RandomConcatSampler` 实现
- `dataloader_utils.py`: `get_local_split` 函数，用于多 GPU 场景划分
- `train_posenet.py`: 添加了 `make_scannet_dataloader_scene_balance` 函数
- `scene_balance_sampling_example.py`: 使用示例和配置说明

## 快速开始

### 基本使用

```python
from pose_tools.train_posenet import (
    make_scannet_dataloader_scene_balance
)

# 创建场景平衡采样的 DataLoader
train_loader = make_scannet_dataloader_scene_balance(
    scannet_root="/path/to/scannet",
    batch_size=8,
    num_workers=4,
    distributed=True,        # 是否分布式训练
    rank=0,                  # 当前 GPU rank
    world_size=4,            # 总 GPU 数
    seed=66,
    n_samples_per_subset=200,     # 每个场景采样 200 个样本
    subset_replacement=True,      # 有放回采样
    subset_shuffle=True,          # 打乱样本顺序
    repeat=1                      # 不重复
)
```

### 分布式训练示例

```python
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main_worker(rank, world_size):
    # 初始化进程组
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    
    # 创建 DataLoader（每个 GPU 处理不同场景）
    train_loader = make_scannet_dataloader_scene_balance(
        scannet_root="/path/to/scannet",
        batch_size=8,
        num_workers=4,
        distributed=True,
        rank=rank,
        world_size=world_size,
        seed=66,
        n_samples_per_subset=200
    )
    
    # 创建模型
    model = YourModel().cuda(rank)
    model = DDP(model, device_ids=[rank])
    
    # 训练循环
    for epoch in range(100):
        for batch in train_loader:
            # 训练代码
            pass

if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    torch.multiprocessing.spawn(
        main_worker,
        args=(world_size,),
        nprocs=world_size
    )
```

## 参数说明

### 场景平衡采样参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `n_samples_per_subset` | int | 200 | 每个场景每个 epoch 采样的样本数 |
| `subset_replacement` | bool | True | 场景内是否有放回采样 |
| `subset_shuffle` | bool | True | 采样后是否打乱样本顺序 |
| `repeat` | int | 1 | 重复采样次数 |

### 分布式训练参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `distributed` | bool | False | 是否启用分布式训练 |
| `rank` | int | 0 | 当前进程的 rank |
| `world_size` | int | 1 | 总进程数（GPU 数量）|
| `seed` | int | None | 随机种子 |

## 工作原理

### 1. 场景划分（多 GPU）

假设有 12 个场景，4 个 GPU：

```
所有场景: [scene_0, scene_1, ..., scene_11]

随机打乱后分配：
GPU 0: [scene_2, scene_5, scene_9]
GPU 1: [scene_0, scene_7, scene_11]
GPU 2: [scene_1, scene_4, scene_10]
GPU 3: [scene_3, scene_6, scene_8]
```

### 2. 场景平衡采样

每个 GPU 从其分配的场景中进行场景平衡采样：

```
GPU 0 的场景平衡采样：
- scene_2: 采样 200 个样本
- scene_5: 采样 200 个样本
- scene_9: 采样 200 个样本
→ 总共 600 个样本

如果某个场景样本不足 200，会重复采样；
如果超过 200，会随机选择 200 个。
```

### 3. 每个 Epoch 的流程

```
1. 从每个场景采样固定数量的样本
2. 合并所有场景的样本
3. 打乱样本顺序（如果 subset_shuffle=True）
4. 按 batch_size 分批
5. 送入模型训练
```

## 对比：普通采样 vs 场景平衡采样

### 普通采样（DistributedSampler）

```
场景1: 1000 个样本  →  采样约 500 个（占 50%）
场景2: 500 个样本   →  采样约 250 个（占 25%）
场景3: 200 个样本   →  采样约 100 个（占 10%）
场景4: 100 个样本   →  采样约 50 个（占 5%）
场景5: 200 个样本   →  采样约 100 个（占 10%）
--------------------------------------------
总共: 2000 个样本   →  采样约 1000 个
```

**问题**：场景1 主导训练，场景4 几乎没有影响。

### 场景平衡采样（RandomConcatSampler）

```
场景1: 1000 个样本  →  采样 200 个（占 20%）
场景2: 500 个样本   →  采样 200 个（占 20%）
场景3: 200 个样本   →  采样 200 个（占 20%）
场景4: 100 个样本   →  采样 200 个（占 20%，重复采样）
场景5: 200 个样本   →  采样 200 个（占 20%）
--------------------------------------------
总共: 2000 个样本   →  采样 1000 个
```

**优点**：所有场景权重相等，训练更加平衡。

## 推荐配置

基于 LoFTR 论文的配置：

```python
config = {
    "n_samples_per_subset": 200,
    "subset_replacement": True,
    "subset_shuffle": True,
    "repeat": 1,
    "min_overlap_score": 0.4,
    "seed": 66
}
```

## 注意事项

1. **内存优化**：分布式训练时，每个 GPU 只加载部分场景的数据，
   显著减少内存占用

2. **随机种子**：确保设置 `seed` 参数以保证可复现性

3. **调试**：使用 `max_scenes` 参数限制加载的场景数量，
   便于快速调试

4. **Epoch 长度**：
   ```
   epoch_length = n_scenes × n_samples_per_subset × repeat
   batches_per_epoch = epoch_length / batch_size
   ```

## 参考资料

- LoFTR 论文: [LoFTR: Detector-Free Local Feature Matching with 
  Transformers](https://arxiv.org/abs/2104.00680)
- LoFTR 代码: https://github.com/zju3dv/LoFTR

