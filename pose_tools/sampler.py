"""
RandomConcatSampler for scene-balanced sampling.
Adapted from LoFTR: https://github.com/zju3dv/LoFTR
"""
import torch
from torch.utils.data import Sampler, ConcatDataset


class RandomConcatSampler(Sampler):
    """
    Random sampler for ConcatDataset. 每个 epoch，从每个子数据集中
    采样 n_samples_per_subset 个样本。

    适用于场景平衡采样策略，确保每个场景（子数据集）被均匀采样。

    Args:
        data_source: ConcatDataset 实例
        n_samples_per_subset: 每个子数据集采样的样本数
        subset_replacement: 子数据集内是否有放回采样
        shuffle: 采样后是否打乱所有样本
        repeat: 重复采样次数（用于数据增强）
        seed: 随机种子
    """
    def __init__(self,
                 data_source: ConcatDataset,
                 n_samples_per_subset: int,
                 subset_replacement: bool = True,
                 shuffle: bool = True,
                 repeat: int = 1,
                 seed: int = None):
        if not isinstance(data_source, ConcatDataset):
            raise TypeError(
                "data_source should be torch.utils.data.ConcatDataset"
            )

        self.data_source = data_source
        self.n_subset = len(self.data_source.datasets)
        self.n_samples_per_subset = n_samples_per_subset
        self.n_samples = self.n_subset * self.n_samples_per_subset * repeat
        self.subset_replacement = subset_replacement
        self.repeat = repeat
        self.shuffle = shuffle
        self.generator = torch.manual_seed(seed) if seed is not None else None
        assert self.repeat >= 1

    def __len__(self):
        return self.n_samples

    def __iter__(self):
        indices = []
        # 从每个子数据集采样
        for d_idx in range(self.n_subset):
            low = (0 if d_idx == 0
                   else self.data_source.cumulative_sizes[d_idx - 1])
            high = self.data_source.cumulative_sizes[d_idx]

            if self.subset_replacement:
                # 有放回采样
                rand_tensor = torch.randint(
                    low, high, (self.n_samples_per_subset,),
                    generator=self.generator, dtype=torch.int64
                )
            else:
                # 无放回采样
                len_subset = len(self.data_source.datasets[d_idx])
                rand_tensor = (
                    torch.randperm(len_subset, generator=self.generator)
                    + low
                )
                if len_subset >= self.n_samples_per_subset:
                    rand_tensor = rand_tensor[:self.n_samples_per_subset]
                else:
                    # 不足的部分用有放回采样填充
                    rand_tensor_replacement = torch.randint(
                        low, high,
                        (self.n_samples_per_subset - len_subset,),
                        generator=self.generator, dtype=torch.int64
                    )
                    rand_tensor = torch.cat(
                        [rand_tensor, rand_tensor_replacement]
                    )
            indices.append(rand_tensor)

        indices = torch.cat(indices)

        if self.shuffle:
            # 打乱采样的数据集（来自多个子集）
            rand_tensor = torch.randperm(
                len(indices), generator=self.generator
            )
            indices = indices[rand_tensor]

        # 重复采样（可用于 RepeatAugmentation 或纯重复采样）
        if self.repeat > 1:
            repeat_indices = [
                indices.clone() for _ in range(self.repeat - 1)
            ]
            if self.shuffle:
                def _choice(x):
                    return x[torch.randperm(
                        len(x), generator=self.generator
                    )]
                repeat_indices = list(map(_choice, repeat_indices))
            indices = torch.cat([indices, *repeat_indices], 0)

        assert indices.shape[0] == self.n_samples
        return iter(indices.tolist())

