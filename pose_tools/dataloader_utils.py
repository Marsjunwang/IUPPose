"""
数据加载工具函数，用于分布式训练的数据划分。
Adapted from LoFTR: https://github.com/zju3dv/LoFTR
"""
import numpy as np


def get_local_split(items: list,
                    world_size: int,
                    rank: int,
                    seed: int) -> np.ndarray:
    """
    将数据集划分给不同的 GPU rank。
    每个 rank 只加载数据集的一个子集，减少内存开销。

    Args:
        items: 数据项列表（如场景名列表）
        world_size: 总进程数（GPU 数量）
        rank: 当前进程的 rank
        seed: 随机种子，用于打乱和填充

    Returns:
        分配给当前 rank 的数据项数组
    """
    n_items = len(items)
    # 使用固定种子打乱数据
    items_permute = np.random.RandomState(seed).permutation(items)

    if n_items % world_size == 0:
        padded_items = items_permute
    else:
        # 如果不能整除，用随机采样填充
        padding = np.random.RandomState(seed).choice(
            items,
            world_size - (n_items % world_size),
            replace=True
        )
        padded_items = np.concatenate([items_permute, padding])
        assert len(padded_items) % world_size == 0, (
            f'len(padded_items): {len(padded_items)}; '
            f'world_size: {world_size}; '
            f'len(padding): {len(padding)}'
        )

    # 分配给当前 rank
    n_per_rank = len(padded_items) // world_size
    local_items = padded_items[n_per_rank * rank: n_per_rank * (rank + 1)]

    return local_items

