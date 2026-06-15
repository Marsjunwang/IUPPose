"""
场景平衡采样示例

演示如何使用 RandomConcatSampler 进行场景平衡采样训练。
"""
import torch
from pose_tools.train_posenet import make_scannet_dataloader_scene_balance


def train_with_scene_balance():
    """
    使用场景平衡采样训练的示例
    """
    # ========== 配置参数 ==========
    
    # 数据路径
    scannet_root = "/path/to/scannet"
    
    # 训练参数
    batch_size = 8
    num_workers = 4
    
    # 分布式训练参数
    distributed = torch.cuda.device_count() > 1
    rank = 0  # 当前进程的 rank（分布式训练时由 DDP 设置）
    world_size = torch.cuda.device_count()
    
    # 随机种子
    seed = 66
    
    # 场景平衡采样参数（参考 LoFTR 配置）
    n_samples_per_subset = 200  # 每个场景每个 epoch 采样 200 个样本
    subset_replacement = True   # 场景内有放回采样
    subset_shuffle = True       # 采样后打乱样本
    repeat = 1                  # 不重复采样
    
    # 数据过滤参数
    min_overlap_score = 0.4
    img_resize = (640, 480)  # 或 None 保持原始大小
    
    # ========== 创建 DataLoader ==========
    
    # 方式1：使用场景平衡采样（推荐用于训练）
    train_loader = make_scannet_dataloader_scene_balance(
        scannet_root=scannet_root,
        batch_size=batch_size,
        num_workers=num_workers,
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        seed=seed,
        min_overlap_score=min_overlap_score,
        img_resize=img_resize,
        n_samples_per_subset=n_samples_per_subset,
        subset_replacement=subset_replacement,
        subset_shuffle=subset_shuffle,
        repeat=repeat,
        max_scenes=None  # None 表示加载所有场景，可设置为小数字用于调试
    )
    
    print(f"DataLoader created:")
    print(f"  - Samples per epoch: {len(train_loader.dataset)}")
    print(f"  - Batches per epoch: {len(train_loader)}")
    print(f"  - Scenes: {len(train_loader.dataset.datasets)}")
    
    # ========== 训练循环 ==========
    
    model = ...  # 你的模型
    optimizer = ...  # 你的优化器
    
    for epoch in range(100):
        for batch in train_loader:
            # batch 包含:
            # - image0, image1: [B, 3, H, W]
            # - K0, K1: [B, 3, 3] 相机内参
            # - T_0to1: [B, 4, 4] 相对位姿
            # - depth0, depth1: [B, H, W] 深度图（如果有）
            # - ...
            
            # 前向传播
            outputs = model(batch)
            
            # 计算损失
            loss = ...
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def compare_sampling_strategies():
    """
    对比不同采样策略的区别
    """
    print("=" * 80)
    print("采样策略对比")
    print("=" * 80)
    
    print("\n1. 普通 DistributedSampler（原有方法）")
    print("   特点：")
    print("   - 将所有数据（所有场景的所有样本）打乱后分配给各 GPU")
    print("   - 大场景的样本会占主导地位")
    print("   - 小场景的样本可能很少被采样到")
    print("   问题：")
    print("   - 场景不平衡：某些场景样本很多，某些很少")
    print("   - 可能导致模型对大场景过拟合")
    
    print("\n2. RandomConcatSampler（场景平衡采样）")
    print("   特点：")
    print("   - 每个场景采样固定数量的样本（如 200 个）")
    print("   - 所有场景权重相等，无论场景大小")
    print("   - 分布式训练时，不同 GPU 处理不同的场景子集")
    print("   优点：")
    print("   - 场景平衡：每个场景贡献相同数量的样本")
    print("   - 提高泛化能力：模型见到更多样化的场景")
    print("   - 减少内存：每个 GPU 只加载部分场景的数据")
    
    print("\n3. 分布式训练中的场景划分")
    print("   - GPU 0: 处理 scene_0, scene_3, scene_6, ...")
    print("   - GPU 1: 处理 scene_1, scene_4, scene_7, ...")
    print("   - GPU 2: 处理 scene_2, scene_5, scene_8, ...")
    print("   每个 GPU 从其分配的场景中进行场景平衡采样")
    
    print("\n" + "=" * 80)


def recommended_config():
    """
    推荐的配置参数（基于 LoFTR 的经验）
    """
    config = {
        # 场景平衡采样参数
        "n_samples_per_subset": 200,
        # 说明：每个场景每个 epoch 采样 200 个样本
        # - 如果场景有 1000 个样本对，每个 epoch 随机采样其中 200 个
        # - 如果场景只有 50 个样本对，会重复采样达到 200 个
        
        "subset_replacement": True,
        # 说明：场景内有放回采样
        # - True: 同一个样本可能在同一个 epoch 被多次采样
        # - False: 每个样本在同一个 epoch 最多被采样一次
        # 推荐：True（增加随机性，防止过拟合）
        
        "subset_shuffle": True,
        # 说明：采样后是否打乱样本顺序
        # 推荐：True（打破场景之间的顺序关系）
        
        "repeat": 1,
        # 说明：重复采样次数
        # - 1: 不重复
        # - 2: 将采样的数据重复使用 2 次（相当于 epoch 翻倍）
        # 推荐：1（除非需要 RepeatAugmentation）
        
        # 数据加载参数
        "batch_size": 8,
        "num_workers": 4,
        
        # 数据过滤参数
        "min_overlap_score": 0.4,
        # 说明：过滤掉重叠分数低于 0.4 的样本对
        
        # 随机种子
        "seed": 66,
        # 说明：固定种子确保可复现性
    }
    
    return config


if __name__ == "__main__":
    compare_sampling_strategies()
    print("\n")
    
    print("推荐配置：")
    import json
    config = recommended_config()
    print(json.dumps(config, indent=2))

