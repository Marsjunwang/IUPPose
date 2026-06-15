"""数据加载器模块

统一的 MegaDepth + ScanNet 数据加载接口
"""
import os
import sys
import glob
import random
import logging
from pathlib import Path

import torch
import numpy as np
import tqdm as _tqdm
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler


def create_mixed_dataloader(
    megadepth_root: str | None,
    scannet_root: str | None,
    batch_size: int,
    num_workers: int,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
    megadepth_weight: float = 0.5,
    scannet_img_resize: tuple | None = None,
    min_overlap_score: float = 0.4,
) -> DataLoader:
    """
    创建混合数据加载器 (MegaDepth + ScanNet)
    
    Args:
        megadepth_root: MegaDepth 数据根目录
        scannet_root: ScanNet 数据根目录
        batch_size: batch 大小
        num_workers: 数据加载线程数
        distributed: 是否分布式训练
        rank: 当前进程 rank
        world_size: 总进程数
        seed: 随机种子
        megadepth_weight: MegaDepth 采样权重 [0, 1]
        scannet_img_resize: ScanNet 图像大小 (W, H)
        min_overlap_score: 最小重叠分数
    
    Returns:
        DataLoader 实例
    """
    # 添加第三方库路径
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.append(str(repo_root / "third_party" / "accelerated_features"))
    
    from modules.dataset.megadepth.megadepth import MegaDepthDataset
    from modules.dataset.scannet.scannet import ScanNetDataset
    
    all_datasets = []
    
    # 加载 MegaDepth
    if megadepth_root and megadepth_weight > 0:
        md_datasets = _create_megadepth_datasets(
            megadepth_root, rank, use_train_list=True
        )
        all_datasets.extend(md_datasets)
        if rank == 0:
            logging.info(
                f"[MegaDepth] Loaded {len(md_datasets)} scenes with "
                f"weight={megadepth_weight:.2f}"
            )
    
    # 加载 ScanNet
    if scannet_root and megadepth_weight < 1.0:
        sn_datasets = _create_scannet_datasets(
            scannet_root,
            rank,
            world_size,
            distributed,
            seed,
            min_overlap_score,
            scannet_img_resize,
        )
        all_datasets.extend(sn_datasets)
        if rank == 0:
            logging.info(
                f"[ScanNet] Loaded {len(sn_datasets)} scenes with "
                f"weight={1.0 - megadepth_weight:.2f}"
            )
    
    if not all_datasets:
        raise ValueError("No datasets loaded")
    
    # 合并数据集
    dataset = ConcatDataset(all_datasets)
    
    # 分布式采样器
    sampler = None
    if distributed and world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
    
    # Worker 初始化
    worker_init_fn = None
    generator = None
    if seed is not None:
        base_seed = int(seed)
        
        def _seed_worker(worker_id: int):
            worker_seed = (base_seed + worker_id) % (2**32)
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)
        
        worker_init_fn = _seed_worker
        generator = torch.Generator()
        generator.manual_seed(base_seed)
    
    # DataLoader 配置
    dl_kwargs = {}
    if num_workers > 0:
        dl_kwargs.update(
            dict(persistent_workers=True, prefetch_factor=2)
        )
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=generator,
        **dl_kwargs,
    )
    
    if rank == 0:
        total_pairs = sum(len(d) for d in all_datasets)
        logging.info(
            f"[DataLoader] Created with {len(all_datasets)} scenes, "
            f"{total_pairs} pairs, batch_size={batch_size}"
        )
    
    return loader


def _create_megadepth_datasets(
    megadepth_root: str, rank: int, use_train_list: bool = True
) -> list:
    """创建 MegaDepth 数据集列表"""
    from modules.dataset.megadepth.megadepth import MegaDepthDataset
    
    TRAIN_BASE_PATH = f"{megadepth_root}/train_data/megadepth_indices"
    TRAINVAL_DATA_SOURCE = f"{megadepth_root}/MegaDepth_v1"
    TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"
    
    # 获取所有 npz 文件
    all_npz_paths = glob.glob(TRAIN_NPZ_ROOT + "/*.npz")
    
    # 根据 train_list.txt 过滤场景
    if use_train_list:
        train_list_path = (
            f"{TRAIN_BASE_PATH}/trainvaltest_list/train_list.txt"
        )
        if os.path.exists(train_list_path):
            with open(train_list_path, "r") as f:
                train_scenes = set(
                    line.strip().split()[0] for line in f if line.strip()
                )
            
            npz_paths = [
                path
                for path in all_npz_paths
                if Path(path).stem in train_scenes
            ]
            
            if rank == 0:
                logging.info(
                    f"[MegaDepth] Using train_list: "
                    f"{len(npz_paths)}/{len(all_npz_paths)} scenes"
                )
        else:
            if rank == 0:
                logging.warning(
                    f"train_list.txt not found: {train_list_path}, "
                    f"using all scenes"
                )
            npz_paths = all_npz_paths
    else:
        npz_paths = all_npz_paths
    
    # 创建数据集
    datasets = [
        MegaDepthDataset(
            root_dir=TRAINVAL_DATA_SOURCE,
            npz_path=path,
            mode="train",
            img_resize=(800, 608),
            df=32,
            img_padding=False,
            depth_padding=False,
            load_depth=True,
        )
        for path in _tqdm.tqdm(
            npz_paths,
            desc="[MegaDepth] Loading metadata",
            disable=(rank != 0),
        )
    ]
    
    return datasets


def _create_scannet_datasets(
    scannet_root: str,
    rank: int,
    world_size: int,
    distributed: bool,
    seed: int,
    min_overlap_score: float,
    img_resize: tuple | None,
) -> list:
    """创建 ScanNet 数据集列表"""
    from modules.dataset.scannet.scannet import ScanNetDataset
    from pose_tools.dataloader_utils import get_local_split
    
    scannet_root_path = Path(scannet_root)
    
    # 自动检测目录结构
    npz_dir = (
        scannet_root_path / "scannet_indices" / "scene_data" / "train"
    )
    intrinsic_path = (
        scannet_root_path / "scannet_indices" / "intrinsics.npz"
    )
    data_root = scannet_root_path / "raw" / "scans"
    
    if not npz_dir.exists():
        npz_dir = scannet_root_path / "scannet_indices"
        intrinsic_path = scannet_root_path / "intrinsics.npz"
        data_root = scannet_root_path
    
    if not npz_dir.exists():
        raise FileNotFoundError(
            f"ScanNet indices dir not found in {scannet_root}"
        )
    
    if not intrinsic_path.exists():
        raise FileNotFoundError(
            f"Intrinsics file not found: {intrinsic_path}"
        )
    
    # 获取所有场景的 npz 文件
    all_npz_paths = sorted(npz_dir.glob("*.npz"))
    if not all_npz_paths:
        raise FileNotFoundError(f"No .npz files found in {npz_dir}")
    
    # 分布式训练：每个 rank 处理不同的场景子集
    if distributed and world_size > 1:
        npz_paths = get_local_split(
            all_npz_paths, world_size, rank, seed
        )
        logging.info(
            f"[Rank {rank}/{world_size}] Assigned "
            f"{len(npz_paths)}/{len(all_npz_paths)} ScanNet scenes"
        )
    else:
        npz_paths = all_npz_paths
    
    # 创建数据集（简化版，不使用并行加载）
    datasets = []
    for npz_path in _tqdm.tqdm(
        npz_paths,
        desc=f"[Rank {rank}] Loading ScanNet scenes",
        disable=(rank != 0),
    ):
        try:
            dataset = ScanNetDataset(
                root_dir=str(data_root),
                npz_path=str(npz_path),
                intrinsic_path=str(intrinsic_path),
                mode="train",
                min_overlap_score=min_overlap_score,
                augment_fn=None,
                img_resize=img_resize,
            )
            if len(dataset) > 0:
                datasets.append(dataset)
        except Exception as e:
            logging.warning(f"Failed to load {npz_path.name}: {e}")
    
    if not datasets:
        raise ValueError("No valid ScanNet datasets found")
    
    return datasets

