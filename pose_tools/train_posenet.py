import os
import sys
from pathlib import Path
from dataclasses import dataclass
import torch.distributed as dist
import random

import hydra
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from copy import deepcopy
from torch.nn.parallel import DistributedDataParallel as DDP
from pose_tools.eval_posenet_lib import (
    evaluate_posenet_on_megadepth1500,
    evaluate_posenet_on_scannet1500,
)

from jaxtyping import install_import_hook
import glob
import tqdm as _tqdm
from modules.dataset.megadepth.megadepth import MegaDepthDataset  # type: ignore
from modules.dataset.scannet.scannet import ScanNetDataset  # type: ignore
from torch.utils.tensorboard import SummaryWriter
from pose_tools.sampler import RandomConcatSampler
from pose_tools.dataloader_utils import get_local_split
import time
import logging
import contextlib
import math
from joblib import Parallel, delayed

import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.model.enhancer.utils.rotation_utils import (
                        extract_yaw_rotation_matrix
                    )
from src.model.enhancer.utils.homo_rot import homo_rot


with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.model.enhancer import get_enhancer
    from src.loss import get_losses
    from src.model.decoder.decoder import DecoderOutput
    from src.model.enhancer.utils.homo_rot import denorm_intrinsics_for_feature
    from src.model.enhancer.utils.wrap_persepective_torch import warp_perspective_torch

from pose_tools.train_utils import V2LossComputer

if os.environ.get("DEBUG_ANOMALY", "0") == "1": torch.autograd.set_detect_anomaly(True)

@dataclass
class DefaultTrainCfg:
    lr: float = 3e-4
    weight_decay: float = 0.0
    steps: int = 160_000
    batch_size: int = 8
    num_workers: int = 4
    save_every: int = 2000
    grad_clip: float = 1.0

def _set_global_seed(seed: int) -> None:
    try:
        seed = int(seed)
    except Exception:
        seed = 0
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_depths(batch_md, names=("depth0","depth1"), out_dir="."):
    for name in names:
        d = batch_md[name]  # [B,H,W]
        B = d.shape[0]
        # pick available RGBs for side-by-side compare
        rgb_sources = {k: batch_md[k] for k in ("image0", "image1") if k in batch_md}
        for i in range(B):
            dep = d[i].detach().cpu()
            dep = torch.nan_to_num(dep, nan=0.0, posinf=0.0, neginf=0.0)

            valid = (dep > 0) & torch.isfinite(dep)
            if valid.any():
                vmin = torch.quantile(dep[valid], 0.02)
                vmax = torch.quantile(dep[valid], 0.98)
            else:
                vmin, vmax = dep.min(), dep.max()

            depn = torch.clamp((dep - vmin) / (vmax - vmin + 1e-6), 0, 1).numpy()

            # 方式一：matplotlib 灰度/伪彩
            plt.imsave(f"{out_dir}/{name}_{i}.png", depn, cmap="magma")

            # 方式二：OpenCV 伪彩（turbo）
            color = cv2.applyColorMap((depn*255).astype(np.uint8), cv2.COLORMAP_TURBO)
            cv2.imwrite(f"{out_dir}/{name}_{i}_turbo.png", color)
            
            # 同步保存对应的 RGB（优先匹配 name 尾号，如 depth0→image0；否则使用 image0）
            rgb_key = None
            if len(name) > 0 and name[-1].isdigit():
                candidate = f"image{name[-1]}"
                if candidate in rgb_sources:
                    rgb_key = candidate
            if rgb_key is None and "image0" in rgb_sources:
                rgb_key = "image0"
            if rgb_key is not None:
                img = rgb_sources[rgb_key][i].detach().cpu()
                # [3,H,W] → [H,W,3]，假定范围在 [0,1]，若不是则夹紧
                if img.dim() == 3 and img.shape[0] in (1, 3):
                    img_np = img.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                elif img.dim() == 2:
                    img_np = np.repeat(img.unsqueeze(-1).clamp(0.0, 1.0).numpy(), 3, axis=-1)
                else:
                    # 不支持的形状则跳过
                    img_np = None
                if img_np is not None:
                    rgb_u8 = (img_np * 255.0).astype(np.uint8)
                    # OpenCV 以 BGR 写出
                    cv2.imwrite(f"{out_dir}/{rgb_key}_{i}.png", rgb_u8[..., ::-1])
                    # 生成并排对比图（尺寸不一致时，调整 depth 到 RGB 尺寸）
                    h, w = rgb_u8.shape[:2]
                    if color.shape[0] != h or color.shape[1] != w:
                        color_resized = cv2.resize(color, (w, h), interpolation=cv2.INTER_NEAREST)
                    else:
                        color_resized = color
                    cmp_img = cv2.hconcat([rgb_u8[..., ::-1], color_resized])  # 左 RGB，右 depth 伪彩
                    cv2.imwrite(f"{out_dir}/cmp_{name}_{rgb_key}_{i}.png", cmp_img)
            
def save_color_depth_composite(batch_md, names=("depth0","depth1"), out_dir=".", alpha=0.5, write_rgba=True):
    """
    Save single images where each pixel carries both color and depth:
    - overlay: RGB blended with depth colormap (visible)
    - RGBA: RGB + depth in alpha channel (machine-friendly)
    """
    os.makedirs(out_dir, exist_ok=True)
    rgb_sources = {k: batch_md[k] for k in ("image0", "image1") if k in batch_md}
    for name in names:
        if name not in batch_md:
            continue
        d = batch_md[name]  # [B,H,W]
        B = d.shape[0]
        for i in range(B):
            dep = d[i].detach().cpu()
            dep = torch.nan_to_num(dep, nan=0.0, posinf=0.0, neginf=0.0)
            valid = (dep > 0) & torch.isfinite(dep)
            if valid.any():
                vmin = torch.quantile(dep[valid], 0.02)
                vmax = torch.quantile(dep[valid], 0.98)
            else:
                vmin, vmax = dep.min(), dep.max()
            depn = torch.clamp((dep - vmin) / (vmax - vmin + 1e-6), 0, 1).numpy()
            depth_color = cv2.applyColorMap((depn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)  # BGR

            # pick matching RGB by suffix (depth0->image0), fallback to image0
            rgb_key = None
            if len(name) > 0 and name[-1].isdigit():
                candidate = f"image{name[-1]}"
                if candidate in rgb_sources:
                    rgb_key = candidate
            if rgb_key is None and "image0" in rgb_sources:
                rgb_key = "image0"
            if rgb_key is None:
                continue
            img = rgb_sources[rgb_key][i].detach().cpu()
            if img.dim() == 3 and img.shape[0] in (1, 3):
                img_np = img.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                rgb_u8 = (img_np * 255.0).astype(np.uint8)           # RGB
                bgr_u8 = rgb_u8[..., ::-1]                            # BGR
            else:
                # unsupported shape
                continue

            # resize depth map to RGB size if needed
            h, w = bgr_u8.shape[:2]
            if depth_color.shape[0] != h or depth_color.shape[1] != w:
                depth_color = cv2.resize(depth_color, (w, h), interpolation=cv2.INTER_NEAREST)
                depn_u8 = (cv2.resize((depn * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST))
            else:
                depn_u8 = (depn * 255).astype(np.uint8)

            # overlay: blend color with depth colormap
            overlay = cv2.addWeighted(depth_color, float(alpha), bgr_u8, 1.0 - float(alpha), 0.0)
            cv2.imwrite(f"{out_dir}/overlay_{name}_{i}.png", overlay)

            # RGBA: put normalized depth into alpha channel (useful for downstream tools)
            if write_rgba:
                bgra = np.dstack([bgr_u8, depn_u8])  # BGRA with A=depth
                cv2.imwrite(f"{out_dir}/rgba_{name}_{i}.png", bgra)

def acos_clamped(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.acos(x.clamp(min=-1.0 + eps, max=1.0 - eps))

def se3_residual(pred_01: torch.Tensor, gt_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert pred_01.shape == gt_01.shape and pred_01.shape[-2:] == (4, 4)
    R_pred = pred_01[..., :3, :3]
    t_pred = pred_01[..., :3, 3]
    R_gt = gt_01[..., :3, :3]
    t_gt = gt_01[..., :3, 3]
    R_rel = R_pred.transpose(-2, -1) @ R_gt
    t_rel = torch.einsum("...ij,...j->...i", R_pred.transpose(-2, -1), (t_gt - t_pred))
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    angle = acos_clamped((trace - 1.0) * 0.5)
    trans_norm = t_rel.norm(dim=-1)
    return angle, trans_norm

def make_dataloader(
    megadepth_root: str,
    batch_size: int,
    num_workers: int,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int | None = None,
    use_train_list: bool = True,
    augmentation: dict | None = None,
) -> DataLoader:
    """
    创建 MegaDepth 数据加载器
    
    Args:
        megadepth_root: MegaDepth 数据集根目录
        batch_size: 批大小
        num_workers: 数据加载线程数
        distributed: 是否使用分布式训练
        rank: 当前进程的 rank
        world_size: 总进程数
        seed: 随机种子
        use_train_list: 是否使用 train_list.txt 过滤场景
                       (默认 True, 与 LoFTR 等方法保持一致)
        augmentation: 数据增强配置
    """
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.append(str(repo_root / "third_party" / "accelerated_features"))
    
    # 创建数据增强函数
    augment_fn = None
    if augmentation is not None and augmentation.get('enabled', True):
        from pose_tools.augmentation import (
            create_augmentation,
            create_preset_augmentation
        )
        
        if 'preset' in augmentation:
            augment_fn = create_preset_augmentation(
                preset=augmentation.get('preset', 'default'),
                mode=augmentation.get('mode', 'full')
            )
            logging.info(
                f"[Rank {rank}] Using preset augmentation: "
                f"{augmentation.get('preset', 'default')} "
                f"({augmentation.get('mode', 'full')})"
            )
        else:
            mode = augmentation.pop('mode', 'full')
            augment_fn = create_augmentation(mode, **augmentation)
            logging.info(
                f"[Rank {rank}] Using custom augmentation: {mode}"
            )
    else:
        logging.info(f"[Rank {rank}] No augmentation for MegaDepth")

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
            
            # 过滤: 只保留在 train_list 中的场景
            npz_paths = [
                path for path in all_npz_paths
                if Path(path).stem in train_scenes
            ]
            
            print(
                f"[MegaDepth] 使用 train_list 过滤: "
                f"{len(npz_paths)}/{len(all_npz_paths)} 个场景"
            )
        else:
            print(
                f"[警告] train_list.txt 不存在: {train_list_path}, "
                f"使用所有场景"
            )
            npz_paths = all_npz_paths
    else:
        npz_paths = all_npz_paths
        print(f"[MegaDepth] 使用所有场景: {len(npz_paths)} 个")
    # npz_paths = npz_paths[:10]
    # Concat multiple scenes; images are resized (800,608) in dataset,
    # enabling batching.
    datasets = [
        MegaDepthDataset(
            root_dir=(
                TRAVAL_DATA_SOURCE
                if (TRAVAL_DATA_SOURCE := TRAINVAL_DATA_SOURCE)
                else TRAINVAL_DATA_SOURCE
            ),
            npz_path=path,
            mode="train",
            img_resize=(800, 608),
            df=32,
            img_padding=False,
            depth_padding=False,
            load_depth=True,
            augment_fn=augment_fn,
        )
        for path in _tqdm.tqdm(npz_paths, desc="[MegaDepth] Loading metadata")
    ]

    dataset = ConcatDataset(datasets)
    sampler = None
    if distributed and world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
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
    dl_kwargs = {}
    if num_workers > 0:
        dl_kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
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
    return loader


# def make_scannet_dataloader(
#     scannet_root: str,
#     batch_size: int,
#     num_workers: int,
#     distributed: bool = False,
#     rank: int = 0,
#     world_size: int = 1,
#     seed: int | None = None,
#     min_overlap_score: float = 0.4,
#     img_resize: tuple = None
# ) -> DataLoader:
#     """
#     创建 ScanNet 数据加载器
    
#     支持的目录结构:
#     1. OpenDataLab 结构:
#        $SCANNET_ROOT/
#        ├── scannet_indices/
#        │   ├── intrinsics.npz
#        │   └── scene_data/train/*.npz
#        └── raw/scans/scene0000_00/
    
#     2. 旧版本结构:
#        $SCANNET_ROOT/
#        ├── scannet_indices/*.npz
#        ├── intrinsics.npz
#        └── scene0000_00/
    
#     Args:
#         scannet_root: ScanNet 数据根目录
#         batch_size: batch 大小
#         num_workers: 数据加载线程数
#         distributed: 是否分布式训练
#         rank: 当前进程 rank
#         world_size: 总进程数
#         seed: 随机种子
#         min_overlap_score: 最小重叠分数
    
#     Returns:
#         DataLoader 实例
#     """
#     repo_root = Path(__file__).resolve().parents[1]
#     sys.path.append(
#         str(repo_root / "third_party" / "accelerated_features")
#     )

#     scannet_root_path = Path(scannet_root)
    
#     # 自动检测目录结构
#     # 1. 尝试 OpenDataLab 结构
#     npz_dir = scannet_root_path / "scannet_indices" / "scene_data" / "train"
#     intrinsic_path = scannet_root_path / "scannet_indices" / "intrinsics.npz"
#     data_root = scannet_root_path / "raw" / "scans"
    
#     if not npz_dir.exists():
#         # 2. 尝试旧版本结构
#         npz_dir = scannet_root_path / "scannet_indices"
#         intrinsic_path = scannet_root_path / "intrinsics.npz"
#         data_root = scannet_root_path
    
#     if not npz_dir.exists():
#         raise FileNotFoundError(
#             f"ScanNet indices dir not found. Tried:\n"
#             f"  - {scannet_root_path / 'scannet_indices' / 'scene_data' / 'train'}\n"
#             f"  - {scannet_root_path / 'scannet_indices'}"
#         )
    
#     if not intrinsic_path.exists():
#         raise FileNotFoundError(
#             f"Intrinsics file not found: {intrinsic_path}"
#         )
    
#     npz_paths = sorted(npz_dir.glob("*.npz"))
#     if not npz_paths:
#         raise FileNotFoundError(
#             f"No .npz files found in {npz_dir}"
#         )
    
#     # 为每个场景创建 dataset
#     datasets = []
#     for npz_path in _tqdm.tqdm(
#         npz_paths, desc="[ScanNet] Loading metadata"
#     ):
#         dataset = ScanNetDataset(
#             root_dir=str(data_root),
#             npz_path=str(npz_path),
#             intrinsic_path=str(intrinsic_path),
#             mode="train",
#             min_overlap_score=min_overlap_score,
#             augment_fn=None,
#             img_resize=img_resize,
#         )
#         if len(dataset) > 0:
#             datasets.append(dataset)
    
#     if not datasets:
#         raise ValueError("No valid ScanNet datasets found")
    
#     dataset = ConcatDataset(datasets)
#     sampler = None
#     if distributed and world_size > 1:
#         sampler = DistributedSampler(
#             dataset,
#             num_replicas=world_size,
#             rank=rank,
#             shuffle=True,
#             drop_last=True
#         )
    
#     worker_init_fn = None
#     generator = None
#     if seed is not None:
#         base_seed = int(seed)
        
#         def _seed_worker(worker_id: int):
#             worker_seed = (base_seed + worker_id) % (2**32)
#             random.seed(worker_seed)
#             np.random.seed(worker_seed)
#             torch.manual_seed(worker_seed)
        
#         worker_init_fn = _seed_worker
#         generator = torch.Generator()
#         generator.manual_seed(base_seed)
    
#     dl_kwargs = {}
#     if num_workers > 0:
#         dl_kwargs.update(
#             dict(persistent_workers=True, prefetch_factor=2)
#         )
    
#     loader = DataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle=(sampler is None),
#         sampler=sampler,
#         num_workers=num_workers,
#         pin_memory=True,
#         drop_last=True,
#         worker_init_fn=worker_init_fn,
#         generator=generator,
#         **dl_kwargs,
#     )
#     return loader


def make_scannet_dataloader_scene_balance(
    scannet_root: str,
    batch_size: int,
    num_workers: int,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int | None = None,
    min_overlap_score: float = 0.4,
    img_resize: tuple = None,
    n_samples_per_subset: int = 200,
    subset_replacement: bool = True,
    subset_shuffle: bool = True,
    repeat: int = 1,
    max_scenes: int | None = None,
    parallel_load: bool = True,
    augmentation: dict | None = None,
) -> DataLoader:
    """
    创建场景平衡采样的 ScanNet 数据加载器

    使用 RandomConcatSampler 实现场景平衡采样，每个 epoch 从每个场景
    采样固定数量的样本，确保不同场景被均匀采样。

    支持分布式训练，每个 GPU 处理不同的场景子集。

    Args:
        scannet_root: ScanNet 数据根目录
        batch_size: batch 大小
        num_workers: 数据加载线程数
        distributed: 是否分布式训练
        rank: 当前进程 rank
        world_size: 总进程数
        seed: 随机种子
        min_overlap_score: 最小重叠分数
        img_resize: 图像大小 (W, H)
        n_samples_per_subset: 每个场景每个 epoch 采样的样本数
        subset_replacement: 场景内是否有放回采样
        subset_shuffle: 采样后是否打乱样本
        repeat: 重复采样次数
        max_scenes: 最大加载场景数（用于调试）
        augmentation: 数据增强配置，例如 {'mode': 'full', 'preset': 'default'}

    Returns:
        DataLoader 实例
    """
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.append(
        str(repo_root / "third_party" / "accelerated_features")
    )
    
    # 创建数据增强函数
    augment_fn = None
    if augmentation is not None and augmentation.get('enabled', True):
        from pose_tools.augmentation import create_augmentation, create_preset_augmentation
        
        if 'preset' in augmentation:
            # 使用预设配置
            augment_fn = create_preset_augmentation(
                preset=augmentation.get('preset', 'default'),
                mode=augmentation.get('mode', 'full')
            )
            logging.info(
                f"[Rank {rank}] Using preset augmentation: "
                f"{augmentation.get('preset', 'default')} ({augmentation.get('mode', 'full')})"
            )
        else:
            # 使用自定义参数
            mode = augmentation.pop('mode', 'full')
            augment_fn = create_augmentation(mode, **augmentation)
            logging.info(f"[Rank {rank}] Using custom augmentation: {mode}")
    else:
        logging.info(f"[Rank {rank}] No augmentation")

    scannet_root_path = Path(scannet_root)

    # 自动检测目录结构
    npz_dir = (
        scannet_root_path / "scannet_indices" / "scene_data" / "train"
    )
    intrinsic_path = scannet_root_path / "scannet_indices" / "intrinsics.npz"
    data_root = scannet_root_path / "raw" / "scans"

    if not npz_dir.exists():
        # 尝试旧版本结构
        npz_dir = scannet_root_path / "scannet_indices"
        intrinsic_path = scannet_root_path / "intrinsics.npz"
        data_root = scannet_root_path

    if not npz_dir.exists():
        raise FileNotFoundError(
            f"ScanNet indices dir not found. Tried:\n"
            f"  - {scannet_root_path / 'scannet_indices' / 'scene_data' / 'train'}\n"
            f"  - {scannet_root_path / 'scannet_indices'}"
        )

    if not intrinsic_path.exists():
        raise FileNotFoundError(
            f"Intrinsics file not found: {intrinsic_path}"
        )

    # 获取所有场景的 npz 文件
    all_npz_paths = sorted(npz_dir.glob("*.npz"))
    if not all_npz_paths:
        raise FileNotFoundError(f"No .npz files found in {npz_dir}")

    # 限制场景数量（用于调试）
    if max_scenes is not None:
        all_npz_paths = all_npz_paths[:max_scenes]

    # 分布式训练：每个 rank 处理不同的场景子集
    if distributed and world_size > 1:
        npz_paths = get_local_split(
            all_npz_paths, world_size, rank,
            seed if seed is not None else 66
        )
        logging.info(
            f"[Rank {rank}/{world_size}] Assigned "
            f"{len(npz_paths)}/{len(all_npz_paths)} scenes"
        )
    else:
        npz_paths = all_npz_paths
        
    # npz_paths = npz_paths[:10]

    # 为每个场景创建 dataset (支持并行加载)
    if parallel_load:
        # 并行加载：使用 joblib 加速
        # 计算并行任务数：每个GPU使用部分CPU核心
        try:
            n_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            n_cpus = os.cpu_count() or 4
        
        # 使用较少的 worker 避免内存问题
        # threading backend 避免 OpenCV/PyTorch 在 fork 子进程中的问题
        n_jobs = min(8, max(1, math.floor(n_cpus * 0.5 / max(1, world_size))))
        
        logging.info(
            f"[Rank {rank}] Parallel loading {len(npz_paths)} scenes "
            f"with {n_jobs} workers (threading backend, total CPUs: {n_cpus})"
        )
        
        def _create_dataset(npz_path):
            """Helper function for parallel dataset creation"""
            try:
                dataset = ScanNetDataset(
                    root_dir=str(data_root),
                    npz_path=str(npz_path),
                    intrinsic_path=str(intrinsic_path),
                    mode="train",
                    min_overlap_score=min_overlap_score,
                    augment_fn=augment_fn,
                    img_resize=img_resize,
                )
                return dataset if len(dataset) > 0 else None
            except Exception as e:
                logging.warning(f"Failed to load {npz_path.name}: {e}")
                return None
        
        try:
            # 使用 threading backend 而不是 loky (multiprocessing)
            datasets = Parallel(n_jobs=n_jobs, backend='threading', verbose=0)(
                delayed(_create_dataset)(npz_path)
                for npz_path in _tqdm.tqdm(
                    npz_paths, 
                    desc=f"[Rank {rank}] Loading ScanNet scenes (parallel)",
                    disable=(rank != 0)
                )
            )
            # 过滤空数据集
            datasets = [d for d in datasets if d is not None]
            logging.info(
                f"[Rank {rank}] Successfully loaded {len(datasets)} scenes "
                "in parallel."
            )
        except Exception as e:
            logging.warning(
                f"[Rank {rank}] Parallel loading failed: {e}. "
                "Falling back to serial loading."
            )
            # 回退到串行加载
            datasets = []
            for npz_path in _tqdm.tqdm(
                npz_paths, 
                desc=f"[Rank {rank}] Loading ScanNet scenes (serial)",
                disable=(rank != 0)
            ):
                dataset = ScanNetDataset(
                    root_dir=str(data_root),
                    npz_path=str(npz_path),
                    intrinsic_path=str(intrinsic_path),
                    mode="train",
                    min_overlap_score=min_overlap_score,
                    augment_fn=augment_fn,
                    img_resize=img_resize,
                )
                if len(dataset) > 0:
                    datasets.append(dataset)
                else:
                    logging.warning(f"Empty dataset: {npz_path.name}")
    else:
        # 串行加载（原始方式）
        logging.info(f"[Rank {rank}] Loading scenes serially...")
        datasets = []
        for npz_path in _tqdm.tqdm(
            npz_paths, 
            desc=f"[Rank {rank}] Loading ScanNet scenes (serial)",
            disable=(rank != 0)
        ):
            dataset = ScanNetDataset(
                root_dir=str(data_root),
                npz_path=str(npz_path),
                intrinsic_path=str(intrinsic_path),
                mode="train",
                min_overlap_score=min_overlap_score,
                augment_fn=augment_fn,
                img_resize=img_resize,
            )
            if len(dataset) > 0:
                datasets.append(dataset)
            else:
                logging.warning(f"Empty dataset: {npz_path.name}")

    if not datasets:
        raise ValueError("No valid ScanNet datasets found")

    logging.info(
        f"[Rank {rank}] Loaded {len(datasets)} scenes with "
        f"total {sum(len(d) for d in datasets)} pairs"
    )

    # 使用 ConcatDataset 合并所有场景
    dataset = ConcatDataset(datasets)

    # 使用 RandomConcatSampler 进行场景平衡采样
    sampler = RandomConcatSampler(
        dataset,
        n_samples_per_subset=n_samples_per_subset,
        subset_replacement=subset_replacement,
        shuffle=subset_shuffle,
        repeat=repeat,
        seed=seed if seed is not None else 66
    )

    logging.info(
        f"[Rank {rank}] RandomConcatSampler: "
        f"{len(datasets)} scenes × {n_samples_per_subset} samples × "
        f"{repeat} repeats = {len(sampler)} samples per epoch"
    )

    # Worker 初始化函数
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

    dl_kwargs = {}
    if num_workers > 0:
        dl_kwargs.update(
            dict(persistent_workers=True, prefetch_factor=2)
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=generator,
        **dl_kwargs,
    )
    return loader


def make_mixed_dataloader(
    megadepth_root: str,
    scannet_root: str | None,
    batch_size: int,
    num_workers: int,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int | None = None,
    scannet_ratio: float = 0.0
) -> DataLoader:
    """
    创建混合数据加载器 (MegaDepth + ScanNet)
    
    Args:
        megadepth_root: MegaDepth 数据根目录
        scannet_root: ScanNet 数据根目录 (可选)
        batch_size: batch 大小
        num_workers: 数据加载线程数
        distributed: 是否分布式训练
        rank: 当前进程 rank
        world_size: 总进程数
        seed: 随机种子
        scannet_ratio: ScanNet 数据的比例 [0, 1]
    
    Returns:
        DataLoader 实例
    """
    all_datasets = []
    
    # 加载 MegaDepth (默认使用 train_list 过滤)
    md_loader = make_dataloader(
        megadepth_root, 1, 0, False, 0, 1, seed, use_train_list=True
    )
    md_dataset = md_loader.dataset
    all_datasets.append(md_dataset)
    
    # 如果提供了 ScanNet 且比例 > 0，则加载 ScanNet
    if scannet_root and scannet_ratio > 0:
        try:
            # TODO: 混合数据集暂时使用默认尺寸 (640, 480)
            sn_loader = make_scannet_dataloader(
                scannet_root, 1, 0, False, 0, 1, seed, img_resize=None
            )
            sn_dataset = sn_loader.dataset
            
            # 根据比例调整数据集权重
            if 0 < scannet_ratio < 1:
                # 使用 WeightedRandomSampler 或简单复制
                # 这里简化为直接拼接
                all_datasets.append(sn_dataset)
            elif scannet_ratio >= 1:
                # 只用 ScanNet
                all_datasets = [sn_dataset]
        except Exception as e:
            logging.warning(f"Failed to load ScanNet: {e}")
    
    dataset = ConcatDataset(all_datasets)
    sampler = None
    if distributed and world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )
    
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
    return loader


def adjust_intrinsics_with_scale(
    K: torch.Tensor, scale: torch.Tensor, img_shape: tuple[int, int]
) -> torch.Tensor:
    # scale = [w/w_new, h/h_new] → sx=1/scale_x, sy=1/scale_y
    assert K.dim() == 3 and scale.dim() == 2 and K.shape[0] == scale.shape[0]
    sx, sy = (1.0 / scale[:, 0]), (1.0 / scale[:, 1])
    K = K.clone()
    K[:, 0, 0] *= sx
    K[:, 1, 1] *= sy
    K[:, 0, 2] *= sx
    K[:, 1, 2] *= sy
    if K.max() > 100:  # 像素内参，归一化到 [0,1] 坐标
        new_h, new_w = img_shape
        K[:, 0] = K[:, 0] / float(new_w)
        K[:, 1] = K[:, 1] / float(new_h)
    return K

def intensity_loss(gen_frames, gt_frames, mask=None, l_num=1):
    gen = gen_frames.detach() if not gen_frames.requires_grad else gen_frames
    gt  = gt_frames.detach() if not gt_frames.requires_grad else gt_frames
    # 在 FP32 中计算，避免 AMP 下溢/溢出
    gen = gen.float()
    gt  = gt.float()

    # 可选：若图像未标准化，这一步可略去；若 warp 可能产生越界值，建议夹紧
    gen = gen.clamp(0.0, 1.0)
    gt  = gt.clamp(0.0, 1.0)

    diff = gen - gt
    err  = diff.abs() if l_num == 1 else diff.pow(2)

    finite = torch.isfinite(err)
    if mask is not None:
        m = mask > 0.5 if mask.dtype != torch.bool else mask
        while m.dim() < err.dim():
            m = m.unsqueeze(1)      # 广播到 [B,C,H,W]
        valid = finite & m
    else:
        valid = finite

    num_valid = valid.sum()
    if num_valid == 0:
        return err.mean()  # 无有效像素时返回 0，避免除 0

    loss = err[valid].mean()
    return loss.to(gen_frames.dtype)

def _resolve_resume_ckpt(path_str: str | None) -> str | None:
    """Return a checkpoint file path to resume from.

    If a directory is passed, pick the latest step checkpoint inside it.
    If a file is passed, return as-is. If None or not found, return None.
    """
    if path_str is None:
        return None
    p = Path(path_str)
    if p.is_dir():
        candidates = sorted(p.glob("**/posenet_md_step_*.pth"))
        if not candidates:
            return None
        # pick the one with largest step number if possible
        def _step_key(x: Path) -> int:
            name = x.stem  # posenet_md_step_XXXX
            try:
                return int(name.split("_")[-1])
            except Exception:
                return -1
        candidates.sort(key=_step_key)
        return str(candidates[-1])
    if p.is_file():
        return str(p)
    return None


def _load_training_state(
    ckpt_path: str,
    train_module: torch.nn.Module,
    opt: optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.cuda.amp.GradScaler | None,
    ema_model: torch.nn.Module | None,
    *,
    is_distributed: bool,
    local_rank: int,
) -> int:
    """Load full training state if present; returns loaded global_step (default 0)."""
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)

    # Load model weights with shape checking
    sd = ckpt.get("state_dict", None)
    if sd is not None:
        target = train_module.module if hasattr(train_module, "module") else train_module
        model_state = target.state_dict()
        filtered_sd = {}
        for k, v in sd.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered_sd[k] = v
        # 使用过滤后的键时采用非严格模式，避免结构小改动导致恢复失败
        target.load_state_dict(filtered_sd, strict=False)

    # Load optimizer/scheduler/scaler if available
    if (opt_state := ckpt.get("optimizer", None)) is not None:
        try:
            opt.load_state_dict(opt_state)
        except Exception:
            pass
    if (sch_state := ckpt.get("scheduler", None)) is not None:
        try:
            # 先直接按原样加载；若不兼容再做兼容处理
            scheduler.load_state_dict(sch_state)
        except Exception as e:
            # 兼容旧的 SequentialLR(warmup+StepLR) 保存格式：复写 step_size 后重试
            try:
                import torch as _torch  # 局部导入以防命名冲突
                is_sequential = isinstance(
                    scheduler, _torch.optim.lr_scheduler.SequentialLR
                )
                if is_sequential and hasattr(scheduler, "_schedulers"):
                    scheds = scheduler._schedulers
                    if (isinstance(scheds, (list, tuple)) and len(scheds) > 1 and
                            hasattr(scheds[1], "step_size")):
                        sch_state["_schedulers"][1]["step_size"] = \
                            scheds[1].step_size  # type: ignore[index]
                        scheduler.load_state_dict(sch_state)
                    else:
                        raise RuntimeError("Incompatible SequentialLR structure")
                else:
                    raise e
            except Exception as e2:
                logging.warning(f"Scheduler state not loaded: {e2}")
    if scaler is not None and (sc_state := ckpt.get("scaler", None)) is not None:
        try:
            scaler.load_state_dict(sc_state)
        except Exception:
            pass

    # Load EMA
    if ema_model is not None and (ema_sd := ckpt.get("ema_state_dict", None)) is not None:
        try:
            ema_model.load_state_dict(ema_sd, strict=False)
        except Exception:
            pass

    # Return global step if present
    return int(ckpt.get("global_step", 0) or 0)


def _load_pretrained_weights(ckpt_path: str, train_module: torch.nn.Module) -> int:
    """Load only model weights (no optimizer/scheduler/scaler). Returns num params loaded."""
    device = torch.device("cpu")
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
    except Exception:
        return 0
    sd = None
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        # Some checkpoints may be the raw state_dict itself
        possible_tensor_values = [v for v in ckpt.values() if torch.is_tensor(v) or (hasattr(v, "shape") and hasattr(v, "dtype"))]
        if possible_tensor_values:
            sd = ckpt  # treat as raw state dict
    if sd is None:
        return 0
    target = train_module.module if hasattr(train_module, "module") else train_module
    model_state = target.state_dict()
    filtered_sd = {}
    for k, v in sd.items():
        if k in model_state and model_state[k].shape == v.shape:
            filtered_sd[k] = v
    if filtered_sd:
        target.load_state_dict(filtered_sd, strict=False)
    return len(filtered_sd)

def _run_lr_sweep_once(
    train_module: torch.nn.Module,
    loss_fn,
    loader: DataLoader,
    device: torch.device,
    *,
    steps: int = 500,
    lr_min: float = 1e-6,
    lr_max: float = 1e-1,
    weight_decay: float = 0.0,
    use_amp: bool = True,
    is_main_process: bool = True,
    writer: SummaryWriter | None = None,
    ) -> tuple[float, list[float], list[float]]:
    """
    Perform a single LR range test (exponential sweep) and return:
    (recommended_lr, losses, lrs). Model weights are restored after sweep.
    """
    target = train_module.module if hasattr(train_module, "module") else train_module
    # Snapshot original weights to restore later
    orig_state = {k: v.detach().clone() for k, v in target.state_dict().items()}
    for p in target.parameters():
        if p.grad is not None:
            p.grad = None

    optimizer = torch.optim.AdamW(target.parameters(), lr=lr_min, weight_decay=weight_decay)
    gamma = float((lr_max / lr_min) ** (1.0 / max(1, steps)))
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    data_iter = iter(loader)
    avg_loss = 0.0
    beta = 0.98
    best = float("inf")
    losses: list[float] = []
    lrs: list[float] = []

    def _autocast_ctx():
        return torch.cuda.amp.autocast(enabled=use_amp) if torch.cuda.is_available() else contextlib.nullcontext()

    for i in range(steps):
        try:
            batch_md = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch_md = next(data_iter)

        for k, v in list(batch_md.items()):
            if isinstance(v, torch.Tensor):
                batch_md[k] = v.to(device, non_blocking=True)

        img0, img1 = batch_md["image0"], batch_md["image1"]
        K0, K1 = batch_md["K0"], batch_md["K1"]
        s0, s1 = batch_md.get("scale0", None), batch_md.get("scale1", None)
        if s0 is not None and s1 is not None:
            K0 = adjust_intrinsics_with_scale(K0, s0, img0.shape[-2:])
            K1 = adjust_intrinsics_with_scale(K1, s1, img1.shape[-2:])
        _, _, h0, w0 = img0.shape
        _, _, h1, w1 = img1.shape
        Ht, Wt = max(h0, h1), max(w0, w1)
        if h0 != Ht or w0 != Wt:
            img0 = F.pad(img0, (0, Wt - w0, 0, Ht - h0))
        if h1 != Ht or w1 != Wt:
            img1 = F.pad(img1, (0, Wt - w1, 0, Ht - h1))
        images = torch.stack([img0, img1], dim=1)
        intrinsics = torch.stack([K0, K1], dim=1)
        B, V, C, H, W = images.shape
        near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
        far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
        context = {
            "image": images,
            "intrinsics": intrinsics,
            "near": near,
            "far": far,
            "gt_pose_0to1": batch_md["T_0to1"],
            "gt_pose_1to0": batch_md["T_1to0"],
        }

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx():
            if hasattr(target, "get_batch_shim"):
                context = target.get_batch_shim()({"context": context})["context"]
            ctx, _ = train_module(context, ())
            eo = ctx.get("_enhancer_outputs", {}) if isinstance(ctx, dict) else {}
            pred_01 = eo.get("pred_pose_0to1", None)
            if pred_01 is None:
                continue
            gt_01 = batch_md["T_0to1"]
            output = DecoderOutput(color=images)
            output.pred_pose_0to1 = pred_01
            output.gt_pose_0to1 = gt_01
            loss, _ = loss_fn.forward_posenet(output, None, None, i)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        sched.step()

        loss_item = float(loss.detach().cpu())
        avg_loss = beta * avg_loss + (1.0 - beta) * loss_item
        debiased = avg_loss / (1.0 - (beta ** (i + 1)))
        cur_lr = optimizer.param_groups[0]["lr"]
        losses.append(float(debiased))
        lrs.append(float(cur_lr))
        best = min(best, debiased)
        if writer is not None and is_main_process:
            writer.add_scalar("lr_sweep/loss", float(debiased), i)
            writer.add_scalar("lr_sweep/lr", float(cur_lr), i)
        if i > 10 and (debiased > 4.0 * best or not torch.isfinite(loss)):
            break

    # Pick a right-edge near steepest descent prior to divergence
    if len(losses) == 0:
        lr_recommended = lr_min
    else:
        losses_arr = np.array(losses, dtype=np.float64)
        lrs_arr = np.array(lrs, dtype=np.float64)
        log_lrs = np.log10(np.maximum(lrs_arr, 1e-12))
        if len(losses_arr) >= 3:
            slopes = -np.gradient(losses_arr, log_lrs)
            i_peak = int(np.argmax(slopes))
            idx = min(i_peak + 5, len(lrs_arr) - 1)
            lr_div = float(lrs_arr[idx])
        else:
            lr_div = float(lrs_arr[int(np.argmin(losses_arr))])
        lr_recommended = max(lr_min, lr_div / 3.0)
    if writer is not None and is_main_process:
        writer.add_scalar("lr_sweep/lr_recommended", float(lr_recommended), 0)

    # Restore weights
    target.load_state_dict(orig_state, strict=True)
    for p in target.parameters():
        if p.grad is not None:
            p.grad = None

    return lr_recommended, losses, lrs


def compute_pose_loss(
    pred_pose, 
    gt_pose, 
    eo_dict, 
    images, 
    loss_fn, 
    global_step,
    rot_log_var_override=None,
    compute_epipolar=False,
    batch=None,
):
    """
    创建DecoderOutput并计算posenet loss
    
    Args:
        pred_pose: 预测的pose
        gt_pose: ground truth pose
        eo_dict: enhancer outputs字典
        images: 图像tensor
        loss_fn: loss函数
        global_step: 当前训练步数
        rot_log_var_override: 可选，覆盖eo_dict中的rot_log_var
    
    Returns:
        loss: 计算的loss
        res: 结果字典
    """
    output = DecoderOutput(color=images)
    output.pred_pose_0to1 = pred_pose
    output.gt_pose_0to1 = gt_pose
    output.rot_axisangle = eo_dict.get("rot_axisangle", None)
    output.rot_log_var = (
        rot_log_var_override 
        if rot_log_var_override is not None 
        else eo_dict.get("rot_log_var", None)
    )
    return loss_fn.forward_posenet(output, batch, None, global_step, compute_epipolar=compute_epipolar)


def compute_score_loss(
    score_map: torch.Tensor,
    score_gt: torch.Tensor,
    valid_mask: torch.Tensor = None,
) -> tuple:
    """
    Score map L1 loss. Upsamples score_map to score_gt size then L1.
    score_map: [B, 1, H_feat, W_feat], score_gt: [B, H_img, W_img] or [H, W].
    """
    if score_map is None:
        return torch.tensor(0.0, device=score_gt.device), {}
    if score_gt.dim() == 2:
        score_gt = score_gt.unsqueeze(0)
    H_img, W_img = score_gt.shape[-2:]
    score_pred_up = F.interpolate(
        score_map,
        size=(H_img, W_img),
        mode="bilinear",
        align_corners=False,
    )
    score_pred_01 = score_pred_up.squeeze(1)
    if valid_mask is not None:
        if valid_mask.dim() == 2:
            valid_mask = valid_mask.unsqueeze(0)
        valid = valid_mask.bool()
    else:
        valid = torch.ones_like(score_gt).bool()
    l1_loss = torch.abs(score_pred_01 - score_gt)
    l1_loss_masked = l1_loss
    if l1_loss_masked.numel() > 0:
        loss = l1_loss_masked.mean()
        mean_error = l1_loss_masked.mean().item()
    else:
        loss = torch.tensor(0.0, device=score_gt.device)
        mean_error = 0.0
    res = {
        "score_l1": mean_error,
        "score_pred_mean": (
            score_pred_01[valid].mean().item() if valid.sum() > 0 else 0.0
        ),
        "score_gt_mean": (
            score_gt[valid].mean().item() if valid.sum() > 0 else 0.0
        ),
    }
    return loss, res


def compute_single_stage_rotation_loss(
    pred_rot_coarse,
    pred_rot_refined,
    gt_transform,
    rotation_stage1_mode,
    eo,
    images,
    loss_fn,
    global_step,
    rot_log_var_coarse=None,
    rot_log_var_refined=None,
    direction="0to1",
    stage_idx=None,
    writer=None,
    is_main_process=False,
    log_every=1
):
    """
    计算单个阶段的旋转loss（coarse + refined）
    
    Args:
        pred_rot_coarse: [B, 4, 4] 粗旋转预测
        pred_rot_refined: [B, 4, 4] or None, 精细旋转预测（残差）
        gt_transform: [B, 4, 4] GT变换矩阵
        rotation_stage1_mode: "full" or "yaw_only"
        eo: enhancer output字典
        images: 图像数据
        loss_fn: 损失函数
        global_step: 当前训练步数
        rot_log_var_coarse: coarse不确定性（可选）
        rot_log_var_refined: refined不确定性（可选）
        direction: "0to1" or "1to0"
        stage_idx: stage索引（多级监督用）
        writer: tensorboard writer
        is_main_process: 是否主进程
        log_every: 日志记录间隔
    
    Returns:
        dict: {
            'coarse_loss': tensor,
            'refined_loss': tensor or None,
            'coarse_res': dict,
            'refined_res': dict or None
        }
    """
    results = {}
    
    # 1. 准备 GT（coarse: 零平移）
    gt_coarse = gt_transform.clone()
    if rotation_stage1_mode == "yaw_only":
        gt_R = gt_transform[:, :3, :3]
        gt_yaw_R = extract_yaw_rotation_matrix(gt_R)
        gt_coarse[:, :3, :3] = gt_yaw_R
    gt_coarse[:, :3, 3] = 0.0
    
    # 2. Coarse loss
    coarse_loss, coarse_res = compute_pose_loss(
        pred_rot_coarse,
        gt_coarse,
        eo,
        images,
        loss_fn,
        global_step,
        rot_log_var_override=rot_log_var_coarse
    )
    results['coarse_loss'] = coarse_loss
    results['coarse_res'] = coarse_res
    
    # 3. 记录 coarse 日志
    if writer is not None and is_main_process and (
        global_step % log_every == 0
    ):
        if stage_idx is not None:
            prefix = (
                f"multi_stage_rot/coarse_{direction}_stage_{stage_idx}"
            )
        else:
            prefix = f"coarse_{direction}"
        writer.add_scalar(prefix, coarse_loss.item(), global_step)
        writer.add_scalar(
            f"{prefix}_rot_deg",
            coarse_res['rot_deg'],
            global_step
        )
    
    # 4. Refined loss（如果有）
    if pred_rot_refined is not None:
        # 组合 refined（残差）与 coarse（detached）
        pred_composed = pred_rot_refined @ pred_rot_coarse  # 去掉detach，联合优化
        
        # GT与coarse相同
        gt_refined = gt_coarse
        
        refined_loss, refined_res = compute_pose_loss(
            pred_composed,
            gt_refined,
            eo,
            images,
            loss_fn,
            global_step,
            rot_log_var_override=rot_log_var_refined
        )
        results['refined_loss'] = refined_loss
        results['refined_res'] = refined_res
        
        # 记录 refined 日志
        if writer is not None and is_main_process and (
            global_step % log_every == 0
        ):
            if stage_idx is not None:
                prefix = (
                    f"multi_stage_rot/refined_{direction}_"
                    f"stage_{stage_idx}"
                )
            else:
                prefix = f"refined_{direction}"
            writer.add_scalar(prefix, refined_loss.item(), global_step)
            writer.add_scalar(
                f"{prefix}_rot_deg",
                refined_res['rot_deg'],
                global_step
            )
    else:
        results['refined_loss'] = None
        results['refined_res'] = None
    
    return results


@hydra.main(version_base=None, config_path="../config", config_name="main_enhanced")
def main(cfg_dict: DictConfig):
    
    # Merge default train settings if not provided
    default = DefaultTrainCfg()
    # Global deterministic seed
    _set_global_seed(cfg_dict.get("seed", 0))

    # Setup distributed (single-node multi-GPU via torchrun)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1 and torch.cuda.is_available()
    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)

    # Output dir (only rank 0 sets up writer)
    rank = dist.get_rank() if is_distributed else 0
    is_main_process = (rank == 0)
    if is_main_process:
        # 获取当前脚本文件的路径
        file_dir = os.path.dirname(os.path.abspath(__file__))
        out_root = Path(file_dir+"/../outputs") / (cfg_dict.get("output_dir") or "posenet_megadepth")
        logging.info(f"Output directory: {os.path.abspath(out_root)}")
        time_str = time.strftime("%Y_%m_%d-%H_%M_%S")
        ckpt_dir = out_root / time_str / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(out_root / "logdir" / time_str) if is_main_process else None
    else:
        writer = None

    if is_main_process and writer is not None:
        run_dir = Path(writer.log_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        yaml_str = OmegaConf.to_yaml(cfg_dict, resolve=True)
        (run_dir / "config.yaml").write_text(yaml_str, encoding="utf-8")
        writer.add_text("config", f"```yaml\n{yaml_str}\n```", global_step=0)
        writer.flush()

    # Build typed cfg and set global
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    # Performance knobs
    try:
        torch.backends.cudnn.benchmark = bool(cfg_dict["posenet_train"].get("cudnn_benchmark", True))
    except Exception:
        torch.backends.cudnn.benchmark = True
    log_every = int(cfg_dict["posenet_train"].get("log_every", 20))
    eval_during_train = bool(cfg_dict["posenet_train"].get("eval_during_train", True))

    # Build PoseNet enhancer from config
    enh_cfg = deepcopy(cfg.model.enhancer)
    print(f"enh_cfg: {enh_cfg}")
    # Ensure pose-only for training
    if hasattr(enh_cfg, "enhance_type"):
        enh_cfg.enhance_type = "pose"
    enhancer, _ = get_enhancer(enh_cfg)
    losses = get_losses(cfg.loss)
    loss_fn = next((l for l in losses if getattr(l, "name", "") == "pose_relative"), None)
    loss_computer = None
    if getattr(enh_cfg.pose_enhancer, "fm_rotation_enabled", False):
        loss_computer = V2LossComputer(
            pose_loss_fn=loss_fn,
            depth_weight=cfg_dict["posenet_train"].get("depth_loss_weight", 0.0),
            enable_bidir=cfg_dict["posenet_train"].get("enable_bidir_loss", False),
            depth_loss_type=cfg_dict["posenet_train"].get("depth_loss_type", "silog"),
            silog_alpha=cfg_dict["posenet_train"].get("silog_alpha", 0.5),
            scale_consistency_cfg=cfg_dict["posenet_train"].get("scale_consistency"),
        )
    enhancer.to(device)
    enhancer.train()
    # Freeze the model
    freeze_cfg = cfg_dict["posenet_train"].get("freeze", None)
    if freeze_cfg is not None:
        enhancer.pose_enhancer.freeze(**freeze_cfg)
    if is_distributed:
        ddp_find_unused = bool(cfg_dict["posenet_train"].get("ddp_find_unused_parameters", True))
        enhancer_ddp = DDP(enhancer, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=ddp_find_unused)
        train_module = enhancer_ddp
    else:
        train_module = enhancer

    # Resolve resume checkpoint (file or directory). Actual loading happens after optimizer/scheduler init
    resume_ckpt_path = _resolve_resume_ckpt(getattr(cfg.checkpointing, "load", None))

    # Optimizer
    # Read optimizer from top-level (preferred) or nested under posenet_train (fallback)
    optimizer_cfg = cfg_dict["posenet_train"].get("optimizer", None)
    
    opt_lr = optimizer_cfg.get("lr", cfg_dict["posenet_train"].get("lr", default.lr)) if optimizer_cfg is not None else cfg_dict["posenet_train"].get("lr", default.lr)
    opt_name = (optimizer_cfg.get("type", "adam") if optimizer_cfg is not None else "adam").lower()
    weight_decay = optimizer_cfg.get("weight_decay", default.weight_decay)
    parameters = filter(lambda p: p.requires_grad, train_module.parameters())
    if opt_name == "adamw":
        opt = optim.AdamW(parameters, lr=opt_lr, weight_decay=weight_decay)
    else:
        opt = optim.Adam(parameters, lr=opt_lr, weight_decay=weight_decay)
    
    # 查看优化器中的参数
    print("\n=== Optimizer Parameters Info ===")
    # 方法1: 查看 param_groups 信息
    print(f"Number of param_groups: {len(opt.param_groups)}")
    for i, group in enumerate(opt.param_groups):
        print(f"Group {i}: lr={group['lr']}, weight_decay={group['weight_decay']}, "
              f"params_count={len(group['params'])}")
    
    # 方法2: 统计参数数量
    total_params = sum(p.numel() for group in opt.param_groups for p in group['params'])
    print(f"Total trainable parameters: {total_params/1e6:.2f}M")
    
    # 方法3: 列出所有参数的名称（前10个作为示例）
    print("\nFirst 10 parameter names in optimizer:")
    param_names = []
    for name, param in train_module.named_parameters():
        if param.requires_grad:
            param_names.append(name)
            if len(param_names) <= 10:
                print(f"  {name}: shape={param.shape}, numel={param.numel()}")
    if len(param_names) > 10:
        print(f"  ... and {len(param_names) - 10} more parameters")
    print(f"Total parameter names: {len(param_names)}")
    
    # 方法4: 按模块分组统计
    print("\nParameters by module:")
    module_params = {}
    for name, param in train_module.named_parameters():
        if param.requires_grad:
            module = name.split('.')[0] if '.' in name else name
            if module not in module_params:
                module_params[module] = {'count': 0, 'numel': 0}
            module_params[module]['count'] += 1
            module_params[module]['numel'] += param.numel()
    for module, info in sorted(module_params.items()):
        print(f"  {module}: {info['count']} params, {info['numel']/1e6:.2f}M")
    print("=" * 50 + "\n")
    # Scheduler: warmup + selectable policy from optimizer config
    steps_total = int(cfg_dict["posenet_train"]["steps"])  # data steps
    accum_for_sched = int(cfg_dict["posenet_train"].get("accum_steps", 1))
    total_opt_steps = max(1, (steps_total + max(1, accum_for_sched) - 1) // max(1, accum_for_sched))
    warm_up_steps = 0
    use_cosine = False
    if optimizer_cfg is not None:
        warm_up_steps = int(optimizer_cfg.get("warm_up_steps", 0) or 0)
        use_cosine = bool(optimizer_cfg.get("cosine_lr", False))
        alpha = optimizer_cfg.get("alpha", 1.0)
    warm_up_updates = max(0, (warm_up_steps + max(1, accum_for_sched) - 1) // max(1, accum_for_sched))
    # New scheduler selection: step | cosine_wr | onecycle (legacy) | warmup_only
    scheduler_type = "onecycle" if use_cosine else "warmup_only"
    if optimizer_cfg is not None:
        scheduler_type = (optimizer_cfg.get("scheduler") or scheduler_type).lower()
        # Back-compat shorthands
        if bool(optimizer_cfg.get("step_lr", False)):
            scheduler_type = "step"
        if bool(optimizer_cfg.get("cosine_wr", False)):
            scheduler_type = "cosine_wr"
    if scheduler_type == "onecycle":
        base_lr = float(opt_lr)
        pct_start = max(0.0, min(0.9, (warm_up_updates / total_opt_steps) if total_opt_steps > 0 else 0.01))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=base_lr,
            total_steps=total_opt_steps,
            pct_start=pct_start,
            cycle_momentum=False,
            anneal_strategy="cos",
        )
    elif scheduler_type == "step":
        step_size = int((optimizer_cfg or {}).get("step_size", 30000))
        gamma = float((optimizer_cfg or {}).get("gamma", 0.5))
        if warm_up_updates > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                opt,
                start_factor=1 / max(1, warm_up_updates),
                end_factor=1.0,
                total_iters=warm_up_updates,
            )
            after = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
            scheduler = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, after], milestones=[warm_up_updates])
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
    elif scheduler_type in ("cosine_wr", "cosine_restart", "sgdr"):
        T_0 = int((optimizer_cfg or {}).get("T_0", max(1, total_opt_steps // 8)))
        T_mult = int((optimizer_cfg or {}).get("T_mult", 2))
        eta_min = float((optimizer_cfg or {}).get("eta_min", 0.0))
        if warm_up_updates > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                opt,
                start_factor=1 / max(1, warm_up_updates),
                end_factor=1.0,
                total_iters=warm_up_updates,
            )
            after = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
            scheduler = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, after], milestones=[warm_up_updates])
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
    else:
        # warmup only or constant lr
        if warm_up_updates > 0:
            scheduler = torch.optim.lr_scheduler.LinearLR(
                opt,
                start_factor=1 / max(1, warm_up_updates),
                end_factor=1.0,
                total_iters=warm_up_updates,
            )
        else:
            scheduler = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=1)

    # AMP / Accumulation / EMA
    use_amp = bool(cfg_dict["posenet_train"].get("use_amp", True))
    accum_steps = int(cfg_dict["posenet_train"].get("accum_steps", 1))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    ema_decay = float(cfg_dict["posenet_train"].get("ema_decay", 0.0) or 0.0)
    ema_model = None
    if ema_decay > 0.0:
        base_model = train_module.module if hasattr(train_module, "module") else train_module
        ema_model = deepcopy(base_model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)


    # Resume training state if a checkpoint is provided; otherwise optionally load pretrained weights
    loaded_global_step = 0
    if resume_ckpt_path is not None:
        try:
            if is_main_process:
                logging.info(f"Resuming from checkpoint: {resume_ckpt_path}")
            loaded_global_step = _load_training_state(
                resume_ckpt_path,
                train_module,
                opt,
                scheduler,
                scaler if use_amp else None,
                ema_model,
                is_distributed=is_distributed,
                local_rank=local_rank,
            )
        except Exception as e:
            if is_main_process:
                logging.warning(f"Failed to fully resume from {resume_ckpt_path}: {e}. Will proceed with available weights.")
    else:
        # Load pretrained if provided and exists
        pretrained_path = getattr(cfg.checkpointing, "pretrained_model", None)
        if isinstance(pretrained_path, str) and os.path.isfile(pretrained_path):
            try:
                num = _load_pretrained_weights(pretrained_path, train_module)
                if is_main_process:
                    logging.info(f"Loaded {num} parameters from pretrained: {pretrained_path}")
                # Sync EMA to current model if EMA is enabled
                if ema_model is not None and num > 0:
                    base_model = train_module.module if hasattr(train_module, "module") else train_module
                    ema_model.load_state_dict(base_model.state_dict(), strict=False)
            except Exception as e:
                if is_main_process:
                    logging.warning(f"Failed to load pretrained weights from {pretrained_path}: {e}")

    # 若恢复 global_step>0，但调度器状态未成功恢复，基于已训练步数进行“快进”，避免重复 warmup
    try:
        if loaded_global_step > 0:
            prev_opt_steps = max(
                0, loaded_global_step // max(1, accum_for_sched)
            )
            last_epoch = getattr(scheduler, "last_epoch", -1)
            need_ff = (last_epoch is None) or (int(last_epoch) < prev_opt_steps - 1)
            if need_ff:
                # 设置到与历史优化器步数一致的位置
                scheduler.step(prev_opt_steps)
                if is_main_process:
                    logging.info(
                        f"Fast-forward scheduler to opt_step={prev_opt_steps} "
                        f"(last_epoch was {last_epoch})."
                    )
    except Exception as e:
        if is_main_process:
            logging.warning(f"Failed to fast-forward scheduler: {e}")

    # Data: 支持 MegaDepth, ScanNet 或混合
    dataset_type = cfg_dict["posenet_train"].get(
        "dataset_type", "megadepth"
    ).lower()
    megadepth_root = os.environ.get(
        "MEGADEPTH_ROOT", "/mnt/data/jun.wang03/xfeat_data"
    )
    scannet_root = os.environ.get("SCANNET_ROOT", None)
    
    if dataset_type == "scannet":
        # 仅使用 ScanNet
        if scannet_root is None:
            raise ValueError(
                "SCANNET_ROOT env var required for ScanNet training"
            )
        
        # 获取图像尺寸配置 (W, H)
        training_res = cfg_dict["posenet_train"].get("training_res", None)
        img_resize = tuple(training_res) if training_res else None
        
        # 获取数据增强配置
        augmentation = cfg_dict["posenet_train"].get("augmentation", None)
        
        loader = make_scannet_dataloader_scene_balance(
            scannet_root,
            cfg_dict["posenet_train"]["batch_size"],
            cfg_dict["posenet_train"]["num_workers"],
            distributed=is_distributed,
            rank=rank,
            world_size=world_size,
            seed=int(cfg_dict.get("seed", 0)),
            min_overlap_score=cfg_dict["posenet_train"].get(
                "min_overlap_score", 0.4
            ),
            img_resize=img_resize,
            augmentation=augmentation,
            parallel_load=cfg_dict["posenet_train"].get(
                "parallel_load_data", True
            ),
            n_samples_per_subset=cfg_dict["posenet_train"].get(
                "n_samples_per_subset", 200
            ),
        )
    elif dataset_type == "mixed":
        # 混合使用 MegaDepth 和 ScanNet
        scannet_ratio = float(
            cfg_dict["posenet_train"].get("scannet_ratio", 0.3)
        )
        loader = make_mixed_dataloader(
            megadepth_root,
            scannet_root,
            cfg_dict["posenet_train"]["batch_size"],
            cfg_dict["posenet_train"]["num_workers"],
            distributed=is_distributed,
            rank=rank,
            world_size=world_size,
            seed=int(cfg_dict.get("seed", 0)),
            scannet_ratio=scannet_ratio,
        )
    else:
        # 默认使用 MegaDepth
        use_train_list = cfg_dict["posenet_train"].get(
            "use_train_list", True
        )
        
        # 获取数据增强配置
        augmentation = cfg_dict["posenet_train"].get("augmentation", None)
        
        loader = make_dataloader(
            megadepth_root,
            cfg_dict["posenet_train"]["batch_size"],
            cfg_dict["posenet_train"]["num_workers"],
            distributed=is_distributed,
            rank=rank,
            world_size=world_size,
            seed=int(cfg_dict.get("seed", 0)),
            use_train_list=use_train_list,
            augmentation=augmentation,
        )


    # One-shot LR sweep (range test) before training, optional
    try:
        lr_sweep_cfg = cfg_dict["posenet_train"].get("lr_sweep", {}) or {}
    except Exception:
        lr_sweep_cfg = {}
    env_enabled = os.environ.get("LR_SWEEP_ONCE", "0") == "1"
    cfg_enabled = bool(cfg_dict["posenet_train"].get("lr_sweep_once", False)) or bool(lr_sweep_cfg.get("enabled", False))
    if env_enabled or cfg_enabled:
        steps_sweep = int(os.environ.get("LR_SWEEP_STEPS", str(lr_sweep_cfg.get("steps", 500))))
        lr_min_sweep = float(os.environ.get("LR_MIN", str(lr_sweep_cfg.get("lr_min", 1e-6))))
        lr_max_sweep = float(os.environ.get("LR_MAX", str(lr_sweep_cfg.get("lr_max", 1e-1))))
        rec_lr, sweep_losses, sweep_lrs = _run_lr_sweep_once(
            train_module=train_module,
            loss_fn=loss_fn,
            loader=loader,
            device=device,
            steps=steps_sweep,
            lr_min=lr_min_sweep,
            lr_max=lr_max_sweep,
            weight_decay=float(weight_decay),
            use_amp=use_amp,
            is_main_process=is_main_process,
            writer=writer,
        )
        if is_main_process:
            # Save CSV
            try:
                result_dir = (out_root / time_str / "lr_sweep")
                result_dir.mkdir(parents=True, exist_ok=True)
                csv_path = result_dir / "lr_sweep.csv"
                with open(csv_path, "w") as f:
                    f.write("step,lr,loss\n")
                    for i, (lr_v, loss_v) in enumerate(zip(sweep_lrs, sweep_losses)):
                        f.write(f"{i},{lr_v},{loss_v}\n")
                print(f"[LR Sweep] recommended lr: {rec_lr:.6g} | saved to {csv_path}")
            except Exception as e:
                print(f"[LR Sweep] save failed: {e}")
        # Optionally apply recommended LR to optimizer and scheduler
        apply_enabled = os.environ.get("LR_SWEEP_APPLY", "0") == "1" or bool(lr_sweep_cfg.get("apply", False))
        if apply_enabled:
            parameters = filter(lambda p: p.requires_grad, train_module.parameters())
            if opt_name == "adamw":
                opt = optim.AdamW(parameters, lr=rec_lr, weight_decay=weight_decay)
            else:
                opt = optim.Adam(parameters, lr=rec_lr, weight_decay=weight_decay)
            # Rebuild scheduler with same policy using new base LR
            if scheduler_type == "onecycle":
                base_lr = float(rec_lr)
                pct_start = max(0.0, min(0.9, (warm_up_steps / steps_total) if steps_total > 0 else 0.01))
                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    opt,
                    max_lr=base_lr,
                    total_steps=steps_total,
                    pct_start=pct_start,
                    cycle_momentum=False,
                    anneal_strategy="cos",
                )
            elif scheduler_type == "step":
                step_size = int((optimizer_cfg or {}).get("step_size", 30000))
                gamma = float((optimizer_cfg or {}).get("gamma", 0.5))
                if warm_up_steps > 0:
                    warmup = torch.optim.lr_scheduler.LinearLR(
                        opt,
                        start_factor=1 / max(1, warm_up_steps),
                        end_factor=1.0,
                        total_iters=warm_up_steps,
                    )
                    after = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
                    scheduler = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, after], milestones=[warm_up_steps])
                else:
                    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=gamma)
            elif scheduler_type in ("cosine_wr", "cosine_restart", "sgdr"):
                T_0 = int((optimizer_cfg or {}).get("T_0", max(1, steps_total // 8)))
                T_mult = int((optimizer_cfg or {}).get("T_mult", 2))
                eta_min = float((optimizer_cfg or {}).get("eta_min", 0.0))
                if warm_up_steps > 0:
                    warmup = torch.optim.lr_scheduler.LinearLR(
                        opt,
                        start_factor=1 / max(1, warm_up_steps),
                        end_factor=1.0,
                        total_iters=warm_up_steps,
                    )
                    after = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
                    scheduler = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, after], milestones=[warm_up_steps])
                else:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T_0, T_mult=T_mult, eta_min=eta_min)
            else:
                if warm_up_steps > 0:
                    scheduler = torch.optim.lr_scheduler.LinearLR(
                        opt,
                        start_factor=1 / max(1, warm_up_steps),
                        end_factor=1.0,
                        total_iters=warm_up_steps,
                    )
                else:
                    scheduler = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=1)
            # 重新快进scheduler到resumed步数
            if loaded_global_step > 0:
                prev_opt_steps = max(0, loaded_global_step // max(1, accum_for_sched))
                try:
                    scheduler.step(prev_opt_steps)
                    if is_main_process:
                        logging.info(f"[LR Sweep Apply] Fast-forward scheduler to opt_step={prev_opt_steps}")
                except Exception as e:
                    if is_main_process:
                        logging.warning(f"[LR Sweep Apply] Failed to fast-forward scheduler: {e}")
            if is_main_process:
                print(f"[LR Sweep] applied recommended lr: {rec_lr:.6g}")
        # Sweep-only mode
        sweep_only = os.environ.get("LR_SWEEP_ONLY", "0") == "1" or bool(cfg_dict["posenet_train"].get("lr_sweep_only", False))
        if sweep_only:
            if is_main_process:
                print("[LR Sweep] sweep-only mode enabled; exiting after sweep.")
            if is_distributed and dist.is_initialized():
                dist.destroy_process_group()
            return

    # Preserve resumed global step
    global_step = int(loaded_global_step)

    # 初始化累积计数器和优化器步数（从resume恢复）
    accum_count = 0
    opt_step = max(0, loaded_global_step // max(1, accum_steps))
    if is_main_process:
        pbar = tqdm(total=cfg_dict["posenet_train"]["steps"], desc="Train PoseNet(MegaDepth)")
    else:
        pbar = None
    # If resumed, advance progress bar
    if pbar is not None and global_step > 0:
        try:
            pbar.update(global_step)
        except Exception:
            pass
    data_iter = iter(loader)
    current_epoch = 0
    # 采样多样性监控：跟踪每个epoch的样本数
    epoch_sample_count = 0
    epoch_start_step = global_step
    # Define a callable that returns a context manager; avoid passing unsupported kwargs to nullcontext
    if torch.cuda.is_available():
        def autocast_ctx():
            return torch.cuda.amp.autocast(enabled=use_amp)
    else:
        autocast_ctx = contextlib.nullcontext
        
    # if resume_ckpt_path is not None or pretrained_path is not None:
    #     # 确保加载后依然保持冻结
    #     for name, param in train_module.named_parameters():
    #         print(f"name: {name}, requires_grad: {param.requires_grad}")
    
    while global_step < cfg_dict["posenet_train"]["steps"]:
        # Measure data loading time per iteration
        t_data_start = time.time()
        data_time = 0.0
        try:
            batch_md = next(data_iter)
            data_time = time.time() - t_data_start
        except StopIteration:
            # Epoch结束，记录采样统计
            if is_main_process and epoch_sample_count > 0:
                epoch_steps = global_step - epoch_start_step
                logging.info(
                    f"Epoch {current_epoch} 完成: "
                    f"本epoch样本数={epoch_sample_count}, "
                    f"训练步数={epoch_steps}"
                )
                if writer is not None:
                    writer.add_scalar(
                        "epoch/samples_per_epoch",
                        epoch_sample_count,
                        current_epoch
                    )
            # 重置计数器
            epoch_sample_count = 0
            epoch_start_step = global_step
            # New epoch for distributed sampler to reshuffle
            if is_distributed and hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                current_epoch += 1
                loader.sampler.set_epoch(current_epoch)
            elif not is_distributed and hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                # 非分布式训练也支持epoch-aware采样
                current_epoch += 1
                loader.sampler.set_epoch(current_epoch)
            data_iter = iter(loader)
            batch_md = next(data_iter)
            data_time = time.time() - t_data_start

        # Move to device
        for k, v in list(batch_md.items()):
            if isinstance(v, torch.Tensor):
                batch_md[k] = v.to(device, non_blocking=True)

        # 统计当前batch的样本数
        batch_size = batch_md["image0"].shape[0]
        epoch_sample_count += batch_size

        # Build context for enhancer (B,2,...) and adjust intrinsics to resized images
        img0, img1 = batch_md["image0"], batch_md["image1"]  # [B,3,H,W]
        K0, K1 = batch_md["K0"], batch_md["K1"]             # [B,3,3]
        s0, s1 = batch_md.get("scale0", None), batch_md.get("scale1", None)
        if s0 is not None and s1 is not None:
            K0 = adjust_intrinsics_with_scale(K0, s0, img0.shape[-2:])
            K1 = adjust_intrinsics_with_scale(K1, s1, img1.shape[-2:])

        # If needed, pad to common size per-batch
        _, _, h0, w0 = img0.shape
        _, _, h1, w1 = img1.shape
        Ht, Wt = max(h0, h1), max(w0, w1)
        if h0 != Ht or w0 != Wt:
            img0 = F.pad(img0, (0, Wt - w0, 0, Ht - h0))
        if h1 != Ht or w1 != Wt:
            img1 = F.pad(img1, (0, Wt - w1, 0, Ht - h1))

        images = torch.stack([img0, img1], dim=1)             # [B,2,3,H,W]
        intrinsics = torch.stack([K0, K1], dim=1)              # [B,2,3,3]
        B, V, C, H, W = images.shape
        near = torch.full((B, V), 0.01, device=device, dtype=images.dtype)
        far = torch.full((B, V), 1000.0, device=device, dtype=images.dtype)
        
        images_vit = None
        intrinsics_vit = None
        if enh_cfg.pose_enhancer.vit_encoder is not None:
            images_vit = torch.stack([batch_md["image0_vit"], batch_md["image1_vit"]], dim=1)  # [B,2,3,H,W]
            intrinsics_vit = torch.stack([batch_md["K0_vit"], batch_md["K1_vit"]], dim=1)    # [B,2,3,3]
        context = {
            "image": images,
            "intrinsics": intrinsics,
            "near": near,
            "far": far,
            "gt_pose_0to1": batch_md["T_0to1"],
            "gt_pose_1to0": batch_md["T_1to0"],
            "gt_depth0": batch_md["depth0"],
            "gt_depth1": batch_md["depth1"],
            "global_step": torch.tensor([global_step], device=device),
            "image_vit": images_vit,
            "intrinsics_vit": intrinsics_vit,
        }

        # Optimizer zero_grad only at accumulation window start
        if accum_count == 0:
            opt.zero_grad(set_to_none=True)

        # Forward
        if hasattr(enhancer, "get_batch_shim"):
            context = enhancer.get_batch_shim()(
                {"context": context})["context"]

        # Measure forward(inference) time
        t_fwd_start = time.time()
        with autocast_ctx():
            ctx, _ = train_module(context, ())
            eo = ctx.get("_enhancer_outputs", {}) if isinstance(
                ctx, dict
            ) else {}
            pred_01 = eo.get("pred_pose_0to1", None)
            has_pred = pred_01 is not None
            gt_01 = batch_md["T_0to1"]
            
            # 完整pose loss（旋转+平移）；FM 模式走 V2LossComputer 以使用 per-step 旋转 loss
            loss, res = (None, {})
            if has_pred:
                if eo.get("fm_enabled", False) and loss_computer is not None:
                    batch_for_loss = {
                        "T_0to1": batch_md["T_0to1"],
                        "T_1to0": batch_md.get("T_1to0"),
                        "depth0": batch_md.get("depth0"),
                        "depth1": batch_md.get("depth1"),
                        "K0": context["intrinsics"][:, 0],
                        "K1": context["intrinsics"][:, 1],
                        "rotation_stage1_mode": getattr(
                            enh_cfg.pose_enhancer, "rotation_stage1_mode", "full"
                        ),
                    }
                    loss, res = loss_computer.compute_loss(
                        eo, batch_for_loss, images, global_step
                    )
                    if is_main_process and "fm_rot_loss" in res:
                        for k, v in res.items():
                            if "fm_rot" in k:
                                writer.add_scalar(
                                    f"fm_mode/{k}",
                                    v.item() if isinstance(v, torch.Tensor) else v,
                                    global_step
                                )
                    if hasattr(loss_fn, "_compute_epipolar_consistency"):
                        output_epi = DecoderOutput(color=images)
                        output_epi.pred_pose_0to1 = pred_01
                        output_epi.gt_pose_0to1 = gt_01
                        epipolar_loss, _ = loss_fn._compute_epipolar_consistency(
                            output_epi, batch_md
                        )
                        if epipolar_loss > 0:
                            loss = loss + epipolar_loss
                            res["loss_epipolar"] = epipolar_loss.detach().item()
                else:
                    loss, res = compute_pose_loss(
                        pred_01, gt_01, eo, images, loss_fn, global_step,
                        compute_epipolar=True,
                        batch=batch_md
                    )
                epipolar_loss = res.get("loss_epipolar", 0.0)
                if epipolar_loss > 0.0 and writer is not None:
                    writer.add_scalar(
                        "train/loss_epipolar",
                        epipolar_loss,
                        global_step
                    )

            score_loss_weight = cfg_dict["posenet_train"].get(
                "score_loss_weight", 1.0
            )
            if has_pred and score_loss_weight > 0.0:
                score_map = eo.get("score_map", None)
                score_gt_01 = batch_md.get("score_gt_01", None)
                valid_01 = batch_md.get("valid_01", None)
                if score_map is not None and score_gt_01 is not None:
                    score_loss, score_res = compute_score_loss(
                        score_map, score_gt_01, valid_01
                    )
                    loss = loss + score_loss_weight * score_loss
                    res.update(score_res)
                    if (
                        writer is not None
                        and is_main_process
                        and (global_step % log_every == 0)
                    ):
                        writer.add_scalar(
                            "train/score_l1",
                            score_res["score_l1"],
                            global_step,
                        )
                        writer.add_scalar(
                            "train/score_pred_mean",
                            score_res["score_pred_mean"],
                            global_step,
                        )
                        writer.add_scalar(
                            "train/score_gt_mean",
                            score_res["score_gt_mean"],
                            global_step,
                        )

            pc_grad = cfg_dict["posenet_train"].get("pc_grad", False)
            enable_bidir_wrap = enh_cfg.pose_enhancer.enable_bidir_wrap_train
            # # 训练时可选加入 1->0 方向损失（评测仍只看 0->1）
            # loss_rev = None
            # res_rev = None
            # if (has_pred and enable_bidir_wrap and 
            #     train_module.training and not is_multi_stage):
            #     pred_10 = eo.get("pred_pose_1to0", None)
            #     if pred_10 is not None and ("T_1to0" in batch_md):
            #         gt_10 = batch_md["T_1to0"]
            #         loss_rev, res_rev = compute_pose_loss(
            #             pred_10, gt_10, eo, images, loss_fn, global_step
            #         )
            #         loss = loss + loss_rev
            
            # 多级旋转监督损失
            is_multi_stage_rot = eo.get("is_multi_stage_rot", False)
            multi_stage_rot_loss = None
            # if is_multi_stage_rot and train_module.training:
            #     all_rot_coarse_0to1 = eo.get(
            #         "all_pred_rot_coarse_0to1", []
            #     )
            #     all_rot_refined_0to1 = eo.get(
            #         "all_pred_rot_refined_0to1", []
            #     )
            #     all_rot_coarse_1to0 = eo.get(
            #         "all_pred_rot_coarse_1to0", []
            #     )
            #     all_rot_refined_1to0 = eo.get(
            #         "all_pred_rot_refined_1to0", []
            #     )
            #     all_rot0_log_var_0to1 = eo.get(
            #         "all_rot0_log_var_0to1", []
            #     )
            #     all_rot1_log_var_0to1 = eo.get(
            #         "all_rot1_log_var_0to1", []
            #     )
            #     all_rot0_log_var_1to0 = eo.get(
            #         "all_rot0_log_var_1to0", []
            #     )
            #     all_rot1_log_var_1to0 = eo.get(
            #         "all_rot1_log_var_1to0", []
            #     )
                
            #     # 准备 GT
            #     gt_01 = batch_md["T_0to1"]
            #     gt_10 = batch_md.get("T_1to0", None)
                
            #     rotation_stage1_mode = getattr(
            #         cfg.model.enhancer.pose_enhancer, 
            #         "rotation_stage1_mode", 
            #         "full"
            #     )
                
            #     # 对每个 stage 计算 coarse 和 refined 旋转损失
            #     stage_loss_list = []
                
            #     for stage_idx in range(len(all_rot_coarse_0to1)):
            #         # 使用抽象函数计算 0->1 方向
            #         stage_results = compute_single_stage_rotation_loss(
            #             pred_rot_coarse=all_rot_coarse_0to1[stage_idx],
            #             pred_rot_refined=(
            #                 all_rot_refined_0to1[stage_idx]
            #                 if (all_rot_refined_0to1 and
            #                     stage_idx < len(all_rot_refined_0to1))
            #                 else None
            #             ),
            #             gt_transform=gt_01,
            #             rotation_stage1_mode=rotation_stage1_mode,
            #             eo=eo,
            #             images=images,
            #             loss_fn=loss_fn,
            #             global_step=global_step,
            #             rot_log_var_coarse=(
            #                 all_rot0_log_var_0to1[stage_idx]
            #                 if (all_rot0_log_var_0to1 and
            #                     stage_idx < len(all_rot0_log_var_0to1))
            #                 else None
            #             ),
            #             rot_log_var_refined=(
            #                 eo.get("all_rot_combined_log_var_0to1", [])[
            #                     stage_idx
            #                 ]
            #                 if (eo.get("all_rot_combined_log_var_0to1", [])
            #                     and stage_idx < len(
            #                         eo.get(
            #                             "all_rot_combined_log_var_0to1", []
            #                         )
            #                     ))
            #                 else (
            #                     all_rot1_log_var_0to1[stage_idx]
            #                     if (all_rot1_log_var_0to1 and
            #                         stage_idx < len(all_rot1_log_var_0to1))
            #                     else None
            #                 )
            #             ),
            #             direction="0to1",
            #             stage_idx=stage_idx,
            #             writer=writer,
            #             is_main_process=is_main_process,
            #             log_every=log_every
            #         )
                    
            #         stage_loss_list.append(stage_results['coarse_loss'])
            #         if stage_results['refined_loss'] is not None:
            #             stage_loss_list.append(stage_results['refined_loss'])
                    
            #         # 1->0 方向（如果启用）
            #         if enable_bidir_wrap and gt_10 is not None:
            #             stage_results_rev = compute_single_stage_rotation_loss(
            #                 pred_rot_coarse=all_rot_coarse_1to0[stage_idx],
            #                 pred_rot_refined=(
            #                     all_rot_refined_1to0[stage_idx]
            #                     if (all_rot_refined_1to0 and
            #                         stage_idx < len(all_rot_refined_1to0))
            #                     else None
            #                 ),
            #                 gt_transform=gt_10,
            #                 rotation_stage1_mode=rotation_stage1_mode,
            #                 eo=eo,
            #                 images=images,
            #                 loss_fn=loss_fn,
            #                 global_step=global_step,
            #                 rot_log_var_coarse=(
            #                     all_rot0_log_var_1to0[stage_idx]
            #                     if (all_rot0_log_var_1to0 and
            #                         stage_idx < len(all_rot0_log_var_1to0))
            #                     else None
            #                 ),
            #                 rot_log_var_refined=(
            #                     eo.get("all_rot_combined_log_var_1to0", [])[
            #                         stage_idx
            #                     ]
            #                     if (eo.get("all_rot_combined_log_var_1to0", [])
            #                         and stage_idx < len(
            #                             eo.get(
            #                                 "all_rot_combined_log_var_1to0", []
            #                             )
            #                         ))
            #                     else (
            #                         all_rot1_log_var_1to0[stage_idx]
            #                         if (all_rot1_log_var_1to0 and
            #                             stage_idx < len(all_rot1_log_var_1to0))
            #                         else None
            #                     )
            #                 ),
            #                 direction="1to0",
            #                 stage_idx=stage_idx,
            #                 writer=writer,
            #                 is_main_process=is_main_process,
            #                 log_every=log_every
            #             )
                        
            #             stage_loss_list.append(
            #                 stage_results_rev['coarse_loss']
            #             )
            #             if stage_results_rev['refined_loss'] is not None:
            #                 stage_loss_list.append(
            #                     stage_results_rev['refined_loss']
            #                 )
                
            #     # 所有 stage 的旋转损失取平均
            #     if stage_loss_list:
            #         multi_stage_rot_loss = torch.stack(
            #             stage_loss_list
            #         ).mean()
                    
            #         if is_main_process and (global_step % log_every == 0):
            #             writer.add_scalar(
            #                 "multi_stage_rot/total_loss",
            #                 multi_stage_rot_loss.item(),
            #                 global_step
            #             )
                        
            rotation_stage1_mode = getattr(
                    cfg.model.enhancer.pose_enhancer, "rotation_stage1_mode", "full"
                )
          
            coarse_loss = None
            coarse_res = None
            # 只在非多级旋转监督且不存在refined的情况下计算单独的 coarse loss
            if ('pred_rot_coarse_0to1' in eo and 
                not is_multi_stage_rot and 
                'pred_rot_coarse_fine_0to1' not in eo and not eo.get("fm_enabled", False)):
                pred_rot_coarse_0to1 = eo.get("pred_rot_coarse_0to1", None)
                gt_coarse_0to1 = gt_01.clone()
                
                # 检查是否配置为yaw_only模式
                
                if rotation_stage1_mode == "yaw_only":
                    # yaw_only模式：从GT中提取z轴旋转作为监督
                    gt_R = gt_01[:, :3, :3]  # [B, 3, 3]
                    gt_yaw_R = extract_yaw_rotation_matrix(gt_R)  # [B, 3, 3]
                    
                    # 构造只包含z轴旋转的GT pose
                    gt_coarse_0to1[:, :3, :3] = gt_yaw_R
                    gt_coarse_0to1[:, :3, 3] = 0.0  # 平移为0
                    
                    if False:
                        homo_rot(
                            context["image"][0, 0],
                            context["image"][0, 1],
                            context["intrinsics"][0, 0],
                            context["intrinsics"][0, 1],
                            gt_coarse_0to1[0],
                            save_path=(
                                "/mnt/data/jun.wang03/IUPPose/"
                                "train_homo_rot.png"
                            ),
                            alpha=0.5,
                            visualize_euler_decomp=True,
                            )
                else:
                    # full模式：使用完整旋转，平移为0
                    gt_coarse_0to1[:, :3, 3] = 0.0
                
                # 获取可选的rot_log_var
                rot_log_var = (
                    eo.get("rot0_log_var_0to1", None) 
                    if 'rot0_log_var_0to1' in eo 
                    else None
                )
                coarse_loss, coarse_res = compute_pose_loss(
                    pred_rot_coarse_0to1,
                    gt_coarse_0to1,
                    eo,
                    images,
                    loss_fn,
                    global_step,
                    rot_log_var_override=rot_log_var
                )
                if is_main_process and (global_step % log_every == 0):
                    writer.add_scalar("coarse_loss", coarse_loss.item(), global_step)
                    writer.add_scalar("coarse_rot_deg", coarse_res['rot_deg'], global_step)
            # reverse-direction coarse rotation-only loss (1->0)
            coarse_rev_loss = None
            coarse_rev_res = None
            # 只在非多级旋转监督且不存在refined的情况下计算单独的 coarse loss
            if (enable_bidir_wrap and 
                ('pred_rot_coarse_1to0' in eo) and 
                not is_multi_stage_rot and
                'pred_rot_coarse_fine_1to0' not in eo):
                pred_rot_coarse_1to0 = eo.get("pred_rot_coarse_1to0", None)
                gt_10 = batch_md.get("T_1to0", None)
                if (gt_10 is not None) and (pred_rot_coarse_1to0 is not None):
                    gt_coarse_1to0 = gt_10.clone()
                    
                    if rotation_stage1_mode == "yaw_only":
                        gt_R_10 = gt_10[:, :3, :3]
                        gt_yaw_R_10 = extract_yaw_rotation_matrix(gt_R_10)
                        gt_coarse_1to0[:, :3, :3] = gt_yaw_R_10
                        gt_coarse_1to0[:, :3, 3] = 0.0
                    else:
                        gt_coarse_1to0[:, :3, 3] = 0.0
                    
                    # 获取可选的rot_log_var
                    rot_log_var_rev = (
                        eo.get("rot0_log_var_1to0", None)
                        if 'rot0_log_var_1to0' in eo
                        else None
                    )
                    coarse_rev_loss, coarse_rev_res = compute_pose_loss(
                        pred_rot_coarse_1to0,
                        gt_coarse_1to0,
                        eo,
                        images,
                        loss_fn,
                        global_step,
                        rot_log_var_override=rot_log_var_rev
                    )
                    if is_main_process and (global_step % log_every == 0):
                        writer.add_scalar(
                            "coarse_loss_rev", 
                            coarse_rev_loss.item(), 
                            global_step
                        )
                        writer.add_scalar(
                            "coarse_rot_deg_rev", 
                            coarse_rev_res['rot_deg'], 
                            global_step
                        )
            # 单阶段 refined rotation (0->1)
            coarse_fine_loss = None
            coarse_fine_res = None
            if 'pred_rot_coarse_fine_0to1' in eo and not eo.get("fm_enabled", False):
                stage_results = compute_single_stage_rotation_loss(
                    pred_rot_coarse=eo.get("pred_rot_coarse_0to1"),
                    pred_rot_refined=eo.get("pred_rot_coarse_fine_0to1"),
                    gt_transform=gt_01,
                    rotation_stage1_mode=rotation_stage1_mode,
                    eo=eo,
                    images=images,
                    loss_fn=loss_fn,
                    global_step=global_step,
                    rot_log_var_coarse=(
                        eo.get("rot0_log_var_0to1", None)
                    ),
                    rot_log_var_refined=(
                        eo.get("rot_combined_log_var_0to1")
                        if "rot_combined_log_var_0to1" in eo
                        else eo.get("rot_log_var", None)
                    ),
                    direction="0to1",
                    stage_idx=None,
                    writer=writer,
                    is_main_process=is_main_process,
                    log_every=log_every
                )
                # 同时使用 coarse 和 refined loss（避免重复计算）
                coarse_loss = stage_results['coarse_loss']
                coarse_res = stage_results['coarse_res']
                coarse_fine_loss = stage_results['refined_loss']
                coarse_fine_res = stage_results['refined_res']
            # 单阶段 refined rotation (1->0)
            coarse_fine_rev_loss = None
            coarse_fine_rev_res = None
            if enable_bidir_wrap and ('pred_rot_coarse_fine_1to0' in eo):
                gt_10 = batch_md.get("T_1to0", None)
                if gt_10 is not None:
                    stage_results_rev = compute_single_stage_rotation_loss(
                        pred_rot_coarse=eo.get("pred_rot_coarse_1to0"),
                        pred_rot_refined=eo.get("pred_rot_coarse_fine_1to0"),
                        gt_transform=gt_10,
                        rotation_stage1_mode=rotation_stage1_mode,
                        eo=eo,
                        images=images,
                        loss_fn=loss_fn,
                        global_step=global_step,
                        rot_log_var_coarse=(
                            eo.get("rot0_log_var_1to0", None)
                        ),
                        rot_log_var_refined=(
                            eo.get("rot_combined_log_var_1to0")
                            if "rot_combined_log_var_1to0" in eo
                            else eo.get("rot_log_var", None)
                        ),
                        direction="1to0",
                        stage_idx=None,
                        writer=writer,
                        is_main_process=is_main_process,
                        log_every=log_every
                    )
                    # 同时使用 coarse 和 refined loss（避免重复计算）
                    coarse_rev_loss = stage_results_rev['coarse_loss']
                    coarse_rev_res = stage_results_rev['coarse_res']
                    coarse_fine_rev_loss = stage_results_rev['refined_loss']
                    coarse_fine_rev_res = stage_results_rev['refined_res']
            # homo_res01s = eo.get("homo_res01", None)
            # homo_res10s = eo.get("homo_res10", None)
            # gt_images = eo.get("gt_images", None)
            # if homo_res01s is not None and homo_res10s is not None and gt_images is not None:
            #     for i, (homo_res01, homo_res10) in enumerate(zip(homo_res01s, homo_res10s)):
            #         homo_loss01 = intensity_loss(homo_res01[0], gt_images[:,1], mask=homo_res01[1], l_num=1)
            #         homo_loss10 = intensity_loss(homo_res10[0], gt_images[:,0], mask=homo_res10[1], l_num=1)
            #         homo_loss = homo_loss01 + homo_loss10
            #         if is_main_process:
            #             pbar.set_description(f"Train PoseNet(MD) | step {global_step} | loss {loss.item():.4f} rot_deg {res['rot_deg']:.2f} trans_deg {res['trans_deg']:.2f} trans_scale {res['trans_scale']:.3f} homo_loss: {homo_loss.item()}")
            #         if is_main_process:
            #             writer.add_scalar("homo_loss", homo_loss.item(), global_step)
            #         # w = alpha * min(1.0, float(global_step) / float(max(1, warm_up_steps)))
            #         loss = homo_loss * 10.0 + loss * 0.0
            homo_res = eo.get("homo_res", None)
            gt_images = eo.get("gt_images", None)
            homo_losses = []
            if homo_res is not None:
                for i, (wrap_image, wrap_one_image) in enumerate(homo_res):
                    homo_loss = intensity_loss(wrap_image, gt_images[:,0], mask=wrap_one_image, l_num=1)
                    homo_losses.append(homo_loss * 4**(2-i))
                if is_main_process and (global_step % log_every == 0):
                    pbar.set_description(f"Train PoseNet(MD) | step {global_step} | loss {loss.item():.4f} rot_deg {res['rot_deg']:.2f} trans_deg {res['trans_deg']:.2f} trans_scale {res['trans_scale']:.3f} homo_loss: {sum(homo_losses).item()}")
                if writer is not None and is_main_process and (global_step % log_every == 0):
                    writer.add_scalar("homo_loss", sum(homo_losses).item(), global_step)
            # Inverse-depth supervision (both views; view0 GT is rotated to current frame)
            def _compute_inv_depth_loss(dir_tag: str, inv_depth_map, eo_local, batch, cfg_local, *, pc_grad_flag: bool, writer_local, step: int, log_every_n: int):
                """
                dir_tag: "01" for 0->1 supervision; "10" for 1->0 supervision
                inv_depth_map: predicted inverse depth map tensor [B,C,Hf,Wf] or [B,Hf,Wf]
                eo_local: enhancer outputs dict (to fetch predicted rotations)
                batch: batch_md dict (to fetch K0/K1, depths and GT transforms)
                """
                if inv_depth_map is None:
                    return None
                tgt_key = "depth1" if dir_tag == "01" else "depth0"
                src_key = "depth0" if dir_tag == "01" else "depth1"
                if tgt_key not in batch:
                    return None
                assert pc_grad_flag is False
                pred_all = inv_depth_map
                if pred_all.dim() == 3:
                    pred_all = pred_all.unsqueeze(1)  # [B,1,Hf,Wf]
                Ht, Wt = batch[tgt_key].shape[-2], batch[tgt_key].shape[-1]
                pred_up_all = F.interpolate(pred_all, size=(Ht, Wt), mode="bilinear", align_corners=False)  # [B,C,H,W]
                # target GT (always supervise target-channel)
                gt_t = batch[tgt_key]
                valid_t = torch.isfinite(gt_t) & (gt_t > 0)
                inv_gt_t = 1.0 / gt_t.clamp_min(1e-6)
                loss_terms = []
                Cpred = pred_up_all.shape[1]
             
                if Cpred >= 2:
                    # target channel supervise
                    pred_t_up = pred_up_all[:, 1]
                    if pred_t_up.dim() == 4:
                        pred_t_up = pred_t_up.squeeze(1)
                    if valid_t.any():
                        loss_terms.append((pred_t_up[valid_t] - inv_gt_t[valid_t]).abs().mean())
                    # source aligned to target via homography
                    gt_s = batch.get(src_key, None)
                    if gt_s is not None:
                        inv_gt_s = 1.0 / gt_s.clamp_min(1e-6)
                        # Build homography H = K_t R_total K_s^{-1}
                        # Choose rotation: predicted or GT (debug flag)
                        debug_rot_gt = bool(cfg_local["posenet_train"].get("debug_translation_use_gt_rotation", False))
                        if debug_rot_gt:
                            T_key = "T_0to1" if dir_tag == "01" else "T_1to0"
                            T = batch[T_key]
                            R_total = T[..., :3, :3]
                        else:
                            if dir_tag == "01":
                                R0p = eo_local.get("pred_rot_coarse_0to1", None)
                                R1p = eo_local.get("pred_rot_coarse_fine_0to1", None)
                            else:
                                R0p = eo_local.get("pred_rot_coarse_1to0", None)
                                R1p = eo_local.get("pred_rot_coarse_fine_1to0", None)
                            if (R0p is not None) and (R0p.dim() == 3) and (R0p.shape[-2:] == (4, 4)):
                                R_total = R0p[..., :3, :3]
                                if (R1p is not None) and (R1p.dim() == 3) and (R1p.shape[-2:] == (4, 4)):
                                    R_total = R1p[..., :3, :3] @ R_total
                            else:
                                R_total = torch.eye(3, device=pred_up_all.device, dtype=pred_up_all.dtype).unsqueeze(0).expand(pred_up_all.shape[0], -1, -1)
                        # Denormalize intrinsics to pixel coords
                        K0_px = denorm_intrinsics_for_feature(batch["K0"], Ht, Wt)
                        K1_px = denorm_intrinsics_for_feature(batch["K1"], Ht, Wt)
                        K_s_px = K0_px if dir_tag == "01" else K1_px
                        K_t_px = K1_px if dir_tag == "01" else K0_px
                        Hmat = K_t_px @ R_total @ torch.inverse(K_s_px)
                        inv_s = inv_gt_s.unsqueeze(1)  # [B,1,H,W]
                        inv_s_warp, valid_s = warp_perspective_torch(inv_s, Hmat.detach(), (Ht, Wt), mode="bilinear", padding_mode="zeros", align_corners=True)
                        inv_s_warp = inv_s_warp.squeeze(1)
                        valid_s = valid_s.squeeze(1) > 0.5
                        if valid_s.any():
                            pred_s_up = pred_up_all[:, 0]
                            if pred_s_up.dim() == 4:
                                pred_s_up = pred_s_up.squeeze(1)
                            loss_terms.append((pred_s_up[valid_s] - inv_s_warp[valid_s]).abs().mean())
                else:
                    # Single-channel prediction: supervise against target view only
                    pred_t_up = pred_up_all[:, 0]
                    if pred_t_up.dim() == 4:
                        pred_t_up = pred_t_up.squeeze(1)
                    if valid_t.any():
                        loss_terms.append((pred_t_up[valid_t] - inv_gt_t[valid_t]).abs().mean())
                if len(loss_terms) == 0:
                    return None
                depth_l = sum(loss_terms) / len(loss_terms)
                if writer_local is not None and is_main_process and (step % log_every_n == 0):
                    writer_local.add_scalar(f"inv_depth_loss/{dir_tag}", depth_l.item(), step)
                return depth_l

            def _compute_inv_depth_loss_based(dir_tag: str, inv_depth_map, eo_local, batch, cfg_local, *, pc_grad_flag: bool, writer_local, step: int, log_every_n: int):
                """
                dir_tag: "01" for 0->1 supervision; "10" for 1->0 supervision
                inv_depth_map: predicted inverse depth map tensor [B,C,Hf,Wf] or [B,Hf,Wf]
                eo_local: enhancer outputs dict (to fetch predicted rotations)
                batch: batch_md dict (to fetch K0/K1, depths and GT transforms)
                """
                if inv_depth_map is None:
                    return None
                tgt_key = "depth1" if dir_tag == "01" else "depth0"
                src_key = "depth0" if dir_tag == "01" else "depth1"
                if tgt_key not in batch:
                    return None
                assert pc_grad_flag is False
                pred_all = inv_depth_map
                if pred_all.dim() == 3:
                    pred_all = pred_all.unsqueeze(1)  # [B,1,Hf,Wf]
                Ht, Wt = batch[tgt_key].shape[-2], batch[tgt_key].shape[-1]
                pred_up_all = F.interpolate(pred_all, size=(Ht, Wt), mode="bilinear", align_corners=False)  # [B,C,H,W]
                # target GT (always supervise target-channel)
                gt_t = batch[tgt_key]
                valid_t = torch.isfinite(gt_t) & (gt_t > 0)
                # inv_gt_t = 1.0 / gt_t.clamp_min(1e-1)
                inv_gt_t = torch.log(gt_t.clamp_min(1e-1))
                loss_terms = []
                Cpred = pred_up_all.shape[1]
             
                if Cpred >= 2:
                    # target channel supervise
                    pred_t_up = pred_up_all[:, 1]
                    if pred_t_up.dim() == 4:
                        pred_t_up = pred_t_up.squeeze(1)
                    if valid_t.any():
                        loss_terms.append((pred_t_up[valid_t] - inv_gt_t[valid_t]).abs().mean())
                    # source aligned to target via homography
                    gt_s = batch.get(src_key, None)
                    if gt_s is not None:
                        valid_s = torch.isfinite(gt_s) & (gt_s > 0)
                        # inv_gt_s = 1.0 / gt_s.clamp_min(1e-1)
                        inv_gt_s = torch.log(gt_s.clamp_min(1e-1))
                        pred_s_up = pred_up_all[:, 0]
                        if pred_s_up.dim() == 4:
                            pred_s_up = pred_s_up.squeeze(1)
                        loss_terms.append((pred_s_up[valid_s] - inv_gt_s[valid_s]).abs().mean())
                else:
                    # Single-channel prediction: supervise against target view only
                    pred_t_up = pred_up_all[:, 0]
                    if pred_t_up.dim() == 4:
                        pred_t_up = pred_t_up.squeeze(1)
                    if valid_t.any():
                        loss_terms.append((pred_t_up[valid_t] - inv_gt_t[valid_t]).abs().mean())
                if len(loss_terms) == 0:
                    return None
                depth_l = sum(loss_terms) / len(loss_terms)
                if writer_local is not None and is_main_process and (step % log_every_n == 0):
                    writer_local.add_scalar(f"inv_depth_loss_based/{dir_tag}", depth_l.item(), step)
                return depth_l

            depth_loss = None
            inv_depth_map = eo.get("inv_depth_map", None)
            inv_depth_map_rev = eo.get("inv_depth_map_rev", None)
            inv_depth_map_based = eo.get("inv_depth_map_based", None)
            # 0->1
            depth_loss = _compute_inv_depth_loss(
                "01", inv_depth_map, eo, batch_md, cfg_dict,
                pc_grad_flag=pc_grad, writer_local=writer, step=global_step, log_every_n=log_every
            )
            # 1->0 (if enabled and provided)
            depth_loss_rev = None
            if enable_bidir_wrap and (inv_depth_map_rev is not None):
                depth_loss_rev = _compute_inv_depth_loss(
                    "10", inv_depth_map_rev, eo, batch_md, cfg_dict,
                    pc_grad_flag=pc_grad, writer_local=writer, step=global_step, log_every_n=log_every
                )
                
            depth_loss_based = None
            if inv_depth_map_based is not None:
                depth_loss_based = _compute_inv_depth_loss_based(
                    "01", inv_depth_map_based, eo, batch_md, cfg_dict,
                    pc_grad_flag=pc_grad, writer_local=writer, step=global_step, log_every_n=log_every
                )
            fwd_time = time.time() - t_fwd_start

        total_homo = sum(homo_losses) if homo_losses else 0.0
        did_backward = False
        if has_pred:
            if not pc_grad:
                # 正常分支：直接把各项相加
                depth_w = float(
                    cfg_dict["posenet_train"].get("depth_loss_weight", 0.1)
                )
                
                # 如果启用了多级旋转监督，使用 multi_stage_rot_loss
                # 替代 coarse_loss 和 coarse_rev_loss
                if is_multi_stage_rot and multi_stage_rot_loss is not None:
                    loss = loss + multi_stage_rot_loss
                else:
                    # 原有的单级旋转监督
                    loss = loss \
                        + (coarse_loss if coarse_loss is not None else 0.0) \
                        + (coarse_rev_loss 
                           if 'coarse_rev_loss' in locals() and 
                              coarse_rev_loss is not None 
                           else 0.0)
                
                # 其他损失项保持不变
                loss = loss \
                    + (coarse_fine_loss 
                       if coarse_fine_loss is not None else 0.0) \
                    + (coarse_fine_rev_loss 
                       if 'coarse_fine_rev_loss' in locals() and 
                          coarse_fine_rev_loss is not None 
                       else 0.0) \
                    + total_homo
                if 'depth_loss' in locals() and depth_loss is not None:
                    loss = loss + depth_w * depth_loss
                if 'depth_loss_rev' in locals() and depth_loss_rev is not None:
                    loss = loss + depth_w * depth_loss_rev
                if 'depth_loss_based' in locals() and depth_loss_based is not None:
                    loss = loss + depth_w * depth_loss_based
                # Backward with grad accumulation
                scaled_loss = loss / max(1, accum_steps)
                if use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                did_backward = True
            else:
                # PCGrad 分支：构建任务损失列表（旋转、平移、可选粗旋、可选同名像素重投影损失）
                task_losses = []
                loss_rot = res.get('loss_rot', None)
                loss_trans = res.get('loss_trans', None)
                # 粗旋转任务（仅旋转）
                if coarse_res is not None and isinstance(coarse_res.get('loss_rot', None), torch.Tensor):
                    loss_rot = loss_rot + coarse_res['loss_rot']
                # 细旋转任务（仅旋转）
                if coarse_fine_res is not None and isinstance(coarse_fine_res.get('loss_rot', None), torch.Tensor):
                    loss_rot = loss_rot + coarse_fine_res['loss_rot']
                # 反向方向的粗旋/细旋
                if 'coarse_rev_res' in locals() and (coarse_rev_res is not None) and isinstance(coarse_rev_res.get('loss_rot', None), torch.Tensor):
                    loss_rot = loss_rot + coarse_rev_res['loss_rot']
                if 'coarse_fine_rev_res' in locals() and (coarse_fine_rev_res is not None) and isinstance(coarse_fine_rev_res.get('loss_rot', None), torch.Tensor):
                    loss_rot = loss_rot + coarse_fine_rev_res['loss_rot']
                
                task_losses.append(loss_rot)
                task_losses.append(loss_trans)

                # 参数与梯度容器
                params = [p for p in train_module.parameters() if p.requires_grad]
                grads = []

                # 使用 autograd.grad 逐项取梯度，避免破坏累积窗口内已有 grad
                for idx, Li in enumerate(task_losses):
                    retain = (idx != len(task_losses) - 1)
                    gi = torch.autograd.grad(Li, params, retain_graph=retain, allow_unused=True)
                    # 将 None 替换为 0 张量
                    gi = [ (g if g is not None else torch.zeros_like(p)) for g, p in zip(gi, params) ]
                    grads.append(gi)
                
                idx_rot, idx_trans = 0, 1
                for j in range(len(grads)):
                    if j == idx_rot:
                        continue
                    gij = sum((gi * gj).sum() for gi, gj in zip(grads[idx_rot], grads[j]))
                    if gij < 0:
                        gj_norm2 = sum((gj * gj).sum() for gj in grads[j]) + 1e-12
                        alpha = gij / gj_norm2
                        for k in range(len(params)):
                            grads[idx_rot][k] = grads[idx_rot][k] - alpha * grads[j][k]

                # 聚合梯度，并按累积步数缩放后累加到 p.grad
                for p_idx, p in enumerate(params):
                    agg = sum(gi[p_idx] for gi in grads)
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    p.grad = p.grad + agg / max(1, accum_steps)

                # 分布式平均梯度（DDP 在 backward 时做同步，这里需要手动 all-reduce）
                if is_distributed and dist.is_initialized():
                    for p in params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                did_backward = True

        # Accumulation-based optimizer step
        if did_backward:
            accum_count += 1
        if accum_count >= max(1, accum_steps):
            if cfg_dict["posenet_train"].get("grad_clip", 0.0) and cfg_dict["posenet_train"]["grad_clip"] > 0:
                if use_amp and not pc_grad:
                    scaler.unscale_(opt)
                # Compute and log grad norms before/after clipping
                try:
                    max_norm = float(cfg_dict["posenet_train"]["grad_clip"])
                    # clip_grad_norm_ returns pre-clip total norm
                    pre_total_norm = torch.nn.utils.clip_grad_norm_(train_module.parameters(), max_norm)
                    grad_norm_before = float(pre_total_norm.detach().cpu()) if torch.is_tensor(pre_total_norm) else float(pre_total_norm)
                    # Compute actual post-clip norm (for verification)
                    params_for_norm = [p for p in train_module.parameters() if p.grad is not None]
                    if params_for_norm:
                        post_norm_terms = []
                        for p in params_for_norm:
                            g = p.grad.detach()
                            # handle possible sparse grads conservatively
                            if g.is_sparse:
                                g = g.coalesce().values()
                            post_norm_terms.append(g.norm(2))
                        grad_norm_after = float(torch.norm(torch.stack(post_norm_terms), 2).detach().cpu())
                    else:
                        grad_norm_after = 0.0
                    if grad_norm_before is not None and grad_norm_before > 0.0:
                        grad_clip_coef = float(min(1.0, max_norm / (grad_norm_before + 1e-12)))
                    else:
                        grad_clip_coef = 1.0
                except Exception:
                    # Fallback to plain clipping if logging fails for any reason
                    torch.nn.utils.clip_grad_norm_(train_module.parameters(), cfg_dict["posenet_train"]["grad_clip"])
            if use_amp and not pc_grad:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            scheduler.step()
            opt_step += 1
            accum_count = 0

            # EMA update
            if ema_model is not None:
                with torch.no_grad():
                    msd = (train_module.module.state_dict() if hasattr(train_module, "module") else train_module.state_dict())
                    for k, v in ema_model.state_dict().items():
                        src = msd[k]
                        if v.dtype.is_floating_point:
                            v.mul_(ema_decay).add_(src, alpha=1.0 - ema_decay)
                        else:
                            v.copy_(src)

        # Advance global step per data batch
        if pbar is not None and is_main_process:
            if has_pred and homo_res is None and (global_step % log_every == 0):
                try:
                    pbar.set_description(f"Train PoseNet(MD) | step {global_step} | loss {loss.item():.4f} rot_deg {res['rot_deg']:.2f} trans_deg {res['trans_deg']:.2f} trans_scale {res['trans_scale']:.3f}")
                except Exception:
                    pass
            pbar.update(1)
            # Show timing (ms) in tqdm postfix
            try:
                if (global_step % log_every == 0):
                    pf = {
                        "data_ms": f"{data_time * 1000.0:.1f}",
                        "fwd_ms": f"{fwd_time * 1000.0:.1f}",
                    }
                    if grad_norm_before is not None and grad_norm_after is not None:
                        pf.update({
                            "g_pre": f"{grad_norm_before:.2f}",
                            "g_post": f"{grad_norm_after:.2f}",
                        })
                    pbar.set_postfix(pf)
            except Exception:
                pass
        if writer is not None and is_main_process and (global_step % log_every == 0) and has_pred:
            writer.add_scalar("loss", loss.item(), global_step)
            writer.add_scalar("rot_deg", res['rot_deg'], global_step)
            writer.add_scalar("trans_deg", res['trans_deg'], global_step)
            writer.add_scalar("trans_scale", res['trans_scale'], global_step)
            writer.add_scalar("lr", scheduler.get_last_lr()[0], global_step)
            if 'loss_rot_uncertainty' in res:
                uncert_val = res['loss_rot_uncertainty']
                if torch.is_tensor(uncert_val):
                    uncert_val = uncert_val.item()
                writer.add_scalar("loss_rot_uncertainty", float(uncert_val), global_step)
            if coarse_res is not None and 'loss_rot_uncertainty' in coarse_res:
                uncert_val = coarse_res['loss_rot_uncertainty']
                if torch.is_tensor(uncert_val):
                    uncert_val = uncert_val.item()
                writer.add_scalar("coarse_loss_rot_uncertainty", float(uncert_val), global_step)
            if coarse_fine_res is not None and 'loss_rot_uncertainty' in coarse_fine_res:
                uncert_val = coarse_fine_res['loss_rot_uncertainty']
                if torch.is_tensor(uncert_val):
                    uncert_val = uncert_val.item()
                writer.add_scalar("coarse_fine_loss_rot_uncertainty", float(uncert_val), global_step)
            # Log grad clipping stats if available
            try:
                if grad_norm_before is not None:
                    writer.add_scalar("grad/total_norm_before", float(grad_norm_before), global_step)
                if grad_norm_after is not None:
                    writer.add_scalar("grad/total_norm_after", float(grad_norm_after), global_step)
                if grad_clip_coef is not None:
                    writer.add_scalar("grad/clip_coef", float(grad_clip_coef), global_step)
                writer.add_scalar("grad/clip_threshold", float(cfg_dict["posenet_train"].get("grad_clip", 0.0) or 0.0), global_step)
            except Exception:
                pass
            try:
                writer.add_scalar("time/data_ms", float(data_time * 1000.0), global_step)
                writer.add_scalar("time/fwd_ms", float(fwd_time * 1000.0), global_step)
            except Exception:
                pass

        # Save and evaluate on schedule by data step
        if (global_step % cfg_dict["posenet_train"]["save_every"] == 0) and (global_step > 0):
            if is_distributed:
                dist.barrier()
            if is_main_process:
                save_path = ckpt_dir / f"posenet_md_step_{global_step}.pth"
                state_dict = train_module.module.state_dict() if hasattr(train_module, "module") else train_module.state_dict()
                torch.save({
                    "state_dict": state_dict,
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": (scaler.state_dict() if use_amp else None),
                    "ema_state_dict": (ema_model.state_dict() if ema_model is not None else None),
                    "global_step": global_step,
                }, save_path)

                if ema_model is not None:
                    ema_path = ckpt_dir / f"posenet_md_step_{global_step}_ema.pth"
                    torch.save({"state_dict": ema_model.state_dict(), "global_step": global_step}, ema_path)

                # In-process evaluation without Hydra/CLI
                base_name = (cfg_dict.get("output_dir") or "posenet_megadepth")
                eval_output_dir_name = f"{base_name}_eval_step_{global_step}"
                if eval_during_train:
                    try:
                        eval_module = ema_model if ema_model is not None else train_module
                        
                        # 获取评测数据集配置
                        eval_dataset = cfg_dict["posenet_train"].get(
                            "eval_dataset", "auto"
                        ).lower()
                        
                        # auto: 根据训练数据集类型自动选择
                        if eval_dataset == "auto":
                            eval_dataset = dataset_type
                        
                        # 执行评测
                        summary = None
                        if eval_dataset in ["scannet", "both"]:
                            # 评测 ScanNet1500
                            if is_main_process:
                                logging.info(
                                    f"[Eval] Running ScanNet1500 evaluation "
                                    f"at step {global_step}"
                                )
                            summary_scannet = evaluate_posenet_on_scannet1500(
                                enhancer=eval_module,
                                device=device,
                                output_dir=out_root / time_str / "eval" / 
                                           f"{eval_output_dir_name}_scannet",
                                num_workers=4,
                                batch_size=1,
                                img_resize=(608, 800),
                            )
                            summary = summary_scannet
                        
                        if eval_dataset in ["megadepth", "both"]:
                            # 评测 MegaDepth1500
                            if is_main_process:
                                logging.info(
                                    f"[Eval] Running MegaDepth1500 evaluation "
                                    f"at step {global_step}"
                                )
                            summary_megadepth = evaluate_posenet_on_megadepth1500(
                                enhancer=eval_module,
                                device=device,
                                output_dir=out_root / time_str / "eval" / 
                                           f"{eval_output_dir_name}_megadepth",
                                num_workers=4,
                                batch_size=1,
                            )
                            # 如果是 both，优先使用 MegaDepth 结果记录到 TensorBoard
                            if eval_dataset == "both":
                                summary = summary_megadepth
                            else:
                                summary = summary_megadepth
                        if writer is not None and isinstance(summary, dict):
                            if (v := summary.get("rot_deg_mean")) is not None:
                                writer.add_scalar("eval/rot_deg_mean", float(v), global_step)
                            if (v := summary.get("trans_l2_mean")) is not None:
                                writer.add_scalar("eval/trans_l2_mean", float(v), global_step)
                            if (v := summary.get("trans_deg_mean")) is not None:
                                writer.add_scalar("eval/trans_deg_mean_no_scale", float(v), global_step)
                            maa = summary.get("maa_auc", {}) or {}
                            for k, v in maa.items():
                                writer.add_scalar(f"eval/maa_{k}", float(v), global_step)
                            macc = summary.get("macc", {}) or {}
                            for k, v in macc.items():
                                writer.add_scalar(f"eval/{k}", float(v), global_step)
                    except Exception as e:
                        print(f"Evaluation failed at step {global_step}: {e}")
            if is_distributed:
                dist.barrier()
                
        global_step += 1

    # Final evaluation before save
    if eval_during_train and is_main_process:
        try:
            logging.info("[Final Eval] Running evaluation before final save")
            eval_module = ema_model if ema_model is not None else train_module
            eval_dataset = cfg_dict["posenet_train"].get(
                "eval_dataset", "auto"
            ).lower()
            if eval_dataset == "auto":
                eval_dataset = dataset_type
            
            base_name = (cfg_dict.get("output_dir") or "posenet_megadepth")
            eval_output_dir_name = f"{base_name}_eval_final"
            
            summary = None
            if eval_dataset in ["scannet", "both"]:
                logging.info("[Final Eval] Evaluating on ScanNet1500")
                summary_scannet = evaluate_posenet_on_scannet1500(
                    enhancer=eval_module,
                    device=device,
                    output_dir=out_root / time_str / "eval" / 
                               f"{eval_output_dir_name}_scannet",
                    num_workers=4,
                    batch_size=1,
                    img_resize=(608, 800),
                )
                summary = summary_scannet
            
            if eval_dataset in ["megadepth", "both"]:
                logging.info("[Final Eval] Evaluating on MegaDepth1500")
                summary_megadepth = evaluate_posenet_on_megadepth1500(
                    enhancer=eval_module,
                    device=device,
                    output_dir=out_root / time_str / "eval" / 
                               f"{eval_output_dir_name}_megadepth",
                    num_workers=4,
                    batch_size=1,
                )
                if eval_dataset == "both":
                    summary = summary_megadepth
                else:
                    summary = summary_megadepth
            
            if writer is not None and isinstance(summary, dict):
                if (v := summary.get("rot_deg_mean")) is not None:
                    writer.add_scalar("eval_final/rot_deg_mean", 
                                    float(v), global_step)
                if (v := summary.get("trans_l2_mean")) is not None:
                    writer.add_scalar("eval_final/trans_l2_mean", 
                                    float(v), global_step)
                if (v := summary.get("trans_deg_mean")) is not None:
                    writer.add_scalar("eval_final/trans_deg_mean_no_scale", 
                                    float(v), global_step)
                maa = summary.get("maa_auc", {}) or {}
                for k, v in maa.items():
                    writer.add_scalar(f"eval_final/maa_{k}", 
                                    float(v), global_step)
                macc = summary.get("macc", {}) or {}
                for k, v in macc.items():
                    writer.add_scalar(f"eval_final/{k}", float(v), global_step)
            
            logging.info("[Final Eval] Evaluation completed")
        except Exception as e:
            logging.error(f"Final evaluation failed: {e}")
    
    if is_distributed:
        dist.barrier()
    
    # Final save
    if is_main_process:
        save_path = ckpt_dir / f"posenet_md_final.pth"
        state_dict = train_module.module.state_dict() if hasattr(train_module, "module") else train_module.state_dict()
        torch.save({
            "state_dict": state_dict,
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": (scaler.state_dict() if use_amp else None),
            "ema_state_dict": (ema_model.state_dict() if ema_model is not None else None),
            "global_step": global_step,
        }, save_path)
        print(f"Saved final PoseNet checkpoint to {save_path}")
        if ema_model is not None:
            ema_path = ckpt_dir / f"posenet_md_final_ema.pth"
            torch.save({"state_dict": ema_model.state_dict(), "global_step": global_step}, ema_path)
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
