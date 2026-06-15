"""检查点管理模块

简化的检查点保存和加载功能
"""
import logging
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.cuda.amp import GradScaler


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
    scaler: GradScaler | None,
    global_step: int,
) -> None:
    """
    保存训练检查点
    
    Args:
        path: 保存路径
        model: 模型（可能是 DDP 包装的）
        optimizer: 优化器
        scheduler: 学习率调度器
        scaler: AMP scaler（可选）
        global_step: 当前训练步数
    """
    # 确保目录存在
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # 提取模型 state_dict（处理 DDP）
    if hasattr(model, "module"):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    
    # 构建检查点（同时保存 state_dict 和 enhancer 以保持兼容性）
    checkpoint = {
        "state_dict": state_dict,
        "enhancer": state_dict,  # 向后兼容
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": global_step,
    }
    
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
    
    # 保存
    torch.save(checkpoint, path)
    logging.info(f"Saved checkpoint to {path} at step {global_step}")


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: _LRScheduler | None = None,
    scaler: GradScaler | None = None,
    strict: bool = False,
    device: torch.device | None = None,
) -> int:
    """
    加载训练检查点
    
    Args:
        path: 检查点路径
        model: 模型（可能是 DDP 包装的）
        optimizer: 优化器（可选）
        scheduler: 学习率调度器（可选）
        scaler: AMP scaler（可选）
        strict: 是否严格匹配模型参数
        device: 加载设备
    
    Returns:
        global_step: 检查点中的训练步数
    """
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    # 加载检查点
    if device is None:
        device = torch.device("cpu")
    
    checkpoint = torch.load(path, map_location=device)
    
    # 加载模型权重
    if "state_dict" in checkpoint:
        # 提取目标模型（处理 DDP）
        if hasattr(model, "module"):
            target_model = model.module
        else:
            target_model = model
        
        # 加载权重
        try:
            target_model.load_state_dict(
                checkpoint["state_dict"], strict=strict
            )
            logging.info(f"Loaded model weights from {path}")
        except Exception as e:
            if strict:
                raise
            logging.warning(
                f"Failed to load some model weights: {e}. "
                "Continuing with partial load."
            )
    
    # 加载优化器
    if optimizer is not None and "optimizer" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
            logging.info("Loaded optimizer state")
        except Exception as e:
            logging.warning(
                f"Failed to load optimizer state: {e}"
            )
    
    # 加载调度器
    if scheduler is not None and "scheduler" in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint["scheduler"])
            logging.info("Loaded scheduler state")
        except Exception as e:
            logging.warning(
                f"Failed to load scheduler state: {e}"
            )
    
    # 加载 scaler
    if scaler is not None and "scaler" in checkpoint:
        try:
            scaler.load_state_dict(checkpoint["scaler"])
            logging.info("Loaded scaler state")
        except Exception as e:
            logging.warning(
                f"Failed to load scaler state: {e}"
            )
    
    # 返回全局步数
    global_step = checkpoint.get("global_step", 0)
    logging.info(f"Resumed from step {global_step}")
    
    return int(global_step)


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    """
    在目录中查找最新的检查点
    
    Args:
        checkpoint_dir: 检查点目录
    
    Returns:
        最新检查点路径，如果没有找到则返回 None
    """
    if not checkpoint_dir.exists():
        return None
    
    # 查找所有检查点
    checkpoints = list(checkpoint_dir.glob("**/posenet_*_step_*.pth"))
    
    if not checkpoints:
        return None
    
    # 按步数排序
    def _extract_step(path: Path) -> int:
        try:
            # 提取 "step_XXX" 中的数字
            stem = path.stem
            if "step_" in stem:
                step_str = stem.split("step_")[-1]
                return int(step_str)
            return -1
        except Exception:
            return -1
    
    checkpoints.sort(key=_extract_step)
    latest = checkpoints[-1]
    
    logging.info(f"Found latest checkpoint: {latest}")
    return latest


def initialize_from_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
    scaler: GradScaler | None,
    resume_path: str | Path | None,
    load_path: str | Path | None,
    device: torch.device,
    is_main_process: bool = True,
) -> int:
    """
    从检查点初始化模型和训练状态
    
    优先级：resume > load
    - resume: 恢复完整训练状态（模型+优化器+调度器+step）
    - load: 只加载模型权重，从头开始训练（step=0）
    
    Args:
        model: 模型（可能是 DDP 包装的）
        optimizer: 优化器
        scheduler: 学习率调度器
        scaler: AMP scaler（可选）
        resume_path: resume 检查点路径（目录或文件）
        load_path: 预训练模型路径（只加载权重）
        device: 加载设备
        is_main_process: 是否为主进程（用于日志打印）
    
    Returns:
        start_step: 训练起始步数
    """
    start_step = 0
    
    # 模式1: resume - 恢复完整训练状态
    if resume_path:
        resume_path = Path(resume_path)
        
        # 如果是目录，查找最新检查点
        if resume_path.is_dir():
            resume_path = find_latest_checkpoint(resume_path)
        
        # 加载检查点
        if resume_path and resume_path.exists():
            try:
                start_step = load_checkpoint(
                    resume_path,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    device=device,
                )
                if is_main_process:
                    logging.info(
                        f"✅ Resumed from {resume_path}, step={start_step}"
                    )
            except Exception as e:
                if is_main_process:
                    logging.warning(f"Failed to resume: {e}")
        else:
            if is_main_process:
                logging.warning(f"Resume path not found: {resume_path}")
    
    # 模式2: load - 只加载模型权重（仅当没有 resume 时）
    elif load_path:
        load_path = Path(load_path)
        
        if load_path.exists():
            try:
                checkpoint = torch.load(load_path, map_location=device)
                
                # 提取目标模型（处理 DDP）
                if hasattr(model, "module"):
                    target_model = model.module
                else:
                    target_model = model
                
                # 智能检测模型权重 key（兼容不同格式）
                model_key = None
                if "state_dict" in checkpoint:
                    model_key = "state_dict"
                elif "enhancer" in checkpoint:
                    model_key = "enhancer"
                
                if model_key:
                    target_model.load_state_dict(
                        checkpoint[model_key], strict=False
                    )
                    if is_main_process:
                        logging.info(
                            f"✅ Loaded pretrained from {load_path}"
                        )
                else:
                    if is_main_process:
                        logging.warning(
                            f"No 'state_dict' or 'enhancer' key in "
                            f"{load_path}"
                        )
            except Exception as e:
                if is_main_process:
                    logging.warning(f"Failed to load pretrained: {e}")
        else:
            if is_main_process:
                logging.warning(f"Load path not found: {load_path}")
    
    return start_step

