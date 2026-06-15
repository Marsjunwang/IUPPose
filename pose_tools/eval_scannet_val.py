"""
在 ScanNet 训练集的验证集上评测 PoseNet
"""
import os
import sys
import json
from pathlib import Path
from copy import deepcopy

import hydra
import torch
from omegaconf import DictConfig

from jaxtyping import install_import_hook

# Ensure typed modules are importable with beartype/jaxtyping
with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.model.enhancer import get_enhancer

from pose_tools.eval_posenet_lib import (
    evaluate_posenet_on_scannet_val,
)


@hydra.main(
    version_base=None, config_path="../config",
    config_name="main_enhanced"
)
def main(cfg_dict: DictConfig):
    """在 ScanNet 验证集上评测 PoseNet"""
    out_root = Path("outputs") / (
        cfg_dict.get("output_dir") or "posenet_eval_scannet_val"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    # 构建 typed cfg 并设置全局 cfg
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 构建增强器，并强制为 pose 模式（与训练时一致）
    enh_cfg = deepcopy(cfg.model.enhancer)
    if hasattr(enh_cfg, "enhance_type"):
        enh_cfg.enhance_type = "pose"
    enhancer, _ = get_enhancer(enh_cfg)

    # 加载训练保存的权重到增强器本体（处理可能的 module. 前缀）
    ckpt_path = cfg.checkpointing.load
    if ckpt_path is not None and os.path.exists(ckpt_path):
        obj = torch.load(ckpt_path, map_location="cpu")
        sd = obj.get("state_dict", obj) if isinstance(obj, dict) else None
        if sd is not None:
            if any(k.startswith("module.") for k in sd.keys()):
                sd = {k[len("module."):]: v for k, v in sd.items()}
            try:
                enhancer.load_state_dict(sd, strict=True)
            except Exception as e:
                print(f"Warning: failed to load checkpoint: {e}")

    enhancer.to(device).eval()

    # 在验证集上评测
    summary = evaluate_posenet_on_scannet_val(
        enhancer=enhancer,
        device=device,
        output_dir=out_root,
        num_workers=4,
        batch_size=1,
        img_resize=(800, 608),  # 与训练一致
        max_samples=50,  # 限制场景数量
        max_pairs=1000,  # 限制图像对数量
    )

    out_path = out_root / "posenet_eval_scannet_val.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Saved validation set eval to {out_path}")
    print(json.dumps(summary, indent=2))

    maa = summary.get("maa_auc", {}) or {}
    macc = summary.get("macc", {}) or {}
    if maa or macc:
        print("\n=== Validation Set Results ===")
        if maa:
            for k, v in maa.items():
                print(f"{k} : {v*100:.1f}")
        for thr in (5, 10, 20):
            key = f"mAcc@{thr}"
            if key in macc:
                print(f"{key}: {macc[key]*100:.1f}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()


