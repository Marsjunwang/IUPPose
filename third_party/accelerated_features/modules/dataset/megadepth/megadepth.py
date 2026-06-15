"""
	"XFeat: Accelerated Features for Lightweight Image Matching, CVPR 2024."
	https://www.verlab.dcc.ufmg.br/descriptors/xfeat_cvpr24/

    MegaDepth data handling was adapted from 
    LoFTR official code: https://github.com/zju3dv/LoFTR/blob/master/src/datasets/megadepth.py
"""

import os.path as osp
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import glob
from modules.dataset.megadepth.utils import (
    read_megadepth_gray, 
    read_megadepth_depth, 
    fix_path_from_d2net
)
import numpy.random as rnd

import pdb, tqdm, os
import cv2


def normalize_scene_by_depth_median(
    depth0: torch.Tensor,
    depth1: torch.Tensor,
    T_0to1: torch.Tensor,
    T_1to0: torch.Tensor,
    target_median: float = 10.0,
    min_scale: float = 0.01,
    max_scale: float = 100.0,
    min_depth: float = 0.1,
    max_depth: float = 200.0,
) -> tuple:
    """
    基于深度中位数归一化场景到统一度量空间
    
    优点：
    - Robust to outliers
    - 深度分布直接反映场景尺度
    - 适用于室内/室外各种场景
    
    Args:
        depth0, depth1: [H, W] 深度图
        T_0to1, T_1to0: [4, 4] 位姿矩阵
        target_median: 目标深度中位数（米）
        min_scale, max_scale: 尺度因子裁剪范围
    
    Returns:
        (depth0_norm, depth1_norm, T_0to1_norm, T_1to0_norm, 
         scale_factor)
    """
    # 1. 收集有效深度
    valid_depths = []
    if depth0.numel() > 0:
        valid_d0 = depth0[depth0 > 0]
        if valid_d0.numel() > 0:
            valid_depths.append(valid_d0.flatten())
    
    if depth1.numel() > 0:
        valid_d1 = depth1[depth1 > 0]
        if valid_d1.numel() > 0:
            valid_depths.append(valid_d1.flatten())
    
    # 如果没有有效深度，返回原始数据
    if len(valid_depths) == 0:
        return (
            depth0, 
            depth1, 
            T_0to1, 
            T_1to0, 
            torch.tensor(1.0)
        )
    
    # 2. 计算联合中位数
    all_depths = torch.cat(valid_depths)
    depth_median = torch.quantile(all_depths, 0.5)
    
    # 3. 计算尺度因子
    scale_factor = target_median / (depth_median + 1e-8)
    scale_factor = torch.clamp(
        scale_factor, min=min_scale, max=max_scale
    )
    
    # 4. 归一化深度
    depth0_norm = depth0 * scale_factor
    depth1_norm = depth1 * scale_factor
    
    # 最终裁剪（确保在合理范围）
    depth0_norm = torch.clamp(depth0_norm, min=min_depth, max=max_depth)
    depth1_norm = torch.clamp(depth1_norm, min=min_depth, max=max_depth)
    
    # 5. 归一化位姿（只缩放平移部分）
    T_0to1_norm = T_0to1.clone()
    T_0to1_norm[:3, 3] *= scale_factor.item()
    
    T_1to0_norm = T_1to0.clone()
    T_1to0_norm[:3, 3] *= scale_factor.item()
    
    return (
        depth0_norm,
        depth1_norm,
        T_0to1_norm,
        T_1to0_norm,
        scale_factor.item()
    )


class MegaDepthDataset(Dataset):
    def __init__(self,
                 root_dir,
                 npz_path,
                 mode='train',
                 min_overlap_score = 0.3, #0.3,
                 max_overlap_score = 1.0, #1,
                 load_depth = True,
                 img_resize = (800,608), #or None
                 df=32,
                 img_padding=False,
                 depth_padding=True,
                 augment_fn=None,
                 scene_normalization=None,
                 **kwargs):
        """
        Manage one scene(npz_path) of MegaDepth dataset.
        
        Args:
            root_dir (str): megadepth root directory that has `phoenix`.
            npz_path (str): {scene_id}.npz path. This contains image pair information of a scene.
            mode (str): options are ['train', 'val', 'test']
            min_overlap_score (float): how much a pair should have in common. In range of [0, 1]. Set to 0 when testing.
            img_resize (int, optional): the longer edge of resized images. None for no resize. 640 is recommended.
                                        This is useful during training with batches and testing with memory intensive algorithms.
            df (int, optional): image size division factor. NOTE: this will change the final image size after img_resize.
            img_padding (bool): If set to 'True', zero-pad the image to squared size. This is useful during training.
            depth_padding (bool): If set to 'True', zero-pad depthmap to (2000, 2000). This is useful during training.
            augment_fn (callable, optional): augments images with pre-defined visual effects.
            scene_normalization (dict, optional): 场景归一化配置
                enabled (bool): 是否启用归一化
                target_depth_median (float): 目标深度中位数
                min_scale_factor (float): 最小尺度因子
                max_scale_factor (float): 最大尺度因子
        """
        super().__init__()
        self.root_dir = root_dir
        self.mode = mode
        self.scene_id = npz_path.split('.')[0]
        self.load_depth = load_depth
        # prepare scene_info and pair_info
        if mode == 'test' and min_overlap_score != 0:
            min_overlap_score = 0
        self.scene_info = np.load(npz_path, allow_pickle=True)
        self.pair_infos = self.scene_info['pair_infos'].copy()
        del self.scene_info['pair_infos']
        self.pair_infos = [pair_info for pair_info in self.pair_infos if pair_info[1] > min_overlap_score and pair_info[1] < max_overlap_score]

        # parameters for image resizing, padding and depthmap padding
        if mode == 'train':
            assert img_resize is not None #and img_padding and depth_padding

        self.img_resize = img_resize
        self.df = df
        self.img_padding = img_padding
        self.depth_max_size = 2000 if depth_padding else None  # the upperbound of depthmaps size in megadepth.

        # for training LoFTR
        self.augment_fn = augment_fn if mode == 'train' else None
        self.coarse_scale = getattr(kwargs, 'coarse_scale', 0.125)
        
        # 场景归一化配置
        self.scene_normalization = scene_normalization or {}
        self.enable_normalization = (
            self.scene_normalization.get('enabled', True) and
            mode in ['train', 'val']
        )
        self.target_depth_median = (
            self.scene_normalization.get('target_depth_median', 100.0)
        )
        self.min_scale_factor = (
            self.scene_normalization.get('min_scale_factor', 0.001)
        )
        self.max_scale_factor = (
            self.scene_normalization.get('max_scale_factor', 10.0)
        )
        # flow 计算配置（含分辨率下采样）
        self.flow_cfg = kwargs.get('flow_computation') or {}
        self.flow_resolution_scale = self.flow_cfg.get(
            'resolution_scale', 0.5
        )

        #pdb.set_trace()
        for idx in range(len(self.scene_info['image_paths'])):
            self.scene_info['image_paths'][idx] = (
                fix_path_from_d2net(self.scene_info['image_paths'][idx])
            )

        for idx in range(len(self.scene_info['depth_paths'])):
            self.scene_info['depth_paths'][idx] = (
                fix_path_from_d2net(self.scene_info['depth_paths'][idx])
            )


    def __len__(self):
        return len(self.pair_infos)

    def _homo_rot(self, image0, image1, K0, K1, T_0to1, return_all=False, save_path=None, alpha=0.5):
        """
        使用纯旋转单应矩阵, 将 image0 扭正到 image1 的视角并可视化.

        Args:
            image0: torch.Tensor[C,H,W] 或 numpy.ndarray[H,W,3/1]
            image1: torch.Tensor[C,H,W] 或 numpy.ndarray[H,W,3/1]
            K0: torch.Tensor[3,3] 或 numpy.ndarray[3,3]
            K1: torch.Tensor[3,3] 或 numpy.ndarray[3,3]
            T_0to1: torch.Tensor[4,4] 或 numpy.ndarray[4,4]
            return_all: 若为 True, 返回 (warped0, overlay, H)
            save_path: 若提供, 将拼贴图保存到该路径
            alpha: overlay 的混合权重

        Returns:
            warped0 或 (warped0, overlay, H) 依据 return_all.
        """

        def to_numpy_image(img):
            if torch.is_tensor(img):
                img_np = img.detach().cpu().numpy()
                if img_np.ndim == 3:  # C,H,W -> H,W,C
                    img_np = np.transpose(img_np, (1, 2, 0))
            else:
                img_np = img
            # 统一为 float32, [0,1]
            if img_np.dtype != np.float32:
                img_np = img_np.astype(np.float32)
            if img_np.max() > 1.5:  # 认为是 [0,255]
                img_np = img_np / 255.0
            return img_np

        def to_numpy_matrix(m):
            if torch.is_tensor(m):
                return m.detach().cpu().numpy()
            return m

        img0 = to_numpy_image(image0)
        img1 = to_numpy_image(image1)

        # 保证三通道便于可视化
        if img0.ndim == 2:
            img0 = np.repeat(img0[..., None], 3, axis=2)
        if img1.ndim == 2:
            img1 = np.repeat(img1[..., None], 3, axis=2)

        K0_np = to_numpy_matrix(K0)
        K1_np = to_numpy_matrix(K1)
        T_np = to_numpy_matrix(T_0to1)

        R = T_np[:3, :3]
        # 纯旋转单应矩阵: H = K1 * R * K0^{-1}
        H = K1_np @ R @ np.linalg.inv(K0_np)

        h, w = img1.shape[0], img1.shape[1]
        warped0 = cv2.warpPerspective(img0, H.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR)

        # 叠加可视化
        overlay = np.clip(alpha * warped0 + (1.0 - alpha) * img1, 0.0, 1.0)

        # 拼贴: 原图0, 目标图1, 扭正后的0, overlay
        try:
            tile = np.concatenate([img0, img1, warped0, overlay], axis=1)
        except Exception:
            # 如尺寸不一致则只拼接 img1 与 warped0
            tile = np.concatenate([img1, warped0, overlay], axis=1)

        if save_path is not None:
            cv2.imwrite(save_path, (tile * 255.0).astype(np.uint8))

        if return_all:
            return warped0, overlay, H
        return warped0

    def visualize_homo_rot(self, image0, image1, K0, K1, T_0to1, save_path, alpha=0.5):
        """
        简便可视化入口: 保存 image0->image1 的单应扭正与叠加结果.
        """
        _ = self._homo_rot(image0, image1, K0, K1, T_0to1, return_all=False, save_path=save_path, alpha=alpha)

    @staticmethod
    def _adjust_intrinsics_with_scale_single(K: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """根据 resize 的 scale 调整单帧内参.
        scale = [w/w_new, h/h_new], 因此 fx' = fx/scale_x, fy' = fy/scale_y.
        """
        assert K.shape == (3, 3)
        assert scale.numel() == 2
        Kn = K.clone()
        sx = 1.0 / scale[0]
        sy = 1.0 / scale[1]
        Kn[0, 0] = Kn[0, 0] * sx
        Kn[1, 1] = Kn[1, 1] * sy
        Kn[0, 2] = Kn[0, 2] * sx
        Kn[1, 2] = Kn[1, 2] * sy
        return Kn

    @staticmethod
    def _normalize_intrinsics(K: torch.Tensor, img_shape: tuple[int, int]) -> torch.Tensor:
        """将像素内参按图像尺寸 (H,W) 归一化到 [0,1] 坐标系."""
        h, w = int(img_shape[0]), int(img_shape[1])
        Kn = K.clone()
        Kn[0] = Kn[0] / float(w)
        Kn[1] = Kn[1] / float(h)
        return Kn
    
    @staticmethod
    def visualize_warped_image_and_depth_for_debug(
        image0: torch.Tensor,
        image1: torch.Tensor, 
        depth0: torch.Tensor,
        depth1: torch.Tensor, 
        T_0to1: torch.Tensor,
        T_1to0: torch.Tensor,
        K0: torch.Tensor,
        K1: torch.Tensor,
        save_path: str,
        scene_id: str = "",
        pair_id: int = 0,
        scale_factor: float = 1.0
    ) -> None:
        """
        可视化双向warp的RGB和深度，验证归一化正确性
        
        生成内容：
        - 上半部分：0→1 warp
          [原始img0 | 原始img1 | warped_img1 | overlay | diff]
        - 中间部分：深度图
          [depth0 | depth1 | warped_depth1 | depth_diff]
        - 下半部分：1→0 warp
          [原始img1 | 原始img0 | warped_img0 | overlay | diff]
        - 底部：掩码和统计信息
        """
        import cv2
        import numpy as np
        from matplotlib import cm
        import sys
        import os
        
        # 获取工作区根目录并添加warp_utils所在路径
        current_file = os.path.abspath(__file__)
        # 从 /ws/third_party/.../megadepth.py 向上到 /ws
        workspace_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(
                            os.path.dirname(current_file)
                        )
                    )
                )
            )
        )
        warp_utils_path = os.path.join(
            workspace_root, 'src', 'model', 'enhancer', 'decoder'
        )
        if warp_utils_path not in sys.path:
            sys.path.insert(0, warp_utils_path)
        from warp_utils import warp_frame_depth
        
        device = depth0.device
        
        # === 1. 准备数据（添加batch维度）===
        if image0.dim() == 3:  # [C, H, W]
            image0 = image0.unsqueeze(0)
            image1 = image1.unsqueeze(0)
        if depth0.dim() == 2:  # [H, W]
            depth0 = depth0.unsqueeze(0).unsqueeze(0)
            depth1 = depth1.unsqueeze(0).unsqueeze(0)
        if T_0to1.dim() == 2:
            T_0to1 = T_0to1.unsqueeze(0)
            T_1to0 = T_1to0.unsqueeze(0)
        if K0.dim() == 2:
            K0 = K0.unsqueeze(0)
            K1 = K1.unsqueeze(0)
        
        # === 2. 双向warp ===
        # 0→1: 使用depth1和T_0to1，将image0 warp到image1
        warped_img1, mask1 = warp_frame_depth(
            image0, depth1, T_0to1, K0, K1
        )
        warped_depth1, _ = warp_frame_depth(
            depth0, depth1, T_0to1, K0, K1
        )
        
        # 1→0: 使用depth0和T_1to0，将image1 warp到image0
        # 注意：这里T_1to0应该等于T_0to1的逆
        warped_img0, mask0 = warp_frame_depth(
            image1, depth0, T_1to0, K1, K0
        )
        warped_depth0, _ = warp_frame_depth(
            depth1, depth0, T_1to0, K1, K0
        )
        
        # 调试信息
        print(f"[DEBUG] Warp stats:")
        print(f"  mask1 valid: {mask1.sum().item()}/{mask1.numel()} "
              f"({100*mask1.float().mean().item():.1f}%)")
        print(f"  mask0 valid: {mask0.sum().item()}/{mask0.numel()} "
              f"({100*mask0.float().mean().item():.1f}%)")
        print(f"  warped_img1 range: [{warped_img1.min():.3f}, "
              f"{warped_img1.max():.3f}]")
        print(f"  warped_img0 range: [{warped_img0.min():.3f}, "
              f"{warped_img0.max():.3f}]")
        print(f"  image0 range: [{image0.min():.3f}, "
              f"{image0.max():.3f}]")
        print(f"  image1 range: [{image1.min():.3f}, "
              f"{image1.max():.3f}]")
        
        # === 3. 转换为numpy并去掉batch维度 ===
        def to_numpy_img(t):
            if t.dim() == 4:
                t = t[0]  # [B, C, H, W] -> [C, H, W]
            if t.shape[0] in [1, 3]:  # [C, H, W] -> [H, W, C]
                t = t.permute(1, 2, 0)
            return t.cpu().numpy()
        
        def to_numpy_depth(t):
            if t.dim() == 4:
                t = t[0, 0]  # [B, 1, H, W] -> [H, W]
            elif t.dim() == 3:
                t = t[0]
            return t.cpu().numpy()
        
        img0_np = to_numpy_img(image0)
        img1_np = to_numpy_img(image1)
        warped_img1_np = to_numpy_img(warped_img1)
        warped_img0_np = to_numpy_img(warped_img0)
        
        depth0_np = to_numpy_depth(depth0)
        depth1_np = to_numpy_depth(depth1)
        warped_depth1_np = to_numpy_depth(warped_depth1)
        warped_depth0_np = to_numpy_depth(warped_depth0)
        
        mask0_np = to_numpy_depth(mask0)
        mask1_np = to_numpy_depth(mask1)
        
        # === 4. 深度可视化（使用colormap）===
        def depth_to_colormap(depth, vmin=None, vmax=None):
            if vmin is None:
                vmin = (
                    depth[depth > 0].min()
                    if (depth > 0).any() else 0
                )
            if vmax is None:
                vmax = depth.max()
            depth_norm = np.clip(
                (depth - vmin) / (vmax - vmin + 1e-8), 0, 1
            )
            depth_color = cm.viridis(depth_norm)[..., :3]  # [H, W, 3]
            depth_color[depth <= 0] = 0  # 无效深度为黑色
            return depth_color
        
        # 统一深度范围用于对比
        all_depths = np.concatenate([
            depth0_np[depth0_np > 0], 
            depth1_np[depth1_np > 0]
        ])
        if len(all_depths) > 0:
            vmin, vmax = np.percentile(all_depths, [2, 98])
        else:
            vmin, vmax = 0, 100
        
        depth0_color = depth_to_colormap(depth0_np, vmin, vmax)
        depth1_color = depth_to_colormap(depth1_np, vmin, vmax)
        warped_depth1_color = depth_to_colormap(
            warped_depth1_np, vmin, vmax
        )
        warped_depth0_color = depth_to_colormap(
            warped_depth0_np, vmin, vmax
        )
        
        # === 5. 计算差异图 ===
        # RGB差异（L1），放大3倍便于可视化
        diff_img1 = (
            np.abs(warped_img1_np - img1_np) * mask1_np[..., None] * 3.0
        )
        diff_img1 = np.clip(diff_img1, 0, 1)  # 截断到[0,1]
        
        diff_img0 = (
            np.abs(warped_img0_np - img0_np) * mask0_np[..., None] * 3.0
        )
        diff_img0 = np.clip(diff_img0, 0, 1)
        
        # 深度差异（相对误差）
        depth_diff1 = (
            np.abs(warped_depth1_np - depth1_np) / (depth1_np + 1e-6)
        )
        depth_diff1 = depth_diff1 * mask1_np * (depth1_np > 0)
        depth_diff1_color = depth_to_colormap(depth_diff1, 0, 0.5)
        
        depth_diff0 = (
            np.abs(warped_depth0_np - depth0_np) / (depth0_np + 1e-6)
        )
        depth_diff0 = depth_diff0 * mask0_np * (depth0_np > 0)
        depth_diff0_color = depth_to_colormap(depth_diff0, 0, 0.5)
        
        # Overlay（半透明叠加）
        # 在有效区域叠加，无效区域显示目标图
        overlay1 = (
            0.5 * warped_img1_np + 0.5 * img1_np
        ) * mask1_np[..., None] + img1_np * (1 - mask1_np[..., None])
        
        overlay0 = (
            0.5 * warped_img0_np + 0.5 * img0_np
        ) * mask0_np[..., None] + img0_np * (1 - mask0_np[..., None])
        
        # === 6. 拼接图像 ===
        # 统一处理灰度图（确保都是3通道）
        def ensure_3ch(img):
            if img.ndim == 2 or img.shape[2] == 1:
                return np.repeat(
                    img[..., None] if img.ndim == 2 else img,
                    3,
                    axis=2
                )
            return img
        
        img0_np = ensure_3ch(img0_np)
        img1_np = ensure_3ch(img1_np)
        warped_img1_np = ensure_3ch(warped_img1_np)
        warped_img0_np = ensure_3ch(warped_img0_np)
        
        # 为warped图像添加背景色（红色）标记无效区域
        # 有效区域显示warped结果，无效区域显示淡红色
        warped_img1_vis = (
            warped_img1_np * mask1_np[..., None] + 
            np.array([0.3, 0.0, 0.0])[None, None, :] * 
            (1 - mask1_np[..., None])
        )
        warped_img0_vis = (
            warped_img0_np * mask0_np[..., None] + 
            np.array([0.3, 0.0, 0.0])[None, None, :] * 
            (1 - mask0_np[..., None])
        )
        
        # 上半部分：0→1
        row1 = np.concatenate([
            img0_np, img1_np, warped_img1_vis, overlay1, diff_img1
        ], axis=1)
        
        # 中间部分：深度（添加一个占位图使宽度匹配row1）
        placeholder = np.zeros_like(depth0_color)
        row2 = np.concatenate([
            depth0_color, depth1_color, 
            warped_depth1_color, depth_diff1_color, placeholder
        ], axis=1)
        
        # 下半部分：1→0
        row3 = np.concatenate([
            img1_np, img0_np, warped_img0_vis, overlay0, diff_img0
        ], axis=1)
        
        # 底部：掩码（添加一个占位图使宽度匹配row1）
        mask1_vis = np.repeat(mask1_np[..., None], 3, axis=2)
        mask0_vis = np.repeat(mask0_np[..., None], 3, axis=2)
        row4 = np.concatenate([
            mask1_vis, mask0_vis, 
            np.zeros_like(mask1_vis), np.zeros_like(mask0_vis),
            np.zeros_like(mask1_vis)
        ], axis=1)
        
        # 纵向拼接
        final = np.concatenate([row1, row2, row3, row4], axis=0)
        
        # === 7. 添加文字标注 ===
        final_uint8 = (np.clip(final, 0, 1) * 255).astype(np.uint8)
        h, w = img0_np.shape[:2]
        
        # 标题
        title_text = (
            f"Scene: {scene_id} | Pair: {pair_id} | "
            f"Scale: {scale_factor:.3f}"
        )
        cv2.putText(
            final_uint8, title_text,
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 0), 2
        )
        
        # 第一行标签
        labels_row1 = ["Img0", "Img1", "Warped(0->1)", "Overlay", "Diff"]
        for i, label in enumerate(labels_row1):
            cv2.putText(
                final_uint8, label, (i*w+10, h+30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
        
        # 第二行标签
        labels_row2 = [
            "Depth0", "Depth1", "Warped_D1", "Depth_Err", ""
        ]
        for i, label in enumerate(labels_row2):
            if label:  # 跳过空标签
                cv2.putText(
                    final_uint8, label, (i*w+10, 2*h+30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                )
        
        # 第三行标签
        labels_row3 = ["Img1", "Img0", "Warped(1->0)", "Overlay", "Diff"]
        for i, label in enumerate(labels_row3):
            cv2.putText(
                final_uint8, label, (i*w+10, 3*h+30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
        
        # 统计信息
        valid_sum1 = mask1_np.sum()
        valid_sum0 = mask0_np.sum()
        rgb_mae_1 = (
            (diff_img1 * mask1_np[..., None]).sum() /
            (valid_sum1 + 1e-8)
        )
        depth_relerr_1 = (
            (depth_diff1 * mask1_np).sum() / (valid_sum1 + 1e-8)
        )
        
        stats_text = [
            f"Depth range: [{vmin:.2f}, {vmax:.2f}]",
            f"Valid ratio (0->1): {mask1_np.mean():.2%}",
            f"Valid ratio (1->0): {mask0_np.mean():.2%}",
            f"RGB MAE (0->1): {rgb_mae_1:.4f}",
            f"Depth RelErr (0->1): {depth_relerr_1:.4f}",
            "",
            "Warped: Red bg = invalid (occluded/out-of-bound)",
            "Diff: RGB L1 error (x3), Brighter = larger error"
        ]
        for i, text in enumerate(stats_text):
            cv2.putText(
                final_uint8, text,
                (10, final_uint8.shape[0] - 100 + i*20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )
        
        # === 8. 保存 ===
        cv2.imwrite(
            save_path, cv2.cvtColor(final_uint8, cv2.COLOR_RGB2BGR)
        )
        print(f"[DEBUG] Warp visualization saved to: {save_path}")

    def __getitem__(self, idx):
        max_retries = 10
        for attempt in range(max_retries):
            try:
                return self._get_single_item(idx)
            except (IOError, RuntimeError) as e:
                if attempt < max_retries - 1:
                    idx = (idx + 1) % len(self)
                    continue
                else:
                    raise RuntimeError(
                        f"Failed to load sample after {max_retries} retries. "
                        f"Last error: {e}"
                    )
    
    def _get_single_item(self, idx):
        (idx0, idx1), overlap_score, central_matches = self.pair_infos[idx % len(self)]

        # read grayscale image and mask. (1, h, w) and (h, w)
        img_name0 = osp.join(self.root_dir, self.scene_info['image_paths'][idx0])
        img_name1 = osp.join(self.root_dir, self.scene_info['image_paths'][idx1])
        
        # TODO: Support augmentation & handle seeds for each worker correctly.
        image0, mask0, scale0 = read_megadepth_gray(
            img_name0, self.img_resize, self.df, self.img_padding, None)
            # np.random.choice([self.augment_fn, None], p=[0.5, 0.5]))
        image1, mask1, scale1 = read_megadepth_gray(
            img_name1, self.img_resize, self.df, self.img_padding, None)
            # np.random.choice([self.augment_fn, None], p=[0.5, 0.5]))

        if self.augment_fn is not None and self.mode == 'train':
            image0, image1 = self.augment_fn(image0, image1)

        if self.load_depth:
            # read depth. shape: (h, w)
            if self.mode in ['train', 'val']:
                depth0 = read_megadepth_depth(
                    osp.join(
                        self.root_dir, 
                        self.scene_info['depth_paths'][idx0]
                    ), 
                    pad_to=self.depth_max_size, 
                    resize=self.img_resize
                )
                depth1 = read_megadepth_depth(
                    osp.join(
                        self.root_dir, 
                        self.scene_info['depth_paths'][idx1]
                    ), 
                    pad_to=self.depth_max_size, 
                    resize=self.img_resize
                )
            else:
                depth0 = depth1 = torch.tensor([])

            # read intrinsics of original size
            K_0 = torch.tensor(
                self.scene_info['intrinsics'][idx0].copy(), 
                dtype=torch.float
            ).reshape(3, 3)
            K_1 = torch.tensor(
                self.scene_info['intrinsics'][idx1].copy(), 
                dtype=torch.float
            ).reshape(3, 3)

            # read and compute relative poses
            T0 = self.scene_info['poses'][idx0]
            T1 = self.scene_info['poses'][idx1]
            T_0to1 = torch.tensor(
                np.matmul(T1, np.linalg.inv(T0)), 
                dtype=torch.float
            )[:4, :4]  # (4, 4)
            T_1to0 = T_0to1.inverse()
            
            # 应用场景归一化
            scale_factor = 1.0
            if self.enable_normalization:
                (depth0, depth1, T_0to1, T_1to0, scale_factor) = (
                    normalize_scene_by_depth_median(
                        depth0, 
                        depth1, 
                        T_0to1, 
                        T_1to0,
                        target_median=self.target_depth_median,
                        min_scale=self.min_scale_factor,
                        max_scale=self.max_scale_factor,
                    )
                )

            # 调整内参到resize后尺寸，并提供归一化版本
            H0, W0 = int(image0.shape[-2]), int(image0.shape[-1])
            H1, W1 = int(image1.shape[-2]), int(image1.shape[-1])
            K0_resized = self._adjust_intrinsics_with_scale_single(
                K_0, scale0
            )
            K1_resized = self._adjust_intrinsics_with_scale_single(
                K_1, scale1
            )
            K0_norm = self._normalize_intrinsics(K0_resized, (H0, W0))
            K1_norm = self._normalize_intrinsics(K1_resized, (H1, W1))
            
            # # === 计算双向flow（rotation + translation分解）===
            # flow_dict = self.compute_bidirectional_flow(
            #     image0, image1,
            #     depth0, depth1,
            #     T_0to1, T_1to0,
            #     K0_resized, K1_resized,
            #     flow_resolution_scale=self.flow_resolution_scale
            # )
            
            # self.visualize_warped_image_and_depth_for_debug(
            #     image0, image1, depth0, depth1, T_0to1, T_1to0, K0_resized, K1_resized, save_path=f'{self.scene_id}_{idx0}_{idx1}.png')
            # exit()
            
            data = {
                'image0': image0,  # (1, h, w)
                'depth0': depth0,  # (h, w)
                'image1': image1,
                'depth1': depth1,
                'T_0to1': T_0to1,  # (4, 4)
                'T_1to0': T_1to0,
                'K0': K_0,  # (3, 3)
                'K1': K_1,
                'K0_resized': K0_resized,
                'K1_resized': K1_resized,
                'K0_norm': K0_norm,
                'K1_norm': K1_norm,
                'scale0': scale0,  # [scale_w, scale_h]
                'scale1': scale1,
                'dataset_name': 'MegaDepth',
                'scene_id': self.scene_id,
                'pair_id': idx,
                'pair_names': (
                    self.scene_info['image_paths'][idx0],
                    self.scene_info['image_paths'][idx1]
                ),
                # # === Flow数据（双向）===
                # 'flow_rot_01': flow_dict['flow_rot_01'],          # [2, H, W]
                # 'flow_trans_01': flow_dict['flow_trans_01'],      # [2, H, W]
                # 'flow_full_01': flow_dict['flow_full_01'],        # [2, H, W]
                # 'flow_trans_mag_01': flow_dict['flow_trans_mag_01'],  # [H, W]
                # 'score_gt_01': flow_dict['score_gt_01'],          # [H, W] ∈[0,1]
                # 'valid_01': flow_dict['valid_01'],                # [H, W]
                
                # 'flow_rot_10': flow_dict['flow_rot_10'],
                # 'flow_trans_10': flow_dict['flow_trans_10'],
                # 'flow_full_10': flow_dict['flow_full_10'],
                # 'flow_trans_mag_10': flow_dict['flow_trans_mag_10'],
                # 'score_gt_10': flow_dict['score_gt_10'],
                # 'valid_10': flow_dict['valid_10'],
            }
            
            # 添加归一化元数据
            if self.enable_normalization:
                data['scale_factor'] = scale_factor
                # 记录归一化后的统计信息
                if depth0.numel() > 0:
                    valid_d0 = depth0[depth0 > 0]
                    if valid_d0.numel() > 0:
                        data['depth0_stats'] = {
                            'min': valid_d0.min().item(),
                            'max': depth0.max().item(),
                            'median': torch.quantile(
                                valid_d0, 0.5
                            ).item(),
                        }
                data['t_norm'] = torch.norm(T_0to1[:3, 3]).item()
            
            # === 可选：Flow可视化（调试）===
            # 用法: VISUALIZE_FLOW=1 python train.py
            if os.environ.get("VISUALIZE_FLOW", "0") == "1":
                vis_dir = os.environ.get("FLOW_VIS_DIR", "flow_vis")
                os.makedirs(vis_dir, exist_ok=True)
                vis_path = os.path.join(
                    vis_dir, 
                    f"flow_vis_{idx0}_{idx1}.png"
                )
                self.visualize_flow_decomposition(
                    image0, image1, flow_dict, vis_path,
                    scene_id=self.scene_id, pair_id=idx
                )

            # for LoFTR training
            if mask0 is not None:  # img_padding is True
                if self.coarse_scale:
                    [ts_mask_0, ts_mask_1] = F.interpolate(torch.stack([mask0, mask1], dim=0)[None].float(),
                                                        scale_factor=self.coarse_scale,
                                                        mode='nearest',
                                                        recompute_scale_factor=False)[0].bool()
                data.update({'mask0': ts_mask_0, 'mask1': ts_mask_1})

        else:
            
            # read intrinsics of original size
            K_0 = torch.tensor(self.scene_info['intrinsics'][idx0].copy(), dtype=torch.float).reshape(3, 3)
            K_1 = torch.tensor(self.scene_info['intrinsics'][idx1].copy(), dtype=torch.float).reshape(3, 3)

            # read and compute relative poses
            T0 = self.scene_info['poses'][idx0]
            T1 = self.scene_info['poses'][idx1]
            T_0to1 = torch.tensor(np.matmul(T1, np.linalg.inv(T0)), dtype=torch.float)[:4, :4]  # (4, 4)
            T_1to0 = T_0to1.inverse()

            # 调整内参到resize后尺寸，并提供归一化版本
            H0, W0 = int(image0.shape[-2]), int(image0.shape[-1])
            H1, W1 = int(image1.shape[-2]), int(image1.shape[-1])
            K0_resized = self._adjust_intrinsics_with_scale_single(K_0, scale0)
            K1_resized = self._adjust_intrinsics_with_scale_single(K_1, scale1)
            K0_norm = self._normalize_intrinsics(K0_resized, (H0, W0))
            K1_norm = self._normalize_intrinsics(K1_resized, (H1, W1))

            data = {
                'image0': image0,  # (1, h, w)
                'image1': image1,
                'T_0to1': T_0to1,  # (4, 4)
                'T_1to0': T_1to0,
                'K0': K_0,  # (3, 3)
                'K1': K_1,
                'K0_resized': K0_resized,
                'K1_resized': K1_resized,
                'K0_norm': K0_norm,
                'K1_norm': K1_norm,
                'scale0': scale0,  # [scale_w, scale_h]
                'scale1': scale1,
                'dataset_name': 'MegaDepth',
                'scene_id': self.scene_id,
                'pair_id': idx,
                'pair_names': (self.scene_info['image_paths'][idx0], self.scene_info['image_paths'][idx1]),
            }
        
        # 使用resize后的像素内参进行可视化单应变换
        # self.visualize_homo_rot(image0, image1, K0_resized, K1_resized, T_0to1, save_path=f'{self.scene_id}_{idx0}_{idx1}.png')
        # exit()
        return data
    
    def compute_bidirectional_flow(
        self,
        image0: torch.Tensor,
        image1: torch.Tensor,
        depth0: torch.Tensor,
        depth1: torch.Tensor,
        T_0to1: torch.Tensor,
        T_1to0: torch.Tensor,
        K0_resized: torch.Tensor,
        K1_resized: torch.Tensor,
        flow_resolution_scale: float = 1.0
    ) -> dict:
        """
        计算双向optical flow，精确分解为rotation和translation成分

        flow_resolution_scale: 计算 flow 的分辨率缩放因子
            1.0=原始分辨率；0.25=4倍下采样（约16倍加速，训练推荐）。
        
        数学公式（严格版本）:
            完整flow: X' = RX + t, x' = K(X'/X'_z), flow_full = x' - x
            Rotation flow: X_R = RX, x_R = K(X_R/(X_R)_z), flow_R = x_R - x
            Translation flow: flow_T = flow_full - flow_R (精确分解)
            Score GT: s = log(1 + ||flow_T||) / max(log(1 + ||flow_T||))
        
        几何意义:
            - flow_R: 纯旋转产生（与深度无关）
            - flow_T: 平移+深度视差产生，∝ |t|·sin(θ)/Z
            - score: translation可观测性，[0,1]归一化
        
        Args:
            image0, image1: [C, H, W] 图像（用于可视化）
            depth0, depth1: [H, W] GT深度图
            T_0to1, T_1to0: [4, 4] GT位姿变换
            K0_resized, K1_resized: [3, 3] resize后内参
            flow_resolution_scale: 下采样比例，<1 时先低分辨率算再上采样
        
        Returns:
            flow_dict: {
                # 0→1 方向（flow 定义在 img1 上）
                'flow_rot_01': [2, H, W],       # rotation flow (dx, dy)
                'flow_trans_01': [2, H, W],     # translation flow
                'flow_full_01': [2, H, W],      # 完整flow
                'flow_trans_mag_01': [H, W],    # ||flow_T||（invalid 处为 0）
                'valid_01': [H, W],             # forward scatter 有效掩码
                'valid_rot_01': [H, W],         # rotation-only scatter 掩码
                'score_gt_01': [H, W],          # 归一化score [0,1]
                # 1→0 方向（对称）
                'flow_rot_10', 'flow_trans_10', 'flow_full_10',
                'flow_trans_mag_10', 'valid_10', 'valid_rot_10', 'score_gt_10'
            }
        """
        device = depth0.device
        dtype = depth0.dtype
        H0_orig, W0_orig = depth0.shape[-2:]
        H1_orig, W1_orig = depth1.shape[-2:]

        if flow_resolution_scale < 1.0:
            depth0 = F.interpolate(
                depth0[None, None],
                scale_factor=flow_resolution_scale,
                mode='bilinear',
                align_corners=False
            )[0, 0]
            depth1 = F.interpolate(
                depth1[None, None],
                scale_factor=flow_resolution_scale,
                mode='bilinear',
                align_corners=False
            )[0, 0]
            K0_resized = K0_resized.clone()
            K0_resized[:2, :] *= flow_resolution_scale
            K1_resized = K1_resized.clone()
            K1_resized[:2, :] *= flow_resolution_scale

        H, W = depth0.shape[-2:]

        def compute_flow_from_pose(
            depth_src: torch.Tensor,
            depth_dst: torch.Tensor,
            K_src: torch.Tensor,
            K_dst: torch.Tensor,
            R: torch.Tensor,
            t: torch.Tensor,
            only_rotation: bool = False,
            on_dst_coords: bool = True
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            完整SE(3)投影链，使用 forward scatter 方式计算 flow。
            on_dst_coords=True 时: 从 src 正向投影到 dst，将 flow 散布到 dst
            对应位置；flow_01[u,v] = src_pixel - (u,v)（backward flow 语义）；
            valid_01[u,v]=True 表示该 dst 点有 src 点能投影到此；
            冲突: last write wins；空洞: dst 中没有 src 投影的位置为 invalid。

            Args:
                depth_src: [H_src, W_src] 源视图深度
                depth_dst: [H, W] 目标视图深度（on_dst_coords 时用）
                K_src, K_dst: [3, 3] 内参
                R: [3, 3] 旋转矩阵 (src→dst)
                t: [3] 平移向量 (src→dst)
                only_rotation: 若True，忽略平移（计算 flow_R）
                on_dst_coords: 若True，flow 定义在 dst 上，表示 dst 像素来自
                    src 哪里

            Returns:
                on_dst_coords=True 且 only_rotation=False 时返回 5 个:
                    flow_full, valid_full, valid_rot, flow_rot, flow_trans
                否则 3 个: flow, valid, valid_rot
            """
            def _scatter_flow_forward(
                src_coords: torch.Tensor,
                dst_coords: torch.Tensor,
                depths: torch.Tensor,
                dst_shape: tuple,
                depth_src: torch.Tensor,
                flow_override: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                """
                Forward scatter: 从 src 正向投影到 dst，自然表达
                "哪些src点能到达dst"。冲突: last write wins；空洞: invalid。
                flow_override: 可选 [2, N] 预计算 flow，若提供则用其代替
                    (dst - src) 写入 dst。
                """
                H_dst, W_dst = dst_shape
                flow_dst = torch.zeros(
                    2, H_dst, W_dst, device=src_coords.device,
                    dtype=src_coords.dtype
                )
                valid_dst = torch.zeros(
                    H_dst, W_dst, dtype=torch.bool, device=src_coords.device
                )
                x_src = src_coords[0]
                y_src = src_coords[1]
                u_dst = dst_coords[0]
                v_dst = dst_coords[1]
                in_bounds = (
                    (u_dst >= 0) & (u_dst < W_dst) &
                    (v_dst >= 0) & (v_dst < H_dst)
                )
                depth_ok = depths > 1e-3
                depth_src_flat = depth_src.view(-1)
                src_depth_ok = depth_src_flat > 0.1
                valid = in_bounds & depth_ok & src_depth_ok
                u_int = torch.round(u_dst[valid]).long().clamp(0, W_dst - 1)
                v_int = torch.round(v_dst[valid]).long().clamp(0, H_dst - 1)
                if flow_override is not None:
                    flow_dst[0, v_int, u_int] = flow_override[0, valid]
                    flow_dst[1, v_int, u_int] = flow_override[1, valid]
                else:
                    flow_dst[0, v_int, u_int] = u_dst[valid] - x_src[valid]
                    flow_dst[1, v_int, u_int] = v_dst[valid] - y_src[valid]
                valid_dst[v_int, u_int] = True
                return flow_dst, valid_dst, valid

            def _scatter_flow_forward_optimized(
                pixel_coords_src: torch.Tensor,
                pixel_coords_dst_rot: torch.Tensor,
                pixel_coords_dst_full: torch.Tensor,
                z_dst_rot: torch.Tensor,
                z_dst_full: torch.Tensor,
                depth_src: torch.Tensor,
                dst_shape: tuple
            ) -> tuple[
                torch.Tensor, torch.Tensor, torch.Tensor,
                torch.Tensor, torch.Tensor
            ]:
                """
                合并 scatter：一次遍历写入 rotation、full、translation 三个 flow。
                复用 cam_coords_dst_rot 后 full=rot+t，避免重复 R@cam_src。
                """
                H_dst, W_dst = dst_shape
                dev = pixel_coords_src.device
                dt = pixel_coords_src.dtype
                flow_rot = torch.zeros(2, H_dst, W_dst, device=dev, dtype=dt)
                flow_full = torch.zeros(2, H_dst, W_dst, device=dev, dtype=dt)
                flow_trans = torch.zeros(2, H_dst, W_dst, device=dev, dtype=dt)
                valid_rot = torch.zeros(
                    H_dst, W_dst, dtype=torch.bool, device=dev
                )
                valid_full = torch.zeros(
                    H_dst, W_dst, dtype=torch.bool, device=dev
                )
                u_rot = pixel_coords_dst_rot[0]
                v_rot = pixel_coords_dst_rot[1]
                u_full = pixel_coords_dst_full[0]
                v_full = pixel_coords_dst_full[1]
                in_bounds_rot = (
                    (u_rot >= 0) & (u_rot < W_dst) &
                    (v_rot >= 0) & (v_rot < H_dst)
                )
                in_bounds_full = (
                    (u_full >= 0) & (u_full < W_dst) &
                    (v_full >= 0) & (v_full < H_dst)
                )
                depth_ok_rot = z_dst_rot.squeeze(0) > 1e-3
                depth_ok_full = z_dst_full.squeeze(0) > 1e-3
                depth_src_flat = depth_src.view(-1)
                src_depth_ok = depth_src_flat > 0.1
                valid_rot_mask = in_bounds_rot & depth_ok_rot & src_depth_ok
                if valid_rot_mask.sum() > 0:
                    valid_full_mask = (
                        in_bounds_full & depth_ok_full & src_depth_ok &
                        valid_rot_mask
                    )
                else:
                    valid_full_mask = (
                        in_bounds_full & depth_ok_full & src_depth_ok
                    )
                if valid_rot_mask.sum() > 0:
                    u_int = torch.round(
                        u_rot[valid_rot_mask]
                    ).long().clamp(0, W_dst - 1)
                    v_int = torch.round(
                        v_rot[valid_rot_mask]
                    ).long().clamp(0, H_dst - 1)
                    x_src = pixel_coords_src[0, valid_rot_mask]
                    y_src = pixel_coords_src[1, valid_rot_mask]
                    flow_rot[0, v_int, u_int] = (
                        u_rot[valid_rot_mask] - x_src
                    )
                    flow_rot[1, v_int, u_int] = (
                        v_rot[valid_rot_mask] - y_src
                    )
                    valid_rot[v_int, u_int] = True
                if valid_full_mask.sum() > 0:
                    u_int = torch.round(
                        u_full[valid_full_mask]
                    ).long().clamp(0, W_dst - 1)
                    v_int = torch.round(
                        v_full[valid_full_mask]
                    ).long().clamp(0, H_dst - 1)
                    x_src = pixel_coords_src[0, valid_full_mask]
                    y_src = pixel_coords_src[1, valid_full_mask]
                    flow_full[0, v_int, u_int] = (
                        u_full[valid_full_mask] - x_src
                    )
                    flow_full[1, v_int, u_int] = (
                        v_full[valid_full_mask] - y_src
                    )
                    u_rot_at_full = pixel_coords_dst_rot[0, valid_full_mask]
                    v_rot_at_full = pixel_coords_dst_rot[1, valid_full_mask]
                    flow_trans[0, v_int, u_int] = (
                        u_full[valid_full_mask] - u_rot_at_full
                    )
                    flow_trans[1, v_int, u_int] = (
                        v_full[valid_full_mask] - v_rot_at_full
                    )
                    valid_full[v_int, u_int] = True
                return flow_rot, flow_full, flow_trans, valid_rot, valid_full

            if on_dst_coords:
                # === Forward Scatter: src → dst（优化：一次投影+合并 scatter）===
                H_dst, W_dst = depth_dst.shape
                H_src, W_src = depth_src.shape
                yy_src, xx_src = torch.meshgrid(
                    torch.arange(H_src, device=device, dtype=dtype),
                    torch.arange(W_src, device=device, dtype=dtype),
                    indexing='ij'
                )
                ones = torch.ones_like(xx_src)
                pixel_coords_src = torch.stack(
                    [xx_src, yy_src, ones], dim=0
                ).view(3, -1)
                K_src_inv = torch.inverse(K_src)
                cam_coords_src = (
                    torch.matmul(K_src_inv, pixel_coords_src) *
                    depth_src.view(1, -1)
                )
                # Rotation 投影（只算一次）
                cam_coords_dst_rot = torch.matmul(R, cam_coords_src)
                z_dst_rot = cam_coords_dst_rot[2:3, :]
                z_dst_rot_safe = torch.where(
                    z_dst_rot > 1e-3, z_dst_rot, torch.ones_like(z_dst_rot)
                )
                pixel_coords_dst_rot = (
                    torch.matmul(K_dst, cam_coords_dst_rot) / z_dst_rot_safe
                )
                if only_rotation:
                    flow_rot, valid_rot, _ = _scatter_flow_forward(
                        src_coords=pixel_coords_src[:2],
                        dst_coords=pixel_coords_dst_rot[:2],
                        depths=z_dst_rot.squeeze(0),
                        dst_shape=(H_dst, W_dst),
                        depth_src=depth_src
                    )
                    return flow_rot, valid_rot, valid_rot
                # Full 投影（复用 cam_coords_dst_rot，避免再次 R@cam_src）
                cam_coords_dst_full = cam_coords_dst_rot + t.view(3, 1)
                z_dst_full = cam_coords_dst_full[2:3, :]
                z_dst_full_safe = torch.where(
                    z_dst_full > 1e-3,
                    z_dst_full,
                    torch.ones_like(z_dst_full)
                )
                pixel_coords_dst_full = (
                    torch.matmul(K_dst, cam_coords_dst_full) / z_dst_full_safe
                )
                flow_rot, flow_full, flow_trans, valid_rot, valid_full = (
                    _scatter_flow_forward_optimized(
                        pixel_coords_src[:2],
                        pixel_coords_dst_rot[:2],
                        pixel_coords_dst_full[:2],
                        z_dst_rot,
                        z_dst_full,
                        depth_src,
                        (H_dst, W_dst),
                    )
                )
                return flow_full, valid_full, valid_rot, flow_rot, flow_trans

            # === 原有逻辑：src 坐标系 (forward flow) ===
            yy, xx = torch.meshgrid(
                torch.arange(H, device=device, dtype=dtype),
                torch.arange(W, device=device, dtype=dtype),
                indexing='ij'
            )
            ones = torch.ones_like(xx)
            pixel_coords = torch.stack([xx, yy, ones], dim=0)
            K_src_inv = torch.inverse(K_src)
            cam_coords = torch.matmul(
                K_src_inv,
                pixel_coords.view(3, -1)
            )
            cam_coords = cam_coords * depth_src.view(1, -1)
            cam_coords_dst = torch.matmul(R, cam_coords)
            if not only_rotation:
                cam_coords_dst = cam_coords_dst + t.view(3, 1)
            pixel_coords_dst = torch.matmul(K_dst, cam_coords_dst)
            z_dst = pixel_coords_dst[2:3, :]
            valid_depth = (z_dst > 1e-3).squeeze(0)
            z_dst_safe = torch.where(
                z_dst > 1e-3, z_dst, torch.ones_like(z_dst)
            )
            pixel_coords_dst = pixel_coords_dst[:2] / z_dst_safe
            pixel_coords_dst = pixel_coords_dst.view(2, H, W)
            flow = pixel_coords_dst - pixel_coords[:2]
            x_dst, y_dst = pixel_coords_dst[0], pixel_coords_dst[1]
            in_bounds = (
                (x_dst >= 0) & (x_dst < W) &
                (y_dst >= 0) & (y_dst < H)
            )
            valid_src_depth = depth_src > 1e-3
            valid = valid_depth.view(H, W) & in_bounds & valid_src_depth
            return flow, valid, valid

        # === 0→1 方向（dst=img1，flow 定义在 img1 上）===
        R_01 = T_0to1[:3, :3]
        t_01 = T_0to1[:3, 3]

        (flow_full_01, valid_01, valid_rot_01, flow_rot_01,
         flow_trans_01) = compute_flow_from_pose(
            depth0, depth1, K0_resized, K1_resized,
            R_01, t_01, only_rotation=False, on_dst_coords=True
        )
        flow_trans_mag_01 = torch.sqrt(
            flow_trans_01[0]**2 + flow_trans_01[1]**2 + 1e-8
        )
        flow_trans_mag_01[~valid_01] = 0.0

        log_mag_01 = torch.log(1.0 + flow_trans_mag_01)
        max_log_mag_01 = log_mag_01[valid_01].max() if valid_01.sum() > 0 else 1.0
        score_gt_01 = log_mag_01 / (max_log_mag_01 + 1e-8)
        score_gt_01 = torch.clamp(score_gt_01, 0.0, 1.0)

        # # === 1→0 方向（dst=img0，对称）===
        # R_10 = T_1to0[:3, :3]
        # t_10 = T_1to0[:3, 3]

        # (flow_full_10, valid_10, valid_rot_10, flow_rot_10,
        #  flow_trans_10) = compute_flow_from_pose(
        #     depth1, depth0, K1_resized, K0_resized,
        #     R_10, t_10, only_rotation=False, on_dst_coords=True
        # )
        # flow_trans_mag_10 = torch.sqrt(
        #     flow_trans_10[0]**2 + flow_trans_10[1]**2 + 1e-8
        # )
        # flow_trans_mag_10[~valid_10] = 0.0

        # log_mag_10 = torch.log(1.0 + flow_trans_mag_10)
        # max_log_mag_10 = log_mag_10[valid_10].max() if valid_10.sum() > 0 else 1.0
        # score_gt_10 = log_mag_10 / (max_log_mag_10 + 1e-8)
        # score_gt_10 = torch.clamp(score_gt_10, 0.0, 1.0)

        flow_dict = {
            # 0→1
            'flow_rot_01': flow_rot_01,
            'flow_trans_01': flow_trans_01,
            'flow_full_01': flow_full_01,
            'flow_trans_mag_01': flow_trans_mag_01,
            'valid_01': valid_01,
            'valid_rot_01': valid_rot_01,
            'score_gt_01': score_gt_01,
            # # 1→0
            # 'flow_rot_10': flow_rot_10,
            # 'flow_trans_10': flow_trans_10,
            # 'flow_full_10': flow_full_10,
            # 'flow_trans_mag_10': flow_trans_mag_10,
            # 'valid_10': valid_10,
            # 'valid_rot_10': valid_rot_10,
            # 'score_gt_10': score_gt_10,
        }

        if flow_resolution_scale < 1.0:
            scale_inv = 1.0 / flow_resolution_scale
            flow_dict['flow_rot_01'] = F.interpolate(
                flow_dict['flow_rot_01'][None],
                size=(H1_orig, W1_orig),
                mode='bilinear',
                align_corners=False
            )[0] * scale_inv
            flow_dict['flow_trans_01'] = F.interpolate(
                flow_dict['flow_trans_01'][None],
                size=(H1_orig, W1_orig),
                mode='bilinear',
                align_corners=False
            )[0] * scale_inv
            flow_dict['flow_full_01'] = F.interpolate(
                flow_dict['flow_full_01'][None],
                size=(H1_orig, W1_orig),
                mode='bilinear',
                align_corners=False
            )[0] * scale_inv
            # flow_dict['flow_rot_10'] = F.interpolate(
            #     flow_dict['flow_rot_10'][None],
            #     size=(H0_orig, W0_orig),
            #     mode='bilinear',
            #     align_corners=False
            # )[0] * scale_inv
            # flow_dict['flow_trans_10'] = F.interpolate(
            #     flow_dict['flow_trans_10'][None],
            #     size=(H0_orig, W0_orig),
            #     mode='bilinear',
            #     align_corners=False
            # )[0] * scale_inv
            # flow_dict['flow_full_10'] = F.interpolate(
            #     flow_dict['flow_full_10'][None],
            #     size=(H0_orig, W0_orig),
            #     mode='bilinear',
            #     align_corners=False
            # )[0] * scale_inv
            for k in ['valid_01', 'valid_rot_01']:
                flow_dict[k] = F.interpolate(
                    flow_dict[k][None, None].float(),
                    size=(H1_orig, W1_orig),
                    mode='nearest'
                )[0, 0].bool()
            # for k in ['valid_10', 'valid_rot_10']:
            #     flow_dict[k] = F.interpolate(
            #         flow_dict[k][None, None].float(),
            #         size=(H0_orig, W0_orig),
            #         mode='nearest'
            #     )[0, 0].bool()
            flow_dict['flow_trans_mag_01'] = F.interpolate(
                flow_dict['flow_trans_mag_01'][None, None],
                size=(H1_orig, W1_orig),
                mode='bilinear',
                align_corners=False
            )[0, 0] * scale_inv
            # flow_dict['flow_trans_mag_10'] = F.interpolate(
            #     flow_dict['flow_trans_mag_10'][None, None],
            #     size=(H0_orig, W0_orig),
            #     mode='bilinear',
            #     align_corners=False
            # )[0, 0] * scale_inv
            flow_dict['score_gt_01'] = F.interpolate(
                flow_dict['score_gt_01'][None, None],
                size=(H1_orig, W1_orig),
                mode='bilinear',
                align_corners=False
            )[0, 0]
            # flow_dict['score_gt_10'] = F.interpolate(
            #     flow_dict['score_gt_10'][None, None],
            #     size=(H0_orig, W0_orig),
            #     mode='bilinear',
            #     align_corners=False
            # )[0, 0]

        return flow_dict
    
    @staticmethod
    def visualize_flow_decomposition(
        image0: torch.Tensor,
        image1: torch.Tensor,
        flow_dict: dict,
        save_path: str,
        scene_id: str = "",
        pair_id: int = 0
    ):
        """
        可视化flow分解：rotation + translation = full
        
        生成6行3列拼贴图：图像、flow色图、warp验证、箭头场、magnitude、统计。
        
        Args:
            image0, image1: [C, H, W] 输入图像
            flow_dict: compute_bidirectional_flow返回值
            save_path: 保存路径
            scene_id, pair_id: 用于标注
        
        注意：
            - flow_01 定义在 img1（dst）上，是 backward flow
            - warp 使用 flow_01，表示从 img0 采样到 img1
            - full warp 考虑 valid_rot_01：rotation 超出边界的点被遮挡
        
        验证要点:
            1. Rotation flow应相对均匀（纯旋转，无深度相关）
            2. Translation flow在边缘/深度突变处magnitude大
            3. Full flow = Rot + Trans（方向和大小目视一致）
            4. Score GT highlight有parallax的区域
            5. 双向flow基本对称（考虑遮挡）
            6. Full warp 在 rotation 超界处应该显示为黑色
        """
        import cv2
        import numpy as np
        
        def flow_to_color(flow_xy: torch.Tensor) -> np.ndarray:
            """
            Flow可视化：HSV颜色编码
            Hue=方向，Value=大小（Middlebury标准）
            
            Args:
                flow_xy: [2, H, W]
            
            Returns:
                rgb: [H, W, 3] uint8
            """
            h, w = flow_xy.shape[1:]
            fx = flow_xy[0].cpu().numpy()
            fy = flow_xy[1].cpu().numpy()
            
            # Magnitude and angle
            mag = np.sqrt(fx**2 + fy**2)
            ang = np.arctan2(fy, fx)
            
            # HSV
            hsv = np.zeros((h, w, 3), dtype=np.uint8)
            hsv[..., 0] = ((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8)  # Hue [0,179]
            hsv[..., 1] = 255  # Saturation=full
            
            # Normalize magnitude
            mag_max = np.percentile(mag, 99) if mag.max() > 0 else 1.0
            mag_norm = np.clip(mag / (mag_max + 1e-8) * 255, 0, 255)
            hsv[..., 2] = mag_norm.astype(np.uint8)  # Value
            
            # HSV to RGB
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            return rgb
        
        def make_colorwheel(size: int = 128) -> np.ndarray:
            """
            Middlebury标准flow colorwheel图例。
            参考: Baker et al. "A Database and Evaluation Methodology
            for Optical Flow", IJCV 2011.
            Hue=方向(0°=红→右, 90°=绿→下), 径向=magnitude(亮度).
            
            Returns:
                rgb: [size, size, 3] uint8, 圆形外为黑
            """
            yy, xx = np.ogrid[-1:1:size*1j, -1:1:size*1j]
            r = np.sqrt(xx**2 + yy**2)
            ang = np.arctan2(yy, xx)  # -pi..pi, 0=右
            ang = (ang + np.pi) / (2 * np.pi)  # 0..1
            hsv = np.zeros((size, size, 3), dtype=np.uint8)
            hsv[..., 0] = (ang * 179).astype(np.uint8)
            hsv[..., 1] = 255
            mag_norm = np.clip(r, 0, 1)
            hsv[..., 2] = (mag_norm * 255).astype(np.uint8)
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            rgb[r > 1.0] = 0  # 圆外置黑
            # 标注方向 (→↓←↑)
            cx, cy = size // 2, size // 2
            for dx, dy, lab in [(1, 0, "R"), (0, 1, "D"), (-1, 0, "L"),
                                (0, -1, "U")]:
                tx = min(size - 5, max(5, cx + dx * (size // 2 - 10)))
                ty = min(size - 5, max(5, cy + dy * (size // 2 - 10)))
                cv2.putText(rgb, lab, (tx - 4, ty + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            return rgb
        
        def warp_with_flow(
            image: torch.Tensor,
            flow: torch.Tensor,
            is_backward_flow: bool = False,
        ) -> tuple:
            """
            使用optical flow对图像进行warping。
            
            两种模式:
            1. Forward flow (默认): flow定义在source上
               - flow[x,y]表示source的(x,y)移动到target的位移
               - warping近似: target[u,v] ≈ source[u - flow[u,v]]
               - 注意:这是近似,因为flow定义在source而不是target
               
            2. Backward flow: flow定义在target上  
               - flow[u,v]表示target的(u,v)来自source的哪里的位移
               - warping精确: target[u,v] = source[u + flow[u,v]]
            
            Args:
                image: [C, H, W] source图像
                flow: [2, H, W], flow[0]=x方向, flow[1]=y方向
                is_backward_flow: True表示flow是backward flow
            
            Returns:
                warped: [C, H, W]
                warp_mask: [H, W] bool
            """
            c, h, w = image.shape
            device = image.device
            yy = torch.arange(h, device=device, dtype=flow.dtype)
            xx = torch.arange(w, device=device, dtype=flow.dtype)
            grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
            
            if is_backward_flow:
                # Backward flow: target上的点直接知道从source哪里采样
                sample_x = grid_x + flow[0]
                sample_y = grid_y + flow[1]
            else:
                # Forward flow: 近似认为target上的点用source的flow
                sample_x = grid_x - flow[0]
                sample_y = grid_y - flow[1]
            
            # 归一化到[-1,1]用于grid_sample
            grid_norm = torch.stack([sample_x, sample_y], dim=-1)
            grid_norm[..., 0] = 2.0 * grid_norm[..., 0] / (w - 1) - 1.0
            grid_norm[..., 1] = 2.0 * grid_norm[..., 1] / (h - 1) - 1.0
            
            img_4d = image.unsqueeze(0)
            grid_4d = grid_norm.unsqueeze(0)
            warped = F.grid_sample(
                img_4d, grid_4d, mode="bilinear",
                padding_mode="zeros", align_corners=True
            )
            warped = warped.squeeze(0)
            
            in_x = (sample_x >= 0) & (sample_x <= w - 1)
            in_y = (sample_y >= 0) & (sample_y <= h - 1)
            warp_mask = in_x & in_y
            return warped, warp_mask
        
        def draw_flow_arrows(
            background: np.ndarray,
            flow_xy: torch.Tensor,
            grid_step: int = 32,
            arrow_scale: float = 1.0,
            mag_threshold: float = 0.5,
        ) -> np.ndarray:
            """
            在背景图上绘制稀疏flow箭头场；箭头颜色与HSV方向编码一致。
            
            注意：flow_01 是 backward flow（定义在 dst 上）
            - flow_01[u,v] = src_pixel - [u,v]
            - 箭头从 dst 点 (u,v) 指向其在 src 的来源 (u+flow[u,v])
            
            Args:
                background: [H, W, 3] uint8
                flow_xy: [2, H, W] backward flow
                grid_step: 采样步长(像素)，建议 24~32 避免过密
                arrow_scale: 箭头长度缩放
                mag_threshold: 小于此magnitude不画箭头
            
            Returns:
                out: [H, W, 3] uint8
            """
            out = background.copy()
            h, w = flow_xy.shape[1], flow_xy.shape[2]
            fx = flow_xy[0].cpu().numpy()
            fy = flow_xy[1].cpu().numpy()
            mag = np.sqrt(fx**2 + fy**2)
            ang = np.arctan2(fy, fx)
            hue = ((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
            mag_max = np.percentile(mag[mag > 0], 99) if mag.max() > 0 else 1.0
            mag_norm = np.clip(mag / (mag_max + 1e-8), 0, 1)
            for y in range(0, h, grid_step):
                for x in range(0, w, grid_step):
                    if mag[y, x] < mag_threshold:
                        continue
                    dx = float(fx[y, x])
                    dy = float(fy[y, x])
                    end_x = x + dx * arrow_scale
                    end_y = y + dy * arrow_scale
                    hsv_val = np.uint8(mag_norm[y, x] * 255)
                    hsv_pix = np.array(
                        [[[hue[y, x], 255, max(80, hsv_val)]]],
                        dtype=np.uint8
                    )
                    rgb_pix = cv2.cvtColor(hsv_pix, cv2.COLOR_HSV2RGB)
                    color = (int(rgb_pix[0, 0, 0]), int(rgb_pix[0, 0, 1]),
                             int(rgb_pix[0, 0, 2]))
                    pt1 = (int(round(x)), int(round(y)))
                    pt2 = (int(round(end_x)), int(round(end_y)))
                    cv2.arrowedLine(out, pt1, pt2, color, 1,
                                    tipLength=0.2)
            return out

        def _backward_to_forward_flow(
            flow_back: torch.Tensor,
            h_src: int,
            w_src: int,
        ) -> tuple[np.ndarray, np.ndarray]:
            """
            从 dst 上的 backward flow 得到 src 上的 forward flow。
            
            Backward flow 定义: flow_back[u,v] = src - dst
            即 dst 像素 (u,v) 来自 src 的 (u+fx, v+fy)
            
            Forward flow 定义: 对 src 像素 (xs, ys)，其对应 dst 像素为
            (xs+fwd_x, ys+fwd_y)
            
            由于 backward: dst + flow = src
            所以 forward: dst = src - flow，即 fwd = -flow
            """
            fx = flow_back[0].cpu().numpy()
            fy = flow_back[1].cpu().numpy()
            h_dst, w_dst = fx.shape
            u = np.arange(w_dst, dtype=np.float32)
            v = np.arange(h_dst, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)
            x_src = uu - fx
            y_src = vv - fy
            xi = np.round(x_src).astype(np.int32)
            yi = np.round(y_src).astype(np.int32)
            in_bounds = (
                (xi >= 0) & (xi < w_src) & (yi >= 0) & (yi < h_src)
            )
            fwd_x = np.full((h_src, w_src), np.nan, dtype=np.float32)
            fwd_y = np.full((h_src, w_src), np.nan, dtype=np.float32)
            fwd_x[yi[in_bounds], xi[in_bounds]] = fx[in_bounds]
            fwd_y[yi[in_bounds], xi[in_bounds]] = fy[in_bounds]
            return fwd_x, fwd_y

        def draw_flow_arrows_overlay(
            src_img: np.ndarray,
            dst_img: np.ndarray,
            flow_xy: torch.Tensor,
            grid_step: int = 32,
            arrow_scale: float = 1.0,
            mag_threshold: float = 0.5,
        ) -> np.ndarray:
            """
            并排显示 src 和 dst，用 forward flow 稀疏箭头连接对应像素。
            flow_xy 为 backward flow（定义在 dst 上），箭头从 src 指向 dst。
            """
            h, w = src_img.shape[:2]
            overlay = np.concatenate([src_img, dst_img], axis=1)
            fwd_x, fwd_y = _backward_to_forward_flow(flow_xy, h, w)
            mag = np.sqrt(fwd_x**2 + fwd_y**2)
            mag = np.nan_to_num(mag, nan=0.0)
            ang = np.arctan2(
                np.nan_to_num(fwd_y, nan=0.0),
                np.nan_to_num(fwd_x, nan=0.0)
            )
            hue = ((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
            valid = ~(np.isnan(fwd_x) | np.isnan(fwd_y))
            mag_valid = mag[valid]
            mag_max = (
                np.percentile(mag_valid, 99)
                if mag_valid.size > 0 and mag_valid.max() > 0 else 1.0
            )
            mag_norm = np.clip(mag / (mag_max + 1e-8), 0, 1)
            for y in range(0, h, grid_step):
                for x in range(0, w, grid_step):
                    if np.isnan(fwd_x[y, x]) or np.isnan(fwd_y[y, x]):
                        continue
                    dx = float(fwd_x[y, x])
                    dy = float(fwd_y[y, x])
                    m = np.sqrt(dx*dx + dy*dy)
                    if m < mag_threshold:
                        continue
                    end_x = x + dx * arrow_scale + w
                    end_y = y + dy * arrow_scale
                    hsv_val = np.uint8(mag_norm[y, x] * 255)
                    hsv_pix = np.array(
                        [[[hue[y, x], 255, max(80, hsv_val)]]],
                        dtype=np.uint8
                    )
                    rgb_pix = cv2.cvtColor(hsv_pix, cv2.COLOR_HSV2RGB)
                    color = (int(rgb_pix[0, 0, 0]), int(rgb_pix[0, 0, 1]),
                             int(rgb_pix[0, 0, 2]))
                    pt1 = (int(round(x)), int(round(y)))
                    pt2 = (int(round(end_x)), int(round(end_y)))
                    cv2.line(overlay, pt1, pt2, color, 1, cv2.LINE_AA)
                    cv2.circle(overlay, pt2, 2, color, -1, cv2.LINE_AA)
            return overlay

        def magnitude_to_heatmap(magnitude: torch.Tensor) -> np.ndarray:
            """
            Magnitude热力图：Turbo colormap
            
            Args:
                magnitude: [H, W]
            
            Returns:
                heatmap: [H, W, 3] uint8
            """
            mag_np = magnitude.cpu().numpy()
            
            # Percentile normalization (robust)
            valid_mag = mag_np[mag_np > 0]
            if len(valid_mag) > 0:
                vmin = np.percentile(valid_mag, 2)
                vmax = np.percentile(valid_mag, 98)
            else:
                vmin, vmax = 0, 1
            
            mag_norm = np.clip(
                (mag_np - vmin) / (vmax - vmin + 1e-8), 0, 1
            )
            
            # Apply turbo colormap
            heatmap = cv2.applyColorMap(
                (mag_norm * 255).astype(np.uint8),
                cv2.COLORMAP_TURBO
            )
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            return heatmap
        
        def to_numpy_img(img: torch.Tensor) -> np.ndarray:
            """转换图像为numpy uint8"""
            if img.dim() == 3:
                img = img.permute(1, 2, 0)  # [C,H,W] -> [H,W,C]
            img_np = img.cpu().numpy()
            if img_np.dtype != np.uint8:
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)
            # 确保3通道
            if img_np.ndim == 2:
                img_np = np.repeat(img_np[..., None], 3, axis=2)
            elif img_np.shape[2] == 1:
                img_np = np.repeat(img_np, 3, axis=2)
            return img_np
        
        # === 转换图像 ===
        img0_np = to_numpy_img(image0)
        img1_np = to_numpy_img(image1)
        h, w = img0_np.shape[:2]
        # 保证 image0 与 flow 同 device，用于 warping
        img0_t = image0.to(flow_dict['flow_full_01'].device)
        if img0_t.dim() == 2:
            img0_t = img0_t.unsqueeze(0).expand(3, -1, -1)
        elif img0_t.shape[0] == 1:
            img0_t = img0_t.expand(3, -1, -1)
        
        # === Row 1: Image0, Image1, Colorwheel ===
        colorwheel = make_colorwheel(128)
        colorwheel = cv2.resize(colorwheel, (w, h), interpolation=cv2.INTER_NEAREST)
        row1 = np.concatenate([img0_np, img1_np, colorwheel], axis=1)
        
        # === Row 2: Rot / Trans / Full Flow (彩色) ===
        flow_rot_01_color = flow_to_color(flow_dict['flow_rot_01'])
        flow_trans_01_color = flow_to_color(flow_dict['flow_trans_01'])
        flow_full_01_color = flow_to_color(flow_dict['flow_full_01'])
        row2 = np.concatenate([
            flow_rot_01_color, flow_trans_01_color, flow_full_01_color
        ], axis=1)
        
        # === Row 3: Warping 验证 (Rot Warped, Full Warped, Diff) ===
        # 现在 flow_01 定义在 img1 上（backward），表示 img1 像素来自 img0 哪里
        warped_rot, warp_mask_rot = warp_with_flow(
            img0_t, flow_dict['flow_rot_01'], is_backward_flow=False
        )
        warped_full, warp_mask_full = warp_with_flow(
            img0_t, flow_dict['flow_full_01'], is_backward_flow=False
        )
        # Full warp 应考虑 rotation 导致的边界外点（valid_rot_01）
        warp_mask = (
            warp_mask_full
            & flow_dict['valid_01'].cpu()
        )
        rot_warp_np = to_numpy_img(warped_rot)
        full_warp_np = to_numpy_img(warped_full)
        # 对于不在 warp_mask 内的点（rotation 超界或 full 超界），diff 显示黑色
        diff = np.abs(
            full_warp_np.astype(np.float32) - img1_np.astype(np.float32)
        ).mean(axis=2)
        diff[~warp_mask.cpu().numpy()] = 0  # 超出边界区域置黑
        diff_heat = cv2.applyColorMap(
            np.clip(diff * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        diff_heat = cv2.cvtColor(diff_heat, cv2.COLOR_BGR2RGB)
        row3 = np.concatenate([rot_warp_np, full_warp_np, diff_heat], axis=1)
        
        # === Row 4: 稀疏箭头场 (src+dst 并排 + forward 箭头) ===
        arrow_rot = draw_flow_arrows_overlay(
            img0_np, img1_np, flow_dict['flow_rot_01'],
            grid_step=32, arrow_scale=1.0
        )
        arrow_trans = draw_flow_arrows_overlay(
            img0_np, img1_np, flow_dict['flow_trans_01'],
            grid_step=32, arrow_scale=1.0
        )
        arrow_full = draw_flow_arrows_overlay(
            img0_np, img1_np, flow_dict['flow_full_01'],
            grid_step=32, arrow_scale=1.0
        )
        row4 = np.concatenate([arrow_rot, arrow_trans, arrow_full], axis=0)
        if row4.shape[1] < 3 * w:
            pad = np.zeros(
                (row4.shape[0], 3 * w - row4.shape[1], 3),
                dtype=row4.dtype
            )
            pad[:] = 255
            row4 = np.concatenate([row4, pad], axis=1)
        
        # === Row 5: Magnitude 热力图 ===
        mag_rot_01 = torch.sqrt(
            flow_dict['flow_rot_01'][0]**2 +
            flow_dict['flow_rot_01'][1]**2 + 1e-8
        )
        mag_rot_01_heat = magnitude_to_heatmap(mag_rot_01)
        mag_trans_01_heat = magnitude_to_heatmap(flow_dict['flow_trans_mag_01'])
        mag_full_01 = torch.sqrt(
            flow_dict['flow_full_01'][0]**2 +
            flow_dict['flow_full_01'][1]**2 + 1e-8
        )
        mag_full_01_heat = magnitude_to_heatmap(mag_full_01)
        row5 = np.concatenate([
            mag_rot_01_heat, mag_trans_01_heat, mag_full_01_heat
        ], axis=1)
        
        # === Row 6: Score GT + Statistics ===
        score_gt_01_heat = magnitude_to_heatmap(flow_dict['score_gt_01'])
        score_gt_10_heat = magnitude_to_heatmap(flow_dict['score_gt_10'])
        # Warp 误差 (valid 区域内 mean abs diff)
        valid_w = warp_mask.cpu().numpy()
        warp_err = float(diff[valid_w].mean()) if valid_w.any() else 0.0
        stats_img = np.ones((h, w, 3), dtype=np.uint8) * 255
        stats_text = [
            f"Scene: {scene_id} | Pair: {pair_id}",
            "",
            "=== 0->1 Statistics ===",
            f"Rot mag: {mag_rot_01.mean():.2f} px",
            f"Trans mag: {flow_dict['flow_trans_mag_01'].mean():.2f} px",
            f"Full mag: {mag_full_01.mean():.2f} px",
            f"Valid ratio: {flow_dict['valid_01'].float().mean():.1%}",
            f"Score range: [{flow_dict['score_gt_01'].min():.3f}, "
            f"{flow_dict['score_gt_01'].max():.3f}]",
            "",
            "=== 1->0 Statistics ===",
            f"Trans mag: {flow_dict['flow_trans_mag_10'].mean():.2f} px",
            f"Valid ratio: {flow_dict['valid_10'].float().mean():.1%}",
            "",
            "=== Warp ===",
            f"|Full_warp - Img1| mean: {warp_err:.2f}",
            "",
            "=== Verification ===",
            "[] Rot flow uniform?",
            "[] Trans flow @ edges?",
            "[] Full = Rot + Trans?",
            "[] Bidir symmetric?",
        ]
        for i, text in enumerate(stats_text):
            y_pos = 20 + i * 22
            if y_pos < h - 10:
                cv2.putText(stats_img, text, (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        row6 = np.concatenate([
            score_gt_01_heat, score_gt_10_heat, stats_img
        ], axis=1)
        
        # === 纵向拼接所有行 (6 行) ===
        final = np.concatenate(
            [row1, row2, row3, row4, row5, row6], axis=0
        )
        
        # === 添加标签 ===
        labels = [
            ["Image 0", "Image 1", "Colorwheel"],
            ["Rot Flow 0→1", "Trans Flow 0→1", "Full Flow 0→1"],
            ["Rot Warped", "Full Warped", "|Full_warp - Img1|"],
            [
                "Rot Flow (Src→Dst)",
                "Trans Flow (Src→Dst)",
                "Full Flow (Src→Dst)"
            ],
            ["Rot Mag", "Trans Mag", "Full Mag"],
            ["Score GT 0→1", "Score GT 1→0", "Statistics"]
        ]
        row_heights = [h, h, h, 3 * h, h, h]
        y_cum = 0
        for row_idx, row_labels in enumerate(labels):
            if row_idx == 3:
                for i, label in enumerate(row_labels):
                    y_offset = y_cum + i * h + 25
                    cv2.putText(
                        final, label, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
                    )
            else:
                y_offset = y_cum + 25
                for col_idx, label in enumerate(row_labels):
                    x_offset = col_idx * w + 10
                    cv2.putText(
                        final, label, (x_offset, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
                    )
            y_cum += row_heights[row_idx]
        
        # === 保存 ===
        cv2.imwrite(
            save_path,
            cv2.cvtColor(final, cv2.COLOR_RGB2BGR)
        )
        print(f"[Flow Visualization] Saved to: {save_path}")