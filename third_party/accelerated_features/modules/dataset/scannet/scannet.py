from os import path as osp
from typing import Dict
from unicodedata import name

import numpy as np
import torch
import torch.utils as utils
from numpy.linalg import inv
from .utils import (
    read_scannet_gray,
    read_scannet_color,
    read_scannet_depth,
    read_scannet_pose,
    read_scannet_intrinsic
)
from PIL import Image
import cv2
from torchvision import transforms


class ScanNetDataset(utils.data.Dataset):
    def __init__(self,
                 root_dir,
                 npz_path,
                 intrinsic_path,
                 mode='train',
                 min_overlap_score=0.4,
                 augment_fn=None,
                 pose_dir=None,
                 img_resize=None,
                 idx_diff_thresh=15,
                 vit_target_resolution=None,
                 enable_vit_preprocess=True,
                 **kwargs):
        """Manage one scene of ScanNet Dataset.
        Args:
            root_dir (str): ScanNet root directory.
            npz_path (str): {scene_id}.npz path.
            intrinsic_path (str): path to depth-camera intrinsic file.
            mode (str): options are ['train', 'val', 'test'].
            augment_fn (callable, optional): augments images.
            pose_dir (str): ScanNet root directory for poses.
            img_resize (tuple): ResNet image size (W, H). Default (640, 480).
            idx_diff_thresh (int): 最小帧间隔
            vit_target_resolution (tuple): ViT 目标分辨率 (W, H)
            enable_vit_preprocess (bool): 是否启用 ViT 预处理
        """
        super().__init__()
        self.root_dir = root_dir
        self.pose_dir = pose_dir if pose_dir is not None else root_dir
        self.mode = mode

        # prepare data_names, intrinsics and extrinsics(T)
        with np.load(npz_path) as data:
            self.data_names = data['name']
            if 'score' in data.keys() and mode not in ['val' or 'test']:
                kept_mask = data['score'] > min_overlap_score
                self.data_names = self.data_names[kept_mask]
                idx_keep = np.abs(
                    self.data_names[:, 2].astype(np.int32) - 
                    self.data_names[:, 3].astype(np.int32)
                ) >= idx_diff_thresh
                self.data_names = self.data_names[idx_keep]
                
        self.intrinsics = dict(np.load(intrinsic_path))

        # for training LoFTR
        self.augment_fn = augment_fn if mode == 'train' else None
        
        # ResNet image resize: (W, H)
        self.img_resize = img_resize if img_resize else (640, 480)
        
        # ViT 预处理配置（简化版：直接 resize）
        self.enable_vit_preprocess = enable_vit_preprocess
        self.vit_target_resolution = (
            vit_target_resolution 
            if vit_target_resolution 
            else (400, 304)
        )

    def __len__(self):
        return len(self.data_names)

    def _read_abs_pose(self, scene_name, name):
        pth = osp.join(self.pose_dir,
                       scene_name,
                       'pose', f'{name}.txt')
        return read_scannet_pose(pth)

    def _compute_rel_pose(self, scene_name, name0, name1):
        pose0 = self._read_abs_pose(scene_name, name0)
        pose1 = self._read_abs_pose(scene_name, name1)
        
        return np.matmul(pose1, inv(pose0))  # (4, 4)

    @staticmethod
    def _compute_scale(original_size, target_size):
        """
        计算 resize 的 scale，格式与 MegaDepth 一致
        
        Args:
            original_size: (H, W) 原始尺寸
            target_size: (W, H) 目标尺寸 (注意顺序)
        
        Returns:
            scale: [scale_w, scale_h] = [w_orig/w_new, h_orig/h_new]
        """
        h_orig, w_orig = original_size
        w_new, h_new = target_size
        scale_w = float(w_orig) / float(w_new)
        scale_h = float(h_orig) / float(h_new)
        return torch.tensor([scale_w, scale_h], dtype=torch.float32)

    @staticmethod
    def _adjust_intrinsics_with_scale_single(K, scale):
        """
        根据 resize 的 scale 调整单帧内参
        
        Args:
            K: (3, 3) 原始内参矩阵
            scale: [w/w_new, h/h_new] resize 的缩放比例
        
        Returns:
            K_adjusted: (3, 3) 调整后的内参矩阵
        
        公式:
            fx' = fx / scale_x = fx * (w_new / w)
            fy' = fy / scale_y = fy * (h_new / h)
            cx' = cx / scale_x = cx * (w_new / w)
            cy' = cy / scale_y = cy * (h_new / h)
        """
        assert K.shape == (3, 3)
        assert scale.numel() == 2
        
        Kn = K.clone()
        sx = 1.0 / scale[0]  # w_new / w
        sy = 1.0 / scale[1]  # h_new / h
        
        Kn[0, 0] = Kn[0, 0] * sx  # fx
        Kn[1, 1] = Kn[1, 1] * sy  # fy
        Kn[0, 2] = Kn[0, 2] * sx  # cx
        Kn[1, 2] = Kn[1, 2] * sy  # cy
        
        return Kn
    
    @staticmethod
    def _normalize_intrinsics(K, img_shape):
        """将像素内参归一化到 [0,1] 坐标系"""
        h, w = int(img_shape[0]), int(img_shape[1])
        Kn = K.clone()
        Kn[0] = Kn[0] / float(w)
        Kn[1] = Kn[1] / float(h)
        return Kn
    
    def _preprocess_vit_image(self, img_path, intrinsics):
        """
        为 ViT 预处理单张图像（简化版：直接 resize）
        
        步骤：
        1. 加载图像
        2. 直接 resize 到目标尺寸
        3. 调整内参矩阵（按比例缩放）
        4. 归一化到 [-1, 1]
        
        Args:
            img_path: 图像路径
            intrinsics: (3, 3) numpy 相机内参矩阵
        
        Returns:
            img: (3, H, W) torch.Tensor, 值域 [-1, 1]
            intrinsics_vit: (3, 3) numpy 调整后的内参矩阵
            true_shape: (2,) numpy [H, W]
        """
        # 1. 加载图像
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"无法加载图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 记录原始尺寸
        h_orig, w_orig = image.shape[:2]
        
        # 2. 直接 resize 到目标尺寸
        w_target, h_target = self.vit_target_resolution
        image_resized = cv2.resize(image, (w_target, h_target))
        
        # 3. 调整内参矩阵（按比例缩放）
        scale_w = w_target / 640
        scale_h = h_target / 480
        intrinsics_vit = intrinsics.copy()
        intrinsics_vit[0, 0] *= scale_w  # fx
        intrinsics_vit[1, 1] *= scale_h  # fy
        intrinsics_vit[0, 2] *= scale_w  # cx
        intrinsics_vit[1, 2] *= scale_h  # cy
        
        # 4. 转为 PIL 并归一化到 [-1, 1]
        image_pil = Image.fromarray(image_resized)
        img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        img = img_transform(image_pil)
        
        # 5. 记录真实尺寸
        true_shape = np.array([h_target, w_target], dtype=np.int32)
        
        return img, intrinsics_vit, true_shape

    def __getitem__(self, idx):
        data_name = self.data_names[idx]
        scene_name, scene_sub_name, stem_name_0, stem_name_1 = data_name
        scene_name = f'scene{scene_name:04d}_{scene_sub_name:02d}'

        # read the grayscale image which will be resized to (1, 480, 640)
        img_name0 = osp.join(
            self.root_dir, scene_name, 'color', f'{stem_name_0}.jpg'
        )
        img_name1 = osp.join(
            self.root_dir, scene_name, 'color', f'{stem_name_1}.jpg'
        )
        
        # 读取原始图像尺寸用于计算 scale
        try:
            with Image.open(img_name0) as img:
                w0_orig, h0_orig = img.size
        except Exception:
            # 如果读取失败，使用 ScanNet 默认尺寸
            w0_orig, h0_orig = 1296, 968
        
        try:
            with Image.open(img_name1) as img:
                w1_orig, h1_orig = img.size
        except Exception:
            w1_orig, h1_orig = 1296, 968
        
        # 读取图像
        image0 = read_scannet_color(
            img_name0, resize=self.img_resize, augment_fn=None
        )
        image1 = read_scannet_color(
            img_name1, resize=self.img_resize, augment_fn=None
        )
        
        # 应用数据增强（仅训练模式）
        if self.augment_fn is not None and self.mode == 'train':
            image0, image1 = self.augment_fn(image0, image1)

        # read the depthmap which is stored as (480, 640)
        # resize to match image size using INTER_LINEAR
        if self.mode in ['train', 'val']:
            depth0 = read_scannet_depth(
                osp.join(
                    self.root_dir, scene_name, 'depth',
                    f'{stem_name_0}.png'
                ),
                resize=self.img_resize
            )
            depth1 = read_scannet_depth(
                osp.join(
                    self.root_dir, scene_name, 'depth',
                    f'{stem_name_1}.png'
                ),
                resize=self.img_resize
            )
        else:
            depth0 = depth1 = torch.tensor([])

        # read the intrinsic of depthmap (original size)
        K_0 = torch.tensor(
            self.intrinsics[scene_name].copy(), dtype=torch.float
        ).reshape(3, 3)
        K_1 = K_0.clone()

        # read and compute relative poses
        T_0to1 = torch.tensor(
            self._compute_rel_pose(scene_name, stem_name_0, stem_name_1),
            dtype=torch.float32
        )
        T_1to0 = T_0to1.inverse()
        
        # 获取实际图像尺寸，用于计算 scale
        H0, W0 = int(image0.shape[-2]), int(image0.shape[-1])
        H1, W1 = int(image1.shape[-2]), int(image1.shape[-1])
        
        # 计算 scale (使用实际原始尺寸和可配置的目标尺寸)
        # ScanNet 原始内参对应 640x480 (WxH)
        # _compute_scale 期望: original_size=(H, W), target_size=(W, H)
        # 原始: H=480, W=640; 目标: self.img_resize=(W_new, H_new)
        scale0 = self._compute_scale((480, 640), self.img_resize)
        scale1 = self._compute_scale((480, 640), self.img_resize)

        # 根据 resize 调整内参矩阵
        K0_resized = self._adjust_intrinsics_with_scale_single(K_0, scale0)
        K1_resized = self._adjust_intrinsics_with_scale_single(K_1, scale1)
        
        # 归一化内参（可选，与 MegaDepth 保持一致）
        K0_norm = self._normalize_intrinsics(K0_resized, (H0, W0))
        K1_norm = self._normalize_intrinsics(K1_resized, (H1, W1))

        data = {
            'image0': image0,   # (1, h, w) or (3, h, w)
            'depth0': depth0,   # (h, w)
            'image1': image1,
            'depth1': depth1,
            'T_0to1': T_0to1,   # (4, 4)
            'T_1to0': T_1to0,
            'K0': K_0,  # (3, 3) 原始内参
            'K1': K_1,
            'K0_resized': K0_resized,  # (3, 3) resize 后的内参
            'K1_resized': K1_resized,
            'K0_norm': K0_norm,  # 归一化内参
            'K1_norm': K1_norm,
            'scale0': scale0,  # [scale_w, scale_h]
            'scale1': scale1,
            'dataset_name': 'ScanNet',
            'scene_id': scene_name,
            'pair_id': idx,
            'pair_names': (
                osp.join(scene_name, 'color', f'{stem_name_0}.jpg'),
                osp.join(scene_name, 'color', f'{stem_name_1}.jpg')
            )
        }
        
        # ViT 预处理（可选）
        if self.enable_vit_preprocess:
            # 使用原始内参矩阵进行 ViT 预处理
            K_0_np = K_0.numpy()
            K_1_np = K_1.numpy()
            
            img0_vit, K0_vit, shape0_vit = self._preprocess_vit_image(
                img_name0, K_0_np
            )
            img1_vit, K1_vit, shape1_vit = self._preprocess_vit_image(
                img_name1, K_1_np
            )
            
            # 添加 ViT 数据到字典
            data.update({
                'image0_vit': img0_vit,  # (3, H, W), [-1, 1]
                'image1_vit': img1_vit,
                'K0_vit': torch.from_numpy(K0_vit).float(),  # (3, 3)
                'K1_vit': torch.from_numpy(K1_vit).float(),
                'true_shape0_vit': torch.from_numpy(shape0_vit),  # (2,)
                'true_shape1_vit': torch.from_numpy(shape1_vit),
            })

        return data