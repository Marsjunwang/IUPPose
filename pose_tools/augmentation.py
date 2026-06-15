"""
室内场景 Pose 估计专用数据增强

针对 ScanNet 等室内数据集设计的数据增强策略，
解决训练集过拟合、测试集泛化能力不足的问题。

支持的增强方法：
- 光度增强：亮度、对比度、饱和度、色调
- 几何增强：遮挡模拟
- 噪声增强：高斯噪声、运动模糊
"""

import torch
import torch.nn.functional as F
import random
import numpy as np
from typing import Optional, Tuple


class IndoorPoseAugmentation:
    """
    室内场景 Pose 估计数据增强
    
    特点：
    - 只增强图像，不改变几何（pose、depth、intrinsics）
    - 对两帧图像应用一致或独立的增强
    - 可配置的增强强度
    
    Args:
        brightness: 亮度抖动范围 [1-b, 1+b]
        contrast: 对比度抖动范围 [1-c, 1+c]
        saturation: 饱和度抖动范围 [1-s, 1+s]
        hue: 色调抖动范围 [-h, h]
        random_erasing_prob: 随机遮挡概率
        random_erasing_scale: 遮挡区域大小范围 (min, max)
        gaussian_noise_std: 高斯噪声标准差
        motion_blur_prob: 运动模糊概率
        motion_blur_kernel_size: 运动模糊核大小
        independent_aug: 是否对两帧独立增强
            False: 室内场景（ScanNet等），同场景连拍光照一致
            True: 室外场景（MegaDepth等），不同光照条件
    """
    
    def __init__(
        self,
        brightness: float = 0.3,
        contrast: float = 0.3,
        saturation: float = 0.2,
        hue: float = 0.1,
        random_erasing_prob: float = 0.2,
        random_erasing_scale: Tuple[float, float] = (0.02, 0.1),
        gaussian_noise_std: float = 0.02,
        motion_blur_prob: float = 0.1,
        motion_blur_kernel_size: int = 7,
        independent_aug: bool = False,
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.random_erasing_prob = random_erasing_prob
        self.random_erasing_scale = random_erasing_scale
        self.gaussian_noise_std = gaussian_noise_std
        self.motion_blur_prob = motion_blur_prob
        self.motion_blur_kernel_size = motion_blur_kernel_size
        self.independent_aug = independent_aug
    
    def __call__(
        self, 
        image0: torch.Tensor, 
        image1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对图像对应用数据增强
        
        Args:
            image0: [C, H, W], 范围 [0, 1]
            image1: [C, H, W], 范围 [0, 1]
        
        Returns:
            augmented_image0, augmented_image1
        """
        if self.independent_aug:
            # 独立增强: 适用于不同光照条件的图像对（如室外场景）
            # 注意: ScanNet等室内数据集不应使用，会破坏光度一致性
            image0 = self._augment_single(image0)
            image1 = self._augment_single(image1)
        else:
            # 共享光度参数: 适用于同场景连拍（如室内ScanNet）
            # 保持相对光度一致性，仅几何增强（遮挡/模糊）独立应用
            params = self._sample_params()
            image0 = self._augment_single(image0, params)
            image1 = self._augment_single(image1, params)
        
        return image0, image1
    
    def _sample_params(self):
        """采样增强参数"""
        return {
            'brightness_factor': random.uniform(
                1 - self.brightness, 1 + self.brightness
            ),
            'contrast_factor': random.uniform(
                1 - self.contrast, 1 + self.contrast
            ),
            'saturation_factor': random.uniform(
                1 - self.saturation, 1 + self.saturation
            ),
            'hue_factor': random.uniform(-self.hue, self.hue),
            'do_erasing': random.random() < self.random_erasing_prob,
            'do_motion_blur': random.random() < self.motion_blur_prob,
        }
    
    def _augment_single(
        self, 
        image: torch.Tensor, 
        params: Optional[dict] = None
    ) -> torch.Tensor:
        """对单张图像应用增强"""
        if params is None:
            params = self._sample_params()
        
        # 1. 光度增强（Color Jitter）
        image = self._color_jitter(
            image,
            params['brightness_factor'],
            params['contrast_factor'],
            params['saturation_factor'],
            params['hue_factor']
        )
        
        # 2. 高斯噪声
        if self.gaussian_noise_std > 0:
            noise = torch.randn_like(image) * self.gaussian_noise_std
            image = image + noise
        
        # 3. 运动模糊
        if params['do_motion_blur']:
            image = self._motion_blur(image, self.motion_blur_kernel_size)
        
        # 4. 随机遮挡
        if params['do_erasing']:
            image = self._random_erasing(image, self.random_erasing_scale)
        
        # 限制到 [0, 1]
        image = torch.clamp(image, 0.0, 1.0)
        
        return image
    
    def _color_jitter(
        self,
        image: torch.Tensor,
        brightness_factor: float,
        contrast_factor: float,
        saturation_factor: float,
        hue_factor: float
    ) -> torch.Tensor:
        """
        颜色抖动
        
        Args:
            image: [C, H, W] or [1, C, H, W]
            
        Returns:
            jittered image
        """
        # 确保是 [C, H, W]
        squeeze = False
        if image.dim() == 4:
            image = image.squeeze(0)
            squeeze = True
        
        # 亮度
        image = image * brightness_factor
        
        # 对比度（相对于灰度均值）
        if image.size(0) == 3:  # RGB
            gray = 0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]
            mean = gray.mean()
        else:  # 灰度图
            mean = image.mean()
        image = (image - mean) * contrast_factor + mean
        
        # 饱和度（仅RGB）
        if image.size(0) == 3:
            gray = 0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]
            gray = gray.unsqueeze(0).expand_as(image)
            image = gray + (image - gray) * saturation_factor
        
        # 色调（仅RGB，简化版）
        if image.size(0) == 3 and abs(hue_factor) > 1e-6:
            # 简单的色调偏移（在HSV空间会更准确，但这里用简化版）
            image = torch.roll(image, int(hue_factor * 10), dims=0)
        
        if squeeze:
            image = image.unsqueeze(0)
        
        return image
    
    def _random_erasing(
        self,
        image: torch.Tensor,
        scale: Tuple[float, float]
    ) -> torch.Tensor:
        """
        随机遮挡（模拟遮挡和缺失）
        
        参考: Random Erasing Data Augmentation (arxiv:1708.04896)
        """
        C, H, W = image.shape[-3:]
        
        # 遮挡区域大小
        area = H * W
        target_area = random.uniform(scale[0], scale[1]) * area
        aspect_ratio = random.uniform(0.3, 3.0)
        
        h = int(round((target_area * aspect_ratio) ** 0.5))
        w = int(round((target_area / aspect_ratio) ** 0.5))
        
        if w < W and h < H:
            x = random.randint(0, W - w)
            y = random.randint(0, H - h)
            
            # 用随机值或均值填充
            if random.random() < 0.5:
                # 随机灰度
                erase_value = random.uniform(0, 1)
            else:
                # 图像均值
                erase_value = image.mean()
            
            image = image.clone()
            image[..., y:y+h, x:x+w] = erase_value
        
        return image
    
    def _motion_blur(
        self,
        image: torch.Tensor,
        kernel_size: int
    ) -> torch.Tensor:
        """
        运动模糊（模拟相机运动）
        
        Args:
            image: [C, H, W]
            kernel_size: 模糊核大小（奇数）
        """
        if kernel_size < 3:
            return image
        
        # 确保是奇数
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        
        # 随机方向的运动模糊
        angle = random.uniform(0, 180)
        
        # 创建运动模糊核
        kernel = torch.zeros((kernel_size, kernel_size))
        center = kernel_size // 2
        
        # 沿着指定角度创建线性核
        angle_rad = angle * np.pi / 180
        for i in range(kernel_size):
            offset = i - center
            x = int(center + offset * np.cos(angle_rad))
            y = int(center + offset * np.sin(angle_rad))
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0
        
        kernel = kernel / kernel.sum()
        kernel = kernel.to(image.device).to(image.dtype)
        
        # 应用卷积（每个通道独立）
        C = image.size(0)
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.expand(C, 1, -1, -1)
        
        # 添加batch维度
        image_4d = image.unsqueeze(0)
        
        # 应用卷积
        padding = kernel_size // 2
        blurred = F.conv2d(
            image_4d, 
            kernel, 
            padding=padding, 
            groups=C
        )
        
        return blurred.squeeze(0)


class LightweightPoseAugmentation:
    """
    轻量级数据增强（更快，适合快速实验）
    
    只包含最重要的增强：
    - 亮度/对比度调整
    - 随机遮挡
    """
    
    def __init__(
        self,
        brightness: float = 0.3,
        contrast: float = 0.3,
        random_erasing_prob: float = 0.2,
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.random_erasing_prob = random_erasing_prob
    
    def __call__(
        self, 
        image0: torch.Tensor, 
        image1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对图像对应用增强"""
        image0 = self._augment(image0)
        image1 = self._augment(image1)
        return image0, image1
    
    def _augment(self, image: torch.Tensor) -> torch.Tensor:
        """增强单张图像"""
        # 亮度
        brightness_factor = random.uniform(
            1 - self.brightness, 1 + self.brightness
        )
        image = image * brightness_factor
        
        # 对比度
        contrast_factor = random.uniform(
            1 - self.contrast, 1 + self.contrast
        )
        mean = image.mean()
        image = (image - mean) * contrast_factor + mean
        
        # 随机遮挡
        if random.random() < self.random_erasing_prob:
            C, H, W = image.shape
            area = H * W
            target_area = random.uniform(0.02, 0.1) * area
            
            h = int((target_area ** 0.5))
            w = int((target_area ** 0.5))
            
            if w < W and h < H:
                x = random.randint(0, W - w)
                y = random.randint(0, H - h)
                image = image.clone()
                image[..., y:y+h, x:x+w] = random.uniform(0, 1)
        
        return torch.clamp(image, 0.0, 1.0)


def create_augmentation(mode: str = 'full', **kwargs):
    """
    创建数据增强实例
    
    Args:
        mode: 'full' (完整增强) or 'light' (轻量级)
        **kwargs: 传递给增强类的参数
    
    Returns:
        augmentation function
    
    Examples:
        # 完整增强
        aug = create_augmentation('full', brightness=0.3)
        
        # 轻量级增强
        aug = create_augmentation('light')
        
        # 使用
        img0_aug, img1_aug = aug(img0, img1)
    """
    if mode == 'full':
        return IndoorPoseAugmentation(**kwargs)
    elif mode == 'light':
        return LightweightPoseAugmentation(**kwargs)
    else:
        raise ValueError(f"Unknown mode: {mode}")


# 预设配置
PRESET_CONFIGS = {
    'default': {
        'brightness': 0.15,
        'contrast': 0.15,
        'saturation': 0.1,
        'hue': 0.05,
        'random_erasing_prob': 0.15,
        'gaussian_noise_std': 0.01,
        'motion_blur_prob': 0.05,
    },
    'strong': {
        'brightness': 0.5,
        'contrast': 0.5,
        'saturation': 0.3,
        'hue': 0.15,
        'random_erasing_prob': 0.3,
        'gaussian_noise_std': 0.03,
        'motion_blur_prob': 0.2,
    },
    'light': {
        'brightness': 0.2,
        'contrast': 0.2,
        'saturation': 0.1,
        'hue': 0.05,
        'random_erasing_prob': 0.1,
        'gaussian_noise_std': 0.01,
        'motion_blur_prob': 0.05,
    },
}


def create_preset_augmentation(preset: str = 'default', mode: str = 'full'):
    """
    使用预设配置创建增强
    
    Args:
        preset: 'default', 'strong', or 'light'
        mode: 'full' or 'light'
    
    Returns:
        augmentation function
    """
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset: {preset}")
    
    config = PRESET_CONFIGS[preset]
    return create_augmentation(mode, **config)


if __name__ == "__main__":
    from pathlib import Path
    from PIL import Image, ImageDraw, ImageFont
    import torchvision.transforms as T
    from torchvision.utils import make_grid, save_image
    
    print("=" * 60)
    print("Data Augmentation Visualization Demo")
    print("=" * 60)
    
    # 图像路径
    image_path = Path(__file__).parent.parent / "pred1.png"
    save_path = Path(__file__).parent.parent / "augmentation_demo.png"
    
    if not image_path.exists():
        print(f"Error: Image not found at {image_path}")
        print("Please ensure pred1.png exists in the project root directory")
        exit(1)
    
    # 加载图像
    print(f"\nLoading image from: {image_path}")
    img = Image.open(image_path).convert('RGB')
    to_tensor = T.ToTensor()
    img_tensor = to_tensor(img)  # [3, H, W], [0, 1]
    print(f"Image shape: {img_tensor.shape}")
    
    # 创建增强实例
    aug = IndoorPoseAugmentation(
        brightness=0.4,
        contrast=0.4,
        saturation=0.3,
        hue=0.1,
        random_erasing_prob=1.0,
        random_erasing_scale=(0.05, 0.15),
        gaussian_noise_std=0.03,
        motion_blur_prob=1.0,
        motion_blur_kernel_size=9,
        independent_aug=False,
    )
    
    # 生成各种增强效果
    samples = []
    labels = []
    
    print("\nGenerating augmentation samples...")
    
    # 1. 原图
    samples.append(img_tensor)
    labels.append("Original")
    print("  [1/9] Original")
    
    # 2. 亮度调整（变亮）
    img_bright = aug._color_jitter(
        img_tensor.clone(), 
        brightness_factor=1.5, 
        contrast_factor=1.0,
        saturation_factor=1.0, 
        hue_factor=0.0
    )
    samples.append(torch.clamp(img_bright, 0.0, 1.0))
    labels.append("Brightness (+50%)")
    print("  [2/9] Brightness adjustment")
    
    # 3. 对比度调整（增强）
    img_contrast = aug._color_jitter(
        img_tensor.clone(),
        brightness_factor=1.0,
        contrast_factor=1.6,
        saturation_factor=1.0,
        hue_factor=0.0
    )
    samples.append(torch.clamp(img_contrast, 0.0, 1.0))
    labels.append("Contrast (+60%)")
    print("  [3/9] Contrast adjustment")
    
    # 4. 饱和度调整（增强）
    img_sat = aug._color_jitter(
        img_tensor.clone(),
        brightness_factor=1.0,
        contrast_factor=1.0,
        saturation_factor=1.5,
        hue_factor=0.0
    )
    samples.append(torch.clamp(img_sat, 0.0, 1.0))
    labels.append("Saturation (+50%)")
    print("  [4/9] Saturation adjustment")
    
    # 5. 色调偏移
    img_hue = aug._color_jitter(
        img_tensor.clone(),
        brightness_factor=1.0,
        contrast_factor=1.0,
        saturation_factor=1.0,
        hue_factor=0.15
    )
    samples.append(torch.clamp(img_hue, 0.0, 1.0))
    labels.append("Hue Shift")
    print("  [5/9] Hue shift")
    
    # 6. 随机遮挡
    img_erase = aug._random_erasing(
        img_tensor.clone(),
        scale=(0.05, 0.15)
    )
    samples.append(torch.clamp(img_erase, 0.0, 1.0))
    labels.append("Random Erasing")
    print("  [6/9] Random erasing")
    
    # 7. 高斯噪声
    img_noise = img_tensor.clone()
    noise = torch.randn_like(img_noise) * 0.03
    img_noise = img_noise + noise
    samples.append(torch.clamp(img_noise, 0.0, 1.0))
    labels.append("Gaussian Noise")
    print("  [7/9] Gaussian noise")
    
    # 8. 运动模糊
    img_blur = aug._motion_blur(
        img_tensor.clone(),
        kernel_size=9
    )
    samples.append(torch.clamp(img_blur, 0.0, 1.0))
    labels.append("Motion Blur")
    print("  [8/9] Motion blur")
    
    # 9. 组合增强
    img_combined, _ = aug(img_tensor.clone(), img_tensor.clone())
    samples.append(torch.clamp(img_combined, 0.0, 1.0))
    labels.append("Combined Aug")
    print("  [9/9] Combined augmentation")
    
    # 创建网格
    print("\nCreating visualization grid...")
    grid = make_grid(samples, nrow=3, padding=20, pad_value=1.0)
    
    # 转换为 PIL 图像以添加标签
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    grid_np = (grid_np * 255).astype(np.uint8)
    grid_img = Image.fromarray(grid_np)
    
    # 添加标签
    draw = ImageDraw.Draw(grid_img)
    
    # 计算每个子图的位置
    h, w = img_tensor.shape[1:]
    padding = 20
    
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24
        )
    except:
        font = ImageFont.load_default()
    
    for idx, label in enumerate(labels):
        row = idx // 3
        col = idx % 3
        x = col * (w + padding) + padding // 2
        y = row * (h + padding) + padding // 2 - 30
        
        # 添加黑色背景的白色文字
        bbox = draw.textbbox((x, y), label, font=font)
        draw.rectangle(
            [(bbox[0]-5, bbox[1]-2), (bbox[2]+5, bbox[3]+2)],
            fill='black'
        )
        draw.text((x, y), label, fill='white', font=font)
    
    # 保存结果
    grid_img.save(save_path, quality=95)
    print(f"\n✓ Augmentation demo saved to: {save_path}")
    print(f"  Grid layout: 3x3")
    print(f"  Total samples: {len(samples)}")
    print(f"  Output size: {grid_img.size}")
    print("\n" + "=" * 60)

