#!/usr/bin/env python3
"""
单张HE图像预测脚本

从单张HE PNG图像通过网格采样或细胞中心坐标生成marker预测，并使用高斯插值还原完整图像。

支持两种模式：
1. 网格采样模式：按固定stride在图像上生成网格采样点
2. 细胞中心坐标模式：从StarDist产生的CSV文件中读取细胞中心坐标

Usage:
    # 网格采样模式
    python predict_single_image.py --input_image /path/to/he.png --output_dir /path/to/output --target_markers CD3 CD8
    
    # 细胞中心坐标模式
    python predict_single_image.py --input_image /path/to/he.png --output_dir /path/to/output --target_markers CD3 CD8 --coordinates_file /path/to/cell_stats.csv
"""

import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import argparse
from typing import List, Tuple, Optional, Union
import cv2
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d
import pandas as pd

# 导入模型构建函数
from model import ProteinPredictor

# 配置常量
DEFAULT_BATCH_SIZE = 32
DEFAULT_PATCH_SIZE = 128
DEFAULT_STRIDE_SIZE = 48
DEFAULT_KERNEL_SIZE = 48

def extract_center_points(image_shape: Tuple[int, int], 
                         stride_size: int = DEFAULT_STRIDE_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """
    按照stride提取中心点坐标，类似dataframe_generator.py的方法。
    
    Args:
        image_shape: 图像尺寸 (height, width)
        stride_size: stride的步长（每次移动的距离）
        
    Returns:
        centers_ys: (Ny,) 行坐标
        centers_xs: (Nx,) 列坐标
    """
    H, W = image_shape
    centers_ys = np.arange(0, H, stride_size)
    centers_xs = np.arange(0, W, stride_size)
    centers_x = np.repeat(centers_xs, centers_ys.size)  # (Nx*Ny,) 每个 x 重复 Ny 次
    centers_y = np.tile(centers_ys, centers_xs.size)
    return centers_y, centers_x

def load_cell_coordinates_from_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    从StarDist产生的CSV文件中加载细胞中心坐标
    
    Args:
        csv_path: CSV文件路径，包含cell_id, centroid_x, centroid_y等列
        
    Returns:
        centers_x: (N,) 列坐标
        centers_y: (N,) 行坐标
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"坐标文件不存在: {csv_path}")
    
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 检查必要的列
    required_cols = ['centroid_x', 'centroid_y']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV文件缺少必要的列: {missing_cols}")
    
    # 提取坐标
    centers_x = df['centroid_x'].values.astype(np.int32)
    centers_y = df['centroid_y'].values.astype(np.int32)
    
    print(f"📊 从CSV文件加载了 {len(centers_x)} 个细胞中心坐标")
    print(f"📍 坐标范围: X[{centers_x.min()}-{centers_x.max()}], Y[{centers_y.min()}-{centers_y.max()}]")
    
    return centers_x, centers_y

def pad_patch(patch: np.ndarray, 
             original_size: Tuple[int, int], 
             x_center: int, 
             y_center: int, 
             patch_size: int = DEFAULT_PATCH_SIZE) -> np.ndarray:
    """
    对patch进行padding，确保尺寸为patch_size x patch_size。
    """
    original_height, original_width = original_size
    current_height, current_width = patch.shape[:2]
    
    if current_height == patch_size and current_width == patch_size:
        return patch
        
    # 计算padding
    half_patch = patch_size // 2
    x_start = x_center - half_patch
    y_start = y_center - half_patch
    x_end = x_center + half_patch
    y_end = y_center + half_patch
    
    # 计算各边的padding
    pad_left = max(0, -x_start)
    pad_right = max(0, x_end - original_width)
    pad_top = max(0, -y_start)
    pad_bottom = max(0, y_end - original_height)
    
    # 应用padding
    if patch.ndim == 3:
        pad_shape = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
    else:
        pad_shape = ((pad_top, pad_bottom), (pad_left, pad_right))
    
    # 使用0进行padding
    padded_patch = np.pad(patch, pad_shape, mode='constant', constant_values=0)
    
    # 确保patch尺寸正确
    padded_patch = padded_patch[:patch_size, :patch_size]
    
    return padded_patch

def box_blur(image_array, window_size=8):
    """
    应用box blur到图像数组。
    """
    kernel = np.ones((window_size, window_size)) / (window_size ** 2)
    blurred_array = convolve2d(image_array, kernel, mode='same')
    return blurred_array

def normalize_image(image, min_value, max_value):
    """
    将图像值归一化到0-255范围。
    """
    return ((image - min_value)*255./(max_value - min_value)).astype(np.uint8)

class HEImageDataset(Dataset):
    """HE图像数据集类，支持网格采样和坐标文件两种模式"""
    
    def __init__(self, image_path: str, transform: Optional[dict] = None, 
                 stride_size: int = DEFAULT_STRIDE_SIZE, patch_size: int = DEFAULT_PATCH_SIZE,
                 coordinates_file: Optional[str] = None):
        self.image_path = image_path
        self.transform = transform
        self.patch_size = patch_size
        self.ps = patch_size // 2
        self.stride_size = stride_size
        self.coordinates_file = coordinates_file
        
        # 加载HE图像
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
            
        # 使用cv2加载图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法加载图像: {image_path}")
        
        # 转换为RGB
        self.he_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = self.he_image.shape[:2]
        
        # 根据模式生成中心点
        if coordinates_file is not None:
            # 坐标文件模式：从CSV文件加载细胞中心坐标
            self.centers_x, self.centers_y = load_cell_coordinates_from_csv(coordinates_file)
            
            # 过滤超出图像边界的坐标
            valid_mask = ((self.centers_x >= 0) & (self.centers_x < width) & 
                         (self.centers_y >= 0) & (self.centers_y < height))
            self.centers_x = self.centers_x[valid_mask]
            self.centers_y = self.centers_y[valid_mask]
            
            print(f"📊 图像尺寸: {width} x {height}")
            print(f"🔢 细胞中心点: {len(self.centers_x)} 个")
            print(f"📏 Patch size: {patch_size}")
            print(f"📁 坐标文件: {coordinates_file}")
        else:
            # 网格采样模式：按stride生成网格中心点
            self.centers_y, self.centers_x = extract_center_points((height, width), stride_size)
            
            print(f"📊 图像尺寸: {width} x {height}")
            print(f"🔢 网格采样点: {len(self.centers_x)} 个")
            print(f"📏 Stride: {stride_size}, Patch size: {patch_size}")
    
    def __len__(self) -> int:
        return len(self.centers_x)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        """获取单个patch"""
        x, y = self.centers_x[idx], self.centers_y[idx]
        
        # 提取patch
        height, width = self.he_image.shape[:2]
        x_start = max(0, x - self.ps)
        x_end = min(width, x + self.ps)
        y_start = max(0, y - self.ps)
        y_end = min(height, y + self.ps)
        
        patch = self.he_image[y_start:y_end, x_start:x_end]
        
        # 调整patch大小
        if patch.shape[:2] != (self.patch_size, self.patch_size):
            patch = pad_patch(patch, (height, width), x, y, self.patch_size)
        
        # 应用变换
        if isinstance(self.transform, dict):
            patch_tensor = self.transform['all_channels'](patch)
            patch_final = self.transform['image_only'](patch_tensor)
        else:
            patch_final = self.transform(patch)
            
        return patch_final, x, y

def postprocess_predictions(predictions, apply_border_threshold=False, 
                          bg_percentile=90, max_percentile=99.9):
    """
    后处理模型预测，包括背景阈值、归一化和平滑。
    """
    processed = np.zeros_like(predictions, dtype=np.uint8)
    
    for i in range(predictions.shape[0]):
        channel = predictions[i]
        
        # 获取背景阈值
        if apply_border_threshold:
            # 使用边缘区域作为背景
            pad = 50
            border_mask = np.zeros_like(channel, dtype=bool)
            border_mask[:pad, :] = True
            border_mask[-pad:, :] = True
            border_mask[:, :pad] = True
            border_mask[:, -pad:] = True
            
            bg_values = channel[border_mask]
            if len(bg_values) > 0:
                bg_threshold = np.percentile(bg_values, bg_percentile)
            else:
                bg_threshold = 0
        else:
            # 使用整个图像
            bg_threshold = np.percentile(channel, bg_percentile)
            
        # 获取最大值
        vmax = np.percentile(channel, max_percentile)
        
        # 如果最大值小于背景阈值，重置背景
        if vmax <= bg_threshold:
            bg_threshold = 0
            
        # 裁剪值
        clipped = np.clip(channel, bg_threshold, vmax)
        
        # 归一化到0-255
        normalized = normalize_image(clipped, bg_threshold, vmax)
        
        # 应用box blur
        blurred = box_blur(normalized)
        
        processed[i] = blurred
        
    return processed

def process_he_image(model: nn.Module,
                    image_path: str,
                    output_dir: str,
                    device: torch.device,
                    target_markers: List[str],
                    stride_size: int = DEFAULT_STRIDE_SIZE,
                    patch_size: int = DEFAULT_PATCH_SIZE,
                    batch_size: int = DEFAULT_BATCH_SIZE,
                    apply_border_threshold: bool = False,
                    smooth_sigma: float = 1.0,
                    postprocess: bool = True,
                    coordinates_file: Optional[str] = None):
    """
    处理单张HE图像并生成marker预测。
    """
    
    # 设置变换
    transform = {
        'all_channels': transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(224, antialias=True),
        ]),
        'image_only': transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    }
    
    # 创建数据集
    dataset = HEImageDataset(image_path, transform=transform, 
                           stride_size=stride_size, patch_size=patch_size,
                           coordinates_file=coordinates_file)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=4)
    
    # 获取图像尺寸
    height, width = dataset.he_image.shape[:2]
    
    # 计算输出通道数
    num_channels = len(target_markers) * 3  # 每个marker有RGB三个通道
    
    # 初始化输出数组和权重数组
    raw_output = np.zeros((num_channels, height, width), dtype=np.float32)
    weight_map = np.zeros((height, width), dtype=np.float32)
    
    # 创建高斯权重核
    if coordinates_file is not None:
        # 坐标文件模式：使用较小的核，因为细胞中心点更密集
        kernel_size = patch_size // 2
    else:
        # 网格采样模式：使用较大的核
        kernel_size = stride_size * 2
    
    y, x = np.mgrid[0:kernel_size, 0:kernel_size]
    center = kernel_size // 2
    weight_kernel = np.exp(-((x - center)**2 + (y - center)**2) / (2 * (kernel_size/4)**2))
    
    print(f"🔮 开始预测 {len(dataset)} 个patch...")
    
    model.eval()
    with torch.no_grad():
        for patches, X, Y in tqdm(dataloader, desc="预测进度"):
            patches = patches.to(device)
            predictions = model(patches).cpu().numpy()
            
            # 使用加权混合填充预测
            for pred, x, y in zip(predictions, X, Y):
                # 定义patch区域
                half_size = kernel_size // 2
                t = np.clip(y - half_size, 0, height)
                b = np.clip(y + half_size, 0, height)
                l = np.clip(x - half_size, 0, width)
                r = np.clip(x + half_size, 0, width)
                
                # 获取权重核的对应部分
                kernel_h, kernel_w = b-t, r-l
                weight = weight_kernel[:kernel_h, :kernel_w]
                
                # 添加加权预测值
                for c in range(num_channels):
                    raw_output[c, t:b, l:r] += pred[c] * weight
                
                # 添加权重到权重图
                weight_map[t:b, l:r] += weight
    
    # 按权重归一化
    weight_map = np.maximum(weight_map, 1e-8)
    for c in range(num_channels):
        raw_output[c] /= weight_map
    
    # 后处理
    if postprocess:
        processed_output = postprocess_predictions(raw_output, apply_border_threshold)
        
        # 应用高斯平滑
        if smooth_sigma > 0:
            processed_output = gaussian_filter(processed_output, sigma=smooth_sigma)
    else:
        # 不进行后处理，直接使用原始值（按照原始ROSIE的做法）
        processed_output = raw_output
    
    # 保存每个marker的预测结果
    os.makedirs(output_dir, exist_ok=True)
    
    for i, marker in enumerate(target_markers):
        start_idx = i * 3
        end_idx = start_idx + 3
        
        # 提取RGB通道
        marker_prediction = processed_output[start_idx:end_idx]  # (3, H, W)
        
        if postprocess:
            # 后处理模式：保存为PNG
            marker_image = np.transpose(marker_prediction, (1, 2, 0))  # (H, W, 3)
            output_path = os.path.join(output_dir, f"{marker}_prediction.png")
            cv2.imwrite(output_path, cv2.cvtColor(marker_image, cv2.COLOR_RGB2BGR))
        else:
            # 原始模式：直接使用原值保存为PNG
            # 将float32直接转换为uint8（截断到0-255范围）
            marker_image = np.clip(marker_prediction, 0, 255).astype(np.uint8)
            marker_image = np.transpose(marker_image, (1, 2, 0))  # (H, W, 3)
            output_path = os.path.join(output_dir, f"{marker}_prediction.png")
            cv2.imwrite(output_path, cv2.cvtColor(marker_image, cv2.COLOR_RGB2BGR))
        
        print(f"✅ {marker} 预测已保存到: {output_path}")
    
    # 保存原始输出（可选）
    raw_output_path = os.path.join(output_dir, "raw_predictions.npy")
    np.save(raw_output_path, raw_output)
    print(f"💾 原始预测数据已保存到: {raw_output_path}")

def main():
    parser = argparse.ArgumentParser(description='从单张HE图像预测marker表达')
    parser.add_argument('--input_image', type=str, required=True, help='输入HE图像路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出目录')
    parser.add_argument('--target_markers', nargs='+', required=True, help='目标marker列表，例如: CD3 CD8')
    parser.add_argument('--model_path', type=str, 
                       default='/home/zheng/zheng/rosie_reproduce/roise/runs/best_model.pth',
                       help='模型权重路径')
    parser.add_argument('--stride_size', type=int, default=DEFAULT_STRIDE_SIZE, 
                       help='网格采样步长')
    parser.add_argument('--patch_size', type=int, default=DEFAULT_PATCH_SIZE, 
                       help='patch大小')
    parser.add_argument('--batch_size', type=int, default=DEFAULT_BATCH_SIZE, 
                       help='批次大小')
    parser.add_argument('--apply_border_threshold', action='store_true', default=False,
                       help='是否使用边缘区域进行背景阈值处理')
    parser.add_argument('--smooth_sigma', type=float, default=1.0,
                       help='高斯平滑的sigma值')
    parser.add_argument('--postprocess', action='store_true', default=False,
                       help='是否进行后处理（默认不进行，按照原始ROSIE的做法）')
    parser.add_argument('--coordinates_file', type=str, default=None,
                       help='细胞中心坐标CSV文件路径（由process_he_image.py产生）')
    
    args = parser.parse_args()
    
    print("🚀 开始HE图像预测")
    print(f"📁 输入图像: {args.input_image}")
    print(f"📁 输出目录: {args.output_dir}")
    print(f"🎯 目标marker: {args.target_markers}")
    print(f"🤖 模型路径: {args.model_path}")
    if args.coordinates_file:
        print(f"📍 坐标文件: {args.coordinates_file}")
        print("🔬 使用细胞中心坐标模式")
    else:
        print("🔢 使用网格采样模式")
    print()
    
    # 检查文件
    if not os.path.exists(args.input_image):
        print(f"❌ 输入图像不存在: {args.input_image}")
        return
    
    if not os.path.exists(args.model_path):
        print(f"❌ 模型文件不存在: {args.model_path}")
        return
    
    if args.coordinates_file and not os.path.exists(args.coordinates_file):
        print(f"❌ 坐标文件不存在: {args.coordinates_file}")
        return
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    # 构建模型
    num_outputs = len(args.target_markers) * 3  # 每个marker有RGB三个通道
    model = ProteinPredictor.build_model(num_outputs)
    
    # 加载权重
    checkpoint = torch.load(args.model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    
    print(f"✅ 模型加载完成，输出维度: {num_outputs}")
    print()
    
    # 处理图像
    process_he_image(
        model=model,
        image_path=args.input_image,
        output_dir=args.output_dir,
        device=device,
        target_markers=args.target_markers,
        stride_size=args.stride_size,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        apply_border_threshold=args.apply_border_threshold,
        smooth_sigma=args.smooth_sigma,
        postprocess=args.postprocess,
        coordinates_file=args.coordinates_file
    )
    
    print(f"\n🎉 预测完成！结果保存在: {args.output_dir}")

if __name__ == "__main__":
    main()
