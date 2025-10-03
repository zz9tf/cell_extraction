#!/usr/bin/env python3
"""
计算模型在测试集上的MSE loss
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 导入你的数据集类和模型构建函数
from patch_dataset import PatchImageDataset, get_default_transforms, collate_fn
from model import ProteinPredictor

def main():
    parser = argparse.ArgumentParser(description="计算模型在测试集上的MSE loss")
    parser.add_argument("--model-path", required=True, help="训练好的模型权重文件路径")
    parser.add_argument("--data-file", required=True, help="数据parquet文件路径")
    parser.add_argument("--target-biomarkers", nargs='+', default=None, help="目标marker列表")
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    parser.add_argument("--patch-size", type=int, default=128, help="patch大小")
    
    args = parser.parse_args()
    
    print("🚀 开始测试集评估")
    print(f"📁 模型路径: {args.model_path}")
    print(f"📊 数据文件: {args.data_file}")
    print(f"🎯 目标marker: {args.target_biomarkers}")
    print()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    # 创建数据集
    _, transform_eval = get_default_transforms()
    
    dataset = PatchImageDataset(
        parquet_path=args.data_file,
        patch_size=args.patch_size,
        transform=transform_eval,
        target_biomarkers=args.target_biomarkers,
        use_zarr=True,
        zarr_marker='HE',
        cache_row_groups=True,
        max_cached_row_groups=5
    )
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4,
        collate_fn=collate_fn
    )
    
    # 构建模型
    num_outputs = len(dataset.rgb_target) * 3 + len(dataset.non_rgb_target)
    model = ProteinPredictor.build_model(num_outputs)
    
    # 加载权重
    checkpoint = torch.load(args.model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    print(f"✅ 模型加载完成，输出维度: {num_outputs}")
    print(f"🎯 目标标记物: {dataset.target_biomarkers}")
    print(f"📊 测试集大小: {len(dataset)} 个样本")
    print()
    
    # 计算MSE loss
    print("🔮 开始评估...")
    total_sq_error = 0.0
    total_count = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="评估进度"):
            if batch is None:
                continue
                
            # 解包batch数据 (patch_tensor, exp_vec, valid_mask, center_x, center_y, img_idx)
            patches, exp_vec, valid_mask, _, _, _ = batch
            patches = patches.to(device)
            exp_vec = exp_vec.to(device)
            valid_mask = valid_mask.to(device).bool()
            
            # 模型预测
            outputs = model(patches)
            
            # 计算masked MSE loss
            mask_bool = valid_mask.bool()
            masked_pred = torch.masked_select(outputs, mask_bool)
            masked_target = torch.masked_select(exp_vec, mask_bool)
            
            if len(masked_pred) > 0:
                batch_loss = torch.nn.functional.mse_loss(masked_pred, masked_target, reduction="mean")
                batch_valid_count = int(valid_mask.sum().item())
                
                # 累加加权损失
                total_sq_error += batch_loss * batch_valid_count
                total_count += batch_valid_count
                num_batches += 1
    
    # 计算最终MSE
    if total_count > 0:
        final_mse = total_sq_error / total_count
        print(f"\n✅ 评估完成！")
        print(f"📊 处理批次: {num_batches}")
        print(f"📊 有效样本数: {total_count}")
        print(f"📈 测试集MSE Loss: {final_mse:.6f}")
        print(f"📈 测试集RMSE: {torch.sqrt(final_mse):.6f}")
    else:
        print("❌ 没有成功处理任何样本")

if __name__ == "__main__":
    main()
