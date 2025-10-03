#!/bin/bash

# 单张HE图像预测脚本
# 使用方法: ./predict_he_image.sh <input_image_path> <output_dir> <target_markers>
# 例如: ./predict_he_image.sh "TumorCenter_HE_block1_x1_y1_patient296.png" "output" "CD3"

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/zheng/zheng/miniconda3/envs/rosie_reproduce_311/lib:$LD_LIBRARY_PATH

# 激活conda环境
source /home/zheng/zheng/miniconda3/etc/profile.d/conda.sh
conda activate rosie_reproduce_311

INPUT_IMAGE="/home/zheng/zheng/mini2/hancock_data/TMA/TMA_TumorCenter_Cores_ori/tma_tumorcenter_HE/TumorCenter_HE_block1_x1_y1_patient296.png"
OUTPUT_DIR="/home/zheng/zheng/rosie_reproduce/roise/results"
TARGET_MARKERS="CD3"

# 设置模型路径
MODEL_PATH="/home/zheng/zheng/rosie_reproduce/roise/runs/best_model.pth"

echo "🚀 开始HE图像预测"
echo "📁 输入图像: $INPUT_IMAGE"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🎯 目标marker: $TARGET_MARKERS"
echo "🤖 模型路径: $MODEL_PATH"
echo ""

# 检查文件是否存在
if [ ! -f "$INPUT_IMAGE" ]; then
    echo "❌ 输入图像不存在: $INPUT_IMAGE"
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ 模型文件不存在: $MODEL_PATH"
    exit 1
fi

# 运行预测
python predict_single_image.py \
    --input_image "$INPUT_IMAGE" \
    --output_dir "$OUTPUT_DIR" \
    --target_markers $TARGET_MARKERS \
    --model_path "$MODEL_PATH" \
    --stride_size 48 \
    --patch_size 128 \
    --batch_size 32 \
    --smooth_sigma 1.0

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 预测完成！"
    echo "📁 结果保存在: $OUTPUT_DIR"
    
    # 列出生成的文件
    echo ""
    echo "📸 生成的文件:"
    ls -la "$OUTPUT_DIR"/*.png 2>/dev/null || echo "未找到PNG文件"
    ls -la "$OUTPUT_DIR"/*.npy 2>/dev/null || echo "未找到NPY文件"
else
    echo "❌ 预测失败！"
    exit 1
fi
